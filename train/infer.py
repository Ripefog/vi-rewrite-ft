"""Batch inference for MiniCPM5 (+ optional LoRA adapter); greedy, enable_thinking=False.

File mode:
    python train/infer.py --model ckpt/MiniCPM5-15B-A2.5B [--adapter DIR] --input X.jsonl --output Y.jsonl [--limit N]
Eval mode (vrw.eval.run.run_eval over data/sft/test_*.jsonl):
    python train/infer.py --model ... [--adapter DIR] --eval --run_name NAME [--limit 200] [--few_shot 3]

max_new_tokens per batch = int(1.5 * max(user-turn tokens in batch)) + 16, no global cap.
Any <think>...</think> in the output is stripped and counted.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, read_jsonl, strip_think  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

# Few-shot demos for the zero-shot baseline (inserted as prior user/assistant turns after the system prompt).
FEW_SHOT = [
    ("[domain: y_te]\nBenh nhan bi tang huyet ap, duoc chi dinh dung amlodipin 5mg moi ngay.",
     "Bệnh nhân bị tăng huyết áp, được chỉ định dùng amlodipin 5mg mỗi ngày."),
    ("Khách hàng muốn đăng kí gói cước V120 nhưng chưa nhận đuợc tin nhắn sác nhận.",
     "Khách hàng muốn đăng ký gói cước V120 nhưng chưa nhận được tin nhắn xác nhận."),
    ("[domain: tai_chinh]\nCổ phiếu HPG tăng 2,5% trong phiên sáng nay.",
     "Cổ phiếu HPG tăng 2,5% trong phiên sáng nay."),
]


class Predictor:
    def __init__(self, model_path: str, adapter: str | None = None, batch_size: int = 32,
                 few_shot: int = 0, max_batch_tokens: int = 48000, fast_moe: bool = True):
        self.tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation="sdpa", trust_remote_code=True)
        if fast_moe:
            from moe_fast import patch_moe
            print(f"[moe] grouped-GEMM experts patched in {patch_moe(self.model)} blocks", flush=True)
        if adapter:
            # peft 0.18.1 imports a symbol removed in torchao 0.18 when torchao is installed (unsloth
            # patches this at train time); we never use torchao-quantized weights, so disable that path.
            import peft.tuners.lora.torchao as _pt
            _pt.is_torchao_available = lambda: False
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.batch_size = batch_size
        self.max_batch_tokens = max_batch_tokens
        self.few_shot = FEW_SHOT[:few_shot]
        eos = self.model.generation_config.eos_token_id
        self.eos = eos if isinstance(eos, list) else [eos]
        self.n_think = 0
        self.n_total = 0
        self.gen_tokens = 0
        self.gen_time = 0.0

    def _prompt(self, messages: list[dict]) -> str:
        msgs = [m for m in messages if m["role"] != "assistant"]
        if self.few_shot:
            demos = []
            for u, a in self.few_shot:
                demos += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
            i = 1 if msgs and msgs[0]["role"] == "system" else 0
            msgs = msgs[:i] + demos + msgs[i:]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)

    def _user_len(self, messages: list[dict]) -> int:
        user = [m["content"] for m in messages if m["role"] == "user"][-1]
        return len(self.tok(user, add_special_tokens=False).input_ids)

    @torch.inference_mode()
    def _generate(self, prompts: list[str], budgets: list[int]) -> list[str]:
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(0)
        t0 = time.time()
        out = self.model.generate(**enc, max_new_tokens=max(budgets), do_sample=False,
                                  temperature=None, top_p=None, top_k=None,
                                  eos_token_id=self.eos, pad_token_id=self.tok.pad_token_id)
        self.gen_time += time.time() - t0
        gen = out[:, enc.input_ids.shape[1]:]
        texts = []
        for row in gen:
            ids = row.tolist()
            n = next((k for k, t in enumerate(ids) if t in self.eos), len(ids))
            self.gen_tokens += n
            texts.append(self.tok.decode(ids[:n], skip_special_tokens=True))
        return texts

    def __call__(self, items: list[dict]) -> list[str]:
        """items: {id, messages (no assistant), src, domain} -> hypotheses (run_eval predict_fn)."""
        prompts = [self._prompt(it["messages"]) for it in items]
        budgets = [int(1.5 * self._user_len(it["messages"])) + 16 for it in items]
        plen = [len(self.tok(p, add_special_tokens=False).input_ids) for p in prompts]
        order = sorted(range(len(items)), key=lambda k: -(plen[k] + budgets[k]))
        res: list[str] = [""] * len(items)
        k = 0
        while k < len(order):
            # length-sorted batches bounded by count and by padded (prompt+gen) token volume
            j = k + 1
            while (j < len(order) and j - k < self.batch_size
                   and (j - k + 1) * (plen[order[k]] + budgets[order[k]]) <= self.max_batch_tokens):
                j += 1
            idx = order[k:j]
            for i, t in zip(idx, self._generate([prompts[i] for i in idx], [budgets[i] for i in idx])):
                clean, had = strip_think(t)
                self.n_think += had
                self.n_total += 1
                res[i] = clean
            k = j
        return res

    def stats(self) -> dict:
        return {"n": self.n_total, "n_think_stripped": self.n_think, "gen_tokens": self.gen_tokens,
                "gen_time_s": round(self.gen_time, 1),
                "gen_tok_per_s": round(self.gen_tokens / self.gen_time, 1) if self.gen_time else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--input")
    ap.add_argument("--output")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--test_dir", default="data/sft")
    ap.add_argument("--eval_out", default="outputs/eval")
    ap.add_argument("--tests", nargs="*", default=None)
    ap.add_argument("--run_name", default="run")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--few_shot", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--no_fast_moe", action="store_true", help="use the reference per-expert loop")
    a = ap.parse_args()

    import os
    os.chdir(ROOT)
    free = torch.cuda.mem_get_info()[0] / (1 << 30)
    print(f"[gpu] free VRAM before load: {free:.1f} GiB", flush=True)
    pred = Predictor(a.model, a.adapter, a.batch_size, a.few_shot, fast_moe=not a.no_fast_moe)
    t0 = time.time()
    if a.eval:
        from vrw.eval.run import run_eval
        res = run_eval(pred, Path(a.test_dir), Path(a.eval_out), test_names=a.tests, limit=a.limit,
                       run_name=a.run_name)
        summary = {t: {k: v for k, v in m.items() if k != "by_domain"} for t, m in res.items()}
        print(json.dumps(summary, ensure_ascii=False, indent=1))
    else:
        rows = read_jsonl(a.input)[: a.limit] if a.limit else read_jsonl(a.input)
        items = [{"id": r.get("id"), "messages": r["messages"], "src": r.get("src"),
                  "domain": r.get("domain")} for r in rows]
        hyps = pred(items)
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        with open(a.output, "w", encoding="utf-8") as f:
            for r, h in zip(rows, hyps):
                f.write(json.dumps({"id": r.get("id"), "src": r.get("src"), "hyp": h, "ref": r.get("tgt")},
                                   ensure_ascii=False) + "\n")
    st = pred.stats()
    st["wall_s"] = round(time.time() - t0, 1)
    st["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / (1 << 30), 2)
    print("[stats]", json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
