"""LoRA SFT of MiniCPM5-15B-A2.5B with Unsloth (based on OpenBMB's train_unsloth.py recipe).

    python train/train.py --config configs/train_stage_a.yaml [--max_samples N] [--steps N] [--output_dir DIR]
                          [--resume PATH|latest] [--allow_slow_4bit]

Trains on the `messages` field of data/sft/*.jsonl, loss on assistant content only, non-thinking chat
rendering (empty <think></think> block, identical to inference with enable_thinking=False).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DEFAULT_TARGET_REGEX, INSTRUCTION_PART, RESPONSE_PART, ROOT, count_trainable,  # noqa: E402
                    load_adapter_strict, load_config, read_jsonl, resolve_4bit)

# Unsloth must be imported before transformers/trl/peft.
from unsloth import FastModel, UnslothTrainer  # noqa: E402
from unsloth.chat_templates import train_on_responses_only  # noqa: E402

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from transformers import TrainerCallback, set_seed  # noqa: E402
from trl import SFTConfig  # noqa: E402


class ThroughputCallback(TrainerCallback):
    """Logs peak VRAM and step wall-clock; tokens/s comes from num_input_tokens_seen."""

    def __init__(self):
        self.t0 = None

    def on_train_begin(self, args, state, control, **kw):
        torch.cuda.reset_peak_memory_stats()
        self.t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kw):
        if logs is None:
            return
        logs["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / (1 << 30), 2)
        logs["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / (1 << 30), 2)
        el = time.time() - self.t0
        logs["elapsed_s"] = round(el, 1)
        if state.num_input_tokens_seen:
            logs["tok_per_s"] = round(state.num_input_tokens_seen / el, 1)


def build_dataset(rows, tokenizer, max_len):
    texts, dropped = [], 0
    for r in rows:
        text = tokenizer.apply_chat_template(r["messages"], tokenize=False, enable_thinking=False)
        # the template already emits <s>; tokenize without adding another BOS
        ids = tokenizer(text, add_special_tokens=False).input_ids
        if len(ids) > max_len:  # never truncate away the target
            dropped += 1
            continue
        texts.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
    return Dataset.from_list(texts), dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--steps", type=int, default=-1)
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--eval_max_samples", type=int, default=None)
    ap.add_argument("--resume", default=None, metavar="PATH|latest",
                    help="resume from a checkpoint dir, or 'latest' = newest checkpoint-* in output_dir")
    ap.add_argument("--allow_slow_4bit", action="store_true",
                    help="permit a QLoRA run (fast MoE patch is unavailable in 4-bit: ~13x slower)")
    cli = ap.parse_args()

    cfg = load_config(cli.config)
    seed = cfg.get("seed", 42)
    set_seed(seed)
    os.chdir(ROOT)
    out_dir = Path(cli.output_dir or cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    max_len = cfg["max_seq_length"]
    eval_steps, save_steps = cfg["eval_steps"], cfg["save_steps"]
    if 0 < cli.steps <= eval_steps:  # short runs (smoke): still exercise eval + checkpointing
        eval_steps = save_steps = max(1, cli.steps // 2)

    load_4bit = resolve_4bit(cfg.get("load_in_4bit", "auto"))
    if load_4bit and not cli.allow_slow_4bit:
        raise SystemExit(
            "[gpu] load_in_4bit resolved to True (free VRAM < 45 GiB or forced). In 4-bit the routed experts are "
            "bnb Linear4bit, so the grouped-GEMM MoE patch is skipped and training is ~13x slower. Free GPU "
            "memory and retry, or pass --allow_slow_4bit to run QLoRA anyway.")
    gc = cfg.get("gradient_checkpointing", "unsloth")

    args = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=cfg["num_train_epochs"],
        max_steps=cli.steps,
        max_length=max_len,
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler"],
        warmup_steps=cfg["warmup_ratio"],  # float < 1 = ratio (transformers 5)
        optim=cfg.get("optim", "adamw_torch"),
        weight_decay=cfg["weight_decay"],
        bf16=cfg.get("bf16", True),
        tf32=False,
        gradient_checkpointing=bool(gc),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        packing=False,
        padding_free=False,
        dataset_text_field="text",
        logging_steps=cfg.get("logging_steps", 10),
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=cfg["save_total_limit"],
        save_only_model=False,  # keep optimizer/scheduler/RNG state so --resume works
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        include_num_input_tokens_seen="non_padding",
        report_to="none",
        seed=seed,
        data_seed=seed,
    )

    model, tokenizer = FastModel.from_pretrained(
        model_name=cfg["model"],
        max_seq_length=max_len,
        dtype=torch.bfloat16,
        load_in_4bit=load_4bit,
        load_in_16bit=not load_4bit,
        full_finetuning=False,
        trust_remote_code=True,
        fix_tokenizer=False,
        device_map={"": torch.cuda.current_device()},
        attn_implementation="sdpa",
        use_gradient_checkpointing=gc,
        return_logits=True,
    )
    targets = cfg.get("target_modules") or DEFAULT_TARGET_REGEX
    model = FastModel.get_peft_model(
        model,
        r=cfg["lora_r"],
        target_modules=targets,
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        bias="none",
        use_gradient_checkpointing=gc,
        random_state=seed,
    )
    if cfg.get("fast_moe", True) and not load_4bit:
        from moe_fast import patch_moe  # frozen routed experts -> grouped GEMM (same math, ~10x faster)
        print(f"[moe] grouped-GEMM experts patched in {patch_moe(model)} blocks", flush=True)
    if cfg.get("init_adapter"):
        n_loaded = load_adapter_strict(model, cfg["init_adapter"])  # raises on any mismatch
        print(f"[init] loaded adapter {cfg['init_adapter']}: {n_loaded} LoRA tensors verified", flush=True)
    lora_mods = sorted({n.rsplit(".lora_A", 1)[0] for n, _ in model.named_parameters() if ".lora_A" in n})
    trainable, total = count_trainable(model)
    print(f"[lora] {len(lora_mods)} LoRA modules; trainable {trainable:,} / {total:,} "
          f"({100 * trainable / total:.3f}%)", flush=True)
    print("[lora] sample modules:", lora_mods[:6], "...", lora_mods[-3:], flush=True)
    (out_dir / "lora_modules.txt").write_text("\n".join(lora_mods) + "\n", encoding="utf-8")

    train_rows = read_jsonl(cfg["train_file"], cfg.get("groups"), cli.max_samples, seed)
    eval_n = cli.eval_max_samples or cfg.get("eval_max_samples")
    eval_rows = read_jsonl(cfg["eval_file"], cfg.get("eval_groups"), eval_n, seed)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_ds, dropped = build_dataset(train_rows, tokenizer, max_len)
    eval_ds, edropped = build_dataset(eval_rows, tokenizer, max_len)
    print(f"[data] train {len(train_ds)} (dropped {dropped} > {max_len} tok), eval {len(eval_ds)} "
          f"(dropped {edropped})", flush=True)

    trainer = UnslothTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
                             processing_class=tokenizer, callbacks=[ThroughputCallback()])
    if cfg.get("train_on_responses_only", True):
        trainer = train_on_responses_only(trainer, instruction_part=INSTRUCTION_PART,
                                          response_part=RESPONSE_PART)
    # Sanity: show what the loss sees for one example.
    ex = trainer.train_dataset[0]
    ids, labels = ex["input_ids"], ex["labels"]
    n_bos = sum(1 for i in ids[:3] if i == tokenizer.bos_token_id)
    print(f"[check] leading BOS tokens: {n_bos}")
    print("[check] supervised text:", repr(tokenizer.decode([i for i, l in zip(ids, labels) if l != -100])))

    resume = None
    if cli.resume:
        resume = True if cli.resume == "latest" else cli.resume
        print(f"[resume] resume_from_checkpoint={resume}", flush=True)
    result = trainer.train(resume_from_checkpoint=resume)
    best = out_dir / "best"
    trainer.save_model(str(best))
    tokenizer.save_pretrained(str(best))
    final_eval = trainer.evaluate()
    stats = {
        "train_runtime_s": result.metrics.get("train_runtime"),
        "train_loss": result.metrics.get("train_loss"),
        "global_step": trainer.state.global_step,
        "num_input_tokens_seen": trainer.state.num_input_tokens_seen,
        "tok_per_s": trainer.state.num_input_tokens_seen / max(result.metrics.get("train_runtime", 1), 1e-9),
        "peak_alloc_gib": torch.cuda.max_memory_allocated() / (1 << 30),
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / (1 << 30),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "final_eval": final_eval,
        "load_in_4bit": load_4bit,
        "trainable_params": trainable,
        "n_train": len(train_ds),
        "n_eval": len(eval_ds),
    }
    (out_dir / "train_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (out_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1), encoding="utf-8")
    print("[done]", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
