"""Shared helpers for train.py / infer.py: config loading, data selection, LoRA targets, GPU checks."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

# Attention projections everywhere + MLP projections of the dense layer 0 and of every shared expert.
# Routed experts (mlp.experts.<i>.*) and the router (mlp.gate) are deliberately NOT matched.
# PEFT treats a str target_modules as a regex that must fullmatch the module name.
DEFAULT_TARGET_REGEX = (
    r".*\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|.*\.layers\.0\.mlp\.(gate_proj|up_proj|down_proj)"
    r"|.*\.layers\.\d+\.mlp\.shared_experts\.(gate_proj|up_proj|down_proj)"
)

# Response marker. The checkpoint's template renders every assistant turn as
# "<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>" (non-thinking), which is
# exactly the generation prompt with enable_thinking=False, so loss starts at the content.
INSTRUCTION_PART = "<|im_start|>user\n"
RESPONSE_PART = "<|im_start|>assistant\n<think>\n\n</think>\n\n"

# A think block plus the blank-line separator the chat template puts after it ("</think>\n\n").
THINK_RE = re.compile(r"<think>.*?</think>\n{0,2}", re.S)


def load_config(path: str | Path) -> dict:
    """YAML config with optional `inherit: <other.yaml>` (relative to this file's dir)."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        base = load_config(path.parent / parent)
        base.update(cfg)
        cfg = base
    return cfg


def read_jsonl(path: str | Path, groups: list[str] | None = None, limit: int | None = None,
               seed: int = 42) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if groups and (r.get("meta") or {}).get("group") not in groups:
                continue
            rows.append(r)
    if limit is not None and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    return rows


def strip_think(text: str) -> tuple[str, bool]:
    """Remove <think>...</think> blocks (and stray tags) only; all other whitespace/newlines are kept."""
    had = "<think>" in text or "</think>" in text
    if had:
        text = THINK_RE.sub("", text).replace("<think>", "").replace("</think>", "")
    return text, had


def disable_peft_torchao() -> None:
    """peft 0.18.1 imports a symbol removed in torchao 0.18 whenever torchao is installed (unsloth patches
    this at train time). We never use torchao-quantized weights, so turn that dispatch path off."""
    import peft.tuners.lora.torchao as _pt
    _pt.is_torchao_available = lambda: False


def _saved_lora_key(name: str) -> str:
    """Model param '...q_proj.lora_A.default.weight' -> saved adapter key '...q_proj.lora_A.weight'."""
    return re.sub(r"\.(lora_[AB])\.[^.]+\.weight$", r".\1.weight", name)


def load_adapter_strict(model, adapter_dir: str | Path) -> int:
    """Load a saved LoRA adapter into an already-built PEFT model; fail loudly on any mismatch.

    Checks: adapter file exists, every lora_A/lora_B param of the model has a saved tensor of the same
    shape, set_peft_model_state_dict reports no unexpected keys, and afterwards every LoRA param equals
    its saved tensor. Returns the number of LoRA tensors loaded.
    """
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    path = Path(adapter_dir) / "adapter_model.safetensors"
    if not path.exists():
        raise FileNotFoundError(f"init_adapter: {path} not found")
    sd = load_file(str(path))
    lora = {n: p for n, p in model.named_parameters() if ".lora_A." in n or ".lora_B." in n}
    if not lora:
        raise RuntimeError("init_adapter: model has no LoRA parameters (build the PEFT model first)")
    missing = [n for n in lora if _saved_lora_key(n) not in sd]
    bad_shape = [n for n in lora if _saved_lora_key(n) in sd
                 and tuple(sd[_saved_lora_key(n)].shape) != tuple(lora[n].shape)]
    if missing or bad_shape:
        raise RuntimeError(
            f"init_adapter {adapter_dir}: {len(missing)} LoRA params have no saved tensor (e.g. {missing[:3]}), "
            f"{len(bad_shape)} have a shape mismatch (e.g. {bad_shape[:3]}); target_modules/lora_r must match")
    res = set_peft_model_state_dict(model, sd)
    unexpected = list(getattr(res, "unexpected_keys", None) or [])
    if unexpected:
        raise RuntimeError(f"init_adapter {adapter_dir}: {len(unexpected)} unexpected keys, e.g. {unexpected[:3]}")
    not_loaded = [n for n, p in lora.items()
                  if not torch.equal(p.detach().cpu(), sd[_saved_lora_key(n)].to(p.dtype).cpu())]
    if not_loaded:
        raise RuntimeError(f"init_adapter {adapter_dir}: {len(not_loaded)} LoRA params did not receive the "
                           f"saved values, e.g. {not_loaded[:3]}")
    return len(lora)


def gpu_free_gb() -> float:
    import torch
    free, _ = torch.cuda.mem_get_info()
    return free / (1 << 30)


def resolve_4bit(setting, threshold_gb: float = 45.0) -> bool:
    free = gpu_free_gb()
    print(f"[gpu] free VRAM: {free:.1f} GiB (threshold {threshold_gb} GiB)", flush=True)
    if setting == "auto":
        use = free < threshold_gb
        print(f"[gpu] load_in_4bit=auto -> {use}", flush=True)
        return use
    return bool(setting)


def count_trainable(model) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
