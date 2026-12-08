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

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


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
    had = "<think>" in text or "</think>" in text
    if had:
        text = THINK_RE.sub("", text).replace("<think>", "").replace("</think>", "")
    return text.strip(), had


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
