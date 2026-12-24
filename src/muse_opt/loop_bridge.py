"""LoopBridge: lightweight zero-init adapter for multi-iteration latent looping.

Active ONLY on extra loop iterations t in {0, ..., L-1} over a fixed contiguous
backbone window [start, end). When L == 0 (low/medium reasoning effort), LoopBridge
is never called so the base model remains 100% bit-exact untouched.

Initialization guarantees step 0 == exact zero-shot damped/anchored recurrence:
  h_in   = (1 - sigmoid(beta_t)) * h + sigmoid(beta_t) * h_0 + W_up[t](SiLU(W_down[t](RMSNorm(h))))
  h_next = h + alpha_vec[t] * (F_t(h_in) - h)
with W_up[t] initialized to zeros and alpha_vec[t] initialized to the chosen scalar schedule.
"""

from __future__ import annotations

import math
import pathlib
from dataclasses import asdict, dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class LoopBridgeConfig:
    d_model: int = 6656
    rank: int = 256
    l_max: int = 3
    window_start: int = 12
    window_end: int = 26
    init_alphas: tuple[float, ...] = (0.4, 0.3, 0.25)
    init_beta: float = 0.15
    eps: float = 1e-5
    use_norm_match: bool = False


class _IterBridge(nn.Module):
    def __init__(self, d_model: int, rank: int, init_alpha: float, init_beta: float, eps: float):
        super().__init__()
        self.norm_w = nn.Parameter(torch.ones(d_model))
        self.w_down = nn.Linear(d_model, rank, bias=False)
        self.w_up = nn.Linear(rank, d_model, bias=False)
        self.alpha_vec = nn.Parameter(torch.full((d_model,), float(init_alpha)))
        b = min(max(float(init_beta), 1e-4), 1.0 - 1e-4)
        self.beta_logit = nn.Parameter(torch.tensor(math.log(b / (1.0 - b))))
        self.eps = eps
        nn.init.normal_(self.w_down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.w_up.weight)

    def prepare_input(self, h: torch.Tensor, h_0: torch.Tensor) -> torch.Tensor:
        beta = torch.sigmoid(self.beta_logit).to(torch.float32)
        mixed = (1.0 - beta) * h.float() + beta * h_0.float()
        hn = F.rms_norm(h.float(), (h.shape[-1],), self.norm_w.float(), self.eps).to(self.w_down.weight.dtype)
        delta = self.w_up(F.silu(self.w_down(hn))).float()
        return (mixed + delta).to(h.dtype)

    def apply_update(self, h: torch.Tensor, h_0: torch.Tensor, h_loop: torch.Tensor, *, use_norm_match: bool = False) -> torch.Tensor:
        alpha = self.alpha_vec.float()
        out = h.float() + alpha * (h_loop.float() - h.float())
        if use_norm_match:
            rms_ref = h_0.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            rms_out = out.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            out = out * (rms_ref / rms_out)
        return out.to(h.dtype)


class LoopBridge(nn.Module):
    def __init__(self, cfg: LoopBridgeConfig):
        super().__init__()
        self.cfg = cfg
        alphas: list[float] = list(cfg.init_alphas)
        while len(alphas) < cfg.l_max:
            alphas.append(alphas[-1] if alphas else 0.35)
        self.iters = nn.ModuleList(
            [
                _IterBridge(cfg.d_model, cfg.rank, alphas[t], cfg.init_beta, cfg.eps)
                for t in range(cfg.l_max)
            ]
        )

    def prepare_input(self, t: int, h: torch.Tensor, h_0: torch.Tensor) -> torch.Tensor:
        return self.iters[t].prepare_input(h, h_0)

    def apply_update(self, t: int, h: torch.Tensor, h_0: torch.Tensor, h_loop: torch.Tensor) -> torch.Tensor:
        return self.iters[t].apply_update(h, h_0, h_loop, use_norm_match=self.cfg.use_norm_match)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def save_loop_bridge(bridge: LoopBridge, path: str | pathlib.Path, extra_meta: dict | None = None) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": asdict(bridge.cfg),
        "state_dict": {k: v.detach().cpu().to(torch.bfloat16) for k, v in bridge.state_dict().items()},
        "meta": extra_meta or {},
    }
    torch.save(payload, p)


def load_loop_bridge(path: str | pathlib.Path, map_location: str | torch.device = "cpu", dtype: torch.dtype | None = None) -> tuple[LoopBridge, dict]:
    payload = torch.load(pathlib.Path(path), map_location=map_location, weights_only=True)
    cd = dict(payload["config"])
    if isinstance(cd.get("init_alphas"), list):
        cd["init_alphas"] = tuple(cd["init_alphas"])
    cfg = LoopBridgeConfig(**cd)
    bridge = LoopBridge(cfg)
    sd = payload["state_dict"]
    if dtype is not None:
        sd = {k: v.to(dtype) for k, v in sd.items()}
    bridge.load_state_dict(sd, strict=True)
    bridge.to(map_location)
    if dtype is not None:
        bridge.to(dtype)
    return bridge, dict(payload.get("meta") or {})


def normalize_for_dedup(text: str) -> str:
    return "".join(ch.lower() for ch in text if ch.isalnum())


def build_exclusion_keys(jsonl_paths: Sequence[str | pathlib.Path], prefix_len: int = 80) -> set[str]:
    """Build normalized substring exclusion set from held-out eval JSONLs."""
    keys: set[str] = set()
    for p in jsonl_paths:
        path = pathlib.Path(p)
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            import json
            rec = json.loads(line)
            for field in ("problem", "prompt", "question_content", "problem_statement"):
                val = rec.get(field)
                if isinstance(val, str) and len(val) >= 40:
                    norm = normalize_for_dedup(val)
                    if len(norm) >= prefix_len:
                        keys.add(norm[:prefix_len])
    return keys


def is_contaminated(text: str, excl_keys: set[str], prefix_len: int = 80) -> bool:
    if not excl_keys:
        return False
    norm = normalize_for_dedup(text)
    if len(norm) < prefix_len:
        return False
    return norm[:prefix_len] in excl_keys
