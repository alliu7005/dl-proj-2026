"""Attention blocks added on 2026-12-07 (docs/tried.md, "attention"). Each is off by default, and then
the model is the old one.

- ``BeatNotes`` + ``BeatNoteAttention`` (meter model, ``MeterConfig.note_xattn``): each tracked beat's
  state attends to the notes played in that beat. The old note encoder pooled them (mean and max), which
  overfit on ~1,100 works; this keeps each note and lets the beat choose which matter (the bass, the
  accent, the grouping), on today's far larger data (Gangqinpu: 3.8M more training beats).
- ``BeatHierarchy`` (note labeller, ``LabellerConfig.beat_level``): the notes of each beat of the grid
  are pooled into one token, the beat tokens attend to each other (rotary over the beat's time), and
  the result goes back to every note of the beat. Rhythm is then decided beat against beat, not only
  note against note: the model-side form of the stray-triplet rules that failed as post-processing.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class BeatNotes(nn.Module):
    """The meter model's note inputs (src/meter.py note_inputs, padded by collate) embedded and laid out
    per beat: returns (notes [B, K, P, d], valid [B, K, P]); a beat's notes past the P-th are dropped."""

    def __init__(self, n_features: int, d: int, per_beat: int = 16, dropout: float = 0.1):
        super().__init__()
        self.per_beat = per_beat
        self.inp = nn.Linear(n_features, d)
        self.pitch = nn.Embedding(128, d)
        self.mlp = nn.Sequential(nn.GELU(), nn.Linear(d, d), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(d)

    def forward(self, notes, k: int):
        feat, pitch, beat = notes
        b, m = beat.shape
        p = self.per_beat
        e = self.norm(self.mlp(self.inp(feat) + self.pitch(pitch.clamp(0, 127))))
        valid = beat >= 0
        bi = beat.clamp(min=0)
        pos = torch.arange(m, device=beat.device)[None].expand(b, -1)
        first = torch.full((b, k), m, device=beat.device, dtype=pos.dtype)
        first.scatter_reduce_(1, bi, pos.masked_fill(~valid, m), reduce="amin", include_self=True)
        rank = pos - first.gather(1, bi)
        keep = valid & (rank >= 0) & (rank < p)
        flat = (torch.arange(b, device=beat.device)[:, None] * k + bi) * p + rank.clamp(0, p - 1)
        out = torch.zeros(b * k * p, e.shape[-1], device=e.device, dtype=e.dtype)
        out.index_copy_(0, flat[keep], e[keep])
        ok = torch.zeros(b * k * p, device=e.device, dtype=torch.bool)
        ok[flat[keep]] = True
        return out.view(b, k, p, -1), ok.view(b, k, p)


class BeatNoteAttention(nn.Module):
    """One pre-norm residual block: the beat states [B, K, d] attend to their own notes ``BeatNotes``.
    A beat with no notes is left as it is. The output projection starts at zero: at step 0 the
    model is the plain meter model."""

    def __init__(self, d: int, heads: int, dropout: float = 0.1):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, notes, valid):
        b, k, p, d = notes.shape
        q = self.q(self.norm(x)).view(b, k, self.h, self.dh)
        kk, v = self.kv(notes).view(b, k, p, 2, self.h, self.dh).unbind(3)
        with torch.autocast(x.device.type, enabled=False):
            s = torch.einsum("bkhd,bkphd->bkhp", q.float(), kk.float()) / math.sqrt(self.dh)
            s = s.masked_fill(~valid[:, :, None, :], -1e4)
            w = s.softmax(-1)
        y = torch.einsum("bkhp,bkphd->bkhd", w.to(v.dtype), v).reshape(b, k, d)
        has = valid.any(-1, keepdim=True).to(y.dtype)
        return x + self.drop(self.o(y)) * has


def beat_groups(grid: torch.Tensor, note_mask: torch.Tensor) -> torch.Tensor:
    """[B, N] the beat of the grid each note is in (0, 1, ... in onset order; -1: no grid, or padding),
    from the labeller's grid features (src/notelabels.py grid_features, the last N_GRID_FEATURES
    columns: ... position in the bar / 4, bar length / 4, log2 seconds per quarter, quarters per beat
    / 4, has a grid). A new beat starts where the beat in the bar changes or the position falls
    back (a new bar)."""
    pos = grid[..., -5].float() * 4.0
    qpb = (grid[..., -2].float() * 4.0).clamp(min=0.25)
    has = (grid[..., -1] > 0.5) & note_mask
    beat = torch.floor(pos / qpb + 1e-3)
    prev_beat = torch.cat([beat[:, :1] - 1, beat[:, :-1]], 1)
    prev_pos = torch.cat([pos[:, :1] + 1, pos[:, :-1]], 1)
    prev_has = torch.cat([torch.zeros_like(has[:, :1]), has[:, :-1]], 1)
    new = has & ((beat != prev_beat) | (pos < prev_pos - 1e-3) | ~prev_has)
    g = torch.cumsum(new.long(), 1) - 1
    return torch.where(has & (g >= 0), g, torch.full_like(g, -1))


class BeatHierarchy(nn.Module):
    """Notes -> beat tokens (mean of their states) -> ``layers`` self-attention layers over the beats
    (rotary over each beat's mean onset, 0.1-64 s) -> added back to every note of its beat. The output
    projection starts at zero: at step 0 the labeller is the plain one."""

    def __init__(self, enc_cfg, layers: int):
        super().__init__()
        from .scoreformer import EncoderLayer
        d = enc_cfg.d_model
        self.inp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.layers = nn.ModuleList(EncoderLayer(enc_cfg) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        dh = d // enc_cfg.n_heads
        periods = torch.logspace(math.log10(0.1), math.log10(64), dh // 2)
        self.register_buffer("freq", 2 * math.pi / periods, persistent=False)

    def forward(self, h, onset, groups):
        from .scoreformer import rope_angles
        b, n, d = h.shape
        valid = groups >= 0
        gi = groups.clamp(min=0)
        w = valid.to(h.dtype)[..., None]
        tok = torch.zeros(b, n, d, device=h.device, dtype=h.dtype).scatter_add_(1, gi[..., None].expand(-1, -1, d), h * w)
        cnt = torch.zeros(b, n, device=h.device, dtype=h.dtype).scatter_add_(1, gi, valid.to(h.dtype))
        t = torch.zeros(b, n, device=h.device, dtype=torch.float32).scatter_add_(
            1, gi, onset.float() * valid.float())
        tmask = cnt > 0
        tmask[:, 0] |= ~tmask.any(1)   # a window with no grid at all: one dummy key, so no row is all masked
        tok = self.inp(tok / cnt.clamp(min=1)[..., None])
        t = t / cnt.float().clamp(min=1)
        cos, sin = rope_angles(t, self.freq)
        m = tmask[:, None, None, :]
        for layer in self.layers:
            tok = layer(tok, cos, sin, m)
        back = self.out(self.norm(tok)).gather(1, gi[..., None].expand(-1, -1, d))
        return h + back * w
