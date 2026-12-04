"""Scoreformer: performed notes -> score tokens, with time-aware attention.

Same interface as ``src.model.Score2Seq`` (``forward(notes, note_mask, dec_in)`` and
``generate(notes, note_mask, prefix, eos_id)``), so it trains on the same batches and is scored by
the same evaluation code. What is different:

Encoder (one vector per performed note, input = the Dataset's [B, N, 8] features)
  * The standardized features are mapped back to seconds inside the model (the train-set mean/std
    are stored in the config), so the encoding does not depend on the feature scaling.
  * Inter-onset gap and duration are log-binned and embedded, velocity is binned: an embedding per
    bin can learn non-linear effects ("a 30 ms gap means a chord, 300 ms means a new beat") that a
    single linear layer on the standardized value cannot. The standardized values are still added
    through a linear layer for the detail inside a bin.
  * **Time rotary attention**: self-attention uses rotary position embeddings driven by each note's
    onset time in seconds instead of its index, with periods from 20 ms to 60 s. Attention between
    two notes then depends on how far apart in time they were played, at any resolution a
    rhythm needs; the note index carries no musical meaning (chord notes are ordered by pitch).
Decoder
  * Standard rotary positions over the token index (no learned position table, so no hard length
    limit), causal self-attention + cross-attention to the notes, SwiGLU feed-forward, pre-norm.
  * Tied input/output embeddings; KV-cached greedy decoding.

Three switches, off by default (pace/attention.sh compares them), each leaving everything else as it is:
  * ``pitch_bias``: encoder attention adds a learned number per layer, head and signed interval between two notes.
  * ``beat_rope``: half of the encoder's rotary pairs turn with the note's position in beats instead of seconds. Needs
    two more input columns (src/beats.py position_columns); a window with a note without a position keeps all seconds.
    ``beat_fill``: the positions are counted through the holes between the tracked beats, so few windows are without.
  * ``alignment_bias``: each decoder layer guesses where in the window it is and half of the cross-attention heads
    prefer the notes played around there. Soft: nothing is forbidden, going back is allowed.

Sizes (``PRESETS``): small ~8M, base ~45M, large ~133M parameters (vocab 621).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

PRESETS = {
    "small": dict(d_model=256, n_heads=4, enc_layers=4, dec_layers=4, ff=1024),
    "base": dict(d_model=512, n_heads=8, enc_layers=6, dec_layers=6, ff=2048),
    "large": dict(d_model=768, n_heads=12, enc_layers=8, dec_layers=8, ff=3072),
}


@dataclass
class ScoreformerConfig:
    vocab_size: int
    d_model: int = 512
    n_heads: int = 8
    enc_layers: int = 6
    dec_layers: int = 6
    ff: int = 2048
    dropout: float = 0.1
    max_tokens: int = 2048        # longest decoder sequence (prompt + target) generate() will produce
    max_notes: int = 1024         # inputs are truncated to this many notes by the collate
    # train-set mean / std of the standardized feature columns 1-4 (onset, ioi, log_dur, velocity);
    # identity if the Dataset doesn't standardize
    feat_mean: list = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    feat_std: list = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0])
    time_min_period: float = 0.02  # seconds, finest time scale of the encoder's rotary attention
    time_max_period: float = 60.0
    n_time_bins: int = 64
    n_vel_bins: int = 32
    n_features: int = 8           # per-note input features: 8, or 10 with context notes (dataset.py)
    context_before: int = 0       # context notes the Dataset / pipeline add before each window
    context_after: int = 0        # ... and after it (0 = none)
    aux_metrical: bool = False    # auxiliary head: each note's downbeat / beat phase (src/metrical.py)
    beat_features: bool = False   # + per-note beat features (src/beats.py): n_features + 7
    pitch_bias: bool = False      # the attention switches (module docstring)
    beat_rope: bool = False       # input: n_features + 2 columns, the last two are not embedded
    beat_fill: bool = False       # beat_rope: how its input columns are made (src/beats.py beat_positions); same model
    alignment_bias: bool = False

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------------------------

def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of channels of x [B,H,T,dh] by angles given as cos/sin [B,1,T,dh/2]."""
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


def rope_angles(pos: torch.Tensor, inv_freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """pos [B,T] (index or seconds) -> cos, sin [B,1,T,dh/2]. Computed in float32 (onset seconds x
    2pi/20ms reach ~20k rad, far beyond bf16 precision); ``rope`` casts the result."""
    ang = pos.float()[..., None] * inv_freq.float()
    return ang.cos()[:, None], ang.sin()[:, None]


def pitch_intervals(pitch: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MIDI pitch [B,N], real notes [B,N] -> [B,N,N] index of the interval query minus key: 87 = unison, 99 = the
    query an octave above, 0..174. Any valid index where a note is padding."""
    p = torch.where(mask, pitch, torch.zeros_like(pitch)).round().long()
    return (p[:, :, None] - p[:, None, :]).clamp(-87, 87) + 87


def window_times(onset: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Onset seconds -> 0 (the window's first note) to 1 (its last); 0 for padding and when all are at once."""
    inf = float("inf")
    lo = onset.masked_fill(~mask, inf).amin(1, keepdim=True)
    span = onset.masked_fill(~mask, -inf).amax(1, keepdim=True) - lo
    t = (onset - lo) / span.clamp(min=1e-3)
    return torch.where(mask & (span > 1e-3), t, torch.zeros_like(t))


class AlignmentBias(nn.Module):
    """Added to the cross-attention scores: each decoder position's guess of where in the window it is (0-1), and for
    the first half of the heads -g ((note time - guess) / WIDTH)^2, g > 0 learned per head."""
    WIDTH = 0.15

    def __init__(self, d: int, h: int):
        super().__init__()
        self.h, self.local = h, h // 2
        self.center = nn.utils.skip_init(nn.Linear, d, 1)     # skip_init: the arms keep the same random numbers
        nn.init.zeros_(self.center.weight)
        nn.init.zeros_(self.center.bias)
        self.raw_g = nn.Parameter(torch.full((self.local,), math.log(math.expm1(0.01))))

    def forward(self, x, mem_time, mem_mask):
        """x [B,T,D], mem_time [B,N], mem_mask [B,1,1,N] -> [B,H,T,N]."""
        c = torch.sigmoid(self.center(x).float())                                 # [B,T,1]
        far = ((mem_time.float()[:, None] - c) / self.WIDTH).square()[:, None]    # [B,1,T,N]
        near = -F.softplus(self.raw_g.float())[None, :, None, None] * far
        free = torch.zeros_like(far).expand(-1, self.h - self.local, -1, -1)
        return torch.cat([near, free], 1).masked_fill(~mem_mask, float("-inf"))


class SwiGLU(nn.Module):
    def __init__(self, d: int, ff: int, p: float):
        super().__init__()
        h = int(ff * 2 / 3)  # same parameter count as a GELU MLP of width ff
        self.w12 = nn.Linear(d, 2 * h)
        self.w3 = nn.Linear(h, d)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class Attention(nn.Module):
    """Multi-head attention on F.scaled_dot_product_attention. Self-attention takes rotary cos/sin
    and an optional KV cache; cross-attention takes precomputed memory keys/values."""

    def __init__(self, d: int, h: int, p: float, cross: bool = False):
        super().__init__()
        self.h, self.dh, self.p = h, d // h, p
        if cross:
            self.q = nn.Linear(d, d)
            self.kv = nn.Linear(d, 2 * d)
        else:
            self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)

    def _split(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.dh).transpose(1, 2)

    def _merge(self, x):
        B, H, T, dh = x.shape
        return x.transpose(1, 2).reshape(B, T, H * dh)

    def memory_kv(self, memory):
        k, v = self.kv(memory).chunk(2, dim=-1)
        return self._split(k), self._split(v)

    def self_attn(self, x, cos, sin, mask=None, causal=False, cache=None):
        q, k, v = (self._split(t) for t in self.qkv(x).chunk(3, dim=-1))
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        if mask is not None and mask.is_floating_point():
            mask = mask.to(q.dtype)
        if cache is not None:
            k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
        p = self.p if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p,
                                           is_causal=causal and mask is None)
        return self.o(self._merge(a)), (k, v)

    def cross_attn(self, x, mem_kv, mem_mask):
        p = self.p if self.training else 0.0
        q = self._split(self.q(x))
        if mem_mask.is_floating_point():
            mem_mask = mem_mask.to(q.dtype)
        a = F.scaled_dot_product_attention(q, *mem_kv, attn_mask=mem_mask, dropout_p=p)
        return self.o(self._merge(a))


class EncoderLayer(nn.Module):
    def __init__(self, c: ScoreformerConfig):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.attn = Attention(c.d_model, c.n_heads, c.dropout)
        self.ff = SwiGLU(c.d_model, c.ff, c.dropout)
        self.drop = nn.Dropout(c.dropout)
        self.pitch_bias = nn.Parameter(torch.zeros(c.n_heads, 175)) if c.pitch_bias else None

    def forward(self, x, cos, sin, mask, intervals=None):
        if self.pitch_bias is not None:
            bias = F.embedding(intervals, self.pitch_bias.float().t())             # [B,N,N,H]
            mask = bias.permute(0, 3, 1, 2).masked_fill(~mask, float("-inf"))
        x = x + self.drop(self.attn.self_attn(self.n1(x), cos, sin, mask=mask)[0])
        return x + self.drop(self.ff(self.n2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, c: ScoreformerConfig):
        super().__init__()
        self.n1, self.n2, self.n3 = (nn.LayerNorm(c.d_model) for _ in range(3))
        self.self_attn = Attention(c.d_model, c.n_heads, c.dropout)
        self.cross = Attention(c.d_model, c.n_heads, c.dropout, cross=True)
        self.ff = SwiGLU(c.d_model, c.ff, c.dropout)
        self.drop = nn.Dropout(c.dropout)
        self.align = AlignmentBias(c.d_model, c.n_heads) if c.alignment_bias else None

    def forward(self, x, cos, sin, mem_kv, mem_mask, self_mask=None, cache=None, mem_time=None):
        a, kv = self.self_attn.self_attn(self.n1(x), cos, sin, mask=self_mask, causal=self_mask is None,
                                         cache=cache)
        x = x + self.drop(a)
        h = self.n2(x)
        if self.align is not None:
            mem_mask = self.align(h, mem_time, mem_mask)
        x = x + self.drop(self.cross.cross_attn(h, mem_kv, mem_mask))
        return x + self.drop(self.ff(self.n3(x))), kv


# ---------------------------------------------------------------------------------------------
# encoder input
# ---------------------------------------------------------------------------------------------

def log_bin(x: torch.Tensor, lo: float, hi: float, n: int) -> torch.Tensor:
    """Bin non-negative seconds on a log scale: 0 -> bin 0, ``hi`` and above -> bin n-1."""
    x = x.clamp(min=0)
    return (torch.log1p(x / lo) / math.log1p(hi / lo) * (n - 1)).round().clamp(0, n - 1).long()


class NoteEmbedding(nn.Module):
    """[B,N,8] Dataset features -> [B,N,D] note vectors, plus each note's onset in seconds."""

    def __init__(self, c: ScoreformerConfig):
        super().__init__()
        d = c.d_model
        self.pitch = nn.Embedding(89, d, padding_idx=0)       # 0 = padding, 1..88 = keys
        self.ioi = nn.Embedding(c.n_time_bins, d)
        self.dur = nn.Embedding(c.n_time_bins, d)
        self.vel = nn.Embedding(c.n_vel_bins, d)
        self.cont = nn.Linear(4, d)                           # standardized onset, ioi, log dur, vel
        self.flags = nn.Linear(c.n_features - 5, d)           # pedal at onset / release, carried over
                                                              # (+ context before / after)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(c.dropout)
        self.n_time, self.n_vel = c.n_time_bins, c.n_vel_bins
        self.register_buffer("mean", torch.tensor(c.feat_mean, dtype=torch.float32), persistent=False)
        self.register_buffer("std", torch.tensor(c.feat_std, dtype=torch.float32), persistent=False)

    def forward(self, x, mask):
        raw = x[..., 1:5].float() * self.std + self.mean      # onset s, ioi s, log dur, velocity/127
        onset, ioi, dur, vel = raw[..., 0], raw[..., 1], raw[..., 2].exp(), raw[..., 3]
        pitch = torch.where(mask, (x[..., 0] - 20).clamp(1, 88), torch.zeros_like(x[..., 0])).long()
        h = (self.pitch(pitch)
             + self.ioi(log_bin(ioi, 0.005, 4.0, self.n_time))
             + self.dur(log_bin(dur, 0.01, 10.0, self.n_time))
             + self.vel((vel * self.n_vel).long().clamp(0, self.n_vel - 1))
             + self.cont(x[..., 1:5]) + self.flags(x[..., 5:]))
        h = h * mask[..., None]
        return self.drop(self.norm(h)), torch.where(mask, onset, torch.zeros_like(onset))


# ---------------------------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------------------------

class Scoreformer(nn.Module):
    arch = "scoreformer"

    def __init__(self, c: ScoreformerConfig):
        super().__init__()
        self.cfg = c
        dh = c.d_model // c.n_heads
        assert dh % 2 == 0 and c.d_model % c.n_heads == 0
        self.embed = NoteEmbedding(c)
        self.enc = nn.ModuleList(EncoderLayer(c) for _ in range(c.enc_layers))
        self.enc_norm = nn.LayerNorm(c.d_model)
        self.tok = nn.Embedding(c.vocab_size, c.d_model, padding_idx=0)
        self.tok_drop = nn.Dropout(c.dropout)
        self.dec = nn.ModuleList(DecoderLayer(c) for _ in range(c.dec_layers))
        self.out_norm = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.head.weight = self.tok.weight  # tied embeddings
        # training-only auxiliary head on the encoder: 1 downbeat logit + metrical.N_PHASE phase logits
        self.aux = nn.Linear(c.d_model, 1 + 5) if c.aux_metrical else None
        # rotary frequencies: encoder = onset seconds (periods time_min..time_max, geometric),
        # decoder = token index (the usual base 10000)
        periods = torch.logspace(math.log10(c.time_min_period), math.log10(c.time_max_period), dh // 2)
        self.register_buffer("time_freq", 2 * math.pi / periods, persistent=False)
        if c.beat_fill and not c.beat_rope:
            raise ValueError("beat_fill needs beat_rope")
        if c.beat_rope:    # half the pairs keep their period in seconds (both ends kept); the others turn with the beats
            if not c.beat_features:
                raise ValueError("beat_rope needs beat_features")
            seconds = torch.linspace(0, dh // 2 - 1, dh // 4).round().long()
            rest = torch.ones(dh // 2, dtype=torch.bool)
            rest[seconds] = False
            freq = torch.zeros(dh // 2)
            freq[rest] = 2 * math.pi / torch.logspace(math.log10(1 / 32), math.log10(128), int(rest.sum()))
            self.register_buffer("beat_pairs", rest, persistent=False)
            self.register_buffer("beat_freq", freq, persistent=False)
        self.register_buffer("tok_freq", 1.0 / (10000 ** (torch.arange(0, dh, 2).float() / dh)), persistent=False)
        self._init_weights()

    def _init_weights(self):
        n_res = 2 * (self.cfg.enc_layers + self.cfg.dec_layers)
        for name, p in self.named_parameters():
            if "pitch_bias" in name or ".align." in name:
                continue                                   # start at no / almost no effect
            if p.dim() == 2:
                nn.init.normal_(p, std=0.02)
                if name.endswith(("attn.o.weight", "cross.o.weight", "w3.weight")):
                    p.data.mul_(1 / math.sqrt(n_res))  # GPT-2 residual scaling
            elif name.endswith(".bias"):
                nn.init.zeros_(p)
        with torch.no_grad():
            self.tok.weight[0].zero_()
            self.embed.pitch.weight[0].zero_()

    # ---- encoder
    def rotation(self, onset, position, has_position, note_mask):
        """cos, sin of the encoder's rotary angles: seconds, and with beat_rope beats for half the pairs, in the windows
        whose every note has a position."""
        if not self.cfg.beat_rope:
            return rope_angles(onset, self.time_freq)
        ang = onset.float()[..., None] * self.time_freq
        usable = ((has_position > 0.5) | ~note_mask).all(1)[:, None, None]
        ang = torch.where(usable & self.beat_pairs, position.float()[..., None] * self.beat_freq, ang)
        return ang.cos()[:, None], ang.sin()[:, None]

    def encode(self, notes, note_mask):
        """-> (memory [B,N,D], its mask, each note's time in the window 0-1 for alignment_bias, else None)"""
        position = has_position = None
        if self.cfg.beat_rope:
            if notes.shape[-1] != self.cfg.n_features + 2:
                raise ValueError(f"beat_rope: {self.cfg.n_features} features and 2 columns of beat positions per note, not {notes.shape[-1]}")
            notes, position, has_position = notes[..., :-2], notes[..., -2], notes[..., -1]
        h, onset = self.embed(notes, note_mask)
        cos, sin = self.rotation(onset, position, has_position, note_mask)
        mask = note_mask[:, None, None, :]
        intervals = pitch_intervals(notes[..., 0], note_mask) if self.cfg.pitch_bias else None
        for layer in self.enc:
            h = layer(h, cos, sin, mask, intervals)
        return self.enc_norm(h), mask, window_times(onset, note_mask) if self.cfg.alignment_bias else None

    # ---- training
    def forward(self, notes, note_mask, dec_in, return_aux: bool = False):
        """Token logits [B,T,V]; with ``return_aux`` also the auxiliary metrical logits [B,N,6]
        (None without the head)."""
        memory, mm, mt = self.encode(notes, note_mask)
        T = dec_in.shape[1]
        pos = torch.arange(T, device=dec_in.device)[None].expand(dec_in.shape[0], T)
        h = self.tok_drop(self.tok(dec_in))
        cos, sin = rope_angles(pos, self.tok_freq)
        for layer in self.dec:
            h, _ = layer(h, cos, sin, layer.cross.memory_kv(memory), mm, mem_time=mt)
        logits = self.head(self.out_norm(h))
        if return_aux:
            return logits, (self.aux(memory) if self.aux is not None else None)
        return logits

    # ---- inference
    @torch.no_grad()
    def generate(self, notes, note_mask, prefix: list[torch.Tensor], eos_id: int, max_new: int = 1200,
                 banned: torch.Tensor | None = None, return_logp: bool = False):
        """Greedy decoding with a KV cache. ``prefix[b]`` = <bos> [prompt <sep>] for item b.
        Prefixes are left-padded; padded positions are masked as keys and rotary positions count
        real tokens only. ``banned``: optional bool [B, vocab] of tokens row b may not generate
        (e.g. a second time signature after a forced one). Returns, per item, the generated ids
        after the prefix (without <eos>); with ``return_logp`` also, per item, the log-probability
        of each generated token under the (ban-renormalized) distribution it was drawn from: one
        per id, plus a last one for <eos> when the item ended (for scoring candidate outputs)."""
        B, dev = len(prefix), notes.device
        ban = banned.to(dev) if banned is not None else None
        memory, mm, mt = self.encode(notes, note_mask)
        mem_kv = [layer.cross.memory_kv(memory) for layer in self.dec]
        Lp = max(len(p) for p in prefix)
        seq = torch.zeros(B, Lp, dtype=torch.long, device=dev)
        valid = torch.zeros(B, Lp, dtype=torch.bool, device=dev)
        for b, p in enumerate(prefix):
            seq[b, Lp - len(p):] = p.to(dev)
            valid[b, Lp - len(p):] = True
        pos = (valid.long().cumsum(1) - 1).clamp(min=0)
        m = torch.ones(Lp, Lp, dtype=torch.bool, device=dev).tril()[None] & valid[:, None, :]
        m |= torch.eye(Lp, dtype=torch.bool, device=dev)[None]  # padded rows attend to themselves
        h = self.tok(seq)
        cos, sin = rope_angles(pos, self.tok_freq)
        caches = []
        for layer, kv in zip(self.dec, mem_kv):
            h, c = layer(h, cos, sin, kv, mm, self_mask=m[:, None], mem_time=mt)
            caches.append(c)
        logits = self.head(self.out_norm(h[:, -1]))
        max_new = max(0, min(max_new, self.cfg.max_tokens - int(valid.sum(1).max())))
        out = torch.zeros(B, max_new, dtype=torch.long, device=dev)
        lp = torch.zeros(B, max_new, dtype=torch.float32, device=dev) if return_logp else None
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        cur = pos[:, -1]
        n_out = 0
        for step in range(max_new):
            if ban is not None:
                logits = logits.masked_fill(ban, float("-inf"))
            nxt = torch.where(done, torch.zeros_like(done, dtype=torch.long), logits.argmax(-1))
            if lp is not None:
                lp[:, step] = logits.float().log_softmax(-1).gather(1, nxt[:, None])[:, 0]
            out[:, step] = nxt
            n_out = step + 1
            done |= nxt == eos_id
            if done.all():
                break
            valid = torch.cat([valid, torch.ones(B, 1, dtype=torch.bool, device=dev)], 1)
            cur = cur + 1
            h = self.tok(nxt[:, None])
            cos, sin = rope_angles(cur[:, None], self.tok_freq)
            sm = valid[:, None, None, :]
            for i, (layer, kv) in enumerate(zip(self.dec, mem_kv)):
                h, caches[i] = layer(h, cos, sin, kv, mm, self_mask=sm, cache=caches[i], mem_time=mt)
            logits = self.head(self.out_norm(h[:, -1]))
        return finish_generation(out, lp, n_out, eos_id)

    @torch.no_grad()
    def generate_naive(self, notes, note_mask, prefix: list[torch.Tensor], eos_id: int, max_new: int = 1200):
        """Reference greedy decoding without a cache, one item at a time (for tests)."""
        res = []
        for b, p in enumerate(prefix):
            seq = p.to(notes.device)[None]
            gen = []
            for _ in range(min(max_new, self.cfg.max_tokens - len(p))):
                nxt = int(self(notes[b:b + 1], note_mask[b:b + 1], seq)[0, -1].argmax())
                if nxt == eos_id:
                    break
                gen.append(nxt)
                seq = torch.cat([seq, torch.tensor([[nxt]], device=seq.device)], 1)
            res.append(gen)
        return res


def finish_generation(out: torch.Tensor, lp: torch.Tensor | None, n_out: int, eos_id: int):
    """Per row: the generated ids up to (not including) <eos>; with ``lp`` (per-step log-probs)
    also their log-probs, plus the <eos> one when the row ended. Shared by both architectures."""
    res, lps = [], []
    for b in range(out.shape[0]):
        g = out[b, :n_out].tolist()
        n = g.index(eos_id) if eos_id in g else len(g)
        res.append(g[:n])
        if lp is not None:
            lps.append(lp[b, :min(n + 1, n_out)].tolist())
    return (res, lps) if lp is not None else res


# ---------------------------------------------------------------------------------------------
# checkpoints (both architectures)
# ---------------------------------------------------------------------------------------------

def build_model(arch: str, cfg: dict) -> nn.Module:
    if arch == "scoreformer":
        return Scoreformer(ScoreformerConfig(**cfg))
    from .model import ModelConfig, Score2Seq
    return Score2Seq(ModelConfig(**cfg))


def load_model(path, device) -> nn.Module:
    """Load a checkpoint from scripts/train_model.py (either arch) or scripts/train.py (Score2Seq)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck.get("arch", "score2seq"), ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval()
