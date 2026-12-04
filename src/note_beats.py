"""NoteBeats: beats and downbeats from a performance's notes, with a long view of the piece.

PM2S (src/pm2s_beats.py) reads 500 notes at a time in training with a CNN and GRUs, and its beats come from
thresholding each note's probability, then filling gaps by rules; its tempo head is not used at inference. On pop
piano (syncopated, beats without a note) it slips by half a beat or to another tempo level. Here:

  the model    a bidirectional transformer over up to 2,048 notes (most of a song). Attention measures distance in
               seconds as well as in notes (rotary embedding, half the dimensions each). Per note: is it on a beat, on
               a downbeat, and how long the beat around it is (IBI_BINS log-spaced classes).
  decode()     one search over the whole piece for the beat sequence that the three outputs find most likely: a beat
               sits on a chord, up to 3 beats without a note may lie evenly between two such chords, the beat length
               has to agree with the model's at the notes passed and changes slowly. Then bar lines: the sequence of
               bar lengths that explains the downbeat outputs best, with a cost for changing the meter.

scripts/train_note_beats.py trains it; its best.pt is picked up by PM2SBeats, so $PM2S_WEIGHTS / $PM2S_TAG run it
everywhere PM2S runs.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARCH = "note_beats"
IBI_MIN, IBI_MAX, IBI_BINS = 0.15, 4.0, 100            # seconds; 3.4% per class
LOG_STEP = math.log(IBI_MAX / IBI_MIN) / (IBI_BINS - 1)
CONFIG = {"dim": 384, "layers": 8, "heads": 8, "dropout": 0.1}
WINDOW, HOP = 2048, 1024                               # notes the model sees at once; windows overlap and are averaged
# costs in nats; scripts/note_beats_report.py chooses on validation between these, its grid and PM2S's post-processing
RESTART = 8.0
DECODER = {"kind": "search", "tempo": 0.1, "smooth": 0.5, "fill": 1.0, "meter": 4.0}


def ibi_class(seconds):
    """Beat length -> fractional class."""
    return np.log(np.maximum(seconds, 1e-6) / IBI_MIN) / LOG_STEP


class Block(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads, self.p = heads, dropout
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, rot, mask):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(rotate(q, rot), rotate(k, rot), v, attn_mask=mask,
                                           dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.ff(self.n2(x)))


def rotate(x, rot):
    cos, sin = rot
    a, b = x.float().chunk(2, dim=-1)                    # full precision: half precision would blur the times
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1).to(x.dtype)


class NoteBeats(nn.Module):
    def __init__(self, dim=384, layers=8, heads=8, dropout=0.1):
        super().__init__()
        self.config = {"dim": dim, "layers": layers, "heads": heads, "dropout": dropout}
        half = dim // heads // 2                        # rotary pairs per head: half seconds, half note index
        assert dim % heads == 0 and dim // heads % 4 == 0
        self.pitch = nn.Embedding(128, dim)
        self.cont = nn.Sequential(nn.Linear(4 * 16 + 1, dim), nn.GELU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList(Block(dim, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 2 + IBI_BINS)
        self.register_buffer("f_time", 2 * math.pi / torch.logspace(math.log10(0.1), 2, half // 2), persistent=False)
        self.register_buffer("f_index", 1e4 ** (-torch.arange(half - half // 2) / (half - half // 2)), persistent=False)
        self.register_buffer("f_cont", math.pi * 2.0 ** torch.arange(-2, 6), persistent=False)

    def embed(self, x):
        pitch, onset, dur, vel = x.unbind(-1)
        gap = torch.diff(onset, dim=1, prepend=onset[:, :1]).clamp(min=0)
        back = torch.diff(onset, dim=1, append=onset[:, -1:]).clamp(min=0)
        feats = [torch.log(v.clamp(max=8.0) + 0.01) for v in (gap, back, dur)] + [pitch / 32]
        w = torch.stack(feats, -1)[..., None] * self.f_cont
        feats = torch.cat([torch.sin(w), torch.cos(w)], -1).flatten(2)
        return self.pitch(pitch.long()) + self.cont(torch.cat([feats, vel[..., None] / 127], -1))

    def forward(self, x, mask=None):
        """x [B, N, 4]: pitch, onset s, duration s, velocity, by onset; mask [B, N]: 1 = a note.
        -> beat logits [B, N], downbeat logits [B, N], beat length logits [B, N, IBI_BINS]."""
        t = x[..., 1] - x[:, :1, 1]
        i = torch.arange(x.shape[1], device=x.device, dtype=t.dtype).expand_as(t)
        ang = torch.cat([t[..., None] * self.f_time, i[..., None] * self.f_index], -1)[:, None]
        rot = (ang.cos(), ang.sin())
        att = None if mask is None or bool(mask.all()) else mask.bool()[:, None, None, :]
        h = self.embed(x)
        for block in self.blocks:
            h = block(h, rot, att)
        y = self.head(self.norm(h)).float()
        return y[..., 0], y[..., 1], y[..., 2:]


def checkpoint(model, decoder=None) -> dict:
    return {"arch": ARCH, "config": model.config, "decoder": dict(decoder or DECODER), "model": model.state_dict()}


def from_checkpoint(ck: dict):
    """(model, decoder settings) of a checkpoint() dict."""
    model = NoteBeats(**ck["config"])
    model.load_state_dict(ck["model"])
    return model, dict(ck["decoder"])


@torch.no_grad()
def outputs(model, seq: np.ndarray, device="cpu"):
    """The whole piece's beat and downbeat logits and beat length log probabilities: windows of WINDOW notes, averaged
    with more weight on their middles. seq [N, 4]: pitch, onset, duration, velocity, by onset."""
    n = len(seq)
    starts = [0] if n <= WINDOW else sorted({*range(0, n - WINDOW, HOP), n - WINDOW})
    tot, acc = np.zeros(n), np.zeros((n, 2 + IBI_BINS))
    for s in starts:
        x = torch.from_numpy(seq[s:s + WINDOW].astype(np.float32))[None].to(device)
        with torch.autocast("cuda", torch.bfloat16, enabled=str(device).startswith("cuda")):
            b, d, t = model(x)
        y = torch.cat([b[0, :, None], d[0, :, None], torch.log_softmax(t[0], -1)], -1).cpu().numpy()
        m = len(y)
        w = np.minimum(np.arange(m) + 1, m - np.arange(m)) / m
        tot[s:s + m] += w
        acc[s:s + m] += y * w[:, None]
    acc /= tot[:, None]
    return acc[:, 0], acc[:, 1], acc[:, 2:]


def chords(onsets: np.ndarray, gap: float = 0.03, span: float = 0.07) -> np.ndarray:
    """The chord each note belongs to: notes at most ``gap`` after the last one and ``span`` after the first."""
    out, first, c = np.zeros(len(onsets), int), onsets[0], 0
    for i in range(1, len(onsets)):
        if onsets[i] - onsets[i - 1] > gap or onsets[i] - first > span:
            c, first = c + 1, onsets[i]
        out[i] = c
    return out


def decode(beat, down, tempo, onsets, cfg=None):
    """The model's outputs -> (beat times, downbeat flags). See the module's description."""
    cfg = {**DECODER, **(cfg or {})}
    onsets = np.asarray(onsets, np.float64)
    if len(onsets) < 2:
        return np.zeros(0), np.zeros(0, bool)
    c = chords(onsets)
    n, size = c[-1] + 1, np.bincount(c)
    t = np.bincount(c, onsets) / size
    b, d = np.full(n, -np.inf), np.full(n, -np.inf)
    np.maximum.at(b, c, np.clip(beat, -8, 8))
    np.maximum.at(d, c, np.clip(down, -8, 8))
    tl = np.stack([np.bincount(c, tempo[:, k]) for k in range(tempo.shape[1])], 1) / size[:, None]
    # how much likelier than not this beat length is at the chords passed (0 = the model has no opinion)
    cum = np.concatenate([np.zeros((1, IBI_BINS)), np.cumsum(np.maximum(tl + math.log(IBI_BINS), -6.0), 0)])
    bins = np.arange(IBI_BINS)
    slow = np.minimum(cfg["smooth"] * np.abs(bins[:, None] - bins[None]), 8.0)
    best = np.full((n, IBI_BINS), -np.inf)               # best sequence ending on chord j whose last beat has length bin k
    came = np.zeros((n, IBI_BINS, 3), np.int32)          # its last chord, that chord's bin (-1: the first), beats between
    go, go_bin = np.full((n, IBI_BINS), -np.inf), np.zeros((n, IBI_BINS), np.int32)
    ks = np.arange(1, 5)
    first = np.maximum(np.searchsorted(t, t - IBI_MAX * 1.5), 0)
    use = b > -5.0                                       # a chord this unlikely is never a beat
    start, link = b.copy(), np.full((n, 2), -1)          # a sequence starting on chord j, and the one it follows:
    top, end = 0.0, (-1, -1)                             # after a long pause the beats start anew (RESTART nats)
    for j in range(n):
        if not use[j]:
            continue
        if top > RESTART:
            start[j], link[j] = b[j] + top - RESTART, end
        i = np.arange(first[j], j)
        i = i[use[i]]
        if len(i):
            length = (t[j] - t[i])[:, None] / ks
            k = np.rint(ibi_class(length)).astype(int)
            ii, kk = np.nonzero((k >= 0) & (k < IBI_BINS))
            if len(ii):
                p, kb = i[ii], k[ii, kk]
                started = start[p] > go[p, kb]
                sc = (np.where(started, start[p], go[p, kb]) + cfg["tempo"] * (cum[j, kb] - cum[p, kb]) - cfg["fill"] * kk)
                o = np.argsort(sc, kind="stable")       # the best of each bin is written last
                best[j, kb[o]] = sc[o] + b[j]
                came[j, kb[o]] = np.stack([p, np.where(started, -1, go_bin[p, kb]), kk], 1)[o]
        step = best[j][None] - slow
        go_bin[j] = step.argmax(1)
        go[j] = step[bins, go_bin[j]]
        if best[j].max() > top:
            top, end = best[j].max(), (j, int(best[j].argmax()))
    if not np.isfinite(best).any():
        return np.zeros(0), np.zeros(0, bool)
    j, k = np.unravel_index(int(np.argmax(best)), best.shape)
    times, logit = [t[j]], [d[j]]
    while k >= 0:
        p, pk, extra = came[j, k]
        for x in range(extra, 0, -1):
            times.append(t[p] + (t[j] - t[p]) * x / (extra + 1))
            logit.append(-1.0)                           # a bar can start without a note, but seldom
        times.append(t[p])
        logit.append(d[p])
        j, k = (p, pk) if pk >= 0 else link[p]
        if pk < 0 and k >= 0:
            times.append(t[j])
            logit.append(d[j])
    return np.array(times[::-1]), bar_lines(np.array(logit[::-1]), cfg["meter"])


def bar_lines(logit: np.ndarray, change: float, longest: int = 8) -> np.ndarray:
    """Which beats start a bar: bars of 1 to ``longest`` beats, ``change`` nats for a bar of another length than the last."""
    n = len(logit)
    up = np.full((n + 1, longest + 1), -np.inf)          # the best up to a bar line at beat i, after a bar of m beats
    prev = np.zeros((n + 1, longest + 1), int)
    for i in range(n + 1):
        gain = logit[i] if i < n else 0.0
        for m in range(1, longest + 1):
            if i < m:                                    # the first bar line: a pickup of i beats
                up[i, m] = gain
                prev[i, m] = -1
                continue
            s = up[i - m] - change * (np.arange(longest + 1) != m)
            prev[i, m] = int(np.argmax(s))
            up[i, m] = s[prev[i, m]] + gain
    flags = np.zeros(n, bool)
    # the piece may end inside a bar: the last bar line is any of the last ``longest`` beats
    _, i, m = max((up[i, m], i, m) for i in range(max(0, n - longest), n + 1) for m in range(1, longest + 1) if n - i < m)
    while True:
        if i < n:
            flags[i] = True
        if prev[i, m] < 0:
            return flags
        i, m = i - m, prev[i, m]
