"""The note labeller (v2): one pass over the performed notes, one set of score labels per note.

Instead of writing the score token by token (src/scoreformer.py), the labeller reads the notes of
a window (plus context notes) together with where a metrical grid puts each of them
(src/notelabels.py grid_features), and predicts per note:
  keep     is it a score note (else a transcription error, or an extra note of a trill / tremolo)
  delta    the bar correction to the grid's bar (-1, 0, +1): notes played just before a bar line
  pos, sub its position in the bar, as the target grammar writes it (pos_k + sub_x)
  dur      its written length, ties included (src/notelabels.py render splits it at bar lines)
  staff    0 .. 3
  flags    grace, arpeggio, fermata, mordent, tremolo, trill, turn (independent yes / no)
No generation: nothing can loop, no window has to guess where in the bar it starts, and the whole
window is labelled in one parallel pass. The encoder is the Scoreformer's (time rotary attention
over onsets in seconds, binned note embeddings); the grid features enter with the other per-note
flags. ``placed_notes`` turns the predictions back into notes the renderer writes as tokens.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .notelabels import FOURIER_PERIODS, N_FLAGS, N_GRID_FEATURES, N_POS, Placed, bar_starts, unflag
from .scoreformer import EncoderLayer, NoteEmbedding, ScoreformerConfig, rope, rope_angles

PRESETS = {
    "small": dict(d_model=256, n_heads=4, enc_layers=4, ff=1024),
    "base": dict(d_model=512, n_heads=8, enc_layers=8, ff=2048),
    "large": dict(d_model=768, n_heads=12, enc_layers=12, ff=3072),
}
N_STAFF = 4


@dataclass
class LabellerConfig:
    n_sub: int
    n_dur: int
    n_features: int
    d_model: int = 512
    n_heads: int = 8
    enc_layers: int = 8
    ff: int = 2048
    dropout: float = 0.1
    max_notes: int = 1024
    feat_mean: list = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    feat_std: list = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0])
    time_min_period: float = 0.02
    time_max_period: float = 60.0
    n_time_bins: int = 64
    n_vel_bins: int = 32
    context_before: int = 0
    context_after: int = 0
    rope: str = "time"         # what the rotary attention measures distance in: time, time_pitch, time_pitch_grid (below)
    successor: bool = False    # successor attention: each note points at the note its written length reaches
    beat_level: int = 0        # > 0: halfway up, the notes of each grid beat pooled, n attention layers over the beats,
                               # added back to the notes (src/attention_blocks.py BeatHierarchy)
    relations: bool = False    # same-onset attention: which notes are written at the same onset (src/structure.py)
    completion: int = 0        # > 0: each note's missing chord tones, intervals -c..c semitones (src/structure.py)
    audio_dim: int = 0         # > 0: that many acoustic feature columns per note (src/audio_feats.py), in n_features
    n_pos: int = N_POS
    n_staff: int = N_STAFF
    n_flags: int = N_FLAGS

    def to_dict(self):
        return asdict(self)

    def heads(self) -> list[tuple[str, int]]:
        return [("keep", 1), ("delta", 3), ("pos", self.n_pos), ("sub", self.n_sub), ("dur", self.n_dur),
                ("staff", self.n_staff), ("flags", self.n_flags)]


def grid_rotation(notes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """cos, sin [B, 1, N, len(FOURIER_PERIODS) + 1] of each note's place in the grid, read off its grid features
    (src/notelabels.py grid_features, the last N_GRID_FEATURES columns: sin, cos of the position in quarters at
    each period, then of the phase in the bar; last of all "has a grid"). No grid: no rotation."""
    g = notes[..., -N_GRID_FEATURES:].float()
    k = 2 * (len(FOURIER_PERIODS) + 1)
    has = g[..., -1:] > 0.5
    sin, cos = g[..., 0:k:2], g[..., 1:k:2]
    return torch.where(has, cos, torch.ones_like(cos))[:, None], (sin * has)[:, None]


class NoteLabeller(nn.Module):
    arch = "labeller"

    def __init__(self, c: LabellerConfig):
        super().__init__()
        self.cfg = c
        enc = ScoreformerConfig(vocab_size=1, d_model=c.d_model, n_heads=c.n_heads, enc_layers=c.enc_layers,
                                dec_layers=0, ff=c.ff, dropout=c.dropout, max_notes=c.max_notes,
                                feat_mean=c.feat_mean, feat_std=c.feat_std, time_min_period=c.time_min_period,
                                time_max_period=c.time_max_period, n_time_bins=c.n_time_bins,
                                n_vel_bins=c.n_vel_bins, n_features=c.n_features)
        self.embed = NoteEmbedding(enc)
        self.enc = nn.ModuleList(EncoderLayer(enc) for _ in range(c.enc_layers))
        self.norm = nn.LayerNorm(c.d_model)
        self.sizes = c.heads()
        self.head = nn.Linear(c.d_model, sum(n for _, n in self.sizes))
        if c.successor:
            self.succ_q, self.succ_k = nn.Linear(c.d_model, c.d_model), nn.Linear(c.d_model, c.d_model)
            self.succ_none = nn.Linear(c.d_model, 1)
        if c.relations:
            self.same_q, self.same_k = nn.Linear(c.d_model, c.d_model), nn.Linear(c.d_model, c.d_model)
        if c.completion:
            self.comp = nn.Linear(c.d_model, 2 * c.completion + 1)
        self.same_weight = 1.0   # how much joint decoding trusts same-onset attention
        self.succ_weight = 1.0   # how much decoding trusts it (scripts/tune_successor.py -> succ.json)
        dh = c.d_model // c.n_heads
        if c.rope not in ("time", "time_pitch", "time_pitch_grid"):
            raise ValueError(f"rope {c.rope!r}")
        if c.rope == "time":
            periods = torch.logspace(math.log10(c.time_min_period), math.log10(c.time_max_period), dh // 2)
        else:
            # time_pitch: half of each head's rotary pairs turn with the onset (periods 0.1-64 s), half with the pitch
            # (12-256 semitones), as TPRoPE (DuET, Zeng & Wang 2026, arXiv 2610.21467, eq. 8).
            # time_pitch_grid, ours: the grid is decided before the notes are labelled, so some pairs turn with the
            # note's place in it: its position in quarters at notelabels.FOURIER_PERIODS and its phase in the bar.
            # Attention then also compares places in the beat and in the bar, whatever the tempo: "on the same beat of
            # another bar", "half a beat after it". The sines and cosines are the grid features themselves
            # (grid_rotation). Related: Wang & Huang 2026 (arXiv 2610.29928) give a learned bar phase to an
            # audio-to-score decoder as an input; here it is a relative distance inside the labeller's attention.
            n_grid = (len(FOURIER_PERIODS) + 1) if c.rope == "time_pitch_grid" else 0
            n_pitch = (dh // 2 - n_grid) // 2
            n_time = dh // 2 - n_grid - n_pitch
            if min(n_pitch, n_time) < 2:
                raise ValueError(f"rope {c.rope}: heads of {dh} are too small")
            periods = torch.logspace(math.log10(0.1), math.log10(64), n_time)
            pitch = torch.logspace(math.log10(12), math.log10(256), n_pitch)
            self.register_buffer("pitch_freq", 2 * math.pi / pitch, persistent=False)
        self.register_buffer("time_freq", 2 * math.pi / periods, persistent=False)
        for name, p in self.named_parameters():
            if p.dim() == 2:
                nn.init.normal_(p, std=0.02)
                if name.endswith(("attn.o.weight", "w3.weight")):
                    p.data.mul_(1 / math.sqrt(2 * c.enc_layers))
            elif name.endswith(".bias"):
                nn.init.zeros_(p)
        with torch.no_grad():
            self.embed.pitch.weight[0].zero_()
        if c.beat_level:   # after the init above, so its output projection keeps its zero start
            from .attention_blocks import BeatHierarchy
            self.beats = BeatHierarchy(enc, c.beat_level)

    def forward(self, notes, note_mask) -> dict[str, torch.Tensor]:
        """{head: logits [B, N, size]} (keep: [B, N] logit, flags: [B, N, n_flags] logits)."""
        h, onset = self.embed(notes, note_mask)
        cos, sin = rope_angles(onset, self.time_freq)
        if self.cfg.rope != "time":
            pc, ps = rope_angles(notes[..., 0] - 60, self.pitch_freq)
            cos, sin = torch.cat([cos, pc], -1), torch.cat([sin, ps], -1)
        if self.cfg.rope == "time_pitch_grid":
            gc, gs = grid_rotation(notes)
            cos, sin = torch.cat([cos, gc], -1), torch.cat([sin, gs], -1)
        mask = note_mask[:, None, None, :]
        groups = None
        if self.cfg.beat_level:
            from .attention_blocks import beat_groups
            groups = beat_groups(notes[..., -N_GRID_FEATURES:], note_mask)
        for i, layer in enumerate(self.enc):
            if groups is not None and i == len(self.enc) // 2:
                h = self.beats(h, onset, groups)
            h = layer(h, cos, sin, mask)
        h = self.norm(h)
        out = self.head(h)
        res, k = {}, 0
        for name, n in self.sizes:
            res[name] = out[..., k:k + n]
            k += n
        res["keep"] = res["keep"][..., 0]
        if self.cfg.successor:
            res["succ"] = self._successors(h, onset, note_mask, cos, sin)
        if self.cfg.relations:
            res["same"] = self._same_onset(h, onset, note_mask, cos, sin)
        if self.cfg.completion:
            res["comp"] = self.comp(h)
        return res

    def _same_onset(self, h, onset, note_mask, cos, sin):
        """[B, N, N] logits: is the other note written at the same onset as this one (src/structure.py). Notes
        played more than SAME_WINDOW seconds apart, and the note itself, are not compared (-1e4)."""
        from .structure import SAME_WINDOW
        B, N, D = h.shape
        H = self.cfg.n_heads
        q, k = (rope(f(h).view(B, N, H, D // H).transpose(1, 2), cos, sin) for f in (self.same_q, self.same_k))
        with torch.autocast(h.device.type, enabled=False):
            s = (q.float() @ k.float().transpose(-1, -2)).sum(1) / math.sqrt(D)
            ok = (note_mask[:, None] & note_mask[..., None] & ((onset[:, None] - onset[..., None]).abs() < SAME_WINDOW)
                  & ~torch.eye(N, dtype=torch.bool, device=h.device))
            return s.masked_fill(~ok, -1e4)

    def _successors(self, h, onset, note_mask, cos, sin):
        """[B, N, N + 1] logits: which note each note's written length reaches (its "successor": the next note of its
        voice, when lengths fill their voice), or none of them (last column). One attention layer whose weights are
        the output: the same rotary distances as the encoder's, over the notes played later."""
        B, N, D = h.shape
        H = self.cfg.n_heads
        q, k = (rope(f(h).view(B, N, H, D // H).transpose(1, 2), cos, sin) for f in (self.succ_q, self.succ_k))
        none = self.succ_none(h)
        with torch.autocast(h.device.type, enabled=False):
            s = (q.float() @ k.float().transpose(-1, -2)).sum(1) / math.sqrt(D)
            # only notes played later (a chord's notes may come up to 0.1 s apart), never itself
            ok = note_mask[:, None] & (onset[:, None] > onset[..., None] - 0.1) & ~torch.eye(N, dtype=torch.bool, device=h.device)
            return torch.cat([s.masked_fill(~ok, -1e4), none.float()], -1)


def labeller_loss(out: dict, labels: torch.Tensor, flags: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Sum of the heads' losses over the notes each has a target for (-1 = none): binary
    cross-entropy for keep and the flags, cross-entropy for the rest. Returns (loss, per head)."""
    parts = {}
    zero = out["keep"].sum() * 0.0
    m = labels[..., 0] >= 0
    parts["keep"] = (F.binary_cross_entropy_with_logits(out["keep"][m].float(), labels[..., 0][m].float())
                     if m.any() else zero)
    for col, name in enumerate(("delta", "pos", "sub", "dur", "staff"), start=1):
        m = labels[..., col] >= 0
        parts[name] = F.cross_entropy(out[name][m].float(), labels[..., col][m]) if m.any() else zero
    m = flags >= 0
    parts["flags"] = (F.binary_cross_entropy_with_logits(out["flags"][m].float(), flags[m].float())
                      if m.any() else zero)
    return sum(parts.values()), {k: float(v.detach()) for k, v in parts.items()}


def successor_loss(succ: torch.Tensor, on: torch.Tensor, end: torch.Tensor, staff: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of successor attention. ``on`` / ``end`` [B, N]: where each note is written to start and end
    (src/notelabels.py written_spans, -1 = unknown). Right: any note that starts where this one ends, those of its
    own staff if there are any; "none" where no note does though the window goes on. A note that ends past the
    window's last labelled note has nothing to learn."""
    succ = succ.float()
    has, known = end >= 0, on >= 0
    eq = ((on[:, None] - end[..., None]).abs() < 1e-3) & known[:, None] & has[..., None] & (succ[..., :-1] > -5e3)
    same = eq & (staff[:, None] == staff[..., None])
    pos = torch.where(same.any(-1, keepdim=True), same, eq)
    found = pos.any(-1)
    none = has & ~found & (end < on.amax(1, keepdim=True) - 1e-3)
    use = found | none
    if not use.any():
        return succ.sum() * 0.0
    right = torch.cat([pos, none[..., None]], -1)[use]
    lg = succ[use]
    return (torch.logsumexp(lg, -1) - torch.logsumexp(lg.masked_fill(~right, -1e4), -1)).mean()


def item_bar_starts(notes: torch.Tensor, bar_est: np.ndarray) -> np.ndarray:
    """bar_starts of an item's bars, from its grid features (the bar lengths) and bar estimates; two bars more than
    its notes reach (bar corrections)."""
    g = notes[:, -N_GRID_FEATURES:].float().cpu().numpy()
    n = len(g)
    ok = (g[:, -1] > 0.5) & (np.asarray(bar_est[:n]) >= 0)
    return bar_starts({int(b): float(x) * 4 for b, x in zip(np.asarray(bar_est[:n])[ok], g[ok, -4])},
                      max(int(np.max(bar_est[:n], initial=0)), 0) + 2)


def successor_lengths(succ: np.ndarray, dur_logits: np.ndarray, start: np.ndarray, use: np.ndarray, durs: np.ndarray,
                      weight: float) -> np.ndarray:
    """Each used note's length class from the length head and successor attention together. ``succ`` [N, N + 1]
    logits, ``dur_logits`` [N, n_dur], ``start`` [N] quarters (the notes as placed), ``use``: the notes written,
    ``durs`` the classes' quarters. The pointer gives a length the probability of the notes that start that much
    later; what it puts on "none" or on notes not written stays with the length head:
    score = log p_dur + weight * log(p_pointer + p_rest * p_dur)."""
    best = dur_logits.argmax(-1)
    idx = np.nonzero(use)[0]
    for i in idx:
        lp = dur_logits[i] - np.logaddexp.reduce(dur_logits[i])
        p = np.exp(succ[i] - np.logaddexp.reduce(succ[i]))
        gap = start[idx] - start[i]
        later = gap > 1e-3
        mass = np.zeros(len(durs))
        k = np.abs(durs[None] - gap[later][:, None]).argmin(1) if later.any() else np.zeros(0, int)
        hit = np.abs(durs[k] - gap[later]) < 1e-3
        np.add.at(mass, k[hit], p[idx[later]][hit])
        rest = max(0.0, 1.0 - mass.sum())
        best[i] = int(np.argmax(lp + weight * np.log(mass + rest * np.exp(lp) + 1e-6)))
    return best


def head_counts(out: dict, labels: torch.Tensor) -> dict:
    """Correct / labelled counts per head (accuracy = sum of correct / sum of n, by the caller)."""
    c = {}
    m = labels[..., 0] >= 0
    c["keep_ok"] = int(((out["keep"] > 0).long() == labels[..., 0])[m].sum())
    c["keep_n"] = int(m.sum())
    for col, name in enumerate(("delta", "pos", "sub", "dur", "staff"), start=1):
        m = labels[..., col] >= 0
        c[f"{name}_ok"] = int((out[name].argmax(-1) == labels[..., col])[m].sum())
        c[f"{name}_n"] = int(m.sum())
    return c


def keep_mask(keep_logits: torch.Tensor, delete_above: float = 0.5) -> torch.Tensor:
    """The notes kept: a note is deleted only when the keep head's probability of "delete" is above
    ``delete_above`` (0.5: the head's own decision, as trained and evaluated; 1 or more: none).
    ``delete_above`` trades notes wrongly left out against transcription errors kept: the "delete"
    label is "the alignment paired no score note with it", which also covers notes really played
    (on clean MIDI, 34% of what the head deletes at 0.5 had a score note; at 0.8, 16%; at 0.95, 4%)."""
    if delete_above >= 1.0:
        return torch.ones_like(keep_logits, dtype=torch.bool)
    t = float(np.log(delete_above / (1.0 - delete_above)))  # p(delete) > d  <=>  logit(keep) < -logit(d)
    return keep_logits > -t


def placed_notes(out: dict, b: int, pitches, bar_est, own: np.ndarray, space, staves: int = 0,
                 delete_above: float = 0.5, pos_est=None, beat_decode=None, dur_chooser=None,
                 frame=None, perf=None, simplicity: float = 0.0, succ=None, joint: float = 0.0,
                 complete: float = 1.0, completion: int = 0) -> list[Placed]:
    """Item ``b`` of a batch's predictions -> the notes to render: every own note (window or
    carried, ``own`` mask over the item's notes; context notes belong to other windows) the keep
    head keeps, at its predicted bar (grid bar + correction, never before bar 0), position,
    length, staff and flags. ``pitches`` / ``bar_est``: the item's notes (performed pitches).
    ``staves``: only the first that many staves (each note on its likeliest of them; 0 = all).
    ``delete_above``: see keep_mask. ``beat_decode`` (src/beat_decode.py BeatDecode) with
    ``pos_est`` (each note's position on the grid, quarters from its grid bar line): the splits of
    the quarter decoded a beat at a time, fused with the timing, instead of each note's likeliest.
    ``dur_chooser`` (src/dur_chooser.py DurChooser) with ``frame`` (the window's bars) and ``perf``
    ((onsets, durations) in seconds per item note): each length chosen among the dur head's top
    candidates from the placed notes around it (a length the beat decoding changed is kept).
    ``simplicity``: each position-in-beat and length class's logit lowered by this x its
    rhythm_complexity, so a 32nd, triplet or quintuplet must be clearly likelier to be written.
    ``joint`` > 0 (with ``succ``'s bar starts): positions and lengths chosen together (src/structure.py joint_decode,
    same-onset attention at this weight when the model has it) after the choices above. ``complete`` < 1: missing chord
    tones added above this probability (src/structure.py add_completions; ``completion``: the model's interval range)."""
    n = min(len(own), out["keep"].shape[1])  # the batch pads every item to its longest one
    if simplicity > 0:   # the rarer subdivisions cost extra (complexity_penalties)
        ps, pd = complexity_penalties(space, out["sub"].device)
        out = dict(out, sub=out["sub"] - simplicity * ps, dur=out["dur"] - simplicity * pd)
    keep = keep_mask(out["keep"][b, :n], delete_above).cpu().numpy()
    pick = {k: out[k][b, :n].argmax(-1).cpu().numpy() for k in ("delta", "pos", "sub", "dur")}
    staff_logits = out["staff"][b, :n]
    if staves:
        staff_logits = staff_logits[:, :staves]
    pick["staff"] = staff_logits.argmax(-1).cpu().numpy()
    flags = (out["flags"][b, :n] > 0).cpu().numpy()
    first_dur = pick["dur"].copy()
    if beat_decode is not None and beat_decode.active and pos_est is not None:
        from .beat_decode import Families, decode_item
        fams = getattr(space, "_families", None)
        if fams is None:
            fams = space._families = Families(space)
        pick["sub"], pick["dur"] = decode_item(out["sub"][b, :n].float().cpu().numpy(),
                                               out["dur"][b, :n].float().cpu().numpy(), pick, bar_est, pos_est,
                                               np.asarray(own[:n], bool) & keep, fams, beat_decode)
    if succ is not None and "succ" in out and succ[0] > 0:   # (weight, bar starts): lengths from successor attention too
        weight, starts = succ
        use = np.asarray(own[:n], bool) & keep & ~flags[:, 0]    # grace notes have no length and end none
        bars = np.clip(np.asarray(bar_est[:n], np.int64) + pick["delta"] - 1, 0, len(starts) - 1)
        start = starts[bars] + np.array([float(space.pos_value(a, b_)) for a, b_ in zip(pick["pos"], pick["sub"])])
        full = out["succ"][b, :n].float().cpu().numpy()
        full = np.concatenate([full[:, :n], full[:, -1:]], 1)    # the batch's padding left out, "none" kept
        new = successor_lengths(full, out["dur"][b, :n].float().cpu().numpy(), start, use,
                                np.array([float(d) for d in space.durs]), float(weight))
        free = use & (pick["dur"] == first_dur)                  # a length the beat decoding changed is kept
        pick["dur"] = np.where(free, new, pick["dur"])
        if joint > 0:
            from .structure import joint_decode
            lg = {k: out[k][b, :n].float().cpu().numpy() for k in ("delta", "pos", "sub", "dur")}
            lg["succ"] = full
            lg["same"] = out["same"][b, :n, :n].float().cpu().numpy() if "same" in out else None
            joint_decode(lg, pick, bar_est, starts, use, space, float(weight), float(joint))
    res = []
    for i in np.nonzero(np.asarray(own[:n], bool) & keep)[0]:
        grace, arp, orns = unflag(int(sum(int(v) << k for k, v in enumerate(flags[i]))))
        bar = max(0, int(bar_est[i]) + int(pick["delta"][i]) - 1)
        res.append(Placed(bar, space.pos_value(pick["pos"][i], pick["sub"][i]), int(round(float(pitches[i]))),
                          space.dur_value(pick["dur"][i]), int(pick["staff"][i]), grace, arp, orns, int(i)))
    if complete < 1.0 and "comp" in out and completion:
        from .structure import add_completions
        add_completions(res, out["comp"][b, :n].float().cpu().numpy(), int(completion), float(complete))
    if dur_chooser is not None and frame is not None and perf is not None and res:
        dur_chooser.apply(res, frame, out["dur"][b, :n].float().cpu().numpy(), np.asarray(perf[0])[:n],
                          np.asarray(perf[1])[:n], space, keep=np.asarray(pick["dur"] != first_dur))
    return res


def rhythm_complexity(x) -> float:
    """How unusual a position in the beat or a written length is: 0 for whole, half, quarter, eighth
    and sixteenth values (and their dotted forms), 1 for 32nds and triplets / sextuplets, 1.5 for
    64ths and triplet 16ths, 2 for anything else (quintuplets, 1/24 ...)."""
    from fractions import Fraction
    d = Fraction(x).limit_denominator(96).denominator
    if d in (1, 2, 4):
        return 0.0
    if d in (8, 3, 6):
        return 1.0
    if d in (16, 12):
        return 1.5
    return 2.0


def complexity_penalties(space, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """(sub [n_sub], dur [n_dur]) penalties of the label space's classes (rhythm_complexity), cached."""
    key = "_complexity"
    if getattr(space, key, None) is None:
        sub = torch.tensor([0.0] + [rhythm_complexity(f) for f in space.subs])
        dur = torch.tensor([rhythm_complexity(f) for f in space.durs])
        setattr(space, key, (sub, dur))
    sub, dur = getattr(space, key)
    return sub.to(device), dur.to(device)


def performed(model_cfg, notes: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """(onsets, durations) in seconds of an item's notes, from its standardised features
    (src/dataset.py note_features: onset column 1, log duration column 3; cfg.feat_mean / feat_std
    over columns 1-4)."""
    f = notes.float().cpu().numpy()
    mean, std = np.asarray(model_cfg.feat_mean, np.float64), np.asarray(model_cfg.feat_std, np.float64)
    onset = f[:, 1] * std[0] + mean[0]
    dur = np.exp(f[:, 3] * std[2] + mean[2])
    return onset, dur


def build_labeller(cfg: dict) -> NoteLabeller:
    return NoteLabeller(LabellerConfig(**cfg))


def load_labeller(path, device) -> NoteLabeller:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_labeller(ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    tuned = Path(path).with_name("succ.json")
    if model.cfg.successor and tuned.exists():
        model.succ_weight = float(json.loads(tuned.read_text())["weight"])
    return model.eval()


@torch.no_grad()
def predict_placed(model, items: list[dict], coll, device, amp: bool, space, batch_size: int = 32,
                   carried: bool = True, staves: int = 0, delete_above: float = 0.5,
                   beat_decode=None, dur_chooser=None, frames: list | None = None,
                   simplicity: float = 0.0, joint: float = 0.0, complete: float = 1.0,
                   oracle=None) -> list[list[Placed]]:
    """Label dataset items (ScoreSegmentDataset(notelabels=True), or src/pipeline.py V2Pipeline's
    windows): the notes each keeps, placed in its window's bars. ``carried``: also the notes carried
    over from the window before (a window's target writes their continuation; a whole piece
    places each note once, in its own window). ``staves``, ``delete_above``, ``beat_decode`` (with
    the items' "pos_est"): see placed_notes. ``dur_chooser`` with ``frames`` (each item's window
    bars): the lengths chosen by src/dur_chooser.py. ``joint``, ``complete``: see placed_notes. ``oracle``: a
    function (outputs, batch) -> outputs (src/structure.py oracle_override), for the component oracle study."""
    from .dataset import ROLE_CARRIED, ROLE_WINDOW
    model.eval()
    res = [None] * len(items)
    order = sorted(range(len(items)), key=lambda k: len(items[k]["notes"]))
    for lo in range(0, len(order), batch_size):
        idx = order[lo:lo + batch_size]
        b = coll([dict(items[i]) for i in idx])
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out = model(b["notes"].to(device), b["note_mask"].to(device))
        out = {k: v.float() for k, v in out.items()}
        if oracle is not None:
            out = oracle(out, b)
        for r, i in enumerate(idx):
            it = items[i]
            own = (it["roles"] <= (ROLE_CARRIED if carried else ROLE_WINDOW)).numpy()
            pe = it["pos_est"].numpy() if "pos_est" in it else None
            ch = dur_chooser if dur_chooser is not None and frames is not None else None
            res[i] = placed_notes(out, r, it["notes"][:, 0].numpy(), it["bar_est"].numpy(), own, space, staves,
                                  delete_above, pos_est=pe, beat_decode=beat_decode, dur_chooser=ch,
                                  frame=frames[i] if ch is not None else None,
                                  perf=performed(model.cfg, it["notes"]) if ch is not None else None,
                                  simplicity=simplicity,
                                  succ=(model.succ_weight, item_bar_starts(it["notes"], it["bar_est"].numpy()))
                                  if "succ" in out else None,
                                  joint=joint * getattr(model, "same_weight", 1.0) if joint else 0.0,
                                  complete=complete, completion=int(out["comp"].shape[-1] // 2) if "comp" in out else 0)
    return res


def predict_windows(model, items: list[dict], windows: list, coll, device, amp: bool, space,
                    batch_size: int = 32, beat_decode=None, joint: float = 0.0, complete: float = 1.0,
                    oracle=None) -> list[list[str]]:
    """Label dataset items (ScoreSegmentDataset(notelabels=True)) and render each as tokens in the
    frame ``windows[k]`` (src/notelabels.py Window: its bars' time / key signatures; Phase 1 gives
    the target's own). Returns one token list per item, in order. The window's own notes only:
    a note carried over from the window before has no label to learn (its continuation is written
    by the window it was struck in, as V2Pipeline renders a piece, and as the label ceiling counts
    it), so its untrained outputs are not rendered."""
    from .notelabels import render
    placed = predict_placed(model, items, coll, device, amp, space, batch_size, carried=False,
                            beat_decode=beat_decode, joint=joint, complete=complete, oracle=oracle)
    return [render(w, pl) for w, pl in zip(windows, placed)]
