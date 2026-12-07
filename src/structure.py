"""Musical structure for the note labeller (v2): relations between notes, joint decoding, missing chord tones.

The labeller predicts each note's position and length on its own; successor attention (which note a written length
reaches) was the one relation it learned, and it helped (-0.4 MUSTER on ASAP). This module adds:

  same-onset attention   which notes are written at the same onset as this one (a chord played unevenly is one
                         event): LabellerConfig.relations, trained on the written onsets (same_onset_loss)
  joint decoding         positions and lengths chosen together (joint_decode): the placed onsets used to be fixed
                         before successor attention chose the lengths, so a length could never correct an onset.
                         Iterated conditional modes over each note's likeliest onsets and lengths, scored by the
                         heads, successor attention (a length should reach a note that starts there) and, with the
                         relations, same-onset attention
  chord-tone completion  each kept note predicts the pitches its written onset has in the score but no performed note
                         gave (LabellerConfig.completion: intervals -c..c semitones): missed and unplayed chord tones,
                         9% of the sounding score notes are unpaired on ASAP; added only above a high probability
  oracle                 any head's output replaced by the truth (oracle_override): the component oracle study
                         (scripts/oracle_study.py) measures what each part would gain if it were perfect
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SAME_WINDOW = 1.0     # seconds: same-onset attention compares notes played this close together


# ---------------------------------------------------------------------------------------------- training targets
def completion_targets(rows: np.ndarray, pitches: np.ndarray, snotes: list, c: int) -> np.ndarray:
    """int8 [N, 2c + 1]: for each paired (kept) note, the chord tones its written onset has in the score that no
    performed note was paired with, as intervals from its pitch (-c..c); -1 rows: nothing to learn (deleted,
    unknown, grace notes). Each missing tone goes to one note of its onset: its staff's nearest in pitch, else the
    onset's nearest. ``rows``: label rows (src/notelabels.py LABEL_COLS) of the window's notes, ``snotes`` its
    score notes (score_notes), ``pitches`` the performed pitches."""
    n = len(rows)
    out = np.full((n, 2 * c + 1), -1, np.int8)
    kept = np.nonzero((rows[:, 0] == 1) & (rows[:, 1] >= 0) & (rows[:, 4] > 0))[0]   # paired, not grace
    if not len(kept):
        return out
    out[kept] = 0
    at = {}
    for i in kept:
        key = (int(rows[i, 1]), Fraction(int(rows[i, 2]), int(rows[i, 3])))
        at.setdefault(key, []).append(i)
    have = {(int(rows[i, 1]), Fraction(int(rows[i, 2]), int(rows[i, 3])), int(round(float(pitches[i])))) for i in kept}
    for s in snotes:
        if s.tie or s.grace:
            continue
        key = (int(s.bar), Fraction(s.pos))
        if key not in at or (key[0], key[1], int(s.pitch)) in have:
            continue
        cands = at[key]
        same = [i for i in cands if int(rows[i, 6]) == int(s.staff)] or cands
        i = min(same, key=lambda i: abs(float(pitches[i]) - s.pitch))
        iv = int(s.pitch) - int(round(float(pitches[i])))
        if -c <= iv <= c and iv != 0:
            out[i, iv + c] = 1
    return out


def same_onset_loss(same: torch.Tensor, on: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy of same-onset attention ([B, N, N] logits, -1e4 = pair not compared) against the
    written onsets (``on`` [B, N], -1 unknown): two notes are one event when they are written at the same onset."""
    same = same.float()
    known = on >= 0
    ok = (same > -5e3) & known[:, None] & known[..., None]
    if not ok.any():
        return same.sum() * 0.0
    target = ((on[:, None] - on[..., None]).abs() < 1e-3).float()
    return F.binary_cross_entropy_with_logits(same[ok], target[ok])


def completion_loss(comp: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy of the chord-tone head ([B, N, 2c + 1] logits) over the rows with a target."""
    rows = (target >= 0).all(-1)
    if not rows.any():
        return comp.sum() * 0.0
    return F.binary_cross_entropy_with_logits(comp[rows].float(), target[rows].float())


# ---------------------------------------------------------------------------------------------------- oracle
ORACLE_PARTS = ("keep", "onset", "dur", "staff", "flags", "complete")


def oracle_override(parts: set):
    """A function (out, batch) -> out with the heads of ``parts`` (ORACLE_PARTS) replaced by the batch's true labels
    wherever a note has one: keep, onset (bar correction, position, split), dur (and successor attention dropped, so
    the true length stands), staff, flags, complete (the missing chord tones, needs the batch's "comp")."""
    bad = set(parts) - set(ORACLE_PARTS)
    if bad:
        raise ValueError(f"oracle parts {sorted(bad)}: choose from {ORACLE_PARTS}")

    def hard(logits, lab):
        lab = lab.to(logits.device)
        one = F.one_hot(lab.clamp(min=0), logits.shape[-1]).to(logits.dtype) * 40 - 20
        return torch.where((lab >= 0)[..., None], one, logits)

    def fn(out: dict, b: dict) -> dict:
        out = dict(out)
        lab = b["labels"][:, : out["keep"].shape[1]]
        if "keep" in parts:
            k = lab[..., 0].to(out["keep"].device)
            out["keep"] = torch.where(k >= 0, k.to(out["keep"].dtype) * 40 - 20, out["keep"])
        if "onset" in parts:
            for col, name in ((1, "delta"), (2, "pos"), (3, "sub")):
                out[name] = hard(out[name], lab[..., col])
        if "dur" in parts:
            out["dur"] = hard(out["dur"], lab[..., 4])
            out.pop("succ", None)
        if "staff" in parts:
            out["staff"] = hard(out["staff"], lab[..., 5])
        if "flags" in parts:
            f = b["flags"][:, : out["flags"].shape[1]].to(out["flags"].device)
            out["flags"] = torch.where(f >= 0, f.to(out["flags"].dtype) * 40 - 20, out["flags"])
        if "complete" in parts and "comp" in b:
            t = b["comp"][:, : out["keep"].shape[1]].to(out["keep"].device)
            out["comp"] = torch.where(t >= 0, t.to(out["keep"].dtype) * 40 - 20,
                                      torch.full(t.shape, -20.0, device=t.device, dtype=out["keep"].dtype))
        return out
    return fn


# ------------------------------------------------------------------------------------------------ joint decoding
def _logsoftmax(x: np.ndarray) -> np.ndarray:
    return x - np.logaddexp.reduce(x, axis=-1, keepdims=True)


def joint_decode(lg: dict, pick: dict, bar_est: np.ndarray, starts: np.ndarray, use: np.ndarray, space,
                 succ_weight: float, same_weight: float = 1.0, k_on: int = 4, k_dur: int = 4, sweeps: int = 3) -> int:
    """Positions and lengths of the ``use`` notes chosen together, in place in ``pick`` (delta, pos, sub, dur), from
    their current values (the heads' and the beat decoding's choice): each note in turn takes the onset among its
    ``k_on`` likeliest and the length among its ``k_dur`` likeliest that maximise

        log p(onset) + log p(length)
        + succ_weight * [log(m_i + r_i p_i(length)) + the same term of every note whose length reaches this onset]
        + same_weight * sum over the notes compared with it of log p(same onset or not, as placed)

    m_i: the probability successor attention gives the notes that start where this one ends; r_i what it gives
    neither those nor any (successor_lengths' score, with the onsets free too). ``lg``: the item's logits (delta,
    pos, sub, dur [n, *]; succ [n, n + 1] without padding; same [n, n] or None), ``starts``: the item's bar starts in
    quarters. Returns how many notes changed."""
    n = len(use)
    idx = np.nonzero(use)[0]
    if len(idx) < 2:
        return 0
    lpd, lpp, lps, lpl = (_logsoftmax(np.asarray(lg[k], np.float64)) for k in ("delta", "pos", "sub", "dur"))
    durs = np.array([float(d) for d in space.durs])
    nb = len(starts)

    def onset_q(i, d, p, s):
        b = int(np.clip(int(bar_est[i]) + int(d) - 1, 0, nb - 1))
        return float(starts[b]) + float(space.pos_value(int(p), int(s)))

    # each note's onset candidates: (delta, pos, sub, quarters, log p); its current choice always among them
    cands, lens = {}, {}
    for i in idx:
        c = {}
        for d in np.argsort(-lpd[i])[:2]:
            for p in np.argsort(-lpp[i])[:3]:
                for s in np.argsort(-lps[i])[:3]:
                    c[(int(d), int(p), int(s))] = lpd[i, d] + lpp[i, p] + lps[i, s]
        cur = (int(pick["delta"][i]), int(pick["pos"][i]), int(pick["sub"][i]))
        c[cur] = lpd[i, cur[0]] + lpp[i, cur[1]] + lps[i, cur[2]]
        top = sorted(c, key=lambda k: -c[k])[:k_on]
        if cur not in top:
            top.append(cur)
        cands[i] = [(k, onset_q(i, *k), c[k]) for k in top]
        dl = list(np.argsort(-lpl[i])[:k_dur])
        if int(pick["dur"][i]) not in dl:
            dl.append(int(pick["dur"][i]))
        lens[i] = dl
    state = {i: ((int(pick["delta"][i]), int(pick["pos"][i]), int(pick["sub"][i])), int(pick["dur"][i])) for i in idx}
    q = np.full(n, np.nan)
    for i in idx:
        q[i] = onset_q(i, *state[i][0])
    psucc = None
    if lg.get("succ") is not None and succ_weight > 0:
        s = np.asarray(lg["succ"], np.float64)
        psucc = np.exp(s - np.logaddexp.reduce(s, axis=-1, keepdims=True))[:, :n]
    lsame = None
    if lg.get("same") is not None and same_weight > 0:
        z = np.asarray(lg["same"], np.float64)[:n, :n]
        valid = z > -5e3
        lsame = (np.where(valid, -np.logaddexp(0, -z), 0.0), np.where(valid, -np.logaddexp(0, z), 0.0), valid)
    pdur = np.exp(lpl)
    usem = np.zeros(n, bool)
    usem[idx] = True

    def succ_term(k, qk, dk, qv):
        """note k's successor term with its onset qk, length class dk, everyone's onsets qv"""
        if psucc is None:
            return 0.0
        hit = usem & (np.abs(qv - (qk + durs[dk])) < 1e-3)
        hit[k] = False
        m = float(psucc[k, hit].sum())
        rest = max(0.0, 1.0 - float(psucc[k, usem].sum()))
        return succ_weight * np.log(m + rest * pdur[k, dk] + 1e-6)

    changed = 0
    for _ in range(sweeps):
        moved = 0
        for i in idx:
            best, best_v = state[i], -np.inf
            others = [k for k in idx if k != i]
            for (key, qi, lon) in cands[i]:
                qv = q.copy()
                qv[i] = qi
                # notes whose length may reach this onset: their terms change with it
                reach = 0.0
                if psucc is not None:
                    for k in others:
                        if psucc[k, i] > 0.01:
                            reach += succ_term(k, q[k], state[k][1], qv)
                same = 0.0
                if lsame is not None:
                    eq = np.abs(qv - qi) < 1e-3
                    row = [k for k in others if lsame[2][i, k]]
                    if row:
                        same = same_weight * float(sum(lsame[0][i, k] if eq[k] else lsame[1][i, k] for k in row))
                for dk in lens[i]:
                    v = lon + lpl[i, dk] + succ_term(i, qi, dk, qv) + reach + same
                    if v > best_v + 1e-9:
                        best, best_v = (key, dk), v
            if best != state[i]:
                moved += 1
                state[i] = best
                q[i] = onset_q(i, *best[0])
        changed += moved
        if not moved:
            break
    for i in idx:
        (d, p, s), dk = state[i]
        pick["delta"][i], pick["pos"][i], pick["sub"][i], pick["dur"][i] = d, p, s, dk
    return changed


# ------------------------------------------------------------------------------------------------ completion
def add_completions(res: list, comp: np.ndarray, c: int, threshold: float) -> int:
    """Chord tones added to the placed notes ``res`` (src/notelabels.py Placed, src = the item's note): for each
    placed note, every interval its chord-tone head gives a probability above ``threshold``, at its onset, length
    and staff, unless that onset already has the pitch. Returns how many were added."""
    from .notelabels import Placed
    if threshold >= 1.0 or comp is None:
        return 0
    have = {(p.bar, p.pos, p.pitch) for p in res}
    add = []
    for p in list(res):
        if p.grace or p.src < 0 or p.src >= len(comp):
            continue
        prob = 1.0 / (1.0 + np.exp(-np.asarray(comp[p.src], np.float64)))
        for k in np.nonzero(prob > threshold)[0]:
            pitch = p.pitch + int(k) - c
            if 21 <= pitch <= 108 and (p.bar, p.pos, pitch) not in have:
                have.add((p.bar, p.pos, pitch))
                add.append(Placed(p.bar, p.pos, pitch, p.total, p.staff, False, p.arp, (), -1))
    res.extend(add)
    return len(add)


# ------------------------------------------------------------------------------- labels on a predicted grid
SCALES = (Fraction(1, 2), Fraction(2, 3), Fraction(1), Fraction(3, 2), Fraction(2))


def relabel_on_grid(rows: np.ndarray, win_true, onsets: np.ndarray, g_t: np.ndarray, g_q: np.ndarray, win_pred,
                    fit_tol: float = 0.25, share: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    """Label rows (src/notelabels.py LABEL_COLS, in the score window's bars ``win_true``) re-expressed in a predicted
    grid's frame (``g_t``, ``g_q``, ``win_pred``: src/notelabels.py window_frame of a meter model's grid), so the
    labeller can train on the grids the system really gives it, meter errors included. Where the predicted grid
    counts the notes' written onsets as a consistent rescaling of the score's (q_pred = a q_true + b, a one of SCALES:
    the right level, double or half tempo, a 3:2 confusion; b any shift of bars or beats), each written onset and
    length is mapped exactly (b snapped to 1/12 quarter) into the predicted bars, and the labeller learns to write
    the music in the grid it is given. Elsewhere (no such fit for ``share`` of the notes within ``fit_tol``
    quarters) positions and lengths are not learned, only keep, staff and flags. Returns (rows, ok [N]: position
    and length labels valid)."""
    from .notelabels import bar_quarters, bar_starts, grid_position
    rows = rows.copy()
    n = len(rows)
    ok = np.zeros(n, bool)
    lab = np.nonzero((rows[:, 0] == 1) & (rows[:, 1] >= 0))[0]

    def drop(idx):
        rows[idx, 1], rows[idx, 2], rows[idx, 3], rows[idx, 4], rows[idx, 5] = -1, 0, 1, 0, 1

    gp = grid_position(onsets, g_t, g_q) if len(lab) else None
    if gp is None or len(lab) < 4:
        drop(lab)
        return rows, ok
    starts = bar_starts({b: float(bar_quarters(ts)) for b, (ts, _) in enumerate(win_true.bars)},
                        max(int(rows[lab, 1].max()), len(win_true.bars)))
    qt = np.array([starts[int(rows[i, 1])] + rows[i, 2] / rows[i, 3] for i in lab])
    qp = gp[0][lab]
    best = None
    for a in SCALES:
        r = qp - float(a) * qt
        b = float(np.median(r))
        err = np.abs(r - b)
        if np.mean(err < fit_tol) >= share and (best is None or np.median(err) < best[2]):
            best = (a, b, float(np.median(err)))
    if best is None:
        drop(lab)
        return rows, ok
    a, b, _ = best
    shift = Fraction(int(round(b * 12)), 12)
    lengths = [bar_quarters(ts) for ts, _ in win_pred.bars] or [Fraction(4)]
    bstart = [Fraction(0)]
    for L in lengths:
        bstart.append(bstart[-1] + L)
    tstart = [Fraction(0)]
    for ts, _ in win_true.bars:
        tstart.append(tstart[-1] + bar_quarters(ts))
    for i in lab:
        bar = int(rows[i, 1])
        q_true = (tstart[bar] if bar < len(tstart) else tstart[-1] + (bar - len(tstart) + 1) * bar_quarters(
            win_true.bars[-1][0] if win_true.bars else "4/4")) + Fraction(int(rows[i, 2]), int(rows[i, 3]))
        q = a * q_true + shift
        if q < 0:
            drop([i])
            continue
        k = 0
        while k + 1 < len(bstart) and q >= bstart[k + 1]:
            k += 1
        if k == len(lengths):   # past the frame's bars: the last bar's length repeated
            extra = (q - bstart[-1]) // lengths[-1]
            k, pos = len(lengths) + int(extra), q - bstart[-1] - extra * lengths[-1]
        else:
            pos = q - bstart[k]
        total = a * Fraction(int(rows[i, 4]), int(rows[i, 5]))
        rows[i, 1], rows[i, 2], rows[i, 3] = k, pos.numerator, pos.denominator
        rows[i, 4], rows[i, 5] = total.numerator, total.denominator
        ok[i] = True
    return rows, ok


def piece_fold(piece: str, folds: int) -> int:
    """A piece's fold (0 .. folds - 1), stable across runs and machines: training on the other folds, a meter model's
    grids of this fold's performances are out of fold (scripts/oof_grids.py)."""
    import hashlib
    return int(hashlib.md5(str(piece).encode()).hexdigest(), 16) % int(folds)


def fold_key(perf: dict) -> str:
    """What a performance's fold is decided by: its piece (performances of one piece share a fold), except
    Gangqinpu's, each its own piece (scripts/compare_systems.py piece_of)."""
    p = str(perf.get("performance", ""))
    return p if p.startswith("gangqinpu/") else str(perf.get("piece") or Path(p).parent)
