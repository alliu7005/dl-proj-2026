"""Acoustic evidence for each transcribed note, from the recording (the labeller's audio fusion).

Once a recording becomes MIDI, the labeller no longer sees whether a note really sounded, whether a neighbouring
pitch did instead, or whether a chord tone the transcriber missed is there. For each performed note this module
reads a piano-key spectrogram of the recording (88 semitone bins, A0..C8, constant-Q) around the note's onset:

  flux   the energy jump at the onset (the 4 frames after it against the 4 before), and
  level  the energy just after it,
at the 2 * SPAN + 1 semitones around the note's own pitch (relative, so the same for a transposed window), each bin
standardised over the recording, and a last column 1 = the note has audio. A note without audio (clean MIDI, a
recording not downloaded, an alignment not trusted) is all zeros.

The note times of a stored window are not the recording's seconds (the ASAP transcriptions are shifted onto the ASAP
timeline, src/preprocessing/performance.py estimate_offset): each performance's lag is found from the audio itself,
the lag whose onset energy at the notes' pitches is highest (find_lag), and trusted only when that peak stands out.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

SR = 22050
HOP = 256                       # 11.6 ms frames
N_BINS = 88
FMIN = 27.5                     # A0
SPAN = 12                       # semitones either side of the note's pitch
DIM = 2 * (2 * SPAN + 1) + 1    # flux, level, has-audio
MIN_Z = 6.0                     # the lag's peak must stand this many standard deviations above the other lags


def key_spectrogram(path, sr: int = SR) -> np.ndarray:
    """[frames, 88] log constant-Q magnitude of the recording, each bin standardised over time."""
    import librosa
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    c = np.abs(librosa.cqt(y, sr=sr, hop_length=HOP, fmin=FMIN, n_bins=N_BINS, bins_per_octave=12))
    L = np.log1p(100.0 * c).T.astype(np.float32)
    return (L - L.mean(0)) / (L.std(0) + 1e-5)


def _onset_strength(L: np.ndarray) -> np.ndarray:
    """[frames, 88] positive energy rise at each frame (the next 3 frames' max against the 2 before)."""
    T = len(L)
    pad = np.pad(L, ((3, 4), (0, 0)), mode="edge")
    after = np.max(np.stack([pad[3 + k:3 + k + T] for k in range(3)]), 0)
    before = np.mean(np.stack([pad[1 + k:1 + k + T] for k in range(2)]), 0)
    return np.maximum(after - before, 0.0)


def find_lag(L: np.ndarray, times: np.ndarray, pitches: np.ndarray, lo: float = -400.0, hi: float = 400.0,
             n_coarse: int = 800, seed: int = 0) -> tuple[float, float]:
    """(lag in seconds, z of its peak): recording seconds = note times + lag, the lag in [lo, hi] at which the notes'
    own pitches rise most at their onsets. A coarse search over a sample of the notes, then a fine one over all."""
    P = _onset_strength(L)
    T = len(P)
    k = np.clip(np.round(np.asarray(pitches)).astype(int) - 21, 0, N_BINS - 1)
    f = np.asarray(times, np.float64) * SR / HOP
    ok = (k >= 0)
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(f), min(n_coarse, len(f)), replace=False) if len(f) else np.zeros(0, int)

    def scores(lags_frames, idx):
        out = np.full(len(lags_frames), -np.inf)
        for j0 in range(0, len(lags_frames), 2048):
            lf = lags_frames[j0:j0 + 2048]
            fr = np.round(f[idx][None] + lf[:, None]).astype(int)
            inside = (fr >= 0) & (fr < T)
            v = np.where(inside, P[np.clip(fr, 0, T - 1), k[idx][None]], 0.0)
            n = inside.sum(1)
            out[j0:j0 + 2048] = np.where(n >= 0.5 * len(idx), v.sum(1) / np.maximum(n, 1), -np.inf)
        return out
    if not len(sub) or not ok.any():
        return 0.0, 0.0
    coarse = np.arange(int(lo * SR / HOP), int(hi * SR / HOP) + 1, 3, dtype=np.float64)
    s = scores(coarse, sub)
    fin = np.isfinite(s)
    if fin.sum() < 10:
        return 0.0, 0.0
    j = int(np.nanargmax(np.where(fin, s, -np.inf)))
    z = float((s[j] - np.median(s[fin])) / (np.std(s[fin]) + 1e-9))
    fine = coarse[j] + np.arange(-6, 7, dtype=np.float64)
    s2 = scores(fine, np.arange(len(f)))
    return float(fine[int(np.argmax(s2))] * HOP / SR), z


def note_features(L: np.ndarray, times: np.ndarray, pitches: np.ndarray) -> np.ndarray:
    """float32 [N, DIM] (module doc) for notes at these recording seconds and pitches."""
    T = len(L)
    n = len(times)
    out = np.zeros((n, DIM), np.float32)
    if n == 0 or T < 8:
        return out
    fr = np.round(np.asarray(times, np.float64) * SR / HOP).astype(int)
    inside = (fr >= 0) & (fr < T)
    pad = np.pad(L, ((8, 8), (SPAN, SPAN)), mode="constant")
    f0 = np.clip(fr, 0, T - 1) + 8
    after = np.max(np.stack([pad[f0 + d] for d in range(0, 4)]), 0)        # [N, 88 + 2 SPAN]
    before = np.mean(np.stack([pad[f0 - d] for d in range(1, 5)]), 0)
    k = np.clip(np.round(np.asarray(pitches)).astype(int) - 21, -SPAN, N_BINS - 1 + SPAN) + SPAN
    cols = k[:, None] + np.arange(-SPAN, SPAN + 1)[None]
    cols = np.clip(cols, 0, N_BINS + 2 * SPAN - 1)
    rows = np.arange(n)[:, None]
    out[:, : 2 * SPAN + 1] = (after - before)[rows, cols]
    out[:, 2 * SPAN + 1: 2 * (2 * SPAN + 1)] = after[rows, cols]
    out[:, -1] = 1.0
    out[~inside] = 0.0
    return out


def performance_features(path, times: np.ndarray, pitches: np.ndarray) -> tuple[np.ndarray, dict]:
    """Every note's features from one recording, its lag found first (every lag that keeps the notes inside the
    recording); all zeros when the lag is not trusted."""
    L = key_spectrogram(path)
    dur = len(L) * HOP / SR
    t = np.asarray(times, np.float64)
    lo, hi = (-float(t.min()) - 5.0, dur - float(t.max()) + 5.0) if len(t) else (0.0, 0.0)
    if hi < lo:   # the notes span more than the recording: not this one
        return np.zeros((len(t), DIM), np.float32), {"trusted": False, "why": "notes longer than the recording"}
    lag, z = find_lag(L, times, pitches, lo, hi)
    info = {"lag": round(lag, 3), "z": round(z, 2), "frames": int(len(L))}
    if z < MIN_Z:
        info["trusted"] = False
        return np.zeros((len(times), DIM), np.float32), info
    info["trusted"] = True
    return note_features(L, np.asarray(times, np.float64) + lag, pitches), info


def asap_audio(asap: Path, maestro: Path) -> dict:
    """ASAP performance (its MIDI's path) -> its MAESTRO recording."""
    out = {}
    p = asap / "metadata.csv"
    if not p.exists():
        return out
    for r in csv.DictReader(open(p)):
        a = r.get("maestro_audio_performance") or ""
        if a:
            out[r["midi_performance"]] = maestro / a.replace("{maestro}/", "")
    return out


def gangqinpu_audio(root: Path) -> dict:
    return {f.stem: f for f in root.glob("*/*.mp3")}


def recording(perf: str, asap_map: dict, gq_map: dict):
    if perf.startswith("gangqinpu/"):
        return gq_map.get(perf.split("/", 1)[1])
    return asap_map.get(perf)
