"""Per-note acoustic features (src/audio_feats.py) of every stored note of the splits with recordings, for the
labeller's audio fusion (train_labeller.py --audio):

    python scripts/audio_features.py --workers 16
        -> data/processed/<split>/audio_feats.npy  float16 [stored notes, DIM], row-aligned with notes.npy
           data/processed/<split>/audio_report.json  per performance: the recording, its lag, whether it was trusted

Recordings: an ASAP performance's MAESTRO audio (data/raw/maestro, scripts/fetch_maestro_audio.py, the path from
ASAP's metadata.csv), a Gangqinpu performance's recording (data/raw/gangqinpu/audio/<split>/<id>.mp3,
scripts/fetch_gangqinpu_audio.py). A performance without one (not downloaded) or whose lag is not trusted gets zeros.
A split already done is skipped unless --force; a rerun after more downloads: --force.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.audio_feats import DIM, asap_audio, gangqinpu_audio, performance_features, recording  # noqa: E402

SPLITS = ("train_transcribed", "val_transcribed", "test_transcribed", "train_gangqinpu", "val_gangqinpu",
          "test_gangqinpu")
FILE = "audio_feats.npy"


def _work(job):
    perf, path, rows, times, pitches = job
    try:
        feats, info = performance_features(path, times, pitches)
    except Exception as e:  # noqa: BLE001  a file that does not decode: no audio for it
        feats, info = np.zeros((len(rows), DIM), np.float32), {"trusted": False, "why": f"{type(e).__name__}: {e}"}
    return perf, rows, feats.astype(np.float16), {**info, "recording": str(path), "notes": int(len(rows))}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--asap", default="data/raw/asap")
    ap.add_argument("--maestro", default="data/raw/maestro")
    ap.add_argument("--gangqinpu-audio", default="data/raw/gangqinpu/audio")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    from src.preprocessing.store import SegmentStore
    asap_map = asap_audio(Path(args.asap), Path(args.maestro))
    gq_map = gangqinpu_audio(Path(args.gangqinpu_audio))
    print(f"recordings: {sum(Path(p).exists() for p in asap_map.values())} ASAP (MAESTRO), {len(gq_map)} Gangqinpu",
          flush=True)
    for split in args.splits.split(","):
        d = Path(args.data) / split
        if not (d / "index.npy").exists():
            print(f"skip {split}: not built")
            continue
        if (d / FILE).exists() and not args.force:
            print(f"skip {split}: {d / FILE} exists (--force to redo)")
            continue
        store = SegmentStore(str(d))
        notes = np.load(d / "notes.npy", mmap_mode="r")
        n_rows = len(notes)
        by_perf = defaultdict(list)
        for i, m in enumerate(store.meta):
            by_perf[m["performance"]].append(i)
        jobs = []
        for perf, wins in by_perf.items():
            path = recording(perf, asap_map, gq_map)
            if path is None or not Path(path).exists():
                continue
            rows, times, pitches = [], [], []
            for i in wins:
                a0, a1 = int(store.index[i, 0]), int(store.index[i, 1])
                r = np.arange(a0, a1)
                rows.append(r)
                times.append(float(store.meta[i]["perf_t0"]) + np.asarray(notes[a0:a1, 1], np.float64))
                pitches.append(np.asarray(notes[a0:a1, 0]))
            jobs.append((perf, path, np.concatenate(rows), np.concatenate(times), np.concatenate(pitches)))
        out = np.lib.format.open_memmap(d / (FILE + ".tmp.npy"), mode="w+", dtype=np.float16, shape=(n_rows, DIM))
        out[:] = 0
        report = {}
        with Pool(args.workers) as pool:
            for k, (perf, rows, feats, info) in enumerate(pool.imap_unordered(_work, jobs)):
                out[rows] = feats
                report[perf] = info
                if (k + 1) % 50 == 0:
                    print(f"{split}: {k + 1}/{len(jobs)} recordings", flush=True)
        out.flush()
        del out
        Path(d / (FILE + ".tmp.npy")).replace(d / FILE)
        trusted = sum(v.get("trusted", False) for v in report.values())
        (d / "audio_report.json").write_text(json.dumps({"performances": len(by_perf), "with_recording": len(jobs),
                                                         "trusted": trusted, "per_performance": report}, indent=1))
        print(f"{split}: {len(by_perf)} performances, {len(jobs)} with a recording, {trusted} aligned", flush=True)


if __name__ == "__main__":
    main()
