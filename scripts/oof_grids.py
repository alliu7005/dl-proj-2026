"""Out-of-fold meter grids of the training performances, for training the labeller on the grids the system really
gives it (train_labeller.py --pred-grids): each performance's grid decoded by the meter model that never trained on
its piece (train_meter.py --fold K/N), on the beats the system would track (the stored PM2S beats of the weights in
use where there are some, the simulated tracker's from --beat-noise elsewhere).

    PM2S_WEIGHTS=outputs/runs/pm2s_hos/best.pt PM2S_TAG=hos \\
    python scripts/oof_grids.py --runs meter_oof0,meter_oof1 --out data/processed/meter/oof_grids.pkl

-> {grid key: grid} (src/meter.py grid_from_logp, with "performance", "span" and "key" as scripts/eval_meter.py
saves them), and a summary of how good the grids are (beat / downbeat F against the truth).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_meter import tracked  # noqa: E402
from scripts.train import pick_device  # noqa: E402
from scripts.train_meter import load  # noqa: E402
from src.beats import BeatNoise, load_beats  # noqa: E402
from src.meter import (DecodeConfig, cover_notes, grid_from_logp, grid_scores, load_meter, perf_key,  # noqa: E402
                       predict_logp, refine_grid)
from src.notelabels import estimate_key  # noqa: E402
from src.structure import fold_key, piece_fold  # noqa: E402

SPLITS = ("train", "train_transcribed", "train_periscope", "train_gangqinpu")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="the fold models, fold 0 first (meter_oof0,meter_oof1)")
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--beat-noise", default="configs/beat_noise_pm2s_hos.json")
    ap.add_argument("--tracked", default="pm2s", help="stored beats to use where a performance has them ('' none)")
    ap.add_argument("--out", default="data/processed/meter/oof_grids.pkl")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--runs-dir", default="outputs/runs")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0, help="at most this many performances per split (a test)")
    args = ap.parse_args(argv)
    device = pick_device(args.device)
    runs = args.runs.split(",")
    models, cfgs = [], []
    for r in runs:
        d = Path(args.runs_dir) / r
        models.append(load_meter(d / "best.pt", device))
        dfile = d / "decode.json"
        cfgs.append(DecodeConfig.from_dict(json.loads(dfile.read_text())["decode"]) if dfile.exists() else DecodeConfig())
    noise = BeatNoise.from_json(args.beat_noise)
    data = Path(args.data)
    grids, summary = {}, {}
    for split in args.splits.split(","):
        perfs = load(data, split)
        if args.limit:
            perfs = perfs[: args.limit]
        if not perfs:
            print(f"skip {split}: no performances")
            continue
        stored = {}
        if args.tracked:
            from scripts.track_meter_data import tracked_path
            stored = load_beats(tracked_path(data / "meter", split, args.tracked))
        scores, n_stored = [], 0
        for k, perf in enumerate(perfs):
            f = piece_fold(fold_key(perf), len(runs))
            if perf_key(perf) in stored:
                bt, bd = (np.asarray(x) for x in stored[perf_key(perf)])
                n_stored += 1
            else:
                bt, bd = tracked(perf, k, noise)
            if len(bt) < 2 or not len(perf["notes"]):
                continue
            lp = predict_logp(models[f], perf["notes"], bt, bd, device, None)
            grid = grid_from_logp(bt, lp, cfgs[f])
            grid = refine_grid(grid, np.asarray(perf["notes"], np.float64)[:, 1], cfgs[f])
            grid["key"] = estimate_key(perf["notes"])
            grid["performance"] = perf["performance"]
            grid["span"] = tuple(perf.get("span") or (float(bt[0]) - 1.0, float(bt[-1]) + 1.0))
            grid["fold"] = f
            scores.append(grid_scores(grid, perf["gt"]))
            on = np.asarray(perf["notes"], np.float64)[:, 1]
            on = on[on >= grid["span"][0]]
            grids[f"{split}:{perf_key(perf)}"] = cover_notes(grid, float(on.min())) if len(on) else grid
        summary[split] = {"performances": len(scores), "stored_beats": n_stored,
                          **{f"grid_{m}": float(np.nanmean([s[m] for s in scores])) for m in scores[0]}} if scores else {}
        print(split, json.dumps(summary[split]), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as fh:
        pickle.dump(grids, fh, protocol=pickle.HIGHEST_PROTOCOL)
    Path(args.out).with_suffix(".json").write_text(json.dumps({"runs": runs, "splits": summary}, indent=1))
    print(f"wrote {args.out}: {len(grids)} grids")


if __name__ == "__main__":
    main()
