"""How much decoding trusts a labeller's successor attention, tuned on validation -> <run>/succ.json (load_labeller
reads it, so every evaluation and the pipeline use it).

    python scripts/tune_successor.py --run outputs/runs/nl_gq_s_p20k

The validation windows of val, val_transcribed and val_gangqinpu on their grid with the tracker's errors (as
train_labeller.py validates), each weight's rendered written-length accuracy averaged over the sets; the best weight
is kept (0 = the length head alone, the smallest of equals).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train import TruncatingCollate, pick_device  # noqa: E402
from src.dataset import ScoreSegmentDataset  # noqa: E402
from src.eval.metrics import Accumulator  # noqa: E402
from src.labeller import load_labeller, predict_windows  # noqa: E402
from src.notelabels import GridNoise, score_notes  # noqa: E402

WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--windows", type=int, default=400, help="per validation set")
    ap.add_argument("--beat-noise", default="configs/beat_noise.json")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    run = Path(args.run) if Path(args.run).exists() else Path("outputs/runs") / args.run
    data, device = Path(args.data), pick_device(args.device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = load_labeller(run / "best.pt", device)
    if not model.cfg.successor:
        raise SystemExit(f"{run}: no successor attention")
    coll = TruncatingCollate(model.cfg.max_notes, 10 ** 9)
    acc = {w: {} for w in WEIGHTS}
    for split in ("val", "val_transcribed", "val_gangqinpu"):
        if not (data / split / "notelabels.npz").exists():
            continue
        ds = ScoreSegmentDataset(str(data / split), str(run / "vocab.json" if (run / "vocab.json").exists() else data / "vocab.json"),
                                 notelabels=True, context_before=model.cfg.context_before, context_after=model.cfg.context_after)
        ds.grid_noise = GridNoise.from_json(args.beat_noise, 1.0)
        if getattr(model.cfg, "audio_dim", 0):
            ds.use_audio(model.cfg.audio_dim)
        idx = np.sort(np.random.default_rng(1).choice(len(ds), min(args.windows, len(ds)), replace=False))
        items = [ds[int(i)] for i in idx]
        gts = [ds.vocab.decode(it["target"][it["prompt_len"]:-1].tolist()) for it in items]
        for w in WEIGHTS:
            model.succ_weight = w
            a = Accumulator()
            for g, p in zip(gts, predict_windows(model, [dict(it) for it in items], [score_notes(g)[1] for g in gts], coll, device,
                                                 amp, ds.label_space)):
                a.add(g, p)
            acc[w][split] = a.result()["duration_acc"]
    mean = {w: float(np.mean(list(v.values()))) for w, v in acc.items()}
    best = max(WEIGHTS, key=lambda w: (round(mean[w], 5), -w))
    (run / "succ.json").write_text(json.dumps({"weight": best, "duration_acc": {str(w): {**acc[w], "mean": mean[w]} for w in WEIGHTS}}, indent=1))
    for w in WEIGHTS:
        print(f"weight {w}: duration accuracy {mean[w]:.4f} " + " ".join(f"{k} {x:.4f}" for k, x in acc[w].items()) + ("  <- kept" if w == best else ""))


if __name__ == "__main__":
    main()
