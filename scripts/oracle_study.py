"""The component oracle study: what would each part of the note labeller (v2) gain if it were perfect?

    python scripts/oracle_study.py --run nl_gq_tpgs --conditions val,val_real            # the true grid
    python scripts/oracle_study.py --run nl_gq_tpgs --conditions clean,real \\
        --grid meter:meter_v4_gq_pmhs@pm2s_hos                                           # the system's grid
    python scripts/oracle_study.py report                                                # -> outputs/oracle_study/report.md

Every window is labelled as scripts/eval_labeller.py labels it, then again with one part of the labeller's output
replaced by the truth wherever the note has a label (src/structure.py oracle_override), and scored with the same window
metrics (src/eval/metrics.py). Arms:
  none            the labeller as it is (successor attention, no beat decoding)
  keep            which notes are written
  onset           bar correction, position, split of the beat
  dur             written length (successor attention left out: the true length stands)
  onset+dur       both: how much the two decisions interact
  staff, flags    staff; grace / arpeggio / ornaments
  complete        the missing chord tones of every written onset added (the targets of LabellerConfig.completion)
  all             every label true: the label scheme's ceiling through the labeller's renderer
  all+complete    and the chord tones: what is left is onsets no performed note gave at all
With --grid meter:<run>[@<suffix>] the windows are framed by a meter model's decoded grids (grids_<cond>[_<suffix>].pkl
from scripts/eval_meter.py; pm2s_hos: the ones it decoded from our retrained PM2S's beats, the best system's), else by
the true grid: the difference between the two "none" rows is what a perfect meter model and beats would gain.
Conditions: val, val_real (validation: the decision set), clean, real (ASAP test). Window metrics, not whole-piece
MUSTER: a diagnosis of where the error is, not a result to compare with other systems.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_labeller import grid_for  # noqa: E402
from scripts.train import TruncatingCollate, lower_priority, pick_device  # noqa: E402
from src.dataset import ScoreSegmentDataset  # noqa: E402
from src.eval.metrics import Accumulator  # noqa: E402
from src.labeller import load_labeller, predict_windows  # noqa: E402
from src.notelabels import LABEL_FILE, score_notes, window_frame  # noqa: E402
from src.structure import oracle_override  # noqa: E402

SPLITS = {"val": "val", "val_real": "val_transcribed", "val_gq": "val_gangqinpu", "clean": "test", "real": "test_transcribed"}
METER_GRIDS = {"clean": "clean", "real": "real"}
ARMS = [("none", ()), ("keep", ("keep",)), ("onset", ("onset",)), ("dur", ("dur",)), ("onset+dur", ("onset", "dur")),
        ("staff", ("staff",)), ("flags", ("flags",)), ("complete", ("complete",)),
        ("all", ("keep", "onset", "dur", "staff", "flags")),
        ("all+complete", ("keep", "onset", "dur", "staff", "flags", "complete"))]
SHOW = ("onset_f1", "note_f1", "duration_acc", "staff_acc", "bar_f1", "grace_f1", "tie_f1")
OUT = Path("outputs/oracle_study")
COMPLETION = 12   # semitones either way: the chord tones the oracle adds (most missing tones are within an octave)


def study(args) -> None:
    lower_priority()
    import torch
    device = pick_device(args.device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    run, data = Path(args.runs_dir) / args.run, Path(args.data)
    model = load_labeller(run / "best.pt", device)
    cfg = model.cfg
    ctx = {"context_before": cfg.context_before, "context_after": cfg.context_after}
    coll = TruncatingCollate(cfg.max_notes, 10 ** 9)
    gname = "true" if args.grid == "true" else args.grid[6:].replace("@", "_")
    for cond in args.conditions.split(","):
        split = SPLITS[cond]
        if not (data / split / LABEL_FILE).exists():
            print(f"skip {cond}: {data / split / LABEL_FILE} missing")
            continue
        ds = ScoreSegmentDataset(str(data / split), str(data / "vocab.json"), notelabels=True, **ctx)
        if getattr(cfg, "audio_dim", 0):
            ds.use_audio(cfg.audio_dim)
        ds.completion = COMPLETION
        perfs = defaultdict(list)
        for i, m in enumerate(ds.store.meta):
            perfs[m["performance"]].append(i)
        names = sorted(perfs)
        if args.limit_perfs and len(names) > args.limit_perfs:
            names = sorted(np.random.default_rng(0).choice(names, args.limit_perfs, replace=False).tolist())
        frames = {}
        if args.grid != "true":
            if cond not in METER_GRIDS:
                print(f"skip {cond}: meter grids exist for {', '.join(METER_GRIDS)} only")
                continue
            meter, _, suffix = args.grid[6:].partition("@")
            gfile = Path(args.runs_dir) / meter / f"grids_{METER_GRIDS[cond]}{'_' + suffix if suffix else ''}.pkl"
            if not gfile.exists():
                print(f"skip {cond}: {gfile} missing")
                continue
            grids = defaultdict(list)
            for key, g in pickle.load(open(gfile, "rb")).items():
                grids[g.get("performance", key)].append(g)
            names = [p for p in names if p in grids]
        windows = [i for p in names for i in sorted(perfs[p], key=lambda i: ds.store.meta[i]["win"])]
        if args.grid != "true":
            for i in windows:
                m = ds.store.meta[i]
                on = ds.store.get(i)[0][:, 1]
                t_mid = float(m["perf_t0"]) + (float(np.median(on[on >= 0])) if (on >= 0).any() else 0.0)
                g = grid_for(grids[m["performance"]], t_mid)
                frames[i] = window_frame(g, float(m["perf_t0"]), on, int(g.get("key", 0)))
            ds.grid_override = frames
        items = [ds[i] for i in windows]
        gts = [ds.vocab.decode(it["target"][it["prompt_len"]:-1].tolist()) for it in items]
        wins = [frames[i][2] for i in windows] if frames else [score_notes(g)[1] for g in gts]
        res = {}
        for arm, parts in ARMS:
            if args.arms and arm not in args.arms.split(","):
                continue
            preds = predict_windows(model, items, wins, coll, device, amp, ds.label_space, args.batch_size,
                                    oracle=oracle_override(set(parts)) if parts else None,
                                    complete=0.5 if "complete" in parts else 1.0)
            acc = Accumulator()
            for g, p in zip(gts, preds):
                acc.add(g, p)
            r = acc.result()
            res[arm] = {k: r[k] for k in SHOW if k in r}
            print(f"{cond} {gname} {arm:13s} " + " ".join(f"{k} {res[arm].get(k, float('nan')):.3f}" for k in SHOW),
                  flush=True)
        dst = OUT / args.run / f"{cond}_{gname}.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps({"run": args.run, "condition": cond, "grid": args.grid, "windows": len(windows),
                                   "performances": len(names), "arms": res}, indent=1))
        print(f"wrote {dst}")


def report(args) -> None:
    lines = ["# Component oracle study (window metrics)", "",
             "Each row replaces one part of the labeller's output with the truth (scripts/oracle_study.py). Onset F1 "
             "and note F1 are the window metrics' (src/eval/metrics.py), higher is better; the change against the "
             "labeller as it is in brackets.", ""]
    for f in sorted(OUT.glob("*/*.json")):
        d = json.loads(f.read_text())
        base = d["arms"].get("none", {})
        lines += [f"## {d['run']}, {d['condition']}, grid {d['grid']} ({d['performances']} performances, "
                  f"{d['windows']} windows)", "", "| arm | " + " | ".join(SHOW) + " |",
                  "|---|" + "---|" * len(SHOW)]
        for arm, r in d["arms"].items():
            cells = []
            for k in SHOW:
                v = r.get(k)
                if v is None:
                    cells.append("")
                elif arm == "none" or k not in base:
                    cells.append(f"{v:.3f}")
                else:
                    cells.append(f"{v:.3f} ({v - base[k]:+.3f})")
            lines.append(f"| {arm} | " + " | ".join(cells) + " |")
        lines.append("")
    # the grid's share: the same labeller on the true grid and on the system's grid
    pairs = defaultdict(dict)
    for f in OUT.glob("*/*.json"):
        d = json.loads(f.read_text())
        pairs[(d["run"], d["condition"])][d["grid"]] = d["arms"].get("none", {})
    rows = [(k, v) for k, v in sorted(pairs.items()) if "true" in v and len(v) > 1]
    if rows:
        lines += ["## Perfect grid against the system's grid (arm none)", "", "| labeller, condition | grid | onset_f1 | "
                  "note_f1 | bar_f1 |", "|---|---|---|---|---|"]
        for (run, cond), v in rows:
            for g, r in v.items():
                lines.append(f"| {run}, {cond} | {g} | {r.get('onset_f1', 0):.3f} | {r.get('note_f1', 0):.3f} | "
                             f"{r.get('bar_f1', 0):.3f} |")
        lines.append("")
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", default="study", choices=["study", "report"])
    ap.add_argument("--run", default="nl_gq_tpgs")
    ap.add_argument("--conditions", default="val,val_real")
    ap.add_argument("--grid", default="true", help="true, or meter:<run>[@<grids suffix>]")
    ap.add_argument("--arms", default="", help="comma-separated subset of the arms (default all)")
    ap.add_argument("--limit-perfs", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--runs-dir", default="outputs/runs")
    args = ap.parse_args(argv)
    study(args) if args.mode == "study" else report(args)


if __name__ == "__main__":
    main()
