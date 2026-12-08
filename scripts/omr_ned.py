"""OMR-NED (the Sheet Music Benchmark's normalised edit distance over engraved symbols, musicdiff's
implementation at its default detail) of every system's MusicXML against the ASAP score: the metric of
Rubato (arXiv 2605.24291, Table 2), so our numbers sit next to theirs.

  rate:   python scripts/omr_ned.py rate --task N --of K [--systems a,b] [--manifest ...]
          pairs N, N+of, ... of the (system, performance) list -> <out>/omr_ned/<system>/<slug>.json
  report: python scripts/omr_ned.py report [--systems a,b] -> <out>/omr_ned/results.md
Needs musicdiff (its own venv: it wants a newer music21 than the Beyer & Dai env, pace/omr_ned.sh).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

DEFAULT_SYSTEMS = "beyer_dai,v2_nl_gq_tpgs_meter_v4_gq_pmhs_d95_tidy_pm_rpm_hos"
# Rubato's Table 2, ASAP-Beyer (25 recordings), OMR-NED %. Our real = Transkun on the audio (their "Tkun ->"
# rows); our clean = the performance MIDI (their "Oracle MIDI" rows).
PAPER = [("Rubato (audio, end to end)", 78.7), ("Aria -> M2ST (audio)", 86.8), ("Tkun -> M2ST (audio)", 89.3),
         ("Tkun -> PM2S (audio)", 92.7), ("Oracle MIDI -> M2ST", 87.9), ("Oracle MIDI -> PM2S", 92.6)]
INPUT = {"real": "Transkun's transcription of the MAESTRO audio", "clean": "the performance MIDI"}


def entries(args) -> list[dict]:
    """The chosen conditions' performances; clean only for those that also have a real (audio) version,
    which are the paper's ASAP-Beyer recordings (Beyer & Dai's test performances with MAESTRO audio)."""
    keep = set(args.conditions.split(","))
    es = json.loads(Path(args.manifest).read_text())
    audio = {e["slug"] for e in es if e["condition"] == "real"}
    return [e for e in es if e["condition"] in keep and e["slug"] in audio]


def tasks(args) -> list[tuple[str, dict]]:
    return [(s, e) for s in args.systems.split(",") for e in entries(args)]


def rate(args) -> None:
    """Pairs task, task + of, task + 2*of, ... of the list (one job does several: the queue caps jobs)."""
    sys.setrecursionlimit(200000)   # music21 recurses deeply on long scores
    import threading
    threading.stack_size(512 * 1024 * 1024)
    errs = []

    def go():
        for i in range(args.task, len(tasks(args)), args.of):
            try:
                rate_one(args, *tasks(args)[i])
            except Exception as e:  # noqa: BLE001  one score that musicdiff cannot handle: the others go on
                errs.append(f"{tasks(args)[i][0]} {tasks(args)[i][1]['slug']}: {type(e).__name__}: {e}")
                print("failed:", errs[-1], flush=True)
    t = threading.Thread(target=go)
    t.start()
    t.join()


def rate_one(args, system: str, e: dict) -> None:
    import musicdiff
    from musicdiff import DetailLevel
    out = Path(args.out)
    dst = out / "omr_ned" / system / f"{e['condition']}_{e['slug']}.json"
    if dst.exists():
        print(f"done already: {dst}")
        return
    pred = out / system / e["condition"] / f"{e['slug']}.musicxml"
    t = time.time()
    rec = {"system": system, "slug": e["slug"], "condition": e["condition"], "pred": str(pred)}
    if not pred.exists():
        rec["error"] = "no prediction"
    else:
        m = musicdiff._diff_omr_ned_metrics(pred, e["reference"], DetailLevel.Default)
        if m is None:
            rec["error"] = "musicdiff could not read a file"
        else:
            rec.update(gt_syms=m.gt_numsyms, pred_syms=m.pred_numsyms, edit=m.omr_edit_distance,
                       omr_ned=m.omr_ned, by_kind=m.edit_distances_dict)
    rec["seconds"] = round(time.time() - t, 1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "by_kind"}))


def boot(xs: list[float], n: int = 10000, seed: int = 0) -> float:
    """Half-width of the 95% bootstrap interval of the mean (the paper's 10k resamples)."""
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return (means[int(0.975 * n)] - means[int(0.025 * n)]) / 2


def report(args) -> None:
    out = Path(args.out) / "omr_ned"
    es = entries(args)
    systems = args.systems.split(",")
    lines = ["# OMR-NED on Beyer & Dai's test performances with audio (the paper's ASAP-Beyer), lower is better", ""]
    for cond in args.conditions.split(","):
        ces = [e for e in es if e["condition"] == cond]
        got = {s: {} for s in systems}
        for s in systems:
            for e in ces:
                p = out / s / f"{cond}_{e['slug']}.json"
                if p.exists():
                    r = json.loads(p.read_text())
                    if "omr_ned" in r:
                        got[s][e["slug"]] = 100 * r["omr_ned"]
        common = [e["slug"] for e in ces if all(e["slug"] in got[s] for s in systems)]
        lines += [f"## {cond}: input is {INPUT.get(cond, cond)}", "",
                  f"{len(common)} of {len(ces)} performances scored for every system (means over those).", "",
                  "| system | OMR-NED % | ±95% CI | scored |", "|---|---|---|---|"]
        for s in systems:
            xs = [got[s][k] for k in common]
            if xs:
                lines.append(f"| {s} | {sum(xs) / len(xs):.1f} | {boot(xs):.1f} | {len(got[s])}/{len(ces)} |")
        if len(systems) >= 2 and common:
            a, b = systems[-1], systems[0]
            d = [got[a][k] - got[b][k] for k in common]
            lines += ["", f"Paired, {a} minus {b}: {sum(d) / len(d):+.1f} ±{boot(d):.1f} "
                      f"(better on {sum(x < 0 for x in d)}/{len(d)} performances)"]
        lines.append("")
    lines += ["Rubato's Table 2 on ASAP-Beyer (25 recordings), for reference:", "",
              "| system | OMR-NED % |", "|---|---|"] + [f"| {n} | {v} |" for n, v in PAPER]
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["rate", "report", "count"])
    ap.add_argument("--task", type=int)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--systems", default=DEFAULT_SYSTEMS)
    ap.add_argument("--manifest", default="outputs/system_eval/manifest.json")
    ap.add_argument("--out", default="outputs/system_eval")
    ap.add_argument("--conditions", default="real,clean")
    args = ap.parse_args(argv)
    if args.mode == "count":
        print(len(tasks(args)))
    elif args.mode == "rate":
        rate(args)
    else:
        report(args)


if __name__ == "__main__":
    sys.exit(main())
