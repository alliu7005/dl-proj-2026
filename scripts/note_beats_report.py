"""The NoteBeats runs of pace/note_beats.sh against our PM2S (pm2s_hos).

    python scripts/note_beats_report.py beats --runs nb_base nb_pop ... --workers 8   # after training (GPU)
    python scripts/note_beats_report.py pieces                                        # after the whole pieces are scored

beats:  each finished run's decoder settings (PM2S's post-processing, or the search with other costs) are chosen on the
        validation splits and written into its best.pt. The run with the best validation score is the pick
        (outputs/note_beats/pick). Then every run and PM2S on the test splits -> beats.md.
pieces: report.md = beats.md + whole pieces written with the pick's beats against PM2S's, MUSTER (lower is better).

Differences are over the same performances, with 95% bootstrap intervals over pieces. Nothing is chosen on a test split.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_systems import load, paired  # noqa: E402
from scripts.train_note_beats import examples  # noqa: E402
from scripts.train_pm2s import VAL, model_input  # noqa: E402
from src.beats import compare  # noqa: E402
from src.note_beats import ARCH, DECODER, decode, outputs  # noqa: E402
from src.pm2s_beats import PM2SBeats  # noqa: E402

TEST = {"asap": "test", "real": "test_transcribed", "periscope": "test_periscope", "gangqinpu": "test_gangqinpu"}
TITLE = {"asap": "classical, clean MIDI (ASAP)", "real": "classical, recordings (ASAP)",
         "periscope": "classical, recordings (PERiScoPe)", "gangqinpu": "web recordings (Gangqinpu)",
         "pop": "pop recordings only (Gangqinpu)"}
BASELINE = "pm2s_hos"


def grid():
    """Rounds of decoder settings: each starts from the best so far."""
    yield lambda best: [{**DECODER, "kind": "pm2s"}] + [{**DECODER, "tempo": t, "smooth": s} for t in (0.03, 0.1, 0.3) for s in (0.2, 0.5, 1.0)]
    yield lambda best: [] if best["kind"] == "pm2s" else [{**best, "fill": f} for f in (0.0, 0.5, 1.0, 2.0, 3.0)]
    yield lambda best: [] if best["kind"] == "pm2s" else [{**best, "meter": m} for m in (1.0, 2.0, 4.0, 8.0)]


def track(job):
    """One performance's outputs and decoder settings -> its scores."""
    out, onsets, t, down, cfg = job
    if cfg["kind"] == "pm2s":
        b, d = out[0], out[1]
        if len(out) == 3:
            b, d = 1 / (1 + np.exp(-b)), 1 / (1 + np.exp(-d))
        bt, bd = PM2SBeats.pm2s_beats(b, d, onsets)
    else:
        bt, bd = decode(*out, onsets, cfg)
    c = compare(t, down, bt, bd)
    return c["beat_f"], c["downbeat_f"], float(c["octave"] in ("half", "double")), float(c["octave"] == "offbeat")


def forward(path, groups, device):
    """{source: [outputs per performance]} of a checkpoint."""
    tracker = PM2SBeats(path, device=device)
    res = {}
    for g, exs in groups.items():
        res[g] = []
        for e in exs:
            if tracker.decoder is not None:
                o = outputs(tracker.model, model_input(e["notes"]), device)
                res[g].append(tuple(x.astype(np.float32) for x in o))
            else:
                res[g].append(tracker.probabilities(e["notes"])[:2])
    return res


def rate(outs, groups, cfg, pool):
    """{source: [(beat F, downbeat F, at half or double tempo, between the beats) per performance]}"""
    jobs = [(o, e["notes"][:, 1].astype(np.float64), e["t"], e["down_flags"], cfg)
            for g in groups for o, e in zip(outs[g], groups[g])]
    rows = iter(pool.map(track, jobs, chunksize=4) if pool else map(track, jobs))
    return {g: [next(rows) for _ in exs] for g, exs in groups.items()}


def select(scores) -> float:
    """scripts/train_pm2s.py's validation score."""
    return float(np.mean([np.mean([(r[0] + r[1]) / 2 for r in rows]) for rows in scores.values()]))


def difference(new, old, exs, col, n_boot=2000):
    """Mean difference and its interval over pieces."""
    by = {}
    for a, b, e in zip(new, old, exs):
        by.setdefault(e["piece"], []).append(a[col] - b[col])
    s, n = np.array([sum(v) for v in by.values()]), np.array([len(v) for v in by.values()])
    i = np.random.default_rng(0).integers(0, len(s), (n_boot, len(s)))
    boot = s[i].sum(1) / n[i].sum(1)
    return s.sum() / n.sum(), *np.quantile(boot, (0.025, 0.975))


def beats(args):
    data, runs, out = Path(args.data), Path(args.runs_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    val = {}
    for g, f in VAL.items():
        exs = examples(data, f)
        if len(exs) > args.val_n:                         # the trainers' draw
            exs = [exs[i] for i in sorted(np.random.default_rng(0).choice(len(exs), args.val_n, replace=False))]
        if exs:
            val[g] = exs
    test = {g: exs for g, f in TEST.items() if (exs := examples(data, f))}
    pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    done, missing = [], []
    for r in args.runs:
        st = runs / r / "status.json"
        ok = (runs / r / "best.pt").exists() and st.exists() and json.loads(st.read_text())["phase"] == "done"
        (done if ok else missing).append(r)
    if not done:
        raise SystemExit("no finished run")
    L = ["# NoteBeats against our PM2S", "", "Validation score: mean of beat F and downbeat F over the four sources, as in training.", "",
         "| run | validation score | decoder chosen | with PM2S's post-processing |", "|---|---|---|---|"]
    base = rate(forward(runs / BASELINE / "best.pt", val, device), val, {"kind": "pm2s"}, pool)
    L.append(f"| {BASELINE} | {select(base):.4f} | PM2S's | {select(base):.4f} |")
    score = {}
    for r in done:
        path = runs / r / "best.pt"
        outs = forward(path, val, device)
        best, top, pps = dict(DECODER), -1.0, None
        for step in grid():
            for cfg in step(best):
                v = select(rate(outs, val, cfg, pool))
                if cfg["kind"] == "pm2s":
                    pps = v
                if v > top:
                    top, best_new = v, cfg
            best = best_new
        score[r] = top
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["arch"] == ARCH
        tmp = path.with_suffix(".tmp")
        torch.save({**ck, "decoder": best}, tmp)
        tmp.replace(path)
        what = "PM2S's" if best["kind"] == "pm2s" else "search: " + ", ".join(f"{k} {v:g}" for k, v in best.items() if k != "kind")
        L.append(f"| {r} | {top:.4f} | {what} | {pps:.4f} |")
        print(L[-1], flush=True)
    pick = max(score, key=score.get)
    (out / "pick").write_text(pick + "\n")
    L += ["", f"Pick (best on validation): **{pick}**"] + ([f"Not finished, left out: {', '.join(missing)}"] if missing else []) + [""]
    names = [BASELINE, *done]
    res = {}
    for r in names:
        outs = forward(runs / r / "best.pt", test, device)
        cfg = {"kind": "pm2s"} if r == BASELINE else torch.load(runs / r / "best.pt", map_location="cpu", weights_only=True)["decoder"]
        res[r] = rate(outs, test, cfg, pool)
    rows = {g: (g, list(range(len(exs)))) for g, exs in test.items()}
    pop = [i for i, e in enumerate(test.get("gangqinpu", [])) if e["pop"]]
    if pop:
        rows["pop"] = ("gangqinpu", pop)
    L += ["## Test splits", "", "Difference: against PM2S, 95% interval over pieces. Wrong tempo: at half or double tempo or the like; off-beat: half a beat out.", ""]
    for g, (src, idx) in rows.items():
        exs = [test[src][i] for i in idx]
        L += [f"### {TITLE[g]}: {len(exs)} performances", "",
              "| run | beat F | difference | downbeat F | difference | wrong tempo | off-beat |", "|---|---|---|---|---|---|---|"]
        old = [res[BASELINE][src][i] for i in idx]
        for r in names:
            new = [res[r][src][i] for i in idx]
            m = np.mean(new, 0)
            d = ["-", "-"] if r == BASELINE else ["{:+.3f} [{:+.3f}, {:+.3f}]".format(*difference(new, old, exs, c)) for c in (0, 1)]
            L.append(f"| {r}{' (pick)' if r == pick else ''} | {m[0]:.3f} | {d[0]} | {m[1]:.3f} | {d[1]} | {m[2]:.0%} | {m[3]:.0%} |")
        L.append("")
    if pool:
        pool.shutdown()
    (out / "beats.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def pieces(args):
    out = Path(args.out)
    pick = (out / "pick").read_text().strip()
    tag = pick.replace("_", "")
    name = "v2_nl_gq_meter_v4_gq_pmhs_d95_tidy_pm_rpm_"
    L = [(out / "beats.md").read_text().rstrip(), "", "## Whole pieces: MUSTER mean error, lower is better", "",
         f"`nl_gq` and `meter_v4_gq_pmhs` with the beats of `{pick}` against `{BASELINE}`'s. The meter model was trained for PM2S's beats "
         "and not for these, so a pick that wins here could win more with a meter model of its own.", "",
         "| input | performances | PM2S | NoteBeats | difference | 95% interval |", "|---|---|---|---|---|---|"]
    for root, conds in (("outputs/system_eval", ("clean", "real")), ("outputs/system_eval_gangqinpu", ("gangqinpu", "gangqinpu_real"))):
        f, man = Path(root) / "results.json", Path(root) / "manifest.json"
        scores = load(f) if f.exists() else {}
        genre = {e["performance"]: e.get("genre") for e in json.loads(man.read_text())} if man.exists() else {}
        for c in conds:
            a, b = scores.get((name + tag, c)), scores.get((name + "hos", c))
            for label, keep in ((c, lambda p: True), (f"{c}, pop", lambda p: "pop" in str(genre.get(p)).lower())):
                if not a or not b:
                    L.append(f"| {label} | no result | | | | |")
                    break
                x, y = ({p: v for p, v in s.items() if keep(p)} for s in (a, b))
                both = set(x) & set(y)
                if not both:
                    continue
                r = paired(x, y)
                L.append(f"| {label} | {len(both)} | {np.mean([y[p] for p in both]):.2f} | {np.mean([x[p] for p in both]):.2f} | "
                         f"{r['mean']:+.2f} | [{r['lo']:+.2f}, {r['hi']:+.2f}] |")
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["beats", "pieces"])
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--val-n", type=int, default=150)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--runs-dir", default="outputs/runs")
    ap.add_argument("--out", default="outputs/note_beats")
    args = ap.parse_args(argv)
    {"beats": beats, "pieces": pieces}[args.what](args)


if __name__ == "__main__":
    main()
