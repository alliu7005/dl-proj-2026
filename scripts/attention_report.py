"""The Scoreformer attention experiments (pace/attention.sh) -> outputs/attention/report.md.

    python scripts/attention_report.py            # validation: the ranking, what explains it, the decision
    python scripts/attention_report.py --test     # the frozen choice on the test sets -> outputs/attention/test.md

a0 is the control (sf_base_reg_cab_c128's recipe trained again), a1 pitch bias, a2 beat rotation, a3 alignment bias, a4 all
three. a5 and a6 are a2 and a4 with the beat positions counted through the holes between the tracked beats: in a2 and a4 one
note in a hole puts its whole window back to seconds (61% of the training windows), so a5 and a6 take their places in the
decision. Arms are ranked by the mean MUSTER error of whole validation pieces from real recordings (lower is better). A piece
without a score counts as 100 and is counted separately. Differences are over the same performances, averaged over the
seeds both arms have, with 95% bootstrap intervals over compositions.

Frozen on the way, never on a test set:
  outputs/attention/best_single_fill   the best of a1, a3 and a5, once these, a0 and a6 have seed 0 (pace/attention.sh seeds
                                       trains it again)
  outputs/attention/choice             once a0, the best single arm and a6 have three seeds: a0, unless the single arm is
                                       surely better (interval below 0), unless a6 is surely better than that
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_systems import paired  # noqa: E402

ARMS = {"a0": "control", "a1": "pitch bias", "a2": "beat rotation", "a3": "alignment bias", "a4": "all three",
        "a5": "beat rotation, holes filled", "a6": "all three, holes filled"}
SINGLE, ALL = ("a1", "a3", "a5"), "a6"    # what the decision is between, besides a0
SEEDS = (0, 1, 2)
VAL, RUNS, OUT = Path("outputs/system_eval_val"), Path("outputs/runs"), Path("outputs/attention")
PARTS = (("PitchER", "pitch"), ("MissRate", "missing"), ("ExtraRate", "extra"), ("OnsetER", "onset"), ("OffsetER", "offset"))
FAILED = 100.0
METRICS = (("note_f1", "note F1"), ("onset_f1", "onset F1"), ("duration_acc", "duration"), ("staff_acc", "staff"), ("bar_f1", "bar F1"))


def run_name(arm: str, seed: int) -> str:
    return f"att_{arm}" + (f"_s{seed}" if seed else "")


def read(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


class Scores:
    """The MUSTER results of one folder of whole pieces."""

    def __init__(self, root: Path):
        self.root = root
        self.entries = defaultdict(list)
        for e in read(root / "manifest.json", []):
            self.entries[e["condition"]].append(e)
        self.rows = {(r["system"], r["condition"], r["performance"]): r.get("muster") or {}
                     for r in read(root / "results.json", {}).get("pieces", [])}

    def system(self, arm, seed):
        return run_name(arm, seed) + "_meter_sb"

    def has(self, arm, seed, cond) -> bool:
        s = self.system(arm, seed)
        return bool(self.entries[cond]) and all((s, cond, e["performance"]) in self.rows for e in self.entries[cond])

    def errors(self, arm, seed, cond) -> dict:
        """{performance: MUSTER mean error}, FAILED without a score."""
        s = self.system(arm, seed)
        v = {e["performance"]: self.rows[(s, cond, e["performance"])].get("MeanER") for e in self.entries[cond]}
        return {p: FAILED if x is None else x for p, x in v.items()}

    def failures(self, arm, seed, cond) -> int:
        s = self.system(arm, seed)
        return sum(self.rows[(s, cond, e["performance"])].get("MeanER") is None for e in self.entries[cond])

    def part(self, arm, seed, cond, key) -> float:
        s = self.system(arm, seed)
        v = [self.rows[(s, cond, e["performance"])].get(key) for e in self.entries[cond]]
        v = [x for x in v if x is not None]
        return float(np.mean(v)) if v else float("nan")


def over_seeds(sc: Scores, arm: str, seeds, cond: str) -> dict:
    each = [sc.errors(arm, s, cond) for s in seeds]
    return {p: float(np.mean([e[p] for e in each])) for p in each[0]}


def difference(sc: Scores, new: str, old: str, cond: str):
    """paired() over the seeds both have, and those seeds; None without one."""
    seeds = [s for s in SEEDS if sc.has(new, s, cond) and sc.has(old, s, cond)]
    return (paired(over_seeds(sc, new, seeds, cond), over_seeds(sc, old, seeds, cond)), seeds) if seeds else None


def decide(sc: Scores, best: str) -> tuple[str, list[str]] | None:
    """The simplest arm nothing is surely better than, once three seeds are there; and why."""
    if not all(sc.has(a, s, "real") for a in ("a0", best, ALL) for s in SEEDS):
        return None
    choice, why = "a0", []
    for new in (best, ALL):
        r, _ = difference(sc, new, choice, "real")
        sure = r["hi"] < 0
        why.append(f"{new} against {choice}: {r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}], {'surely better' if sure else 'not surely better'}")
        choice = new if sure else choice
    return choice, why


def meters(path) -> list | None:
    """The time signatures a MusicXML score's first part writes, repeats of the same one left out."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    first = text.split("<part ", 2)[1] if "<part " in text else text
    out = []
    for ts in re.findall(r"<beats>\s*([\d+]+)\s*</beats>\s*<beat-type>\s*(\d+)", first):
        if not out or out[-1] != ts:
            out.append(ts)
    return out


def decoding(sc: Scores, arm: str, seed: int, cond: str) -> dict:
    """Per 100 windows: fallbacks to decoding without the context, and time signatures corrected, both before the score is
    written. Time signature changes written in pieces that have one time signature. Seconds per piece."""
    rows = [p for p in read(sc.root / sc.system(arm, seed) / "summary.json", {}).get("pieces", []) if p["condition"] == cond]
    ref = {e["performance"]: e["reference"] for e in sc.entries[cond]}
    win = sum(p.get("windows") or 0 for p in rows)
    changes = []
    for p in rows:
        if p.get("musicxml") and len(meters(ref.get(p["performance"], "")) or []) == 1:
            got = meters(p["musicxml"])
            if got is not None:
                changes.append(max(0, len(got) - 1))
    per = lambda k: 100 * sum(p.get(k) or 0 for p in rows) / win if win else float("nan")  # noqa: E731
    return {"fallbacks": per("guard_fallbacks"), "fixes": per("meter_fixes"), "changes": float(np.mean(changes)) if changes else float("nan"),
            "seconds": float(np.mean([p["seconds"] for p in rows])) if rows else float("nan")}


def window_groups(split: Path) -> dict | None:
    """{title: [(group, {(performance, window)})]}: thirds of the windows by chord density and by the tracked tempo."""
    from src.beats import beats_path, load_beats
    from src.preprocessing.store import SegmentStore
    if not (split / "index.npy").exists():
        return None
    store = SegmentStore(split)
    beats = load_beats(beats_path(split, "tracked")) if beats_path(split, "tracked").exists() else {}
    dens, tempo = {}, {}
    for i, m in enumerate(store.meta):
        key = (m["performance"], m["win"])
        on = np.sort(store.get(i)[0][:, 1])
        dens[key] = float(np.mean(np.diff(on) <= 0.03)) if len(on) > 1 else 0.0
        t, _ = beats.get(m["performance"], (np.zeros(0), None))
        t = t[(t >= m["perf_t0"]) & (t <= m["perf_t0"] + m["window_sec"])]
        if len(t) > 2:
            tempo[key] = 60 / float(np.median(np.diff(t)))
    out = {}
    for title, v, unit in (("chords (share of notes within 30 ms of the one before)", dens, "{:.2f}"), ("tracked tempo (beats per minute)", tempo, "{:.0f}")):
        if len(v) < 3:
            continue
        a, b = np.quantile(list(v.values()), (1 / 3, 2 / 3))
        f = unit.format
        out[title] = [(f"below {f(a)}", {k for k, x in v.items() if x < a}), (f"{f(a)} to {f(b)}", {k for k, x in v.items() if a <= x < b}),
                      (f"{f(b)} and above", {k for k, x in v.items() if x >= b})]
    return out


def breakdown(arm: str, split: Path, groups: dict, mode: str = "meter") -> dict:
    """{(title, group): window metrics} of seed 0's predictions."""
    from src.eval.metrics import Accumulator
    from src.preprocessing.store import SegmentStore
    from src.preprocessing.vocab import Vocab
    f = RUNS / run_name(arm, 0) / "pred_pieces_best_val_real.jsonl"
    if not f.exists():
        return {}
    store, vocab = SegmentStore(split), Vocab.load(str(split.parent / "vocab.json"))
    index = {(m["performance"], m["win"]): i for i, m in enumerate(store.meta)}
    acc = {(t, g): Accumulator() for t, gs in groups.items() for g, _ in gs}
    for line in open(f):
        r = json.loads(line)
        if r["mode"] != mode:
            continue
        key = (r["performance"], r["win"])
        gt = vocab.decode(store.get(index[key])[2].tolist())
        for t, gs in groups.items():
            for g, keys in gs:
                if key in keys:
                    acc[(t, g)].add(gt, r["pred"])
    return {k: a.result() for k, a in acc.items()}


def alignment(arm: str, split: Path, n: int = 24) -> list[str]:
    """What the alignment bias learned: its strength per layer, and how its centre moves as the score is written."""
    import torch
    import torch.nn.functional as F

    from src.beats import beats_path
    from src.dataset import ScoreSegmentDataset, collate
    from src.scoreformer import load_model
    ck = RUNS / run_name(arm, 0) / "best.pt"
    if not ck.exists() or not (split / "index.npy").exists():
        return []
    m = load_model(ck, "cpu")
    if not m.cfg.alignment_bias:
        return []
    src = "tracked" if beats_path(split, "tracked").exists() else "none"
    ds = ScoreSegmentDataset(str(split), str(split.parent / "vocab.json"), context_before=m.cfg.context_before, context_after=m.cfg.context_after,
                             **({"beats": src, "beat_positions": m.cfg.beat_rope, "beat_fill": m.cfg.beat_fill} if m.cfg.beat_features else {}))
    b = collate([ds[int(i)] for i in np.unique(np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int))])
    seen = []
    hooks = [layer.align.center.register_forward_hook(lambda _m, _i, o: seen.append(torch.sigmoid(o[..., 0]).detach())) for layer in m.dec]
    with torch.no_grad():
        m(b["notes"], b["note_mask"], b["target"][:, :-1])
    for h in hooks:
        h.remove()
    out = ["| decoder layer | strength g, per local head | centre at the start / middle / end of the target | correlation of the centre with the token's place |", "|---|---|---|---|"]
    lm = b["loss_mask"][:, 1:]
    for k, (layer, c) in enumerate(zip(m.dec, seen)):
        ends, cors = [], []
        for row, keep in zip(c, lm):
            v = row[keep].numpy()
            if len(v) >= 10:
                d = max(1, len(v) // 10)
                ends.append([v[:d].mean(), v[len(v) // 2 - d // 2: len(v) // 2 + d // 2 + 1].mean(), v[-d:].mean()])
                cors.append(np.corrcoef(v, np.arange(len(v)))[0, 1] if v.std() > 1e-6 else 0.0)
        g = F.softplus(layer.align.raw_g).tolist()
        where = " / ".join(f"{x:.2f}" for x in np.mean(ends, 0)) if ends else "-"
        out.append(f"| {k + 1} | {', '.join(f'{x:.3f}' for x in g)} | {where} | {np.mean(cors) if cors else float('nan'):.2f} |")
    return out + ["", "g started at 0.010. Strengths still near it, or a centre that does not move, mean the model ignores the bias."]


def num(x, spec="{:.2f}") -> str:
    return "-" if x is None or x != x else spec.format(x)


def diff_cell(d) -> str:
    if d is None:
        return "-"
    r, seeds = d
    return f"{r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ("" if len(seeds) == len(SEEDS) else f" ({len(seeds)} seed{'s' if len(seeds) > 1 else ''})")


def validation(data: Path) -> list[str]:
    sc = Scores(VAL)
    have = {a: [s for s in SEEDS if sc.has(a, s, "real")] for a in ARMS}
    L = ["# Scoreformer attention experiments: validation", "", __doc__.split("\n\n", 2)[2].split("\n\nFrozen")[0].strip(), ""]
    L += ["## Ranking: whole pieces from real recordings, MUSTER mean error (lower is better)", "",
          "| arm | | seeds | real | seed by seed | against a0 | failed | clean MIDI | clean against a0 |", "|---|---|---|---|---|---|---|---|---|"]
    mean = {}
    for a, what in ARMS.items():
        if not have[a]:
            L.append(f"| {a} | {what} | 0 | no result yet | | | | | |")
            continue
        each = [float(np.mean(list(sc.errors(a, s, "real").values()))) for s in have[a]]
        mean[a] = float(np.mean(each))
        clean = [s for s in SEEDS if sc.has(a, s, "clean")]
        c = np.mean([np.mean(list(sc.errors(a, s, "clean").values())) for s in clean]) if clean else float("nan")
        vs = lambda cond: "-" if a == "a0" else diff_cell(difference(sc, a, "a0", cond))  # noqa: E731
        failed = sum(sc.failures(a, s, "real") for s in have[a]), sum(sc.failures(a, s, "clean") for s in clean)
        L.append(f"| {a} | {what} | {len(have[a])} | **{mean[a]:.2f}** | {', '.join(f'{x:.2f}' for x in each)} | {vs('real')} | "
                 f"{failed[0]} real, {failed[1]} clean | {num(c)} | {vs('clean')} |")
    n = len(sc.entries["real"])
    L += ["", f"{n} real and {len(sc.entries['clean'])} clean performances. " + "Arms with one seed are provisional: one run differs from the next by more than its interval says."]

    L += ["", "## Where the errors are (real recordings, pieces with a score, mean over the seeds)", "",
          "| arm | " + " | ".join(t for _, t in PARTS) + " | fallbacks per 100 windows | meter fixes per 100 windows | meter changes written per constant-meter piece | seconds per piece |",
          "|---|" + "---|" * (len(PARTS) + 4)]
    for a in mean:
        dec = [decoding(sc, a, s, "real") for s in have[a]]
        L.append(f"| {a} | " + " | ".join(num(np.mean([sc.part(a, s, 'real', k) for s in have[a]])) for k, _ in PARTS) + " | "
                 + " | ".join(num(np.mean([d[k] for d in dec]), f) for k, f in (("fallbacks", "{:.1f}"), ("fixes", "{:.1f}"), ("changes", "{:.2f}"), ("seconds", "{:.1f}"))) + " |")

    L += ["", "## Training", "", "| run | phase | steps | best validation loss (step) | notes per second | peak memory, GB | GPU | windows read by seconds alone |", "|---|---|---|---|---|---|---|---|"]
    for a in ARMS:
        for s in SEEDS:
            st = read(RUNS / run_name(a, s) / "status.json", None)
            if st:
                L.append(f"| {run_name(a, s)} | {st['phase']} | {st['step']} | {num(st.get('best'), '{:.4f}')} ({st.get('best_step')}) | {st.get('notes_per_s', '-')} | "
                         f"{st.get('peak_gb', '-')} | {st.get('gpu', '-')} | {num(st.get('windows_without_beat_positions'), '{:.1%}')} |")
    L += ["", "Speeds compare only between runs on the same GPU."]

    L += ["", "## Windows of the real recordings, seed 0 (oracle: with the true bars before each window)", "",
          "| arm | decoding | " + " | ".join(t for _, t in METRICS) + " | time signature |", "|---|---|" + "---|" * (len(METRICS) + 1)]
    for a in ARMS:
        ev = read(RUNS / run_name(a, 0) / "eval_pieces_best.json", {}).get("val_real", {})
        for mode in ("oracle", "chained", "meter"):
            if mode in ev:
                L.append(f"| {a} | {mode} | " + " | ".join(num(ev[mode].get(k), "{:.3f}") for k, _ in METRICS) + f" | {num(ev[mode].get('ts_acc'), '{:.3f}')} |")
    split = data / "val_transcribed"
    groups = window_groups(split)
    if groups:
        res = {a: breakdown(a, split, groups) for a in ARMS}
        for t, gs in groups.items():
            L += ["", f"### By {t}, meter decoding", "", "| windows | arm | " + " | ".join(x for _, x in METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
            for g, keys in gs:
                L += [f"| {g} ({len(keys)}) | {a} | " + " | ".join(num(res[a][(t, g)].get(k), "{:.3f}") for k, _ in METRICS) + " |" for a in ARMS if res[a]]
    for a in ("a3", "a4", "a6"):
        t = alignment(a, split)
        if t:
            L += ["", f"## What the alignment bias of {a} learned", ""] + t

    OUT.mkdir(parents=True, exist_ok=True)
    L += ["", "## Decision", ""]
    f = OUT / "best_single_fill"
    if not f.exists() and all(0 in have[a] for a in ("a0", *SINGLE, ALL)):
        first = {a: float(np.mean(list(sc.errors(a, 0, "real").values()))) for a in SINGLE}
        f.write_text(min(first, key=first.get) + "\n")
    if not f.exists():
        return L + ["Nothing yet: seed 0 of a0, a1, a3, a5 and a6 is needed (`bash pace/attention.sh`, `bash pace/attention.sh fill`)."]
    best = f.read_text().strip()
    L.append(f"Best single arm on seed 0: **{best}** ({ARMS[best]}), frozen. {ALL} against it: {diff_cell(difference(sc, ALL, best, 'real'))}.")
    got = decide(sc, best)
    if got is None:
        return L + ["", "**Provisional.** The choice waits for three seeds of a0, " + best + f" and {ALL}: `bash pace/attention.sh seeds`"]
    if not (OUT / "choice").exists():
        (OUT / "choice").write_text(got[0] + "\n")
    L += [""] + [f"- {w}" for w in got[1]] + ["", f"Choice: **{(OUT / 'choice').read_text().strip()}** (the simplest arm nothing is surely better than), frozen. Next: `bash pace/attention.sh test`"]
    return L


def test() -> list[str]:
    choice = (OUT / "choice").read_text().strip()
    L = ["# Scoreformer attention experiments: the test sets", "", f"The choice frozen on validation, {choice} ({ARMS[choice]}), against the control. "
         "MUSTER mean error, lower is better, mean over the seeds; a piece without a score counts as 100.", "",
         "| input | performances | seeds | a0 | " + choice + " | difference | failed (a0, " + choice + ") |", "|---|---|---|---|---|---|---|"]
    for root, conds in ((Path("outputs/system_eval"), ("real", "clean")), (Path("outputs/system_eval_gangqinpu"), ("gangqinpu_real", "gangqinpu"))):
        sc = Scores(root)
        for c in conds:
            seeds = [s for s in SEEDS if sc.has("a0", s, c) and sc.has(choice, s, c)]
            if not seeds:
                L.append(f"| {c} | {len(sc.entries[c])} | 0 | no result | | | |")
                continue
            a, b = (np.mean(list(over_seeds(sc, x, seeds, c).values())) for x in ("a0", choice))
            d = "-" if choice == "a0" else diff_cell(difference(sc, choice, "a0", c))
            L.append(f"| {c} | {len(sc.entries[c])} | {len(seeds)} | {a:.2f} | {b:.2f} | {d} | {sum(sc.failures('a0', s, c) for s in seeds)}, {sum(sc.failures(choice, s, c) for s in seeds)} |")
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--data", default="data/processed")
    args = ap.parse_args(argv)
    L = test() if args.test else validation(Path(args.data))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("test.md" if args.test else "report.md")).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
