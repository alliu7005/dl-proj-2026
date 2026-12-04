"""Train NoteBeats (src/note_beats.py), a beat tracker on notes with a long view of the piece, on PM2S's training data.

    python scripts/train_note_beats.py --name nb_base                        # -> outputs/runs/nb_base/best.pt
    python scripts/train_note_beats.py --name nb_pop --pop                   # + pop rhythms made from the same data
    python scripts/train_note_beats.py --name nb_syn --pop --synthetic 0.25  # + performances rendered from PDMX scores
    PM2S_WEIGHTS=outputs/runs/nb_base/best.pt PM2S_TAG=nbbase python scripts/system_scores.py ...

Data, held-out pieces, targets, augmentation and the validation score ("select", the mean of beat F and downbeat F over
the sources) are scripts/train_pm2s.py's, so ``nb_base`` against ``pm2s_hos`` (0.7434) is the architecture alone.
Training samples are random stretches of --min-length to --length notes.

--pop, each on a share of the samples:
  swing         the second half of every beat (or of every half beat) played late, up to a triplet feel
  anticipation  chords of some beats moved half a beat or a quarter of a beat early, with the beats left where they are:
                the syncopation of pop, and beats without a note
  and Gangqinpu's pop recordings drawn twice as often as its others.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train import lower_priority, pick_device  # noqa: E402
from scripts.train_pm2s import (SOURCES, VAL, augment, example, load, make_schedule, model_input, near,  # noqa: E402
                                validate, write_status)
from src.note_beats import CONFIG, DECODER, IBI_BINS, NoteBeats, checkpoint, ibi_class  # noqa: E402
from src.pm2s_beats import PM2SBeats  # noqa: E402


def is_pop(genre) -> bool:
    return "pop" in str(genre or "").lower()


def examples(data: Path, name: str) -> list:
    out = []
    for p in load(data, name):
        e = example(p)
        if e is not None:
            out.append({**e, "pop": is_pop(p.get("genre")), "piece": p.get("piece") or e["key"]})
    return out


def phase(x: np.ndarray, t: np.ndarray):
    """The beat each time is in and how far through it (0-1); times outside the beats: beat -1."""
    i = np.searchsorted(t, x, side="right") - 1
    ok = (i >= 0) & (i < len(t) - 1)
    j = np.clip(i, 0, len(t) - 2)
    return np.where(ok, j, -1), np.where(ok, (x - t[j]) / (t[j + 1] - t[j]), 0.0)


def swing(ex: dict, rng: np.random.Generator) -> dict:
    t, notes = ex["t"], ex["notes"].astype(np.float64).copy()
    half = rng.random() < 0.5                             # swung sixteenths, else swung eighths
    mid = rng.uniform(0.53, 0.68)
    for col in (1, 2):
        i, f = phase(notes[:, col], t)
        u = f * 2 if half else f
        base, r = np.floor(u), u - np.floor(u)
        r = np.where(r < 0.5, r * 2 * mid, mid + (r - 0.5) * 2 * (1 - mid))
        new = (base + r) / (2 if half else 1)
        j = np.maximum(i, 0)
        notes[:, col] = np.where(i >= 0, t[j] + new * (t[j + 1] - t[j]), notes[:, col])
    return tidy(ex, notes)


def anticipate(ex: dict, rng: np.random.Generator) -> dict:
    """Notes on some beats played early; in some pieces the right hand's only (the bass stays on the beat)."""
    t, notes = ex["t"], ex["notes"].astype(np.float64).copy()
    j = nearest(notes[:, 1], t)
    on = (np.abs(notes[:, 1] - t[j]) <= 0.05) & (j > 0)
    beats = rng.random(len(t)) < rng.uniform(0.1, 0.5)
    if rng.random() < 0.5:                                # the same beat of every bar, as a riff does
        k = int(rng.integers(2, 5))
        beats = np.arange(len(t)) % k == int(rng.integers(k))
    move = on & beats[j]
    if rng.random() < 0.6:
        move &= notes[:, 0] >= np.median(notes[:, 0])
    early = rng.choice([0.5, 0.25], p=[0.75, 0.25]) * (t[j] - t[np.maximum(j - 1, 0)])
    notes[move, 1] -= early[move]
    return tidy(ex, notes)


def nearest(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    j = np.clip(np.searchsorted(t, x), 1, len(t) - 1)
    return np.where(x - t[j - 1] < t[j] - x, j - 1, j)


def tidy(ex: dict, notes: np.ndarray) -> dict:
    notes[:, 2] = np.maximum(notes[:, 2], notes[:, 1] + 0.02)
    return {**ex, "notes": notes[np.argsort(notes[:, 1], kind="stable")].astype(np.float32)}


def targets(onsets: np.ndarray, beats: np.ndarray, downbeats: np.ndarray):
    """PM2S's beat and downbeat targets; the beat length around each note as a fractional class (-1: none)."""
    i, _ = phase(onsets, beats)
    yt = np.full(len(onsets), -1.0, np.float32)
    if len(beats) >= 2:
        c = ibi_class(np.diff(beats))[np.maximum(i, 0)]
        ok = (i >= 0) & (c >= 0) & (c <= IBI_BINS - 1)
        yt[ok] = c[ok]
    return near(onsets, beats), near(onsets, downbeats), yt


class Samples(torch.utils.data.IterableDataset):
    """Endless training samples: a source by its share, one of its performances, augmented, a stretch of it."""

    def __init__(self, pool, probs, weights, args, start):
        self.pool, self.probs, self.weights, self.args, self.start = pool, probs, weights, args, start

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.args.seed, self.start, info.id if info else 0])
        names = list(self.pool)
        while True:
            yield self.sample(names[rng.choice(len(names), p=self.probs)], rng)

    def sample(self, source, rng):
        a, exs = self.args, self.pool[source]
        ex = exs[int(np.searchsorted(self.weights[source], rng.random(), side="right"))]
        if a.pop:
            if rng.random() < 0.35:
                ex = anticipate(ex, rng)
            if rng.random() < 0.25:
                ex = swing(ex, rng)
        ex = augment(ex, rng)
        notes = ex["notes"]
        n = int(rng.integers(min(a.min_length, a.length), a.length + 1))
        s = int(rng.integers(0, len(notes) - n + 1)) if len(notes) > n else 0
        seg = notes[s:s + n]
        return (model_input(seg), *targets(seg[:, 1].astype(np.float64), ex["t"], ex["down"]))


def collate(items):
    """-> x [B, N, 4], beat, downbeat, beat length class targets [B, N], mask [B, N]."""
    n = max(len(i[0]) for i in items)
    n = min((n + 127) // 128 * 128, max(n, 2048))
    x = torch.zeros(len(items), n, 4)
    yb, yd, m = (torch.zeros(len(items), n) for _ in range(3))
    yt = torch.full((len(items), n), -1.0)
    for k, (a, b, d, t) in enumerate(items):
        x[k, :len(a)] = torch.from_numpy(a)
        x[k, len(a):, 1] = float(a[-1, 1])
        for y, v in ((yb, b), (yd, d), (yt, t)):
            y[k, :len(a)] = torch.from_numpy(v)
        m[k, :len(a)] = 1
    return x, yb, yd, yt, m


def loss_of(model, x, yb, yd, yt, m):
    b, d, t = model(x, m)
    n = m.sum().clamp(min=1.0)
    lb = (F.binary_cross_entropy_with_logits(b, yb, reduction="none") * m).sum() / n
    ld = (F.binary_cross_entropy_with_logits(d, yd, reduction="none") * m).sum() / n
    ok = yt >= 0
    if ok.any():                                          # a narrow bump of classes around the true length
        soft = torch.exp(-0.5 * (torch.arange(IBI_BINS, device=x.device) - yt[ok][:, None]) ** 2)
        lt = -(soft / soft.sum(-1, keepdim=True) * torch.log_softmax(t[ok], -1)).sum(-1).mean()
    else:
        lt = t.sum() * 0.0
    return lb + ld + 0.5 * lt, {"beat": lb.item(), "downbeat": ld.item(), "tempo": lt.item()}


def in_memory(model, device) -> PM2SBeats:
    tracker = PM2SBeats(model=model, device=str(device))
    tracker.decoder = dict(DECODER)
    return tracker


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--pop", action="store_true", help="swing, anticipation, pop recordings drawn more often")
    ap.add_argument("--synthetic", type=float, default=0.0, help="share of the samples from train_synthetic.pkl")
    ap.add_argument("--synthetic-data", default="", help="the folder whose meter/train_synthetic.pkl is used (default: --data)")
    ap.add_argument("--gangqinpu-share", type=float, default=0.5, help="of the samples that are not synthetic")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--min-lr-frac", type=float, default=0.02)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--length", type=int, default=2048)
    ap.add_argument("--min-length", type=int, default=256)
    ap.add_argument("--dim", type=int, default=CONFIG["dim"])
    ap.add_argument("--layers", type=int, default=CONFIG["layers"])
    ap.add_argument("--dropout", type=float, default=CONFIG["dropout"])
    ap.add_argument("--val-n", type=int, default=150, help="validation performances per source (train_pm2s.py's draw)")
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--max-hours", type=float, default=0.0, help="stop cleanly (last.pt) after this long; --resume goes on")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--normal-priority", action="store_true")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--runs-dir", default="outputs/runs")
    args = ap.parse_args(argv)
    args.schedule, args.lr_step = "cosine", 0
    if not args.normal_priority:
        lower_priority()
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    data, run = Path(args.data), Path(args.runs_dir) / args.name
    run.mkdir(parents=True, exist_ok=True)

    pool = {s: e for s, f in SOURCES.items() if (e := examples(data, f))}
    if not pool:
        raise SystemExit(f"no training performances in {data / 'meter'} (scripts/build_meter_data.py)")
    share = {s: float(len(e)) for s, e in pool.items()}
    if "gangqinpu" in pool and len(pool) > 1:
        rest = sum(v for s, v in share.items() if s != "gangqinpu")
        share = {s: args.gangqinpu_share if s == "gangqinpu" else v / rest * (1 - args.gangqinpu_share)
                 for s, v in share.items()}
    total = sum(share.values())
    share = {s: v / total * (1 - args.synthetic) for s, v in share.items()}
    if args.synthetic:
        pool["synthetic"] = examples(Path(args.synthetic_data or data), "train_synthetic")
        if not pool["synthetic"]:
            raise SystemExit("--synthetic: no train_synthetic.pkl (scripts/build_synthetic_meter.py)")
        share["synthetic"] = args.synthetic
    weights = {}
    for s, exs in pool.items():
        w = np.cumsum([2.0 if args.pop and e["pop"] else 1.0 for e in exs])
        weights[s] = w / w[-1]
        weights[s][-1] = 1.0
    groups = {}
    for s in VAL:
        exs = examples(data, VAL[s])
        if len(exs) > args.val_n:
            exs = [exs[i] for i in sorted(np.random.default_rng(0).choice(len(exs), args.val_n, replace=False))]
        if exs:
            groups[s] = exs
    if not groups:
        raise SystemExit(f"no validation performances in {data / 'meter'}")

    model = NoteBeats(args.dim, args.layers, CONFIG["heads"], args.dropout).to(device)
    decay = [p for p in model.parameters() if p.ndim > 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01},
                             {"params": [p for p in model.parameters() if p.ndim <= 1], "weight_decay": 0.0}], lr=args.lr)
    sched = make_schedule(opt, args)
    step, best, best_step = 0, -1.0, 0
    if args.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, best, best_step = ck["step"], ck["best"], ck["best_step"]
        print(f"resumed at step {step} (best {best:.4f} at {best_step})", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    n_pop = sum(e["pop"] for e in pool.get("gangqinpu", []))
    json.dump({"args": vars(args), "arch": "note_beats", "params": n_params, "model": model.config,
               "data": {"train_by_source": {s: len(e) for s, e in pool.items()}, "gangqinpu_pop": n_pop,
                        "sample_share": share, "val_by_source": {k: len(v) for k, v in groups.items()}}},
              open(run / "config.json", "w"), indent=1)
    print(f"NoteBeats: {n_params / 1e6:.2f}M parameters on {device} | training: "
          + ", ".join(f"{s} {len(pool[s])} ({p:.0%})" for s, p in share.items()) + f" | Gangqinpu pop: {n_pop}"
          + " | validation: " + ", ".join(f"{k} {len(v)}" for k, v in groups.items()), flush=True)

    samples = Samples(pool, np.array([share[s] for s in pool]), weights, args, step)
    batches = iter(torch.utils.data.DataLoader(samples, batch_size=args.batch_size, collate_fn=collate,
                                               num_workers=args.workers, pin_memory=device.type == "cuda"))
    log_path = run / "log.csv"
    new_log = not (args.resume and log_path.exists())
    log, writer = open(log_path, "w" if new_log else "a", newline=""), None
    t0, acc, n_acc = time.time(), dict.fromkeys(("beat", "downbeat", "tempo", "grad_norm"), 0.0), 0
    write_status(run, phase="training", step=step, total_steps=args.steps, best=best, best_step=best_step)
    model.train()
    stopped = False
    while step < args.steps:
        b = [a.to(device, non_blocking=device.type == "cuda") for a in next(batches)]
        with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
            loss, parts = loss_of(model, *b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        parts["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if not np.isfinite(parts["grad_norm"]):
            raise SystemExit(f"step {step}: gradient not finite (losses {parts}); best.pt and last.pt are kept")
        opt.step()
        sched.step()
        step += 1
        acc = {k: v + parts[k] for k, v in acc.items()}
        n_acc += 1
        if step % args.eval_every and step != args.steps:
            continue
        val = validate(in_memory(model, device), groups, device)
        row = {"step": step, "lr": opt.param_groups[0]["lr"], "minutes": round((time.time() - t0) / 60, 1),
               **{(k if k == "grad_norm" else f"loss_{k}"): v / n_acc for k, v in acc.items()}, **val}
        acc, n_acc = dict.fromkeys(acc, 0.0), 0
        if writer is None:
            writer = csv.DictWriter(log, fieldnames=list(row))
            if new_log:
                writer.writeheader()
        writer.writerow(row)
        log.flush()
        print("  step " + " | ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        if val["select"] > best:
            best, best_step = val["select"], step
            torch.save(checkpoint(model), run / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                    "best": best, "best_step": best_step}, run / "last.pt")
        write_status(run, phase="training", step=step, total_steps=args.steps, best=best, best_step=best_step)
        if args.max_hours and time.time() - t0 > args.max_hours * 3600 and step < args.steps:
            stopped = True
            break
    log.close()
    write_status(run, phase="stopped" if stopped else "done", step=step, total_steps=args.steps, best=best, best_step=best_step)
    print(f"{'stopped (--resume goes on)' if stopped else 'done'}: {step} steps; best validation score {best:.4f} at step "
          f"{best_step} -> {run / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
