"""Train the note labeller (v2, src/labeller.py) on the precomputed labels and grids.

    python scripts/build_notelabels.py                          # once per data build
    python scripts/train_labeller.py --name nl_base             # 8-layer encoder, ~26M parameters
    python scripts/train_labeller.py --name nl_base --resume    # continue from last.pt

Data: the clean training windows with synthetic transcription noise, mixed in their natural
proportion with the real Transkun transcriptions (train_transcribed) when that split exists, with
transposition / tempo / velocity augmentation; 64 / 32 context notes around each window (as the
best seq2seq model). Every note's input includes where the TRUE grid (the score's beats timed
through the note alignment) puts it: Phase 1 measures the labeller given the right grid, like
the beat-snap baselines given the annotated beats; Phase 2 swaps in an estimated grid.

Validation (every --eval-every steps): the heads' losses and accuracies on --eval-loss-windows
windows of val (and val_transcribed), and the windows rendered back to tokens and scored with
src/eval/metrics.py on --eval-decode-windows of them (onset F1 etc., the numbers every system is
compared on). The best mean validation loss keeps best.pt; early stopping, cooldown, resume,
atomic checkpoints and status.json work as in scripts/train_model.py.

--grid-noise P: the true grid of P of the training windows gets the beat tracker's timing errors
(src/notelabels.py GridNoise, the fitted Beat This! errors of --beat-noise): the grid the real
system gives the labeller is anchored on tracked beats, ~20 ms off and with missed / spurious
ones, not on the beats as played. Validation then gets the same noise on the same windows every
time (a fixed draw), so the selection measures the labeller as it will be used.

--gangqinpu-share S: S of the training windows come from Gangqinpu's scores (train_gangqinpu,
scripts/build_gangqinpu_windows.py: pop, classical, folk, jazz piano, the recordings' aligned
Transkun notes with the noise model's extra notes added), the rest from the usual data in its usual
proportions. An epoch stays the usual data's: it is 1 / (1 - S) times as many steps, so patience
and the learning-rate schedule cover the same passes over it. Validation adds val_gangqinpu
("val_gq"), and the selection averages over it too.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train import TokenBudgetBatches, TruncatingCollate, lower_priority, pick_device, store_lengths  # noqa: E402
from scripts.train_model import learning_rate  # noqa: E402
from src.dataset import AugmentConfig, MixedTrainDataset, ScoreSegmentDataset, ShareMixDataset  # noqa: E402
from src.eval.metrics import Accumulator  # noqa: E402
from src.labeller import PRESETS, build_labeller, head_counts, labeller_loss, predict_windows, successor_loss  # noqa: E402
from src.notelabels import GridNoise, score_notes  # noqa: E402
from src.preprocessing.noise import NoiseModel  # noqa: E402
from src.preprocessing.vocab import pin_vocab  # noqa: E402

D = Path("data/processed")
SHOW = ("onset_f1", "onset_shift_f1", "duration_acc", "staff_acc", "bar_f1", "note_f1")


def has_split(d: Path, name: str) -> bool:
    return (d / name / "index.npy").exists() and len(np.load(d / name / "index.npy", mmap_mode="r")) > 0


class Validator:
    """Fixed validation windows: losses / head accuracies, and rendered-token metrics."""

    def __init__(self, data: Path, vocab_path: str, ctx: dict, n_loss: int, n_decode: int, coll, seed: int = 0,
                 grid_noise: GridNoise | None = None, extra: tuple = ()):
        """``extra``: more (name, split) validation sets after val and val_transcribed."""
        self.sets, self.coll = {}, coll
        rng = np.random.default_rng(seed)
        for name, split in (("val", "val"), ("val_real", "val_transcribed")) + tuple(extra):
            if not has_split(data, split):
                continue
            ds = ScoreSegmentDataset(str(data / split), vocab_path, notelabels=True, **ctx)
            ds.grid_noise = grid_noise  # epoch 0 always: the same draw at every validation
            idx = np.arange(len(ds))
            loss_idx = np.sort(rng.choice(idx, min(n_loss, len(idx)), replace=False))
            dec_idx = np.sort(rng.choice(idx, min(n_decode, len(idx)), replace=False))
            self.sets[name] = (ds, loss_idx, dec_idx)
        self.space = next(iter(self.sets.values()))[0].label_space
        print("validation windows:", {k: (len(v[1]), len(v[2])) for k, v in self.sets.items()}, flush=True)

    @torch.no_grad()
    def run(self, model, device, amp, batch_size) -> dict:
        model.eval()
        res, losses = {}, []
        for name, (ds, loss_idx, dec_idx) in self.sets.items():
            tot, n, counts = 0.0, 0, {}
            for lo in range(0, len(loss_idx), batch_size):
                b = self.coll([ds[int(i)] for i in loss_idx[lo:lo + batch_size]])
                b = {k: v.to(device) for k, v in b.items()}
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    out = model(b["notes"], b["note_mask"])
                loss, _ = labeller_loss({k: v.float() for k, v in out.items()}, b["labels"], b["flags"])
                tot, n = tot + float(loss) * len(b["notes"]), n + len(b["notes"])
                for k, v in head_counts(out, b["labels"]).items():
                    counts[k] = counts.get(k, 0) + v
            res[f"{name}_loss"] = tot / max(n, 1)
            losses.append(res[f"{name}_loss"])
            for h in ("keep", "delta", "pos", "sub", "dur", "staff"):
                res[f"{name}_head_{h}_acc"] = counts[f"{h}_ok"] / max(counts[f"{h}_n"], 1)
            items = [ds[int(i)] for i in dec_idx]
            gts = [ds.vocab.decode(it["target"][it["prompt_len"]:-1].tolist()) for it in items]
            preds = predict_windows(model, items, [score_notes(g)[1] for g in gts], self.coll, device, amp,
                                    self.space, batch_size)
            acc = Accumulator()
            for g, p in zip(gts, preds):
                acc.add(g, p)
            r = acc.result()
            for k in SHOW:
                res[f"{name}_{k}"] = r[k]
        res["val_loss"] = float(np.mean(losses))
        model.train()
        return res


def selection(res: dict, select: str) -> float:
    """The value best.pt minimises: the mean validation loss, or minus the mean decoded onset F1 of
    the validation sets there are (clean, real, Gangqinpu)."""
    if select == "loss":
        return float(res["val_loss"])
    f1 = [res[k] for k in ("val_onset_f1", "val_real_onset_f1", "val_gq_onset_f1") if k in res]
    return -float(np.mean(f1)) if f1 else float("inf")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--size", default="base", choices=list(PRESETS))
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--epochs", type=float, default=30)
    ap.add_argument("--patience", type=float, default=4, help="epochs without a better selection value (0 = off)")
    ap.add_argument("--select", default="loss", choices=["loss", "onset_f1"],
                    help="what keeps best.pt and stops training: the mean validation loss, or the mean onset F1 "
                         "of the decoded validation windows (clean and real; with --grid-noise, on the "
                         "tracker-timed grid, as the labeller is used). The loss keeps falling-then-rising "
                         "while onset F1 still improves: an overconfident model can place notes better")
    ap.add_argument("--cooldown", type=float, default=1)
    ap.add_argument("--batch-notes", type=int, default=16384, help="input notes per batch (context included)")
    ap.add_argument("--batch-size", type=int, default=32, help="evaluation batch size")
    ap.add_argument("--max-notes", type=int, default=1024)
    ap.add_argument("--context-before", type=int, default=64)
    ap.add_argument("--context-after", type=int, default=32)
    ap.add_argument("--successor", action="store_true",
                    help="successor attention (src/labeller.py): each note also points at the note its written length "
                         "reaches; scripts/tune_successor.py tunes how much decoding trusts it")
    ap.add_argument("--relations", action="store_true",
                    help="same-onset attention (src/structure.py): which notes are written at the same onset; decoding "
                         "uses it in the joint decoding (system option jd)")
    ap.add_argument("--completion", type=int, default=0,
                    help="> 0: each note also predicts its onset's missing chord tones, intervals -c..c semitones "
                         "(src/structure.py; system option cp<percent> adds them above that probability)")
    ap.add_argument("--audio", action="store_true",
                    help="audio fusion: per-note acoustic features from the recordings (src/audio_feats.py, "
                         "scripts/audio_features.py) as extra inputs; zeros where a note has no recording")
    ap.add_argument("--pred-grids", default="",
                    help="out-of-fold meter grids of the training performances (scripts/oof_grids.py): --pred-share of "
                         "the windows are framed by them, the labels mapped into them (src/structure.py relabel_on_grid)")
    ap.add_argument("--pred-share", type=float, default=0.5)
    ap.add_argument("--beat-level", type=int, default=0,
                    help="n attention layers over the grid's beats halfway up (src/attention_blocks.py BeatHierarchy)")
    ap.add_argument("--rope", default="time", choices=["time", "time_pitch", "time_pitch_grid"],
                    help="what attention measures distance in (src/labeller.py): seconds; and semitones (after DuET, "
                         "arXiv 2610.21467); and the note's place in the metrical grid")
    ap.add_argument("--noise", default="configs/noise_stats.json")
    ap.add_argument("--grid-noise", type=float, default=0.0,
                    help="share of training windows whose true grid gets the beat tracker's timing (GridNoise)")
    ap.add_argument("--beat-noise", default="configs/beat_noise.json", help="the tracker errors --grid-noise draws")
    ap.add_argument("--piece-balance", action="store_true",
                    help="each window weighed by 1 / its work's performances: works with many performances "
                         "(PERiScoPe, ATEPP) do not dominate (src/dataset.py piece_counts)")
    ap.add_argument("--exclude-sources", default="",
                    help="never draw training windows of these sources (comma-separated), e.g. aria_real")
    ap.add_argument("--gangqinpu-share", type=float, default=0.0,
                    help="share of training windows from train_gangqinpu (scripts/build_gangqinpu_windows.py); 0 = none")
    ap.add_argument("--mask-contradicted", action="store_true",
                    help="leave out of the loss the positions (and lengths) of training notes whose written split of "
                         "the quarter the performance contradicts (src/notelabels.py contradicted: written as a "
                         "triplet, played on a straight sixteenth, or the reverse; scripts/audit_labels.py counts them)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-loss-windows", type=int, default=400)
    ap.add_argument("--eval-decode-windows", type=int, default=200)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--init", default=None,
                    help="start from this checkpoint's encoder (scripts/pretrain_labeller.py; its config must match "
                         "the one this run builds); the heads the checkpoint lacks start fresh")
    ap.add_argument("--articulation", type=float, default=0.0,
                    help="share of training windows played with another articulation (src/dataset.py articulate: "
                         "detached, legato, held, stretch by stretch): written lengths do not follow played ones")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--normal-priority", action="store_true")
    ap.add_argument("--data", default=str(D))
    ap.add_argument("--runs-dir", default="outputs/runs")
    args = ap.parse_args(argv)
    if not args.normal_priority:
        lower_priority()
    torch.manual_seed(args.seed)
    data = Path(args.data)
    device = pick_device(args.device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    run = Path(args.runs_dir) / args.name
    run.mkdir(parents=True, exist_ok=True)
    vocab_path = str(data / "vocab.json")
    pin_vocab(vocab_path, run)  # the run keeps the vocabulary it trains with (demo, pipelines)
    ctx = {"context_before": args.context_before, "context_after": args.context_after}

    # ---- data (training sets only: weights by work)
    tctx = {**ctx, "piece_balance": bool(args.piece_balance),
            "exclude_sources": tuple(x for x in args.exclude_sources.split(",") if x)}
    nm = NoiseModel.from_json(args.noise)
    if has_split(data, "train_transcribed"):
        train = MixedTrainDataset(str(data / "train"), str(data / "train_transcribed"), vocab_path, noise=nm,
                                  augment=AugmentConfig(articulation=args.articulation), real_fraction=0.0, notelabels=True, **tctx)
        train.real_fraction = len(train.real) / len(train)
        sampler = train.sampler()
        a, b_ = store_lengths(train.synthetic.store, args.max_notes, 10 ** 9)
        c, d = store_lengths(train.real.store, args.max_notes, 10 ** 9)
        note_len = np.concatenate([b_, d])
        space = train.synthetic.label_space
        parts = [train.synthetic, train.real]
    else:
        print(f"note: no {data / 'train_transcribed'}, training on `train` only", flush=True)
        train = ScoreSegmentDataset(str(data / "train"), vocab_path, noise=nm, augment=AugmentConfig(articulation=args.articulation),
                                    notelabels=True, **tctx)
        sampler = train.sampler()
        _, note_len = store_lengths(train.store, args.max_notes, 10 ** 9)
        space = train.label_space
        parts = [train]
    gq_n = 0
    if args.gangqinpu_share > 0:
        if not 0 < args.gangqinpu_share < 1:
            raise SystemExit("--gangqinpu-share must be between 0 and 1")
        if not has_split(data, "train_gangqinpu"):
            raise SystemExit(f"--gangqinpu-share: no {data / 'train_gangqinpu'} (scripts/build_gangqinpu_windows.py, "
                             "then scripts/build_notelabels.py --splits train_gangqinpu,val_gangqinpu,test_gangqinpu)")
        gq = ScoreSegmentDataset(str(data / "train_gangqinpu"), vocab_path, noise=nm, augment=AugmentConfig(articulation=args.articulation),
                                 seed=args.seed + 2, notelabels=True, **tctx)
        gq_n = len(gq)
        S = args.gangqinpu_share
        if isinstance(train, MixedTrainDataset):
            rf, n_old = train.real_fraction, train.n_syn
            shares = [(1 - S) * (1 - rf), (1 - S) * rf, S]
        else:
            n_old, shares = len(train), [1 - S, S]
        _, g_len = store_lengths(gq.store, args.max_notes, 10 ** 9)
        note_len = np.concatenate([note_len, g_len])
        parts = parts + [gq]
        train = ShareMixDataset(parts, shares, epoch_samples=int(round(n_old / (1 - S))))
        sampler = train.sampler()
        print(f"Gangqinpu: {gq_n} training windows, {S:.0%} of the samples; shares {np.round(shares, 3).tolist()}",
              flush=True)
    gnoise = GridNoise.from_json(args.beat_noise, args.grid_noise) if args.grid_noise > 0 else None
    for part in parts:
        part.grid_noise = gnoise
        part.mask_contradicted = bool(args.mask_contradicted)
        part.completion = int(args.completion)
        if args.audio:
            from src.audio_feats import DIM as _ADIM
            print(f"audio: {part.use_audio(_ADIM)} notes of {part.store.dir.name} have a recording", flush=True)
    if args.pred_grids:
        import pickle
        from collections import defaultdict as _dd
        by_perf = _dd(list)
        for g in pickle.load(open(args.pred_grids, "rb")).values():
            by_perf[g["performance"]].append(g)
        for part in parts:
            part.pred_grids, part.pred_share = dict(by_perf), float(args.pred_share)
        print(f"predicted grids: {len(by_perf)} performances, {args.pred_share:.0%} of their windows", flush=True)
    note_len = np.minimum(note_len + args.context_before + args.context_after, args.max_notes)
    coll = TruncatingCollate(args.max_notes, 10 ** 9)
    batches = TokenBudgetBatches(sampler, note_len, note_len, args.batch_notes, args.batch_notes, seed=args.seed)
    dl = torch.utils.data.DataLoader(train, batch_sampler=batches, collate_fn=coll, num_workers=args.workers,
                                     pin_memory=device.type == "cuda", prefetch_factor=4 if args.workers else None)
    steps_per_epoch = max(1, len(dl))
    total_steps = int(args.epochs * steps_per_epoch)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)

    # ---- model
    first = train[0] if not hasattr(train, "synthetic") else train.synthetic[0]
    cfg = dict(n_sub=space.n_sub, n_dur=space.n_dur, n_features=int(first["notes"].shape[1]), dropout=args.dropout,
               max_notes=args.max_notes, **ctx, **PRESETS[args.size])
    if args.successor:
        cfg["successor"] = True
    if args.rope != "time":   # only then: earlier runs' configs stay as they are
        cfg["rope"] = args.rope
    if args.beat_level:
        cfg["beat_level"] = args.beat_level
    if args.relations:
        cfg["relations"] = True
    if args.audio:
        from src.audio_feats import DIM as _ADIM
        cfg["audio_dim"] = _ADIM
    if args.completion:
        cfg["completion"] = args.completion
    stats = data / "feature_stats.json"
    if stats.exists():
        st = json.loads(stats.read_text())
        assert st["index"] == [1, 2, 3, 4], st["index"]
        cfg.update(feat_mean=st["mean"], feat_std=st["std"])
    ck = None
    if args.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=device, weights_only=False)
        cfg = ck["config"]
    elif (run / "last.pt").exists():
        raise SystemExit(f"{run} already has a checkpoint: use --resume, or a different --name")
    model = build_labeller(cfg).to(device)
    if args.init and ck is None:   # a pretrained encoder (masked-note pretraining)
        init = torch.load(args.init, map_location=device, weights_only=False)
        keys = ("n_features", "d_model", "n_heads", "enc_layers", "ff", "max_notes", "context_before", "context_after")
        diff = {k: (init["config"].get(k), cfg.get(k)) for k in keys if init["config"].get(k) != cfg.get(k)}
        if diff:
            raise SystemExit(f"--init {args.init}: its config differs from this run's: {diff}")
        enc = {k: v for k, v in init["model"].items() if not k.startswith("head.")}
        missing, unexpected = model.load_state_dict(enc, strict=False)
        if unexpected or any(not k.startswith("head.") for k in missing):
            raise SystemExit(f"--init {args.init}: does not fit (missing {missing}, unexpected {unexpected})")
        print(f"started from {args.init}'s encoder (the heads start fresh)", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.98), fused=device.type == "cuda")
    phase, cool = "train", {"start": 0, "steps": 0, "lr0": 0.0}

    def lr_at(step):
        return learning_rate(step, lr=args.lr, warmup=args.warmup, total_steps=total_steps,
                             min_lr_frac=args.min_lr_frac, phase=phase, cool=cool)

    step, epoch, best, best_step, stopped_early = 0, 0, float("inf"), 0, False
    in_epoch = 0
    if ck is not None:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, epoch, best, best_step = ck["step"], ck["epoch"], ck["best"], ck["best_step"]
        in_epoch = ck.get("batch_in_epoch", 0)  # batches of this epoch trained on already
        batches.skip = in_epoch
        phase, cool, stopped_early = ck["phase"], ck["cool"], ck.get("stopped_early", False)
        print(f"resumed {run} at step {step} (epoch {epoch}, phase {phase})", flush=True)
    json.dump({"args": vars(args), "arch": "labeller", "model": cfg, "params": n_params,
               "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
               "data": {"train_windows": len(train), "train_transcribed": has_split(data, "train_transcribed"),
                        "grid": "true (score beats timed through the note alignment)",
                        "grid_noise": args.grid_noise, "beat_noise": args.beat_noise if gnoise else None,
                        "gangqinpu_share": args.gangqinpu_share, "gangqinpu_windows": gq_n}},
              open(run / "config.json", "w"), indent=1)
    print(f"labeller: {n_params / 1e6:.1f}M parameters on {device} | {len(train)} training windows, "
          f"{steps_per_epoch} steps/epoch, {total_steps} steps total", flush=True)
    extra = ()
    if args.gangqinpu_share > 0:
        if has_split(data, "val_gangqinpu"):
            extra = (("val_gq", "val_gangqinpu"),)
        else:
            print(f"note: no {data / 'val_gangqinpu'}: validation on the usual sets only", flush=True)
    validator = Validator(data, vocab_path, ctx, args.eval_loss_windows, args.eval_decode_windows, coll, args.seed,
                          grid_noise=GridNoise.from_json(args.beat_noise, 1.0) if gnoise else None, extra=extra)
    if args.audio:
        for ds_, _, _ in validator.sets.values():
            ds_.use_audio(cfg["audio_dim"])

    def write_status():
        tmp = run / "status.json.tmp"
        tmp.write_text(json.dumps({"phase": phase, "step": step, "total_steps": total_steps, "epoch": epoch,
                                   "best": best, "best_step": best_step, "stopped_early": stopped_early}))
        os.replace(tmp, run / "status.json")

    def save(path):
        tmp = path.with_name(path.name + ".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "epoch": epoch,
                    "batch_in_epoch": in_epoch,
                    "best": best, "best_step": best_step, "phase": phase, "cool": cool,
                    "stopped_early": stopped_early, "arch": "labeller", "config": cfg}, tmp)
        os.replace(tmp, path)
        if path.name == "last.pt":
            write_status()

    patience_steps = max(1, int(args.patience * steps_per_epoch)) if args.patience > 0 else 0

    def end_of_training():
        nonlocal phase, stopped_early
        if phase == "train" and step >= total_steps:
            phase = "done"
        elif phase == "train" and patience_steps and step - best_step >= patience_steps:
            stopped_early = True
            print(f"early stop at step {step}: no better validation {args.select} for {args.patience:g} epochs",
                  flush=True)
            n = max(1, int(args.cooldown * steps_per_epoch)) if args.cooldown > 0 else 0
            if not n:
                phase = "done"
                return
            ckb = torch.load(run / "best.pt", map_location=device, weights_only=False)
            model.load_state_dict(ckb["model"])
            opt.load_state_dict(ckb["opt"])
            cool.update(start=step, steps=n, lr0=lr_at(best_step))
            phase = "cooldown"
        elif phase == "cooldown" and step >= cool["start"] + cool["steps"]:
            phase = "done"

    write_status()
    if phase == "done":
        print(f"{run} already finished (best {best:.4f} at step {best_step}); nothing to train", flush=True)
    log_path = run / "log.csv"
    model.train()
    t_int, run_loss, n_loss, parts_sum = time.time(), 0.0, 0, {}
    try:
        while phase != "done":
            if hasattr(train, "set_epoch"):
                train.set_epoch(epoch)
            batches.set_epoch(epoch)
            for b in dl:
                in_epoch += 1
                b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    out = model(b["notes"], b["note_mask"])
                loss, parts = labeller_loss(out, b["labels"], b["flags"])
                if "succ" in out:   # in training only: the validation loss stays comparable with other labellers'
                    sl = successor_loss(out["succ"], b["score_on"], b["score_end"], b["labels"][..., 5])
                    loss, parts = loss + sl, {**parts, "succ": float(sl.detach())}
                if "same" in out:
                    from src.structure import same_onset_loss
                    sm = same_onset_loss(out["same"], b["score_on"])
                    loss, parts = loss + sm, {**parts, "same": float(sm.detach())}
                if "comp" in out and "comp" in b:
                    from src.structure import completion_loss
                    cl = completion_loss(out["comp"], b["comp"])
                    loss, parts = loss + cl, {**parts, "comp": float(cl.detach())}
                loss.backward()
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                run_loss, n_loss = run_loss + float(loss.detach()), n_loss + 1
                for k, v in parts.items():
                    parts_sum[k] = parts_sum.get(k, 0.0) + v
                if step % 100 == 0:
                    print(f"step {step}/{total_steps} ep {epoch} loss {run_loss / n_loss:.4f} ("
                          + " ".join(f"{k} {v / n_loss:.3f}" for k, v in parts_sum.items())
                          + f") lr {lr_at(step):.2e} | {time.time() - t_int:.0f} s", flush=True)
                    t_int, run_loss, n_loss, parts_sum = time.time(), 0.0, 0, {}
                cool_end = phase == "cooldown" and step >= cool["start"] + cool["steps"]
                if step % args.eval_every == 0 or step == total_steps or cool_end:
                    res = validator.run(model, device, amp, args.batch_size)
                    res.update(step=step, epoch=epoch, lr=lr_at(step))
                    new = not log_path.exists()
                    with open(log_path, "a", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(res))
                        if new:
                            w.writeheader()
                        w.writerow(res)
                    print("  eval " + " | ".join(f"{k}={v:.3f}" for k, v in res.items()
                                                if isinstance(v, float) and k not in ("lr",)), flush=True)
                    value = selection(res, args.select)
                    if value < best:
                        best, best_step = value, step
                        save(run / "best.pt")
                    end_of_training()
                    save(run / "last.pt")
                if phase == "done":
                    break
            else:
                epoch += 1
                in_epoch = 0
    except KeyboardInterrupt:
        save(run / "last.pt")
        print(f"\nstopped at step {step}: python scripts/train_labeller.py --name {args.name} --resume", flush=True)
        sys.exit(130)
    save(run / "last.pt")
    shown = best if args.select == "loss" else -best
    print(f"done: {step} steps. best validation {args.select} {shown:.4f} at step {best_step} -> {run / 'best.pt'}")


if __name__ == "__main__":
    main()
