"""Make the model release (models/, src/release.py) from the training runs: each checkpoint without
its optimizer state (a third of the size), with the files it needs beside it, a manifest with
sha256 sums, and the model card. Then loads the release the way the demo does, to check it.

    python scripts/export_models.py                     # the release (on PACE: every run is there)
    python scripts/export_models.py --meter outputs/runs/meter_v3 --release v2-round4 \\
        --decode outputs/runs/meter_v3_tp/decode.json   # the round-4 release again
    python scripts/export_models.py --seq2seq outputs/runs/sf_base_reg_cab   # another run for one model
    python scripts/export_models.py --no-seq2seq        # v2 only

A meter ensemble (scripts/make_ensemble.py's run: ensemble.json, no best.pt) goes into the v2_meter slot
packed as one model.pt (src/meter.py pack_ensemble: every member's config and weights, the views), its
config.json recording the members' beats ("beats", src/pipeline.py meter_beats) and their own configs, and
its own tuned decode.json: the demo and download_models.py handle it as one model.

PM2S (models/pm2s/, --pm2s): scripts/train_pm2s.py's best.pt is a plain state dict, already without an
optimizer: copied as it is, with its run's config.json naming the run (what src/pipeline.py pm2s_run_of
reads; written from the folder's name when a run copied in from elsewhere has only best.pt). The check refuses a release whose meter model was trained for another tracker's beats, or
other PM2S weights, than the release holds (src/pipeline.py meter_beats).

Our fine-tuned Beat This! (models/beat_this_ft/, --beat-this-ft, pace/v2_btft.sh): a run of
scripts/train_beat_this.py (outputs/beat_this/<run>/: final.ckpt, its weights and hyper-parameters only,
what beat_this.inference loads; status.json) copied as model.pt once Beat This! builds it, with a
config.json naming the run (what src/pipeline.py bt_run_of reads). Only the model trained on every fold
(bt_ft_full, bt_ftm_full) may go in: a fold model trained on pieces the others track.

The vocabulary for each model is the one it was trained with: its run folder's vocab.json if it has
one (train_model.py / train_labeller.py keep it since 2026-11-23), else the first --vocab candidate
that fits the checkpoint (a seq2seq model: as many tokens as it has outputs; the labeller: as many
positions and lengths as its heads). A seq2seq model trained before the 2026-11-22 data rebuild has
data/processed_pre1122/vocab.json (the rebuild added tokens at the end, so the new one does not fit).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.release import DELETE_ABOVE, RELEASE, TIDY  # noqa: E402

KEEP = ("model", "config", "arch", "step", "best", "best_step")   # everything but the optimizer / resume state
VOCABS = ("data/processed_pre1122/vocab.json", "data/processed/vocab.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def slim(src: Path, dst: Path) -> dict:
    """The checkpoint without its optimizer state; returns what it kept (step, parameters)."""
    import torch
    ck = torch.load(src, map_location="cpu", weights_only=False)
    out = {k: ck[k] for k in KEEP if k in ck}
    if "model" not in out or "config" not in out:
        raise ValueError(f"{src}: not a training checkpoint (no model / config)")
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)
    return {"step": out.get("step"), "best_step": out.get("best_step"),
            "params": int(sum(v.numel() for v in out["model"].values() if hasattr(v, "numel")))}


def is_ensemble(run: Path) -> bool:
    """A meter ensemble run (scripts/make_ensemble.py): ensemble.json and no checkpoint of its own."""
    from src.meter import ENSEMBLE_FILE
    return (run / ENSEMBLE_FILE).exists() and not (run / "best.pt").exists()


def pack_meter_ensemble(run: Path, dst: Path) -> dict:
    """An ensemble run -> dst/model.pt (src/meter.py pack_ensemble) and dst/config.json: the run's, with
    the beats its members were trained for (src/pipeline.py meter_beats: which tracker the demo gives
    it) and each member's own config.json (what scripts/publish_model.py checks). Returns what slim does."""
    from src.meter import pack_ensemble
    from src.pipeline import meter_beats
    packed = pack_ensemble(run, dst / "model.pt")
    cfg = json.loads((run / "config.json").read_text())
    members = json.loads((run / "ensemble.json").read_text())["members"]
    member_cfgs = {}
    for m in members:
        f = run.parent / Path(m).parent / "config.json"
        member_cfgs[Path(m).parent.name] = json.loads(f.read_text()) if f.exists() else {}
    cfg.update(beats=meter_beats(run / "best.pt"), member_configs=member_cfgs, packed=True)
    (dst / "config.json").write_text(json.dumps(cfg, indent=1))
    return {"step": None, "best_step": None, "params": packed["params"], "members": packed["members"]}


def slim_pm2s(run: Path, dst: Path) -> dict:
    """A PM2S run's best.pt (a plain state dict, scripts/train_pm2s.py) copied as it is, once it loads
    into PM2S's model; its best step from status.json."""
    import torch

    from src.pm2s_beats import _model
    sd = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    _model().load_state_dict(sd)          # PM2S's model, or a clear error
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(run / "best.pt", dst)
    try:
        st = json.loads((run / "status.json").read_text())
    except (OSError, ValueError):
        st = {}
    return {"step": st.get("step"), "best_step": st.get("best_step"),
            "params": int(sum(v.numel() for v in sd.values() if hasattr(v, "numel")))}


def bt_problem(run: Path) -> str | None:
    """Why a Beat This! run cannot be the release's fine-tuned tracker (None: it can): not finished, or a
    cross-fitting fold model."""
    if not (run / "final.ckpt").exists():
        return f"{run / 'final.ckpt'} not found (scripts/train_beat_this.py writes it when training ends)"
    try:
        st = json.loads((run / "status.json").read_text())
    except (OSError, ValueError):
        st = {}
    if st and not st.get("done"):
        return f"not finished training (status.json: {st.get('epochs_done')} of {st.get('max_epochs')} epochs)"
    if st.get("fold") is not None:
        return (f"a fold model (fold {st['fold']}): it tracks only the pieces its fold left out; "
                "the release takes the model trained on every fold (bt_<set>_full)")
    return None


def slim_bt(run: Path, dst: Path) -> dict:
    """A fine-tuned Beat This! run's final.ckpt (weights and hyper-parameters only) copied as it is,
    once beat_this.inference builds the model from it."""
    why = bt_problem(run)
    if why:
        raise ValueError(f"{run}: {why}")
    from beat_this.inference import load_model
    model = load_model(str(run / "final.ckpt"), device="cpu")   # Beat This!'s model, or a clear error
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(run / "final.ckpt", dst)
    try:
        st = json.loads((run / "status.json").read_text())
    except (OSError, ValueError):
        st = {}
    return {"step": st.get("epochs_done"), "best_step": None,
            "params": int(sum(p.numel() for p in model.parameters()))}


def fits(vocab_path: Path, kind: str, cfg) -> bool:
    """Whether a vocab.json is the one a checkpoint was trained with (as far as its shape shows)."""
    from src.preprocessing.vocab import Vocab
    vocab = Vocab.load(str(vocab_path))
    if kind == "seq2seq":
        return len(vocab) == int(cfg["vocab_size"] if isinstance(cfg, dict) else cfg.vocab_size)
    from src.notelabels import LabelSpace
    space = LabelSpace(vocab.itos)
    get = (lambda k: cfg[k]) if isinstance(cfg, dict) else (lambda k: getattr(cfg, k))
    return (space.n_sub, space.n_dur) == (int(get("n_sub")), int(get("n_dur")))


def pick_vocab(run: Path, kind: str, candidates) -> Path:
    import torch
    cfg = torch.load(run / "best.pt", map_location="cpu", weights_only=False)["config"]
    tried = []
    for p in [run / "vocab.json"] + [Path(c) for c in candidates]:
        if p.exists():
            if fits(p, kind, cfg):
                return p
            tried.append(str(p))
    raise FileNotFoundError(f"{run}: no vocab.json fits its checkpoint (tried {tried or 'none found'}); "
                            "give the one it trained on with --vocab")


def export(name: str, run: Path, out: Path, kind: str, vocabs, decode: Path | None = None) -> dict:
    """One model: models/<name>/model.pt + the files beside it. Returns its manifest entry."""
    ck = run / ("final.ckpt" if kind == "beat_this_ft" else "best.pt")
    ensemble = kind == "meter" and is_ensemble(run)
    if not ck.exists() and not ensemble:
        raise FileNotFoundError(f"{ck} not found")
    dst = out / name
    if dst.exists():
        shutil.rmtree(dst)
    if ensemble:
        info = pack_meter_ensemble(run, dst)
    elif kind == "beat_this_ft":
        info = slim_bt(run, dst / "model.pt")
    else:
        info = slim_pm2s(run, dst / "model.pt") if kind == "pm2s" else slim(ck, dst / "model.pt")
    extra = {}
    if ensemble:
        pass   # its config.json written by pack_meter_ensemble
    elif kind == "pm2s":   # its config names the run (src/pipeline.py pm2s_run_of): written, as a copied-in run may have none
        cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
        cfg["arch"] = "pm2s_beat"
        cfg["args"] = {**(cfg.get("args") or {}), "name": run.name}
        (dst / "config.json").write_text(json.dumps(cfg, indent=1))
    elif kind == "beat_this_ft":   # names the run (src/pipeline.py bt_run_of), with its training record
        st = json.loads((run / "status.json").read_text()) if (run / "status.json").exists() else {}
        (dst / "config.json").write_text(json.dumps({"arch": "beat_this", "args": {"name": run.name}, "status": st},
                                                    indent=1))
    elif (run / "config.json").exists():
        extra["config.json"] = run / "config.json"
    if kind in ("seq2seq", "labeller"):
        extra["vocab.json"] = pick_vocab(run, kind, vocabs)
    if kind == "labeller" and (run / "beat_decode.json").exists():   # its tuned beat decoding (src/beat_decode.py)
        extra["beat_decode.json"] = run / "beat_decode.json"
    if kind == "seq2seq":
        for p in [run / "feature_stats.json", Path("data/processed/feature_stats.json")]:
            if p.exists():
                extra["feature_stats.json"] = p
                break
    if kind == "meter":
        if not (run / "config.json").exists() and not (dst / "config.json").exists():   # the pipeline reads from it which tracker's beats to give it
            raise FileNotFoundError(f"{run / 'config.json'} not found: which tracker's beats the meter model "
                                    "was trained for is unknown (src/pipeline.py meter_beats)")
        d = decode or run / "decode.json"
        if not d.exists():
            raise FileNotFoundError(f"{d}: the meter model's tuned decoder (eval_meter.py --tune) not found")
        extra["decode.json"] = d
    for fname, src in extra.items():
        shutil.copy(src, dst / fname)
    return {"what": RELEASE[name]["what"], "kind": kind, "source_run": run.name,
            "sources": {k: str(v) for k, v in extra.items()}, **info,
            "files": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in sorted(dst.iterdir())}}


def check(out: Path, names) -> dict:
    """Load the release as the demo does (CPU): v2 = labeller + meter on the beats of its own tracker
    (PM2S with the release's weights; refused when they are not the ones the meter was trained for),
    seq2seq on its own."""
    from src.pipeline import ScorePipeline, V2Pipeline, meter_beats
    seen = {}
    if {"v2_labeller", "v2_meter"} <= set(names):
        pm2s = out / "pm2s" / "model.pt"
        bt = out / "beat_this_ft" / "model.pt"
        want = meter_beats(out / "v2_meter" / "model.pt")
        if want.get("bt_run") and not bt.exists():   # not from outputs/beat_this/: the release must hold it
            raise ValueError(f"the meter model reads our fine-tuned Beat This! {want['bt_run']}'s beats and the "
                             f"release holds none: give --beat-this-ft outputs/beat_this/{want['bt_run']}")
        pipe = V2Pipeline(out / "v2_labeller" / "model.pt", out / "v2_meter" / "model.pt", device="cpu",
                          delete_above=DELETE_ABOVE, tidy=TIDY, beat_source="auto",
                          pm2s_weights=pm2s if pm2s.exists() else None, bt_ft_weights=bt if bt.exists() else None)
        if pipe.beat_warning:
            raise ValueError(f"the release does not hold the meter model's beats: {pipe.beat_warning} "
                             "(give the tracker run it was trained for with --pm2s / --beat-this-ft)")
        seen["v2"] = pipe.info
        if not pipe.decode_cfg.tempo_weight:
            print("note: the meter's decoder has no tempo prior (tempo_weight 0)")
    if "pm2s" in names:
        from src.pm2s_beats import PM2SBeats
        seen["pm2s"] = PM2SBeats(out / "pm2s" / "model.pt").weights
    if "beat_this_ft" in names:
        from beat_this.inference import load_model
        load_model(str(out / "beat_this_ft" / "model.pt"), device="cpu")
        seen["beat_this_ft"] = str(out / "beat_this_ft" / "model.pt")
    if "seq2seq" in names:
        seen["seq2seq"] = ScorePipeline(out / "seq2seq" / "model.pt", device="cpu").info
    return seen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="models")
    ap.add_argument("--labeller", default=str(Path(RELEASE["v2_labeller"]["run"]).parent),
                    help="the v2 note labeller's run (default: the release's, src/release.py)")
    ap.add_argument("--meter", default=str(Path(RELEASE["v2_meter"]["run"]).parent),
                    help="the v2 meter model's run (default: the release's)")
    ap.add_argument("--pm2s", default=str(Path(RELEASE["pm2s"]["run"]).parent),
                    help="the PM2S run whose beats the meter model reads (default: the release's, pm2s_hos)")
    ap.add_argument("--no-pm2s", action="store_true", help="no PM2S (a meter model for Beat This!'s beats)")
    ap.add_argument("--beat-this-ft", default="",
                    help="our fine-tuned Beat This!'s run (outputs/beat_this/bt_ft_full), for a meter model trained on "
                         "its beats ('' = none: the default release reads PM2S's)")
    ap.add_argument("--decode", default="",
                    help="the meter's tuned decoder ('' = the meter run's own: meter_v4_gq's has the tempo prior; "
                         "the round-4 release used outputs/runs/meter_v3_tp/decode.json with meter_v3)")
    ap.add_argument("--seq2seq", default="outputs/runs/sf_base_reg_cab_c128", help="the seq2seq model's run")
    ap.add_argument("--no-seq2seq", action="store_true")
    ap.add_argument("--vocab", action="append", default=None,
                    help=f"vocab.json candidates when a run has none (repeatable; default: {', '.join(VOCABS)})")
    ap.add_argument("--card", default="docs/model_card.md", help="the model card (models/README.md)")
    ap.add_argument("--release", default="v2-v6-pm2s", help="the release's name, in the manifest")
    ap.add_argument("--no-check", action="store_true", help="skip loading the release afterwards")
    args = ap.parse_args(argv)
    final = Path(args.out)
    out = final.with_name(final.name + ".partial")   # built here; replaces --out only once it loads
    if out.exists():
        shutil.rmtree(out)
    vocabs = args.vocab or list(VOCABS)
    todo = [("v2_labeller", Path(args.labeller), "labeller", None),
            ("v2_meter", Path(args.meter), "meter", Path(args.decode) if args.decode else None)]
    if not args.no_pm2s:
        todo.append(("pm2s", Path(args.pm2s), "pm2s", None))
    if args.beat_this_ft:
        todo.append(("beat_this_ft", Path(args.beat_this_ft), "beat_this_ft", None))
    if not args.no_seq2seq:
        todo.append(("seq2seq", Path(args.seq2seq), "seq2seq", None))
    out.mkdir(parents=True, exist_ok=True)
    models = {}
    for name, run, kind, decode in todo:
        models[name] = export(name, run, out, kind, vocabs, decode)
        size = sum(f["bytes"] for f in models[name]["files"].values()) / 1e6
        print(f"{name}: {run} -> {out / name} ({size:.0f} MB, {models[name]['params'] / 1e6:.1f}M parameters, "
              f"step {models[name]['best_step'] or models[name]['step']})", flush=True)
    if Path(args.card).exists():
        shutil.copy(args.card, out / "README.md")
    else:
        print(f"no model card at {args.card}")
    manifest = {"release": args.release, "created": datetime.date.today().isoformat(),
                "settings": {"delete_above": DELETE_ABOVE, "tidy": TIDY}, "models": models}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    if not args.no_check:
        for k, v in check(out, list(models)).items():
            print(f"loads: {k}: {v}", flush=True)
    if final.exists():
        shutil.rmtree(final)
    out.rename(final)
    total = sum(f["bytes"] for m in models.values() for f in m["files"].values()) / 1e6
    print(f"wrote {final} ({total:.0f} MB): upload it as it is (docs/handoff.md, 'Models')")


if __name__ == "__main__":
    main()
