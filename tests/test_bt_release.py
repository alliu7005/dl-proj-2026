"""Tests for shipping our fine-tuned Beat This! (pace/v2_btft.sh) with a meter model trained on its beats:
the release's beat_this_ft slot (src/release.py), the pipeline tracking with it (src/pipeline.py
meter_beats / bt_checkpoint / V2Pipeline beat_source beat_this_ft), its export (scripts/export_models.py)
and publishing (scripts/publish_model.py), the demo and the CLI passing it on.

    python -m tests.test_bt_release        # or: pytest tests/test_bt_release.py

The Beat This! checkpoints are tiny random ones in the layout scripts/train_beat_this.py writes
(final.ckpt: weights with Lightning's "model." prefix and the hyper-parameters); the Hub is
tests/test_publish.py's stand-in, so nothing leaves the machine.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FT = {"tracked": "beat_this_ft,beat_this_render_ft", "beat_noise_gangqinpu": "configs/beat_noise_bt_gangqinpu.json"}
FTM = {"tracked": "beat_this_ftm,beat_this_render_ftm"}
PMHS = {"tracked": "pm2s", "beat_noise": "configs/beat_noise_pm2s_hos.json"}
TINY = dict(transformer_dim=64, n_layers=1, head_dim=16, stem_dim=16, ff_mult=2)


def bt_run(runs: Path, name: str, fold=None, done: bool = True, seed: int = 0) -> Path:
    """A Beat This! run as scripts/train_beat_this.py leaves it: final.ckpt, status.json, metrics.csv."""
    import torch
    from beat_this.model.beat_tracker import BeatThis
    torch.manual_seed(seed)
    run = runs / name
    run.mkdir(parents=True)
    m = BeatThis(**TINY)
    torch.save({"state_dict": {"model." + k: v for k, v in m.state_dict().items()}, "hyper_parameters": dict(TINY)},
               run / "final.ckpt")
    (run / "status.json").write_text(json.dumps({"name": name, "fold": fold, "done": done, "epochs_done": 10 if done else 4,
                                                 "max_epochs": 10, "multitask": name.startswith("bt_ftm")}))
    (run / "metrics.csv").write_text("epoch,val_loss\n9,0.1\n")
    return run


def _config(d: Path, **args) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"arch": "meter", "args": {"aux": "none", **args}}))
    return d / "best.pt"


def test_meter_beats_ft():
    """A meter model trained on a fine-tuned set's beats (recordings and renders) reads that set's full model;
    the released trackers' meters are as before (no bt_run key); two sets' beats are refused; ft_tag names the set."""
    from src.pipeline import bt_full_run, ft_tag, meter_beats
    assert [ft_tag(t) for t in ("beat_this", "beat_this_render", "pm2s", "beat_this_ft", "beat_this_render_ft",
                                "beat_this_ftm", "madmom")] == [None, None, None, "ft", "ft", "ftm", None]
    assert bt_full_run("ftm") == "bt_ftm_full"
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        assert meter_beats(_config(tmp / "ft", **FT)) == {"source": "beat_this_ft", "pm2s_run": None, "bt_run": "bt_ft_full"}
        assert meter_beats(_config(tmp / "ftm", **FTM))["bt_run"] == "bt_ftm_full"
        assert meter_beats(_config(tmp / "r", tracked="beat_this_render_ft"))["source"] == "beat_this_ft"
        assert meter_beats(_config(tmp / "plain", tracked="beat_this,beat_this_render")) == {"source": "beat_this",
                                                                                             "pm2s_run": None}
        assert meter_beats(_config(tmp / "pm", **PMHS)) == {"source": "pm2s", "pm2s_run": "pm2s_hos"}
        aux = meter_beats(_config(tmp / "aux", tracked="beat_this_ft", aux="pm2s"))   # PM2S as evidence beside it
        assert aux["source"] == "beat_this_ft" and aux["bt_run"] == "bt_ft_full" and aux["pm2s_run"] == "released"
        try:
            meter_beats(_config(tmp / "two", tracked="beat_this_ft,beat_this_ftm"))
            raise AssertionError("two fine-tuned sets' beats accepted")
        except ValueError as e:
            assert "several fine-tuned" in str(e)


def test_ensemble_ft():
    """An ensemble of meters for one fine-tuned set reads it; one with another set's member is refused."""
    from src.pipeline import meter_beats
    from tests.test_publish import meter_run
    from tests.test_round17 import _ensemble
    with tempfile.TemporaryDirectory() as t:
        runs = Path(t)
        for i, m in enumerate(("fa", "fb")):
            meter_run(runs, m, {"clean": 0.5}, seed=i, args=FT)
        meter_run(runs, "fm", {"clean": 0.5}, seed=3, args=FTM)
        assert meter_beats(_ensemble(runs, "ens", ["fa", "fb"]) / "best.pt")["bt_run"] == "bt_ft_full"
        try:
            meter_beats(_ensemble(runs, "mix", ["fa", "fm"]) / "best.pt")
            raise AssertionError("members for two sets accepted")
        except ValueError as e:
            assert "different beats" in str(e)


def test_checkpoint_lookup():
    """bt_checkpoint: a given checkpoint that exists; else the release's or the training run's, the one of
    the run the meter wants first; else None. bt_run_of names an exported one by its config."""
    import src.pipeline as pl
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        old = pl.BT_RUNS
        pl.BT_RUNS = tmp / "outputs" / "beat_this"
        try:
            assert pl.bt_checkpoint(None, "bt_ft_full") is None
            ft = bt_run(pl.BT_RUNS, "bt_ft_full") / "final.ckpt"
            ftm = bt_run(pl.BT_RUNS, "bt_ftm_full", seed=1) / "final.ckpt"
            assert pl.bt_checkpoint(None, "bt_ftm_full") == str(ftm)
            assert pl.bt_checkpoint(tmp / "missing.ckpt", "bt_ft_full") == str(ft)
            assert pl.bt_checkpoint(ftm, "bt_ft_full") == str(ftm)            # given: kept (the warning says so)
            assert pl.bt_run_of(ft) == "bt_ft_full" and pl.bt_run_of(None) is None
            rel = tmp / "models" / "beat_this_ft"
            rel.mkdir(parents=True)
            (rel / "model.pt").write_bytes(ftm.read_bytes())
            (rel / "config.json").write_text(json.dumps({"arch": "beat_this", "args": {"name": "bt_ftm_full"}}))
            assert pl.bt_run_of(rel / "model.pt") == "bt_ftm_full"
            assert pl.bt_checkpoint(None, "bt_ftm_full") == str(rel / "model.pt")   # the release's first
            assert pl.bt_checkpoint(None, "bt_ft_full") == str(ft)                  # the release holds another
        finally:
            pl.BT_RUNS = old


def test_export_bt():
    """export_models: the full model's final.ckpt into beat_this_ft/ as model.pt with a config naming the run
    (Beat This! loads it); a fold model and an unfinished run are refused."""
    from beat_this.inference import load_model

    from scripts.export_models import bt_problem, export
    from src.pipeline import bt_run_of
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        runs, out = tmp / "beat_this", tmp / "models"
        run = bt_run(runs, "bt_ft_full")
        entry = export("beat_this_ft", run, out, "beat_this_ft", [])
        slot = out / "beat_this_ft"
        assert sorted(p.name for p in slot.iterdir()) == ["config.json", "model.pt"]
        assert entry["source_run"] == "bt_ft_full" and entry["params"] > 0 and entry["step"] == 10
        assert bt_run_of(slot / "model.pt") == "bt_ft_full" and json.loads((slot / "config.json").read_text())["status"]["done"]
        load_model(str(slot / "model.pt"), device="cpu")
        assert "fold model" in bt_problem(bt_run(runs, "bt_ft_fold2", fold=2))
        assert "not finished" in bt_problem(bt_run(runs, "bt_ft_half", done=False))
        assert "not found" in bt_problem(runs / "nothing")
        try:
            export("beat_this_ft", runs / "bt_ft_fold2", out, "beat_this_ft", [])
            raise AssertionError("a fold model exported")
        except ValueError as e:
            assert "fold model" in str(e)


def test_publish_bt():
    """publish_model.py from the release's state (pm2s_hos, a PM2S meter the default): a meter for our fine-tuned
    Beat This! is archived only until the beat_this_ft slot holds its set's full model (not even --force); that
    model fills the empty slot, another is chosen on whole pieces (--force) and never one the default meter does
    not read; then the meter with --force is the default, its beats in the manifest; fold models refused."""
    from beat_this.inference import load_model

    from scripts import publish_model as P
    from tests.test_publish import FakeHub, meter_run
    from tests.test_release import pm2s_run
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        hub = FakeHub(tmp / "hub")
        runs, bts = tmp / "runs", tmp / "beat_this"
        repo = ["--repo", "me/models", "--runs-dir", str(runs)]

        def manifest():
            return json.loads((tmp / "hub" / "me/models" / "manifest.json").read_text())
        assert P.main(["--run", str(pm2s_run(runs, "pm2s_hos"))] + repo, hub=hub) == 0
        rel = meter_run(runs, "meter_v4_gq_pmhs", {"clean": 0.6, "real": 0.6, "gangqinpu": 0.6}, args=PMHS)
        assert P.main(["--run", str(rel)] + repo, hub=hub) == 0
        ft = meter_run(runs, "meter_v6_ft", {"clean": 0.9, "real": 0.9, "gangqinpu": 0.9}, seed=1, args=FT)
        assert P.kind_of(ft) == "meter" and P.incompatible(ft, "meter") is None
        assert P.main(["--run", str(ft)] + repo, hub=hub) == 0                    # other beats: archived only
        assert manifest()["models"]["v2_meter"]["source_run"] == "meter_v4_gq_pmhs" and "meter_v6_ft" in manifest()["archive"]
        assert P.main(["--run", str(ft), "--force"] + repo, hub=hub) == 0         # its tracker not in the slot
        m = manifest()
        assert m["models"]["v2_meter"]["source_run"] == "meter_v4_gq_pmhs"
        assert "publish outputs/beat_this/bt_ft_full first" in P.beats_block("meter", ft, m["models"])
        # the trackers
        full, other = bt_run(bts, "bt_ft_full"), bt_run(bts, "bt_ftm_full", seed=1)
        fold = bt_run(bts, "bt_ft_fold0", fold=0)
        assert P.kind_of(full) == "beat_this_ft" and P.incompatible(full, "beat_this_ft") is None
        assert P.main(["--run", str(fold)] + repo, hub=hub) == 1
        assert P.main(["--run", str(full)] + repo, hub=hub) == 0                  # the empty slot
        m = manifest()
        assert m["models"]["beat_this_ft"]["source_run"] == "bt_ft_full" and m["models"]["v2_meter"]["source_run"] == "meter_v4_gq_pmhs"
        assert {"beat_this_ft/model.pt", "beat_this_ft/config.json", "runs/bt_ft_full/model.pt",
                "runs/bt_ft_full/status.json", "runs/bt_ft_full/metrics.csv"} <= set(hub.commits[-1][1])
        assert P.main(["--run", str(other)] + repo, hub=hub) == 0                 # chosen on whole pieces
        assert manifest()["models"]["beat_this_ft"]["source_run"] == "bt_ft_full" and "bt_ftm_full" in manifest()["archive"]
        # the meter, now with its tracker in the slot
        assert P.main(["--run", str(ft), "--force"] + repo, hub=hub) == 0
        m = manifest()
        assert m["models"]["v2_meter"]["source_run"] == "meter_v6_ft"
        assert m["models"]["v2_meter"]["beats"] == {"source": "beat_this_ft", "pm2s_run": None, "bt_run": "bt_ft_full"}
        n = len(m["history"])
        assert P.main(["--run", str(other), "--force"] + repo, hub=hub) == 0      # the default meter reads bt_ft_full
        m = manifest()
        assert m["models"]["beat_this_ft"]["source_run"] == "bt_ft_full" and len(m["history"]) == n
        assert P.beats_block("beat_this_ft", other, m["models"]).startswith("the default meter model reads")
        got = tmp / "hub" / "me/models" / "beat_this_ft"
        load_model(str(got / "model.pt"), device="cpu")
        assert json.loads((got / "config.json").read_text())["args"]["name"] == "bt_ft_full"


def test_pipeline_and_front_ends():
    """V2Pipeline with a meter for our fine-tuned Beat This!: auto beats from it (the release's checkpoint),
    no warning; another set's checkpoint warned about; none at all refused; run() tracks with that checkpoint
    (a MIDI input: rendered, as the meter was trained); the demo and the CLI pass --beat-this-ft on."""
    import numpy as np

    import src.pipeline as pl
    from tests.test_v2_system import V, make_v2
    if not V.exists():
        print("  (skipped: no data/processed/vocab.json)")
        return
    from tests.test_pipeline import make_performance
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        lab, met = make_v2(tmp / "v2")
        (met.parent / "config.json").write_text(json.dumps({"arch": "meter", "args": {"aux": "none", **FT}}))
        bts = tmp / "beat_this"
        full, other = bt_run(bts, "bt_ft_full") / "final.ckpt", bt_run(bts, "bt_ftm_full", seed=1) / "final.ckpt"
        old = pl.BT_RUNS
        pl.BT_RUNS = tmp / "empty" / "outputs" / "beat_this"
        try:
            pipe = pl.V2Pipeline(lab, met, vocab=V, device="cpu", window_notes=48, beat_source="auto", bt_ft_weights=full)
            assert pipe.beat_source == "beat_this_ft" and pipe.beat_warning is None, pipe.beat_warning
            assert pipe.info["beat_this_ft"] == "bt_ft_full" and pipe.info["meter_beats"] == "beat_this_ft"
            warned = pl.V2Pipeline(lab, met, vocab=V, device="cpu", window_notes=48, beat_source="auto", bt_ft_weights=other)
            assert "bt_ft_full, not bt_ftm_full" in warned.beat_warning
            plain = pl.V2Pipeline(lab, met, vocab=V, device="cpu", window_notes=48, beat_source="beat_this")
            assert "trained for beat_this_ft's beats, not beat_this's" in plain.beat_warning
            try:
                pl.V2Pipeline(lab, met, vocab=V, device="cpu", window_notes=48, beat_source="auto")
                raise AssertionError("no fine-tuned checkpoint accepted")
            except FileNotFoundError as e:
                assert "fine-tuned Beat This!" in str(e)
            midi = tmp / "perf.mid"
            make_performance(midi, n=80)
            seen = []

            def fake_midi_beats(notes, checkpoint):
                seen.append(checkpoint)
                times = np.arange(0.3, float(notes[:, 1].max()) + 1.0, 0.5)
                return times, np.arange(len(times)) % 4 == 0
            pipe.track_midi_beats = fake_midi_beats
            res = pipe.run(midi, tmp / "out")
            assert seen == [str(full)], seen
            assert res.stats["beats"].startswith("our fine-tuned Beat This! (bt_ft_full) on the MIDI"), res.stats["beats"]
            assert not any(e.startswith("beats:") for e in res.errors), res.errors
        finally:
            pl.BT_RUNS = old
        # the demo: the release's slot path by default, --beat-this-ft as given; the CLI the same
        import demo.app as demo
        assert demo.default_paths()["beat_this_ft"] == str(Path("models/beat_this_ft/model.pt"))
        got = {}

        class FakeV2:
            def __init__(self, *a, **k):
                got.update(k)
                self.beat_source, self.beat_warning, self.info = "beat_this_ft", None, {"beat_this_ft": "bt_ft_full"}
        old_v2 = demo.V2Pipeline
        demo.V2Pipeline = FakeV2
        try:
            demo.load_pipes({"labeller": str(lab), "meter": str(met), "pm2s": None, "beat_this_ft": str(full),
                             "ckpt": str(tmp / "none.pt")}, V, "cpu", True, log=lambda *_: None)
        finally:
            demo.V2Pipeline = old_v2
        assert got["bt_ft_weights"] == str(full) and got["beat_source"] == "auto"
        import scripts.audio_to_score as cli
        src = Path(cli.__file__).read_text(encoding="utf-8")
        assert '"--beat-this-ft", default=None' in src and "bt_ft_weights=args.beat_this_ft" in src
        assert "beat_this_ft" in pl.BEAT_SOURCES


def main():
    for f in (test_meter_beats_ft, test_ensemble_ft, test_checkpoint_lookup, test_export_bt, test_publish_bt,
              test_pipeline_and_front_ends):
        print(f.__name__)
        f()
    print("all passed")


if __name__ == "__main__":
    main()
