"""Tests for PM2S's beat tracker as a beat source (src/pm2s_beats.py and what uses it).

    python -m tests.test_pm2s        # or: pytest tests/test_pm2s.py

No download: the model runs on random weights of its architecture (saved to a temporary file), so
these check the plumbing, not the beats. Covers the post-processing on known probabilities (the
gap filling, merged downbeats), the weights' hash check, the tracker's output (sorted, within the
notes, downbeats flagged on beats), V2Pipeline's beat_source, the beats a meter model was trained for
(src/pipeline.py meter_beats: the release's meter reads PM2S's, auto gives it them with the release's
weights, other beats or weights are said), system_scores.py's --clean-beats pm2s / --real-beats pm2s
names and the batch options.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import pm2s_beats as pb  # noqa: E402


def test_complement_fills_gaps():
    beats = np.arange(0.0, 10.0, 0.5)
    gappy = np.delete(beats, [5, 12, 13])                      # one beat missing, then two
    out = pb.complement(gappy)
    assert len(out) == len(beats) and np.allclose(out, beats)
    assert np.allclose(pb.complement(beats), beats)            # nothing to fill


def test_postprocess():
    onsets = np.arange(0.0, 8.0, 0.25)                         # 32 notes, a beat every other note
    beat_p = np.where(np.arange(32) % 2 == 0, 0.9, 0.05)
    down_p = np.where(np.arange(32) % 8 == 0, 0.9, 0.05)
    beats, downs = pb.postprocess(beat_p, down_p, onsets)
    assert np.allclose(beats, onsets[::2]) and np.allclose(downs, onsets[::8])
    # a downbeat no beat was found at is merged in as a beat
    beat_p2 = beat_p.copy()
    beat_p2[8] = 0.05
    beats2, _ = pb.postprocess(beat_p2, down_p, onsets)
    assert np.any(np.isclose(beats2, onsets[8]))
    # too few beats to fill: returned as they are
    few, _ = pb.postprocess(np.array([0.9, 0.1]), np.array([0.9, 0.1]), np.array([0.0, 0.3]))
    assert np.allclose(few, [0.0])


def random_weights(path: Path) -> Path:
    import torch
    torch.manual_seed(0)
    torch.save(pb._model().state_dict(), path)
    return path


def notes_of(n: int = 120) -> np.ndarray:
    rng = np.random.default_rng(0)
    on = np.cumsum(rng.uniform(0.1, 0.4, n))
    return np.stack([rng.integers(40, 80, n), on, on + 0.3, rng.integers(40, 100, n)], axis=1).astype(np.float32)


def test_tracker_on_random_weights():
    with tempfile.TemporaryDirectory() as t:
        tr = pb.PM2SBeats(random_weights(Path(t) / "w.pth"))
        notes = notes_of()
        b, d, onsets = tr.probabilities(notes[::-1].copy())     # unsorted input is sorted first
        assert len(b) == len(d) == len(notes) and np.all(np.diff(onsets) >= 0)
        assert np.all((b >= 0) & (b <= 1)) and np.all((d >= 0) & (d <= 1))
        times, down = tr(notes)
        assert down.dtype == bool and len(times) == len(down)
        assert np.all(np.diff(times) > 0) or len(times) < 2
        if len(times):
            assert times[0] >= notes[:, 1].min() - 1e-6 and times[-1] <= notes[:, 1].max() + 1e-6
        e_t, e_d = tr(notes[:1])                                 # one note: nothing to track
        assert len(e_t) == 0 and len(e_d) == 0


def test_weights_hash_check():
    with tempfile.TemporaryDirectory() as t:
        target = Path(t) / "sub" / "w.pth"
        real = pb.urllib.request.urlretrieve
        pb.urllib.request.urlretrieve = lambda url, dst: Path(dst).write_bytes(b"not the weights")
        try:
            pb.fetch_weights(target)
            raise AssertionError("a file with the wrong hash must be refused")
        except RuntimeError as e:
            assert "SHA-256" in str(e) and not target.exists() and not target.with_name("w.pth.part").exists()
        finally:
            pb.urllib.request.urlretrieve = real
        target.write_bytes(b"x")                                 # already there: used as it is
        assert pb.fetch_weights(target) == target
    import os
    old = os.environ.get("PM2S_WEIGHTS")
    os.environ["PM2S_WEIGHTS"] = "/somewhere/mine.pth"
    try:
        assert pb.default_weights_path() == Path("/somewhere/mine.pth")
    finally:
        if old is None:
            del os.environ["PM2S_WEIGHTS"]
        else:
            os.environ["PM2S_WEIGHTS"] = old


def test_pipeline_beat_source():
    """V2Pipeline.run(beat_source=...): pm2s takes the beats from the notes (no Beat This!),
    an unknown source is refused before anything runs."""
    from src.pipeline import BEAT_SOURCES, V2Pipeline
    assert BEAT_SOURCES == ("beat_this", "pm2s", "beat_this_ft")
    pipe = V2Pipeline.__new__(V2Pipeline)
    try:
        pipe.run("x.mid", tempfile.gettempdir(), beat_source="madmom")
        raise AssertionError("unknown beat source should be refused")
    except ValueError as e:
        assert "beat_source" in str(e)


def _config(d: Path, **cfg) -> Path:
    """A run folder with this config.json; its best.pt path (not written)."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg))
    return d / "best.pt"


def test_meter_beats():
    """meter_beats reads a meter run's config.json: PM2S's beats when its simulated tracker errors are
    PM2S's (the weights from the config's record, else the noise file's tag), Beat This!'s otherwise
    (no config: every meter before PM2S); a second tracker (--aux pm2s) still reads PM2S's weights.
    pm2s_run_of names PM2S weights by their run (an exported model by its config's name)."""
    from src.pipeline import meter_beats, pm2s_run_of
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        bt = {"source": "beat_this", "pm2s_run": None}
        assert meter_beats(tmp / "none" / "best.pt") == bt
        assert meter_beats(_config(tmp / "a", args={"tracked": "beat_this,beat_this_render", "aux": "none",
                                                     "beat_noise": "configs/beat_noise.json"})) == bt
        # the release's meter_v4_gq_pmhs: trained on another account's pm2s_hos
        assert meter_beats(_config(tmp / "b", args={"tracked": "pm2s", "aux": "none",
                                                     "beat_noise": "configs/beat_noise_pm2s_hos.json"},
                                   pm2s={"tag": "hos", "weights": "/elsewhere/outputs/runs/pm2s_hos/best.pt"})) == \
            {"source": "pm2s", "pm2s_run": "pm2s_hos"}
        # before the config kept the weights (2026-11-25): from the noise file's name
        assert meter_beats(_config(tmp / "c", args={"tracked": "pm2s", "beat_noise": "configs/beat_noise_pm2s_ho.json"})) == \
            {"source": "pm2s", "pm2s_run": "pm2s_ho"}
        assert meter_beats(_config(tmp / "d", args={"tracked": "pm2s", "beat_noise": "configs/beat_noise_pm2s.json"})) == \
            {"source": "pm2s", "pm2s_run": "released"}
        assert meter_beats(_config(tmp / "e", args={"tracked": "beat_this", "aux": "pm2s", "beat_noise": "configs/beat_noise.json"},
                                   pm2s={"tag": "", "weights": "released"})) == {"source": "beat_this", "pm2s_run": "released"}
        assert pm2s_run_of(_config(tmp / "runs" / "pm2s_hos", arch="pm2s_beat", args={"name": "pm2s_hos"})) == "pm2s_hos"
        assert pm2s_run_of(_config(tmp / "models" / "pm2s", arch="pm2s_beat", args={"name": "pm2s_hos"})) == "pm2s_hos"
        assert pm2s_run_of(tmp / "runs" / "pm2s_x" / "best.pt") == "pm2s_x"          # no config: the folder
        old = os.environ.pop("PM2S_WEIGHTS", None)
        try:
            assert pm2s_run_of(None) == "released"
            os.environ["PM2S_WEIGHTS"] = str(tmp / "runs" / "pm2s_hos" / "best.pt")
            assert pm2s_run_of(None) == "pm2s_hos"
        finally:
            os.environ.pop("PM2S_WEIGHTS", None)
            if old is not None:
                os.environ["PM2S_WEIGHTS"] = old


def test_auto_beat_source():
    """V2Pipeline(beat_source="auto"): a meter model trained for PM2S's beats gets PM2S's beats of the
    notes, from the weights given; other weights, or Beat This! asked for, are said in the pipeline's
    beat_warning and in each result's errors (not when the beats are given); a meter for Beat This!
    keeps Beat This!; the default (beat_this, scoring's) is unchanged."""
    from tests.test_v2_system import V, make_v2
    if not V.exists():
        print("  (skipped: no data/processed/vocab.json)")
        return
    from src.pipeline import V2Pipeline
    from src.preprocessing.performance import load_performance
    from tests.test_pipeline import make_performance
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        lab, met = make_v2(tmp / "v2")
        hos = tmp / "runs" / "pm2s_hos"
        hos.mkdir(parents=True)
        w = random_weights(hos / "best.pt")
        other = tmp / "runs" / "pm2s_x"
        other.mkdir(parents=True)
        wx = random_weights(other / "best.pt")
        midi = tmp / "perf.mid"
        make_performance(midi, n=80)
        notes, _ = load_performance(midi)
        times = np.arange(0.3, float(notes[:, 1].max()) + 1.0, 0.5)
        beats = (times, np.arange(len(times)) % 4 == 0)
        # a meter for Beat This!'s beats (no config): auto keeps Beat This!, nothing said
        pipe = V2Pipeline(lab, met, vocab=V, device="cpu", window_notes=48, beat_source="auto", pm2s_weights=w)
        assert pipe.beat_source == "beat_this" and pipe.beat_warning is None and "pm2s" not in pipe.info
        # the release's kind: trained for pm2s_hos's beats
        _config(met.parent, arch="meter", args={"tracked": "pm2s", "aux": "none",
                                                "beat_noise": "configs/beat_noise_pm2s_hos.json"},
                pm2s={"tag": "hos", "weights": "/elsewhere/outputs/runs/pm2s_hos/best.pt"})
        pipe = V2Pipeline(lab, met, vocab=V, device="cpu", window_notes=48, beat_source="auto", pm2s_weights=w)
        assert pipe.beat_source == "pm2s" and pipe.beat_warning is None, pipe.beat_warning
        assert pipe.info["pm2s"] == "pm2s_hos" and pipe.info["meter_beats"] == "pm2s"
        pipe.pm2s_beats(notes)                                   # the weights given are the ones loaded
        assert pipe._pm2s.weights == str(w)
        seen = []
        pipe._pm2s = lambda n: (seen.append(len(n)), beats)[1]   # a stand-in for PM2S: the beats above
        pipe._tracker = lambda audio, checkpoint: (_ for _ in ()).throw(AssertionError("Beat This! not wanted"))
        res = pipe.run(midi, tmp / "a")
        assert seen == [len(notes)] and res.stats["beats"].startswith("PM2S on the notes"), res.stats["beats"]
        assert not any(e.startswith("beats:") for e in res.errors), res.errors
        # Beat This! asked for: said, in the result too
        pipe._tracker = lambda audio, checkpoint: beats
        res = pipe.run(midi, tmp / "b", beat_source="beat_this")
        assert res.errors[0].startswith("beats: the meter model was trained for pm2s's beats, not beat_this's"), res.errors
        assert not any(e.startswith("beats:") for e in pipe.run(midi, tmp / "c", beats=beats).errors)   # given: not said
        # other PM2S weights: said
        pipe = V2Pipeline(lab, met, vocab=V, device="cpu", window_notes=48, beat_source="auto", pm2s_weights=wx)
        assert "pm2s_hos, not pm2s_x" in pipe.beat_warning, pipe.beat_warning
        pipe._pm2s = lambda n: beats
        assert pipe.run(midi, tmp / "d").errors[0].startswith("beats: the meter model was trained for the beats of PM2S pm2s_hos")
        # the default: Beat This! (scoring passes beat_source per run), the meter's said only when it tracks
        pipe = V2Pipeline(lab, met, vocab=V, device="cpu", window_notes=48)
        assert pipe.beat_source == "beat_this"
        try:
            V2Pipeline(lab, met, vocab=V, device="cpu", beat_source="madmom")
            raise AssertionError("an unknown beat source is refused")
        except ValueError as e:
            assert "beat_source" in str(e)


def test_system_names_and_batch_options():
    from scripts.system_scores import system_name
    assert system_name(None, "meter", "none", "nl+m", "pm2s", 0.95, True) == "v2_nl_m_d95_tidy_pm"
    assert system_name(None, "meter", "none", "nl+m", "pm2s", 0.95, True, "pm2s") == "v2_nl_m_d95_tidy_pm_rpm"
    assert system_name(None, "meter", "none", "nl+m", real_beats="pm2s") == "v2_nl_m_rpm"
    assert system_name(None, "meter", "none", "nl+m") == "v2_nl_m"
    jobs = (ROOT / "pace" / "v2_jobs.sh").read_text()
    assert 'pm) out="$out --clean-beats pm2s"' in jobs and 'rpm) out="$out --real-beats pm2s"' in jobs
    batch = (ROOT / "pace" / "v2_gangqinpu.sh").read_text()
    assert "compare_beats.py" in batch and ":tidy,d95,pm,rpm" in batch


def test_noise_with_many_extra_beats():
    """A fitted tracker that adds more beats than it finds (extra > 0.5: 6 of PM2S's 120 profiles
    on Gangqinpu) is simulated, with about that share of spurious beats; up to 0.5 the draws are
    the ones they always were (Beat This!'s profiles, the fixed-seed test condition)."""
    from src.beats import BeatNoise
    times, down = np.arange(0, 200, 0.5), np.arange(400) % 4 == 0
    heavy = BeatNoise(p_double=0, p_half=0, miss=0.0, extra=0.7, jitter=0.0)
    t, _ = heavy(times, down, np.random.default_rng(0))
    share = 1 - len(times) / len(t)
    assert 0.6 < share < 0.75, share
    light = BeatNoise(p_double=0, p_half=0, miss=0.1, extra=0.3, jitter=0.01)
    a = light(times, down, np.random.default_rng(5))
    b = light(times, down, np.random.default_rng(5))
    assert np.array_equal(a[0], b[0]) and len(a[0]) > 0      # (tests/test_beats.py: the fitted draws unchanged)


def test_train_for_pm2s():
    """The 2 x 2 at the meter level, end to end on a stand-in Gangqinpu: PM2S's errors fitted
    (scripts/fit_pm2s_noise.py, with a stand-in tracker: the true beats, jittered, every fourth
    one missed), a tiny model trained on them (--beat-noise, --real-beats simulated), its decoder
    tuned on them (--tune-noise) and evaluated with Beat This!'s simulated beats and with PM2S's
    (--tracker pm2s: <condition>_pm2s, the Beat This! results kept)."""
    import json
    import os
    import shutil
    from scripts import fit_pm2s_noise
    from scripts.build_meter_data import main as build
    from scripts.eval_meter import main as evaluate
    from scripts.train_meter import main as train
    from tests.test_gangqinpu import beats_of, row_of, write_release
    tmp = Path(tempfile.mkdtemp())
    old_env = {k: os.environ.get(k) for k in ("PM2S_WEIGHTS", "PM2S_TAG")}
    try:
        write_release(tmp / "release", {
            "train": [row_of(f"tr{k}", beats_of(40, ts, sec_per_beat=0.4 + 0.05 * k))
                      for k, ts in enumerate(["3/4", "4/4", "6/8", "2/4"] * 2)],
            "validation": [row_of(f"va{k}", beats_of(30, ts), split="val") for k, ts in enumerate(["3/4", "4/4"])],
            "test": [row_of(f"te{k}", beats_of(30, ts), split="test") for k, ts in enumerate(["6/8", "4/4"])]})
        data, runs = tmp / "processed", tmp / "runs"
        build(["--data", str(data), "--gangqinpu", str(tmp / "release"), "--gangqinpu-only"])

        class StandIn:
            weights = "stand-in"

            def __init__(self, *a, **k):
                self.rng = np.random.default_rng(0)

            def __call__(self, notes):   # the segment's true beats are not known here: every other note onset
                on = np.unique(np.round(np.asarray(notes)[:, 1], 3))[::2]
                keep = np.arange(len(on)) % 4 != 3
                t = on[keep] + self.rng.normal(0, 0.005, keep.sum())
                return t, np.arange(len(t)) % 3 == 0
        real_tracker = fit_pm2s_noise.PM2SBeats
        fit_pm2s_noise.PM2SBeats = StandIn
        try:
            fit_pm2s_noise.main(["--data", str(data), "--min-beats", "16", "--out", str(tmp / "noise_pm2s.json")])
        finally:
            fit_pm2s_noise.PM2SBeats = real_tracker
        fitted = json.loads((tmp / "noise_pm2s.json").read_text())
        assert fitted["fitted"] and fitted["tracker"] == "pm2s" and fitted["fit_on"]["performances"] == 8
        assert "tracker_on_val_gangqinpu" in fitted
        common = ["--data", str(data), "--runs-dir", str(runs)]
        train(["--name", "pm", "--gangqinpu", "--no-periscope", "--steps", "6", "--eval-every", "3", "--d-model", "32",
               "--layers", "1", "--workers", "0", "--batch", "4", "--chunk", "64", "--device", "cpu", "--normal-priority",
               "--beat-noise", str(tmp / "noise_pm2s.json"), "--real-beats", "simulated", *common])
        cfg = json.loads((runs / "pm" / "config.json").read_text())
        assert cfg["args"]["real_beats"] == "simulated" and cfg["args"]["beat_noise"].endswith("noise_pm2s.json")
        os.environ["PM2S_WEIGHTS"] = str(random_weights(tmp / "pm2s.pth"))   # other weights: a tag (weights_tag)
        os.environ["PM2S_TAG"] = "rand"
        evaluate(["--run", "pm", "--conditions", "gangqinpu", "--device", "cpu", "--tune", "--tune-max", "2",
                  "--tune-noise", str(tmp / "noise_pm2s.json"), *common])
        evaluate(["--run", "pm", "--conditions", "gangqinpu", "--device", "cpu", "--tracker", "pm2s", *common])
        res = json.loads((runs / "pm" / "eval_meter.json").read_text())
        assert res["gangqinpu"]["tracker"] == "beat_this" and res["gangqinpu_pm2s_rand"]["tracker"] == "pm2s"
        assert res["gangqinpu_pm2s_rand"]["pm2s_fallbacks"] >= 0 and "gangqinpu_pm2s" not in res
        assert (runs / "pm" / "grids_gangqinpu.pkl").exists() and (runs / "pm" / "grids_gangqinpu_pm2s_rand.pkl").exists()
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"{len(tests)} tests passed")


def test_released_weights():
    """weights="released" (demo/app.py and scripts/audio_to_score.py --pm2s released): PM2S's published
    weights from the torch cache even when $PM2S_WEIGHTS names others; their run is "released"; a meter
    model trained for pm2s_hos's beats says it in beat_warning; the demo passes "released" through."""
    from src.pipeline import V2Pipeline, pm2s_run_of
    from tests.test_v2_system import V, make_v2
    old = {k: os.environ.pop(k, None) for k in ("PM2S_WEIGHTS", "TORCH_HOME")}
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        try:
            os.environ["TORCH_HOME"] = str(tmp / "torch")
            pub = tmp / "torch" / "pm2s" / "RNNJointBeatModel.pth"
            pub.parent.mkdir(parents=True)
            random_weights(pub)                                   # in the cache: no download
            (tmp / "runs" / "pm2s_hos").mkdir(parents=True)
            hos = random_weights(tmp / "runs" / "pm2s_hos" / "best.pt")
            os.environ["PM2S_WEIGHTS"] = str(hos)
            assert pb.released_weights_path() == pub and pb.default_weights_path() == hos
            assert pb.PM2SBeats(pb.RELEASED).weights == str(pub)  # not $PM2S_WEIGHTS's
            assert pb.PM2SBeats(None).weights == str(hos)
            assert pm2s_run_of("released") == "released" and pm2s_run_of(None) == "pm2s_hos"
            if not V.exists():
                print("  (pipeline part skipped: no data/processed/vocab.json)")
                return
            lab, met = make_v2(tmp / "v2")
            _config(met.parent, arch="meter", args={"tracked": "pm2s", "aux": "none",
                                                    "beat_noise": "configs/beat_noise_pm2s_hos.json"},
                    pm2s={"tag": "hos", "weights": "/elsewhere/outputs/runs/pm2s_hos/best.pt"})
            pipe = V2Pipeline(lab, met, vocab=V, device="cpu", window_notes=48, beat_source="auto",
                              pm2s_weights="released")
            assert pipe.beat_source == "pm2s" and pipe.info["pm2s"] == "released"
            assert "PM2S pm2s_hos, not released" in pipe.beat_warning, pipe.beat_warning
            from tests.test_pipeline import make_performance
            from src.preprocessing.performance import load_performance
            make_performance(tmp / "perf.mid", n=40)
            pipe.pm2s_beats(load_performance(tmp / "perf.mid")[0])
            assert pipe._pm2s.weights == str(pub)
            sys.path.insert(0, str(ROOT / "demo"))
            import app as demo
            logs = []
            pipes = demo.load_pipes({"labeller": lab, "meter": met, "pm2s": "released", "ckpt": tmp / "none.pt"},
                                    V, "cpu", True, log=logs.append)
            assert pipes["v2"].pm2s_weights == "released" and pipes["v2"].info["pm2s"] == "released"
            assert any("(released)" in m and "not released" in m for m in logs), logs
            pipes = demo.load_pipes({"labeller": lab, "meter": met, "pm2s": str(tmp / "missing.pt"), "ckpt": tmp / "none.pt"},
                                    V, "cpu", True, log=logs.append)
            assert pipes["v2"].pm2s_weights is None              # a missing file: $PM2S_WEIGHTS, as before
        finally:
            for k, v in old.items():
                os.environ.pop(k, None)
                if v is not None:
                    os.environ[k] = v


if __name__ == "__main__":
    main()
