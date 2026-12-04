"""Tests for the demo's extra systems (src/release.py EXTRA_SYSTEMS: v2_btft, v2 on our fine-tuned Beat This!'s
beats): where their models are looked for (extra_paths), scripts/download_models.py fetching their published
runs with the release (and again when one is missing or does not match), demo/app.py loading and serving them
as v2 pipelines, and scripts/audio_to_score.py --system.

    python -m tests.test_demo_extras        # or: pytest tests/test_demo_extras.py

The Hub is tests/test_publish.py's stand-in and the Beat This! runs tests/test_bt_release.py's tiny random
ones, so nothing leaves the machine.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_extra_paths():
    """v2_btft: the release's labeller, meter_v6_ftm and bt_ftm_full (runs/<run> on the Hub); models/runs/<run>/
    model.pt when it is there, else the training run's checkpoint; the runs download_models.py fetches."""
    import src.release as R
    sysd = R.EXTRA_SYSTEMS["v2_btft"]
    assert sysd["labeller"] == "v2_labeller" and sysd["meter"] == "runs/meter_v6_ftm" and sysd["beat_this_ft"] == "runs/bt_ftm_full"
    assert R.extra_runs() == ["runs/bt_ftm_full", "runs/meter_v6_ftm"]
    old = R.ROOT
    with tempfile.TemporaryDirectory() as t:
        R.ROOT = Path(t)
        try:
            xp = R.extra_paths("v2_btft")
            assert xp == {"labeller": R.default_path("v2_labeller"),
                          "meter": str(Path("outputs/runs/meter_v6_ftm/best.pt")),
                          "beat_this_ft": str(Path("outputs/beat_this/bt_ftm_full/final.ckpt"))}, xp
            m = Path(t) / "models" / "runs" / "meter_v6_ftm" / "model.pt"
            m.parent.mkdir(parents=True)
            m.write_bytes(b"x")
            xp = R.extra_paths("v2_btft")
            assert xp["meter"] == str(Path("models/runs/meter_v6_ftm/model.pt"))
            assert xp["beat_this_ft"] == str(Path("outputs/beat_this/bt_ftm_full/final.ckpt"))   # not downloaded
        finally:
            R.ROOT = old
    from scripts import download_models as D
    assert {"runs/bt_ftm_full/*", "runs/meter_v6_ftm/*"} <= set(D.DEFAULT_FILES)
    assert not [f for f in D.DEFAULT_FILES if f.startswith("runs/") and f not in ("runs/bt_ftm_full/*", "runs/meter_v6_ftm/*")]


def test_download_extras():
    """download_models.update: no extra runs while they are not published (and nothing else of the archive);
    once publish_model.py --no-promote archives them, the next check fetches them (the release unchanged),
    then nothing; a missing or altered one is fetched again; still missing after the fetch (a broken
    upload): logged, the release stands."""
    from scripts import download_models as D
    from scripts import publish_model as P
    from tests.test_bt_release import FTM, bt_run
    from tests.test_publish import FakeHub, meter_run
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        hub = FakeHub(tmp / "hub")
        runs, bts = tmp / "runs", tmp / "beat_this"
        repo = ["--repo", "me/models", "--runs-dir", str(runs)]
        a = meter_run(runs, "meter_a", {"clean": 0.6, "real": 0.5})
        assert P.main(["--run", str(a)] + repo, hub=hub) == 0
        out, logs = tmp / "models", []
        assert D.update("me/models", out, hub=hub, log=logs.append)
        assert not (out / "runs").exists() and not D.missing_extras(out, json.loads((out / "manifest.json").read_text()))
        assert not D.update("me/models", out, hub=hub, log=logs.append)
        # the extra system's runs, archived only
        ftm = meter_run(runs, "meter_v6_ftm", {"clean": 0.9, "real": 0.9}, seed=1, args=FTM)
        assert P.main(["--run", str(ftm), "--no-promote"] + repo, hub=hub) == 0
        assert P.main(["--run", str(bt_run(bts, "bt_ftm_full")), "--no-promote"] + repo, hub=hub) == 0
        other = meter_run(runs, "meter_b", {"clean": 0.1, "real": 0.1}, seed=2)
        assert P.main(["--run", str(other), "--no-promote"] + repo, hub=hub) == 0
        remote = json.loads((tmp / "hub" / "me/models" / "manifest.json").read_text())
        assert remote["models"]["v2_meter"]["source_run"] == "meter_a" and "beat_this_ft" not in remote["models"]
        assert D.missing_extras(out, remote) == ["runs/bt_ftm_full", "runs/meter_v6_ftm"]
        n = len(hub.downloads)
        assert D.update("me/models", out, hub=hub, log=logs.append)
        assert any("for the demo's extra systems" in m for m in logs), logs
        got = {p for p in hub.downloads[n:] if p.startswith("runs/")}
        assert {"runs/meter_v6_ftm/model.pt", "runs/bt_ftm_full/model.pt"} <= got
        assert not [p for p in got if p.startswith("runs/meter_b/") or p.startswith("runs/meter_a/")]
        assert (out / "runs" / "meter_v6_ftm" / "config.json").exists() and not D.missing_extras(out, remote)
        assert json.loads((out / "manifest.json").read_text())["models"]["v2_meter"]["source_run"] == "meter_a"
        from beat_this.inference import load_model
        load_model(str(out / "runs" / "bt_ftm_full" / "model.pt"), device="cpu")
        n = len(hub.downloads)
        assert not D.update("me/models", out, hub=hub, log=logs.append) and len(hub.downloads) == n
        # the real pipeline on what arrived: beats from the downloaded tracker, the one its meter was trained for
        from tests.test_v2_system import V, make_v2
        if V.exists():
            import src.pipeline as pl
            lab, _ = make_v2(tmp / "v2")
            old = pl.BT_RUNS
            pl.BT_RUNS = tmp / "empty"   # not the training runs: only models/
            try:
                pipe = pl.V2Pipeline(lab, out / "runs" / "meter_v6_ftm" / "model.pt", vocab=V, device="cpu",
                                     window_notes=48, beat_source="auto",
                                     bt_ft_weights=str(out / "runs" / "bt_ftm_full" / "model.pt"))
            finally:
                pl.BT_RUNS = old
            assert pipe.beat_source == "beat_this_ft" and pipe.beat_warning is None, pipe.beat_warning
            assert pipe.info["beat_this_ft"] == "bt_ftm_full", pipe.info
        else:
            print("  (real pipeline skipped: no data/processed/vocab.json)")
        # one missing, one altered: fetched again
        (out / "runs" / "bt_ftm_full" / "model.pt").unlink()
        assert D.missing_extras(out, remote) == ["runs/bt_ftm_full"]
        assert D.update("me/models", out, hub=hub, log=logs.append) and not D.missing_extras(out, remote)
        (out / "runs" / "meter_v6_ftm" / "model.pt").write_bytes(b"not the model")
        assert D.update("me/models", out, hub=hub, log=logs.append) and not D.missing_extras(out, remote)
        # an upload that never arrives whole: the release still stands, the system is said to be left out
        (tmp / "hub" / "me/models" / "runs" / "bt_ftm_full" / "model.pt").write_bytes(b"truncated")
        (out / "runs" / "bt_ftm_full" / "model.pt").unlink()
        assert D.update("me/models", out, hub=hub, log=logs.append)
        assert "runs/bt_ftm_full did not download whole" in logs[-2] and not D.verify(out), logs[-3:]


def _fake_v2(calls: list, fail_on: str | None = None):
    class FakeV2:
        def __init__(self, labeller, meter, vocab, device, **k):
            if fail_on and str(meter) == fail_on:
                raise RuntimeError("bad checkpoint")
            calls.append({"labeller": str(labeller), "meter": str(meter), **k})
            self.beat_source = "beat_this_ft" if k.get("bt_ft_weights") and "ftm" in str(meter) else "pm2s"
            self.beat_warning = None
            self.info = {"system": "v2", "meter": str(meter), "beat_this_ft": "bt_ftm_full", "pm2s": "pm2s_hos"}
    return FakeV2


def test_demo_loads_extras():
    """load_pipes: v2 and v2_btft (its own meter and tracker, v2's labeller and settings, info["what"]); not with
    extras=False; left out (said why) when a file is missing or it fails to load, the release's systems served."""
    try:
        import demo.app as demo
    except ModuleNotFoundError as e:   # the web server (fastapi / uvicorn) is not installed, e.g. on PACE
        print(f"  (skipped: {e})")
        return
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        files = {k: tmp / f"{k}.pt" for k in ("lab", "met", "ftm_meter", "bt")}
        for f in files.values():
            f.write_bytes(b"x")
        xp = {"labeller": str(files["lab"]), "meter": str(files["ftm_meter"]), "beat_this_ft": str(files["bt"])}
        paths = {"labeller": str(files["lab"]), "meter": str(files["met"]), "pm2s": None,
                 "beat_this_ft": str(tmp / "no_slot.pt"), "ckpt": str(tmp / "none.pt")}
        old_v2, old_xp = demo.V2Pipeline, demo.extra_paths
        demo.extra_paths = lambda name: dict(xp)
        try:
            calls, logs = [], []
            demo.V2Pipeline = _fake_v2(calls)
            pipes = demo.load_pipes(paths, None, "cpu", True, log=logs.append)
            assert list(pipes) == ["v2", "v2_btft"], list(pipes)
            v2, bt = calls
            assert bt["meter"] == xp["meter"] and bt["labeller"] == xp["labeller"] and bt["bt_ft_weights"] == xp["beat_this_ft"]
            assert bt["beat_source"] == "auto" and "pm2s_weights" not in bt
            assert {k: v for k, v in v2.items() if k not in ("labeller", "meter", "pm2s_weights", "bt_ft_weights")} \
                == {k: v for k, v in bt.items() if k not in ("labeller", "meter", "bt_ft_weights")}   # the same settings
            assert pipes["v2_btft"].info["what"] == demo.EXTRA_SYSTEMS["v2_btft"]["what"]
            assert any(m.startswith("v2_btft beats: beat_this_ft (bt_ftm_full)") for m in logs), logs
            calls.clear()
            assert list(demo.load_pipes(paths, None, "cpu", True, log=logs.append, extras=False)) == ["v2"]
            files["bt"].unlink()
            logs.clear()
            assert list(demo.load_pipes(paths, None, "cpu", True, log=logs.append)) == ["v2"]
            assert any(m.startswith("no v2_btft (") and "bt.pt" in m and "--no-promote" in m for m in logs), logs
            files["bt"].write_bytes(b"x")
            demo.V2Pipeline = _fake_v2(calls, fail_on=xp["meter"])
            logs.clear()
            assert list(demo.load_pipes(paths, None, "cpu", True, log=logs.append)) == ["v2"]
            assert "no v2_btft: RuntimeError: bad checkpoint" in logs, logs
        finally:
            demo.V2Pipeline, demo.extra_paths = old_v2, old_xp
        assert demo.ALL_SYSTEMS == ("v2", "seq2seq", "v2_btft")
        assert demo.is_v2("v2") and demo.is_v2("v2_btft") and not demo.is_v2("seq2seq")


def test_demo_serves_extras():
    """create_app: /api/info lists v2_btft with what it is; a job on it runs as v2 (the page's deletion setting,
    no seq2seq mode); the default is v2 while it is there, else v2_btft before nothing; the page offers it."""
    try:
        from fastapi.testclient import TestClient

        from demo.app import create_app
    except Exception as e:  # noqa: BLE001 (needs fastapi and httpx)
        print(f"  (skipped: {e})")
        return
    from src.pipeline import Result
    calls = []

    class Fake:
        def __init__(self, name, what=None):
            self.name = name
            self.info = {"system": "v2" if name != "seq2seq" else "seq2seq", "params_M": 1.0, "device": "cpu"}
            if what:
                self.info["what"] = what

        def run(self, src, out, progress=None, **kw):
            calls.append((self.name, kw))
            return Result(["bar"], {}, {"system": self.info["system"]})
    with tempfile.TemporaryDirectory() as t:
        app = create_app({"v2": Fake("v2"), "v2_btft": Fake("v2_btft", "fine-tuned"), "seq2seq": Fake("seq2seq")}, Path(t))
        c = TestClient(app)
        info = c.get("/api/info").json()
        assert set(info["systems"]) == {"v2", "v2_btft", "seq2seq"} and info["default"] == "v2"
        assert info["systems"]["v2_btft"]["what"] == "fine-tuned"
        for name, data in (("x.mid", {"system": "v2_btft"}), ("x.mp3", {"system": "v2_btft", "delete": "off", "mode": "none"})):
            jid = c.post("/api/jobs", files={"file": (name, b"MThd")}, data=data).json()["id"]
            for _ in range(100):
                if c.get(f"/api/jobs/{jid}").json()["status"] in ("done", "error"):
                    break
                time.sleep(0.05)
            assert c.get(f"/api/jobs/{jid}").json()["status"] == "done"
        assert calls == [("v2_btft", {"delete_above": 0.8}), ("v2_btft", {"delete_above": 1.0})], calls
        assert create_app({"v2_btft": Fake("v2_btft"), "seq2seq": Fake("seq2seq")}, Path(t)).routes   # builds
        only = TestClient(create_app({"seq2seq": Fake("seq2seq"), "v2_btft": Fake("v2_btft")}, Path(t), "v2"))
        assert only.get("/api/info").json()["default"] == "seq2seq"   # SYSTEMS' order first, then the extras
        only = TestClient(create_app({"v2_btft": Fake("v2_btft")}, Path(t), "v2"))
        assert only.get("/api/info").json()["default"] == "v2_btft"
        page = c.get("/").text
        assert "sys-v2_btft" in page and "'v2_btft'" in page and "k.startsWith('v2_')" in page


def test_cli_system():
    """audio_to_score.py --system v2_btft: v2 with the system's models (explicit flags win); missing ones refused
    with the download command."""
    import scripts.audio_to_score as cli
    seen = {}

    class Stop(Exception):
        pass

    class FakeV2:
        def __init__(self, labeller, meter, vocab, device, **k):
            seen.update(labeller=labeller, meter=meter, **k)
            raise Stop
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        xp = {k: str(tmp / f"{k}.pt") for k in ("labeller", "meter", "beat_this_ft")}
        for p in xp.values():
            Path(p).write_bytes(b"x")
        old = cli.V2Pipeline, cli.extra_paths, sys.argv
        cli.V2Pipeline, cli.extra_paths = FakeV2, lambda name: dict(xp)
        try:
            sys.argv = ["audio_to_score.py", "x.mid", "--system", "v2_btft"]
            try:
                cli.main()
            except Stop:
                pass
            assert seen["labeller"] == xp["labeller"] and seen["meter"] == xp["meter"]
            assert seen["bt_ft_weights"] == xp["beat_this_ft"] and seen["beat_source"] == "auto"
            mine = tmp / "mine.pt"
            mine.write_bytes(b"x")
            sys.argv = ["audio_to_score.py", "x.mid", "--system", "v2_btft", "--meter", str(mine)]
            try:
                cli.main()
            except Stop:
                pass
            assert seen["meter"] == str(mine) and seen["bt_ft_weights"] == xp["beat_this_ft"]
            Path(xp["beat_this_ft"]).unlink()
            sys.argv = ["audio_to_score.py", "x.mid", "--system", "v2_btft"]
            import contextlib
            import io
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                try:
                    cli.main()
                    raise AssertionError("missing models accepted")
                except SystemExit as e:
                    assert e.code == 2
            assert "beat_this_ft.pt missing" in err.getvalue() and "download_models.py" in err.getvalue()
        finally:
            cli.V2Pipeline, cli.extra_paths, sys.argv = old


def main():
    for f in (test_extra_paths, test_download_extras, test_demo_loads_extras, test_demo_serves_extras, test_cli_system):
        print(f.__name__)
        f()
    print("all passed")


if __name__ == "__main__":
    main()
