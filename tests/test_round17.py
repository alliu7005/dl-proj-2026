"""Round 17 (pace/v2_round17.sh): the labeller trained on PM2S's beat errors, and meter ensembles for
PM2S's beats shipped as one checkpoint.

    python -m tests.test_round17

Covers: the new recipes in pace/v2_jobs.sh (nl_v6_pmhs on PM2S's errors; meter_v6_pmhs_s1 / _s2, seeds,
tuned on PM2S's errors); scripts/tune_beat_decode.py tuning a labeller on the errors it trained with; an
ensemble's beats from its members (src/pipeline.py meter_beats; members trained for different beats refused);
src/meter.py pack_ensemble / load_meter (the packed file predicts what the ensemble run does);
scripts/export_models.py packing an ensemble into the v2_meter slot (config with its beats, its own
decoder) and V2Pipeline giving it PM2S's beats; scripts/publish_model.py publishing an ensemble run (gate,
archive, slot; a member for a tracker the demo does not run refused); the batch's jobs and dependencies;
compare_systems.py's round 17 pairs named as system_scores.py names the systems.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PMHS = {"tracked": "pm2s", "beat_noise": "configs/beat_noise_pm2s_hos.json"}


def _bin(tmp: Path, name: str, body: str):
    (tmp / "bin").mkdir(exist_ok=True)
    f = tmp / "bin" / name
    f.write_text("#!/bin/bash\n" + body)
    f.chmod(0o755)


def _ensemble(runs: Path, name: str, members: list[str], scores: dict | None = None) -> Path:
    """An ensemble run of finished members (scripts/make_ensemble.py), tuned and evaluated."""
    from scripts.make_ensemble import main as make
    for m in members:
        (runs / m / "status.json").write_text(json.dumps({"phase": "done"}))
    assert make(["--name", name, "--members", *members, "--runs-dir", str(runs)]) == 0
    run = runs / name
    (run / "decode.json").write_text(json.dumps({"decode": {"bar_weight": 2.0, "tempo_weight": 0.5}}))
    (run / "eval_meter.json").write_text(json.dumps(
        {c: {"grid_downbeat_f": v, "grid_ts_acc": v} for c, v in (scores or {}).items()}))
    return run


def test_job_recipes():
    """nl_v6_pmhs trains with nl_v6's recipe and PM2S's errors; the new seeds with meter_v6_pmhs's and their
    seed; a finished seed is tuned on PM2S's errors; the ensembles and seeds are PM2S_RUNS (tested with PM2S)."""
    from tests.batch_env import batch_env
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        (tmp / "pace").mkdir()
        shutil.copy(ROOT / "pace" / "v2_jobs.sh", tmp / "pace")
        _bin(tmp, "python", 'echo "$*" >> "$CALLS"\n')

        def run(*a):
            return subprocess.run(["bash", "-c", 'export PATH="$PWD/bin:$PATH"; bash pace/v2_jobs.sh "$@"', "_", *a], cwd=tmp,
                                  env=batch_env(CALLS=str(tmp / "calls.txt"), PUBLISH="0"), capture_output=True, text=True)
        r = run("labellers", "nl_v6_pmhs")
        assert r.returncode == 1 and "nl_v6_pmhs: not done" in r.stdout, r.stdout + r.stderr   # the fake trains nothing
        call = (tmp / "calls.txt").read_text().splitlines()[0]
        assert call.startswith("scripts/train_labeller.py --name nl_v6_pmhs --size base --grid-noise 0.8 --gangqinpu-share 0.5 "
                               "--mask-contradicted --piece-balance --beat-noise configs/beat_noise_pm2s_hos.json"), call
        (tmp / "calls.txt").unlink()
        r = run("meters", "meter_v6_pmhs_s1", "meter_v6_pmhs_s2")
        calls = (tmp / "calls.txt").read_text().splitlines()
        for s in ("1", "2"):
            c = next(c for c in calls if f"--name meter_v6_pmhs_s{s} " in c)
            assert (f"--beat-noise configs/beat_noise_pm2s_hos.json --real-beats simulated --tracked pm2s --tracked-share 0.5 "
                    f"--seed {s} ") in c and "--steps 80000 --patience 0" in c, c
        # finished, not evaluated: tuned on PM2S's errors
        (tmp / "calls.txt").unlink()
        d = tmp / "outputs/runs/meter_v6_pmhs_s1"
        d.mkdir(parents=True)
        (d / "status.json").write_text('{"phase": "done"}')
        (d / "best.pt").write_text("x")
        run("meters", "meter_v6_pmhs_s1")
        assert (tmp / "calls.txt").read_text().splitlines() == [
            "scripts/eval_meter.py --run meter_v6_pmhs_s1 --tune --tempo-prior --tune-noise configs/beat_noise_pm2s_hos.json"]
    jobs = (ROOT / "pace" / "v2_jobs.sh").read_text()
    runs_line = next(ln for ln in jobs.splitlines() if ln.startswith("PM2S_RUNS="))
    for m in ("meter_v6_pmhs_s1", "meter_v6_pmhs_s2", "meter_pmhs_ens3", "meter_pmhs_ens4", "meter_v6_pmhs_ens3"):
        assert f" {m}" in runs_line, m


def test_tune_noise():
    """tune_beat_decode.py: the errors the labeller trained with (its config.json), else Beat This!'s."""
    from scripts.tune_beat_decode import DEFAULT_NOISE, trained_noise
    with tempfile.TemporaryDirectory() as t:
        run = Path(t)
        assert trained_noise(run) == DEFAULT_NOISE == "configs/beat_noise.json"          # no config
        (run / "config.json").write_text(json.dumps({"args": {"beat_noise": "configs/beat_noise_pm2s_hos.json"}}))
        assert trained_noise(run) == "configs/beat_noise_pm2s_hos.json"
        (run / "config.json").write_text(json.dumps({"args": {"grid_noise": 0.8}}))         # none recorded
        assert trained_noise(run) == DEFAULT_NOISE
        (run / "config.json").write_text("{not json")
        assert trained_noise(run) == DEFAULT_NOISE
    src = (ROOT / "scripts" / "tune_beat_decode.py").read_text(encoding="utf-8")
    assert 'args.beat_noise = args.beat_noise or trained_noise(run)' in src and '"beat_noise": args.beat_noise' in src


def test_ensemble_beats_and_pack():
    """An ensemble run reads its members' beats (all PM2S pm2s_hos); one member for Beat This! makes it refused;
    the packed checkpoint predicts exactly what the run does, and holds no optimizer state."""
    import numpy as np
    import torch

    from src.meter import MeterEnsemble, load_meter, pack_ensemble, predict_logp
    from src.pipeline import meter_beats
    from tests.test_ensemble import close, piece
    from tests.test_publish import meter_run
    notes, t, down = piece(seed=2)
    with tempfile.TemporaryDirectory() as d:
        runs = Path(d)
        for i, m in enumerate(("ma", "mb", "mc")):
            meter_run(runs, m, {"clean": 0.5}, seed=i, args=PMHS)
        meter_run(runs, "mbt", {"clean": 0.5}, seed=5)                      # for Beat This!'s beats
        ens = _ensemble(runs, "ens", ["ma", "mb", "mc"])
        assert meter_beats(ens / "best.pt") == {"source": "pm2s", "pm2s_run": "pm2s_hos"}
        mixed = _ensemble(runs, "mixed", ["ma", "mbt"])
        try:
            meter_beats(mixed / "best.pt")
            raise AssertionError("members trained for different beats accepted")
        except ValueError as e:
            assert "different beats" in str(e)
        info = pack_ensemble(ens, runs / "packed" / "model.pt")
        assert info["members"] == ["ma", "mb", "mc"] and info["params"] > 0
        ck = torch.load(runs / "packed" / "model.pt", map_location="cpu", weights_only=False)
        assert set(ck) == {"ensemble", "config"} and all(set(m) == {"name", "config", "model", "step", "best_step"}
                                                          for m in ck["ensemble"]["members"])   # no "opt"
        a, b = load_meter(ens / "best.pt"), load_meter(runs / "packed" / "model.pt")
        assert isinstance(b, MeterEnsemble) and b.names == ["ma", "mb", "mc"] and b.views == a.views
        assert close(predict_logp(a, notes, t, down), predict_logp(b, notes, t, down))
        assert sum(p.numel() for p in b.parameters()) == info["params"]
        assert not np.isnan(predict_logp(b, notes, t, down)["ts"]).any()


def test_export_and_pipeline():
    """export_models: an ensemble run into the v2_meter slot as one model.pt, its config recording the members'
    beats and configs, its own decoder; the pipeline loads it (auto beats: PM2S, no warning with pm2s_hos)."""
    from scripts.export_models import export, is_ensemble
    from src.meter import MeterEnsemble, load_meter
    from src.pipeline import meter_beats
    from tests.test_publish import meter_run
    with tempfile.TemporaryDirectory() as d:
        runs, out = Path(d) / "runs", Path(d) / "models"
        for i, m in enumerate(("ma", "mb")):
            meter_run(runs, m, {"clean": 0.5}, seed=i, args=PMHS)
        ens = _ensemble(runs, "ens", ["ma", "mb"])
        assert is_ensemble(ens) and not is_ensemble(runs / "ma")
        entry = export("v2_meter", ens, out, "meter", [])
        slot = out / "v2_meter"
        assert sorted(p.name for p in slot.iterdir()) == ["config.json", "decode.json", "model.pt"]
        assert set(entry["files"]) == {"config.json", "decode.json", "model.pt"} and entry["members"] == ["ma", "mb"]
        cfg = json.loads((slot / "config.json").read_text())
        assert cfg["arch"] == "meter_ensemble" and cfg["packed"] is True
        assert cfg["beats"] == {"source": "pm2s", "pm2s_run": "pm2s_hos"} and set(cfg["member_configs"]) == {"ma", "mb"}
        assert meter_beats(slot / "model.pt") == cfg["beats"]                   # from the config: no members here
        assert (slot / "decode.json").read_text() == (ens / "decode.json").read_text()
        assert isinstance(load_meter(slot / "model.pt"), MeterEnsemble)
        from tests.test_v2_system import V, make_v2
        if not V.exists():
            print("  (pipeline part skipped: no data/processed/vocab.json)")
            return
        from src.pipeline import V2Pipeline
        from tests.test_pm2s import random_weights
        lab, _ = make_v2(Path(d) / "v2")
        (Path(d) / "pruns" / "pm2s_hos").mkdir(parents=True)
        w = random_weights(Path(d) / "pruns" / "pm2s_hos" / "best.pt")
        pipe = V2Pipeline(lab, slot / "model.pt", vocab=V, device="cpu", window_notes=48, beat_source="auto", pm2s_weights=w)
        assert isinstance(pipe.meter, MeterEnsemble) and pipe.beat_source == "pm2s" and pipe.beat_warning is None, pipe.beat_warning


def test_publish_ensemble():
    """publish_model.py: an ensemble run is a meter model; with the pm2s slot holding pm2s_hos and a single PM2S
    meter the default, a better-scoring ensemble is promoted by the gate (one model.pt in the slot, the archive);
    the downloaded slot loads as the ensemble; members for a tracker the demo does not run are refused."""
    from scripts import publish_model as P
    from src.meter import MeterEnsemble, load_meter
    from tests.test_publish import FakeHub, meter_run
    from tests.test_release import pm2s_run
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        hub = FakeHub(tmp / "hub")
        runs = tmp / "runs"
        repo = ["--repo", "me/models", "--runs-dir", str(runs)]

        def manifest():
            return json.loads((tmp / "hub" / "me/models" / "manifest.json").read_text())
        assert P.main(["--run", str(pm2s_run(runs, "pm2s_hos"))] + repo, hub=hub) == 0
        single = meter_run(runs, "meter_single", {"clean": 0.6, "real": 0.6, "gangqinpu": 0.6}, args=PMHS)
        assert P.main(["--run", str(single)] + repo, hub=hub) == 0
        assert manifest()["models"]["v2_meter"]["source_run"] == "meter_single"
        for i, m in enumerate(("ma", "mb")):
            meter_run(runs, m, {"clean": 0.5}, seed=i + 1, args=PMHS)
        ens = _ensemble(runs, "meter_ens", ["meter_single", "ma", "mb"], {"clean": 0.7, "real": 0.7, "gangqinpu": 0.7})
        assert P.kind_of(ens) == "meter" and P.incompatible(ens, "meter") is None
        assert P.main(["--run", str(ens), "--dry-run"] + repo, hub=hub) == 0
        assert manifest()["models"]["v2_meter"]["source_run"] == "meter_single"   # a dry run uploads nothing
        assert P.main(["--run", str(ens)] + repo, hub=hub) == 0
        m = manifest()
        assert m["models"]["v2_meter"]["source_run"] == "meter_ens" and "meter_ens" in m["archive"]
        assert m["models"]["v2_meter"]["beats"] == {"source": "pm2s", "pm2s_run": "pm2s_hos"}
        assert {"v2_meter/model.pt", "v2_meter/config.json", "v2_meter/decode.json", "runs/meter_ens/model.pt",
                "runs/meter_ens/eval_meter.json"} <= set(hub.commits[-1][1])
        got = load_meter(tmp / "hub" / "me/models" / "v2_meter" / "model.pt")
        assert isinstance(got, MeterEnsemble) and got.names == ["meter_single", "ma", "mb"]
        n = len(hub.commits)
        assert P.main(["--run", str(ens)] + repo, hub=hub) == 0 and len(hub.commits) == n   # again: nothing to do
        # refusals: a member for a tracker the demo does not run; a member for our fine-tuned Beat This! among
        # PM2S ones (different beats); members for different beats; no decoder
        meter_run(runs, "mmm", {"clean": 0.5}, seed=6, args={"tracked": "madmom"})
        bad = _ensemble(runs, "meter_bad", ["ma", "mmm"])
        assert "member mmm: trained for another tracker's beats" in P.incompatible(bad, "meter")
        meter_run(runs, "mft", {"clean": 0.5}, seed=7, args={"tracked": "beat_this_ft"})
        assert "different beats" in P.incompatible(_ensemble(runs, "meter_ftmix", ["ma", "mft"]), "meter")
        meter_run(runs, "mbt", {"clean": 0.5}, seed=8)
        mixed = _ensemble(runs, "meter_mixed", ["ma", "mbt"])
        assert "different beats" in P.incompatible(mixed, "meter")
        (ens / "decode.json").unlink()
        assert "not tuned" in P.incompatible(ens, "meter")
        assert P.main(["--run", str(ens)] + repo, hub=hub) == 1


def test_round17_batch():
    """The tests first; the labeller and the two seeds after them; their resumes; the ensembles after the seeds'
    resume; the whole pieces after their models; the scoring after every systems job and after the scoring
    queued already; every PM2S job with pm2s_hos's weights; refusals before anything is submitted."""
    from tests.batch_env import batch_env
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        (tmp / "pace").mkdir()
        shutil.copy(ROOT / "pace" / "v2_round17.sh", tmp / "pace")
        files = ["data/processed/vocab.json", "data/processed/meter/train_gangqinpu.pkl", "outputs/runs/pm2s_hos/best.pt",
                 "configs/beat_noise_pm2s_hos.json", "outputs/runs/meter_v4_gq_pmhs/best.pt",
                 "outputs/runs/meter_v4_gq_pmhs/decode.json", "outputs/runs/meter_v6_pmhs/best.pt",
                 "outputs/runs/meter_v6_pmhs/decode.json", "outputs/runs/nl_v6/best.pt", "outputs/runs/nl_v6/beat_decode.json",
                 "data/processed/meter/tracked_train_pm2s_hos.npz"]
        for f in files:
            (tmp / f).parent.mkdir(parents=True, exist_ok=True)
            (tmp / f).write_text("x")
        for r in ("meter_v4_gq_pmhs", "meter_v6_pmhs", "nl_v6"):
            (tmp / "outputs/runs" / r / "status.json").write_text('{"phase": "done"}')
        _bin(tmp, "sbatch", 'n=$(( $(cat "$SUBMITS.n" 2>/dev/null || echo 100) + 1 ))\n'
                            'echo $n > "$SUBMITS.n"\nprintf "%s\\t%s\\n" "$n" "$*" >> "$SUBMITS"\necho $n\n')
        # squeue: "<id> <name>" lines from $QUEUE; -o %j gives the names alone
        _bin(tmp, "squeue", 'case "$*" in *"%i %j"*) printf "%s" "$QUEUE" ;; *) printf "%s" "$QUEUE" | awk \'{print $2}\' ;; esac\n')

        def run(queue=""):
            if (tmp / "jobs.txt").exists():
                (tmp / "jobs.txt").unlink()
                (tmp / "jobs.txt.n").unlink()
            return subprocess.run(["bash", "-c", 'export PATH="$PWD/bin:$PATH"; bash pace/v2_round17.sh'], cwd=tmp,
                                  env=batch_env(SUBMITS=str(tmp / "jobs.txt"), USER="me", QUEUE=queue),
                                  capture_output=True, text=True)
        r = run("7000 sqfinal\n7001 bttrack2\n7002 btfinal\n")
        assert r.returncode == 0, r.stdout + r.stderr
        rows = [ln.split("\t") for ln in (tmp / "jobs.txt").read_text().splitlines()]
        by = {cmd.split("-J ")[1].split()[0]: (jid, cmd) for jid, cmd in rows}
        assert list(by) == ["p17tests", "p17nl", "p17nlres", "p17met1", "p17met2", "p17metres", "p17ens1", "p17ens2",
                            "p17sys1", "p17sys2", "p17sys3", "p17sys4", "p17final"], list(by)
        i = {k: v[0] for k, v in by.items()}
        c = {k: v[1] for k, v in by.items()}
        assert "gpu" not in c["p17tests"] and "tests.test_round17" in c["p17tests"]
        for j in ("p17nl", "p17met1", "p17met2"):
            assert f"--dependency=afterok:{i['p17tests']}" in c[j] and "--kill-on-invalid-dep=yes" in c[j], j
        assert "labellers nl_v6_pmhs" in c["p17nl"] and "PM2S_TAG" not in c["p17nl"]
        assert f"afterany:{i['p17nl']}" in c["p17nlres"] and "beatdecode nl_v6_pmhs" in c["p17nlres"]
        assert "meters meter_v6_pmhs_s1 && PUBLISH=0 bash pace/v2_jobs.sh trackers meter_v6_pmhs_s1" in c["p17met1"]
        assert "meters meter_v6_pmhs_s2" in c["p17met2"]
        assert f"afterany:{i['p17met1']}:{i['p17met2']}" in c["p17metres"]
        for j in ("p17ens1", "p17ens2"):
            assert f"afterany:{i['p17metres']}" in c[j] and "ENS_KIND=pm2s ENS_NOISE=configs/beat_noise_pm2s_hos.json" in c[j], j
        assert "ensemble meter_pmhs_ens3 none meter_v4_gq_pmhs meter_v6_pmhs meter_v6_pmhs_s1 " in c["p17ens1"]
        assert "ensemble meter_pmhs_ens4 none meter_v4_gq_pmhs meter_v6_pmhs meter_v6_pmhs_s1 meter_v6_pmhs_s2" in c["p17ens1"]
        assert "ensemble meter_v6_pmhs_ens3 none meter_v6_pmhs meter_v6_pmhs_s1 meter_v6_pmhs_s2" in c["p17ens2"]
        want = {"p17sys1": (["p17nlres"], ["nl_v6_pmhs+meter_v4_gq_pmhs"]),
                "p17sys2": (["p17metres"], ["nl_v6+meter_v6_pmhs_s1", "nl_v6+meter_v6_pmhs_s2"]),
                "p17sys3": (["p17ens1"], ["nl_v6+meter_pmhs_ens3", "nl_v6+meter_pmhs_ens4"]),
                "p17sys4": (["p17ens1", "p17ens2", "p17nlres"], ["nl_v6+meter_v6_pmhs_ens3", "nl_v6_pmhs+meter_pmhs_ens4"])}
        for j, (deps, specs) in want.items():
            assert "--dependency=afterany:" + ":".join(i[d] for d in deps) in c[j], (j, c[j])
            for s in specs:   # on ASAP and on Gangqinpu, the release's configuration, only what is missing
                assert c[j].count(f"{s}:tidy,d95,bd,pm,rpm,missing") == 2, (j, s)
            assert "--manifest outputs/system_eval_gangqinpu/manifest.json" in c[j] and "exit $rc" in c[j]
        for j in ("p17nlres", "p17met1", "p17met2", "p17metres", "p17ens1", "p17ens2", "p17sys1", "p17sys2", "p17sys3", "p17sys4"):
            if j != "p17nlres":
                assert 'PM2S_WEIGHTS="$SLURM_SUBMIT_DIR/outputs/runs/pm2s_hos/best.pt" PM2S_TAG=hos' in c[j], j
            assert "--gres=gpu:1" in c[j], j
        sysids = ":".join(i[f"p17sys{k}"] for k in range(1, 5))
        assert f"--dependency=afterany:{sysids}:7000:7002" in c["p17final"], c["p17final"]   # bttrack2 is not a scoring
        assert c["p17final"].count("beyer_dai.py score") == 2 and c["p17final"].count("compare_systems.py") == 2
        assert "gpu" not in c["p17final"]
        assert "PUBLISH=0" in c["p17nl"] and all("publish_model" not in v for v in c.values())
        # nothing else queued: the scoring waits for this round alone
        r = run()
        final = [ln for ln in (tmp / "jobs.txt").read_text().splitlines() if "-J p17final" in ln][0]
        assert final.split("--dependency=afterany:")[1].split()[0].count(":") == 3
        # refusals: queued already; a model not done; PM2S's stored beats missing
        r = run("7100 p17nl\n")
        assert r.returncode == 1 and "queued already" in r.stdout and not (tmp / "jobs.txt").exists()
        (tmp / "outputs/runs/meter_v6_pmhs/status.json").write_text('{"phase": "train"}')
        r = run()
        assert r.returncode == 1 and "meter_v6_pmhs is not done" in r.stdout and not (tmp / "jobs.txt").exists()
        (tmp / "outputs/runs/meter_v6_pmhs/status.json").write_text('{"phase": "done"}')
        (tmp / "data/processed/meter/tracked_train_pm2s_hos.npz").unlink()
        r = run()
        assert r.returncode == 1 and "tracked_*_pm2s_hos.npz" in r.stdout and not (tmp / "jobs.txt").exists()


def test_pairs():
    """compare_systems.py's round 17 pairs: every system named as system_scores.py names it (PM2S_TAG=hos),
    against the release."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import compare_systems as cs
    from system_scores import system_name
    old = {k: os.environ.pop(k, None) for k in ("PM2S_WEIGHTS", "PM2S_TAG")}
    try:
        os.environ.update(PM2S_WEIGHTS="w.pt", PM2S_TAG="hos")

        def name(spec):
            return system_name(None, "meter", "none", spec, delete_above=0.95, tidy=True, beat_decode=True,
                               clean_beats="pm2s", real_beats="pm2s")
        specs = ["nl_v6_pmhs+meter_v4_gq_pmhs", "nl_v6+meter_pmhs_ens3", "nl_v6+meter_pmhs_ens4", "nl_v6+meter_v6_pmhs_ens3",
                 "nl_v6_pmhs+meter_pmhs_ens4", "nl_v6+meter_v6_pmhs", "nl_v6+meter_v6_pmhs_s1", "nl_v6+meter_v6_pmhs_s2"]
        named = {x for p in cs.R17_PAIRS for x in p[:2]}
        for s in specs:
            assert name(s) in named, (s, name(s))
        assert cs.REL_PM == name("nl_v6+meter_v4_gq_pmhs") and sum(p[1] == cs.REL_PM for p in cs.R17_PAIRS) == 8
        assert all(p in cs.PAIRS for p in cs.R17_PAIRS)
    finally:
        for k, v in old.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
