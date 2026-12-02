"""Tests for queueing the v6 stages behind each other (AFTER=<Slurm dependency> in pace/v2_data.sh and
pace/v2_btft.sh), pace/v2_data.sh's PM2S arm (in stage 3, or alone with STAGE=pm2s) and its STAGE=extend
(with pace/v2_jobs.sh's extend task), run with stand-ins for sbatch, squeue (QUEUED="name=id ..." are
the jobs queued) and scontrol (calls logged)."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SBATCH = ('#!/bin/bash\nn=$(( $(cat "$SUBMITS.n" 2>/dev/null || echo 100) + 1 ))\n'
          'echo $n > "$SUBMITS.n"\nprintf "%s\\t%s\\n" "$n" "$*" >> "$SUBMITS"\necho $n\n')
SQUEUE = ('#!/bin/bash\nn="" st=""\nwhile [ $# -gt 0 ]; do case $1 in -n) n=$2; shift ;; -t) st=$2; shift ;; esac; shift; done\n'
          'for kv in $QUEUED; do name=${kv%%=*}; [ "$name" = "$n" ] || continue\n'
          '  r=0; for x in $RUNNING; do [ "$x" = "$name" ] && r=1; done\n'
          '  [ "$st" = PENDING ] && [ $r = 1 ] && continue\n'
          '  [ "$st" = RUNNING ] && [ $r = 0 ] && continue\n'
          '  echo "${kv#*=}"\ndone\nexit 0\n')   # RUNNING="name ...": those are running, the rest pending
SCANCEL = '#!/bin/bash\necho "scancel $*" >> "$CALLS"\nexit 0\n'
SCONTROL = ('#!/bin/bash\necho "$*" >> "$CALLS"\n'
            '[ "$1" = show ] && echo "   JobState=PENDING Dependency=afterany:$DEP_OF(unfulfilled) Reason=Dependency"\n'
            'exit 0\n')


def run(script: str, files: list, env: dict, calls: list | None = None) -> tuple[subprocess.CompletedProcess, dict]:
    """``script`` (pace/...) in a scratch repo holding ``files`` (a path, or (path, its text)); (the run,
    {job name: (id, sbatch args)}); the scontrol calls appended to ``calls``."""
    from tests.batch_env import batch_env
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        (tmp / "pace").mkdir()
        shutil.copy(ROOT / script, tmp / "pace")
        for f in files:
            f, text = f if isinstance(f, tuple) else (f, "x")
            (tmp / f).parent.mkdir(parents=True, exist_ok=True)
            (tmp / f).write_text(text)
        (tmp / "bin").mkdir()
        (tmp / "bin" / "sbatch").write_text(SBATCH)
        (tmp / "bin" / "squeue").write_text(SQUEUE)
        (tmp / "bin" / "scontrol").write_text(SCONTROL)
        (tmp / "bin" / "scancel").write_text(SCANCEL)
        for b in ("sbatch", "squeue", "scontrol", "scancel"):
            (tmp / "bin" / b).chmod(0o755)
        r = subprocess.run([shutil.which("bash"), "-c", f'export PATH="$PWD/bin:$PATH"; bash {script}'], cwd=tmp,
                           env=batch_env(SUBMITS=str(tmp / "jobs.txt"), CALLS=str(tmp / "calls.txt"), USER="me", **env),
                           capture_output=True, text=True)
        jobs = {}
        if (tmp / "jobs.txt").exists():
            for ln in (tmp / "jobs.txt").read_text().splitlines():
                jid, cmd = ln.split("\t")
                jobs[cmd.split("-J ")[1].split()[0]] = (jid, cmd)
        if calls is not None and (tmp / "calls.txt").exists():
            calls += (tmp / "calls.txt").read_text().splitlines()
        return r, jobs


def dep(cmd: str) -> str | None:
    """The job's --dependency (None: waits for nothing)."""
    for a in cmd.split():
        if a.startswith("--dependency="):
            return a.split("=", 1)[1]
    return None


DATA_FILES = ["data/raw/pianocore/metadata.parquet", "data/raw/pianocore/periscope/selection.parquet",
              "data/processed/vocab.json", "data/processed/meter/train_gangqinpu.pkl", "data/raw/gangqinpu/x"]
PM2S_FILES = ["outputs/runs/pm2s_hos/best.pt", "configs/beat_noise_pm2s_hos.json",
              "outputs/runs/meter_v4_gq_pmhs/best.pt"]


def test_data_train_after():
    """STAGE=train with AFTER, before stage 2 has rebuilt the data: submitted all the same; only the
    job that waited for nothing (mtests) waits for AFTER (and is killed if it never can); the rest keep
    their own order; the PM2S arm runs with pm2s_hos and the scoring waits for both evaluations."""
    if shutil.which("bash") is None:
        print("  (skipped: no bash)")
        return
    r, jobs = run("pace/v2_data.sh", DATA_FILES + PM2S_FILES, {"STAGE": "train", "AFTER": "afterok:9001"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert list(jobs) == ["mtests", "mnl", "mnll", "mmeter", "mmeterl", "mresume", "meval",
                          "mpmtrack", "mpm", "mpmres", "mpmeval", "mfinal"], list(jobs)
    i = {k: v[0] for k, v in jobs.items()}
    assert dep(jobs["mtests"][1]) == "afterok:9001" and "--kill-on-invalid-dep=yes" in jobs["mtests"][1]
    for j in ("mnl", "mnll", "mmeter", "mmeterl", "mpmtrack"):
        assert dep(jobs[j][1]) == f"afterok:{i['mtests']}", j
    assert dep(jobs["mpm"][1]) == f"afterok:{i['mpmtrack']}"
    # the jobs waiting for others to end also need the tests to pass, and are cancelled if they fail
    g = f",afterok:{i['mtests']}"
    assert dep(jobs["mresume"][1]) == f"afterany:{i['mnl']}:{i['mnll']}:{i['mmeter']}:{i['mmeterl']}{g}"
    assert dep(jobs["meval"][1]) == f"afterany:{i['mresume']}{g}"
    assert dep(jobs["mpmres"][1]) == f"afterany:{i['mpm']}{g}"
    assert dep(jobs["mpmeval"][1]) == f"afterany:{i['mpmres']}:{i['mresume']}{g}"
    assert dep(jobs["mfinal"][1]) == f"afterany:{i['meval']}:{i['mpmeval']}{g}"
    for j in jobs:
        assert "--kill-on-invalid-dep=yes" in jobs[j][1], j
    assert sum("9001" in c for _, c in jobs.values()) == 1
    for j in ("mpmtrack", "mpm", "mpmres", "mpmeval"):
        c = jobs[j][1]
        assert "outputs/runs/pm2s_hos/best.pt" in c and "PM2S_TAG=hos" in c, j
    assert "track_meter_data.py --trackers pm2s" in jobs["mpmtrack"][1]
    assert "meters meter_v6_pmhs && bash pace/v2_jobs.sh trackers meter_v6_pmhs" in jobs["mpm"][1]
    e = jobs["mpmeval"][1]
    for spec in ("nl_v6+meter_v6_pmhs:tidy,d95,bd,pm,rpm", "nl_v6+meter_v4_gq_pmhs:tidy,d95,bd,pm,rpm",
                 "nl_gq_mc+meter_v4_gq_pmhs:tidy,d95,bd,pm,rpm"):
        assert e.count(spec) == 2, spec   # ASAP and Gangqinpu
    assert "PM2S_WEIGHTS" not in jobs["meval"][1]   # the Beat This! systems keep the released tracker


def test_data_train_without_pm2s_or_after():
    """Without pm2s_hos (or meter_v4_gq_pmhs) the PM2S arm is left out (with a note) and the scoring
    waits for meval alone; without AFTER and before stage 2, nothing is submitted."""
    if shutil.which("bash") is None:
        print("  (skipped: no bash)")
        return
    r, jobs = run("pace/v2_data.sh", DATA_FILES, {"STAGE": "train", "AFTER": "afterok:9001"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PM2S arm left out" in r.stdout
    assert "mpm" not in jobs and len(jobs) == 8
    assert dep(jobs["mfinal"][1]) == f"afterany:{jobs['meval'][0]},afterok:{jobs['mtests'][0]}"
    r, jobs = run("pace/v2_data.sh", DATA_FILES + PM2S_FILES[:2], {"STAGE": "train", "AFTER": "afterok:9001"})
    assert "PM2S arm left out" in r.stdout and "mpm" not in jobs
    r, jobs = run("pace/v2_data.sh", DATA_FILES + PM2S_FILES, {"STAGE": "train"})
    assert r.returncode == 1 and "stage 2 has not rebuilt the data" in r.stdout and not jobs


STAGE3 = "mtests=7418933 mresume=7418938 meval=7418939 mfinal=7418940"


def test_data_pm2s_joins_queue():
    """STAGE=pm2s with stage 3 queued: only the PM2S arm, its tracking behind the queued tests, its whole
    pieces behind the queued mresume (nl_v6); the pending mfinal is made to wait for them too."""
    if shutil.which("bash") is None:
        print("  (skipped: no bash)")
        return
    calls = []
    r, jobs = run("pace/v2_data.sh", DATA_FILES + PM2S_FILES, {"STAGE": "pm2s", "QUEUED": STAGE3,
                                                               "DEP_OF": "7418939"}, calls)
    assert r.returncode == 0, r.stdout + r.stderr
    assert list(jobs) == ["mpmtrack", "mpm", "mpmres", "mpmeval"], list(jobs)
    i = {k: v[0] for k, v in jobs.items()}
    assert dep(jobs["mpmtrack"][1]) == "afterok:7418933" and "--kill-on-invalid-dep=yes" in jobs["mpmtrack"][1]
    assert dep(jobs["mpm"][1]) == f"afterok:{i['mpmtrack']}"
    assert dep(jobs["mpmres"][1]) == f"afterany:{i['mpm']},afterok:7418933"
    assert dep(jobs["mpmeval"][1]) == f"afterany:{i['mpmres']}:7418938,afterok:7418933"
    for j in jobs:
        assert "outputs/runs/pm2s_hos/best.pt" in jobs[j][1] and "PM2S_TAG=hos" in jobs[j][1], j
    assert f"update JobId=7418940 Dependency=afterany:7418939,afterany:{i['mpmeval']}" in calls, calls
    assert "mfinal (job 7418940) now also waits for" in r.stdout


def test_data_pm2s_after_stage3():
    """STAGE=pm2s once stage 3 is over (nl_v6 done): the arm waits for nothing and a new mfinal scores it;
    it refuses without the PM2S files, a second time, or without nl_v6."""
    if shutil.which("bash") is None:
        print("  (skipped: no bash)")
        return
    done = ("outputs/runs/nl_v6/status.json", '{"phase": "done"}')
    calls = []
    r, jobs = run("pace/v2_data.sh", DATA_FILES + PM2S_FILES + [done, "data/processed_pre_v6/x"],
                  {"STAGE": "pm2s"}, calls)
    assert r.returncode == 0, r.stdout + r.stderr
    assert list(jobs) == ["mpmtrack", "mpm", "mpmres", "mpmeval", "mfinal"], list(jobs)
    assert dep(jobs["mpmtrack"][1]) is None and not calls
    assert dep(jobs["mpmeval"][1]) == f"afterany:{jobs['mpmres'][0]}"
    assert dep(jobs["mfinal"][1]) == f"afterany:{jobs['mpmeval'][0]}"
    assert "beyer_dai.py score" in jobs["mfinal"][1]
    base = DATA_FILES + [done, "data/processed_pre_v6/x"]
    r, jobs = run("pace/v2_data.sh", base + PM2S_FILES[:2], {"STAGE": "pm2s"})
    assert r.returncode == 1 and "meter_v4_gq_pmhs" in r.stdout and not jobs
    r, jobs = run("pace/v2_data.sh", base + PM2S_FILES, {"STAGE": "pm2s", "QUEUED": STAGE3 + " mpm=5"})
    assert r.returncode == 1 and "submitted" in r.stdout and not jobs
    r, jobs = run("pace/v2_data.sh", DATA_FILES + PM2S_FILES + ["data/processed_pre_v6/x"], {"STAGE": "pm2s"})
    assert r.returncode == 1 and "nl_v6 not done" in r.stdout and not jobs


BTFT_FILES = ["data/raw/soundfonts/a.sf2", "outputs/beat_this/bt_noasap/final.ckpt",
              "data/processed/meter/train.pkl", "data/processed/meter/train_gangqinpu.pkl",
              "data/processed/meter/train_periscope.pkl", "data/raw/asap_bd/metadata.csv",
              "configs/beat_noise_bt_gangqinpu.json", "outputs/system_eval/manifest.json",
              "outputs/system_eval_gangqinpu/manifest.json"]


def test_btft_after():
    """Each stage of pace/v2_btft.sh queued behind the one before it: the export behind the rebuild
    (the finished base model kept), the ten fine-tunes behind the export, the use stage behind the
    fine-tunes; only the jobs that waited for nothing take AFTER. Without AFTER the checks stay."""
    if shutil.which("bash") is None:
        print("  (skipped: no bash)")
        return
    r, jobs = run("pace/v2_btft.sh", BTFT_FILES, {"STAGE": "train", "AFTER": "afterok:9002"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert list(jobs) == ["btexport"] and dep(jobs["btexport"][1]) == "afterok:9002"
    r, jobs = run("pace/v2_btft.sh", BTFT_FILES, {"STAGE": "finetune", "AFTER": "afterok:9003"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert list(jobs) == ["ftfull", "ft01", "ft23", "ftres", "ftmfull", "ftm01", "ftm23", "ftmres"], list(jobs)
    for j in ("ftfull", "ft01", "ft23", "ftmfull", "ftm01", "ftm23"):
        assert dep(jobs[j][1]) == "afterok:9003" and "--kill-on-invalid-dep=yes" in jobs[j][1], j
    assert dep(jobs["ftres"][1]) == "afterany:" + ":".join(jobs[j][0] for j in ("ftfull", "ft01", "ft23")) + ",afterok:9003"
    assert "--kill-on-invalid-dep=yes" in jobs["ftres"][1] and "--kill-on-invalid-dep=yes" in jobs["ftmres"][1]
    assert "--multitask" in jobs["ftmfull"][1] and "--multitask" not in jobs["ftfull"][1]
    # as queued in the runbook: the fine-tunes' and mresume's end, and the export's and mtests' success
    r, jobs = run("pace/v2_btft.sh", BTFT_FILES, {"STAGE": "use", "AFTER": "afterany:1:2:3,afterok:4:5"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert list(jobs)[0] == "btprep" and dep(jobs["btprep"][1]) == "afterany:1:2:3,afterok:4:5"
    assert "--kill-on-invalid-dep=yes" in jobs["btprep"][1] and "no afterok" not in r.stdout
    assert all("4:5" not in c for name, (_, c) in jobs.items() if name != "btprep")
    r, _ = run("pace/v2_btft.sh", BTFT_FILES, {"STAGE": "use", "AFTER": "afterany:1:2:3"})
    assert r.returncode == 0 and "AFTER has no afterok" in r.stdout
    assert dep(jobs["bttrack0"][1]) == f"afterok:{jobs['btprep'][0]}"
    for j in ("btmeter", "btmeter2", "bteval", "btfinal"):   # cancelled if btprep fails
        d = dep(jobs[j][1])
        assert d.startswith("afterany:") and d.endswith(f",afterok:{jobs['btprep'][0]}"), (j, d)
        assert "--kill-on-invalid-dep=yes" in jobs[j][1], j
    # without AFTER the resume jobs wait for their fine-tunes alone
    r, jobs = run("pace/v2_btft.sh", BTFT_FILES + ["data/processed_pre_v6/x", "data/beat_this_ft/pieces.json"],
                  {"STAGE": "finetune"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "afterok" not in dep(jobs["ftres"][1]) and dep(jobs["ftfull"][1]) is None
    # without AFTER: each stage still refuses to start before the one it needs
    r, jobs = run("pace/v2_btft.sh", BTFT_FILES, {"STAGE": "train"})
    assert r.returncode == 1 and "not built yet" in r.stdout and not jobs
    r, jobs = run("pace/v2_btft.sh", BTFT_FILES + ["data/processed_pre_v6/x"], {"STAGE": "finetune"})
    assert r.returncode == 1 and "pieces.json" in r.stdout and not jobs
    r, jobs = run("pace/v2_btft.sh", BTFT_FILES + ["data/processed_pre_v6/x"], {"STAGE": "use"})
    assert r.returncode == 1 and "stage 2 (finetune) first" in r.stdout and not jobs


FT_QUEUED = ("ftfull=7438796 ft01=7438797 ft23=7438798 ftres=7438799 ftmfull=7438800 ftm01=7438801 "
             "ftm23=7438802 ftmres=7438803 btprep=7448960 mresume=7448953")


def test_btft_resume():
    """STAGE=resume as on 2026-12-01: one resume job per unfinished fine-tune, each after the job training
    it now (ftfull ended: its resume waits for nothing); finished runs skipped; the pending ftres / ftmres
    cancelled, after btprep is made to wait for the new jobs and mresume; a running ftmres waited for
    instead of cancelled; a second run refused."""
    if shutil.which("bash") is None:
        print("  (skipped: no bash)")
        return
    files = BTFT_FILES + ["data/processed_pre_v6/x", "outputs/beat_this/bt_ftm_fold3/final.ckpt"]
    queued = FT_QUEUED.replace("ftfull=7438796 ", "")
    calls = []
    r, jobs = run("pace/v2_btft.sh", files, {"STAGE": "resume", "QUEUED": queued,
                                             "RUNNING": "ft01 ft23 ftmfull ftm01 ftm23"}, calls)
    assert r.returncode == 0, r.stdout + r.stderr
    assert list(jobs) == ["ftrfull", "ftr0", "ftr1", "ftr2", "ftr3", "ftmrfull", "ftmr0", "ftmr1", "ftmr2"], list(jobs)
    assert dep(jobs["ftrfull"][1]) is None
    assert dep(jobs["ftr0"][1]) == dep(jobs["ftr1"][1]) == "afterany:7438797"
    assert dep(jobs["ftr2"][1]) == dep(jobs["ftr3"][1]) == "afterany:7438798"
    assert dep(jobs["ftmrfull"][1]) == "afterany:7438800" and dep(jobs["ftmr2"][1]) == "afterany:7438802"
    assert "bt_ftm_fold3: finished" in r.stdout
    for name, (_, c) in jobs.items():
        assert "-t 4:00:00" in c and "--max-hours 3.5" in c and "--finetune" in c, name
        assert ("--multitask" in c) == name.startswith("ftm"), name
        assert "--kill-on-invalid-dep" not in c, name
    assert "--name bt_ft_fold2 " in jobs["ftr2"][1] and "--fold 2 " in jobs["ftr2"][1]
    new = ":".join(jobs[j][0] for j in jobs)
    assert calls == [f"update JobId=7448960 Dependency=afterany:{new}:7448953", "scancel 7438799 7438803"], calls
    # ftmres already running: the multi-task resumes wait for it too, and it is not cancelled
    calls = []
    r, jobs = run("pace/v2_btft.sh", files, {"STAGE": "resume", "QUEUED": queued,
                                             "RUNNING": "ft01 ft23 ftmfull ftm01 ftm23 ftmres"}, calls)
    assert r.returncode == 0, r.stdout + r.stderr
    assert dep(jobs["ftmr0"][1]) == "afterany:7438801:7438803" and "ftmres (job 7438803) is running" in r.stdout
    assert calls[-1] == "scancel 7438799", calls
    # twice: refused
    r, jobs = run("pace/v2_btft.sh", files, {"STAGE": "resume", "QUEUED": queued + " ftr0=5"})
    assert r.returncode == 1 and "queued already" in r.stdout and not jobs
    # no btprep queued: told how to queue the use stage
    r, jobs = run("pace/v2_btft.sh", files, {"STAGE": "resume", "QUEUED": "ft01=1"})
    assert r.returncode == 0 and "no btprep pending" in r.stdout and len(jobs) == 9


EXT_QUEUED = "mresume=7448953 meval=7448954 mpm=7448956 mpmres=7448957 mpmeval=7448958 mfinal=7448959"


def test_data_extend():
    """STAGE=extend as on 2026-12-01: mext / mextl after the queued mresume, mpmext after mpmres (mpm running,
    with the old --patience 8); the pending meval made to wait for mext / mextl too, mpmeval for mpmext.
    With mpm still pending: no mpmext (it trains with --patience 0). Refused a second time. With stage 3
    over: nothing to wait for, and told to run the whole pieces again."""
    if shutil.which("bash") is None:
        print("  (skipped: no bash)")
        return
    files = DATA_FILES + PM2S_FILES
    calls = []
    r, jobs = run("pace/v2_data.sh", files, {"STAGE": "extend", "QUEUED": EXT_QUEUED, "RUNNING": "mpm",
                                             "DEP_OF": "7448953"}, calls)
    assert r.returncode == 0, r.stdout + r.stderr
    assert list(jobs) == ["mext", "mextl", "mpmext"], list(jobs)
    assert dep(jobs["mext"][1]) == dep(jobs["mextl"][1]) == "afterany:7448953"
    assert dep(jobs["mpmext"][1]) == "afterany:7448957"
    assert "v2_jobs.sh extend meter_v6 meter_v6_s1 meter_v6_ne meter_v6_noaria" in jobs["mext"][1]
    assert "v2_jobs.sh extend meter_v6_large meter_v6_large_s1" in jobs["mextl"][1]
    pm = jobs["mpmext"][1]
    assert "extend meter_v6_pmhs && bash pace/v2_jobs.sh trackers meter_v6_pmhs" in pm
    assert "outputs/runs/pm2s_hos/best.pt" in pm and "PM2S_TAG=hos" in pm and "PM2S_WEIGHTS" not in jobs["mext"][1]
    for name, (_, c) in jobs.items():
        assert "PUBLISH=0" in c and "--gres=gpu:1" in c and "--kill-on-invalid-dep" not in c, name
    ext = f"{jobs['mext'][0]}:{jobs['mextl'][0]}"
    assert calls == ["show job 7448954", f"update JobId=7448954 Dependency=afterany:7448953,afterany:{ext}",
                     "show job 7448958", f"update JobId=7448958 Dependency=afterany:7448953,afterany:{jobs['mpmext'][0]}"], calls
    # mpm still pending: it reads the recipe (--patience 0) when it starts
    calls = []
    r, jobs = run("pace/v2_data.sh", files, {"STAGE": "extend", "QUEUED": EXT_QUEUED, "DEP_OF": "7448953"}, calls)
    assert r.returncode == 0, r.stdout + r.stderr
    assert list(jobs) == ["mext", "mextl"] and "trains with --patience 0" in r.stdout, (list(jobs), r.stdout)
    assert [c.split()[0] for c in calls] == ["show", "update"] and "7448954" in calls[1]
    # twice: refused
    r, jobs = run("pace/v2_data.sh", files, {"STAGE": "extend", "QUEUED": EXT_QUEUED + " mextl=5"})
    assert r.returncode == 1 and "queued already" in r.stdout and not jobs
    # stage 3 over (meter_v6_pmhs trained): waits for nothing; the whole pieces are to be run again
    calls = []
    st = ("outputs/runs/meter_v6_pmhs/status.json", '{"phase": "done", "step": 30000, "total_steps": 80000}')
    r, jobs = run("pace/v2_data.sh", files + [st], {"STAGE": "extend"}, calls)
    assert r.returncode == 0, r.stdout + r.stderr
    assert list(jobs) == ["mext", "mextl", "mpmext"] and all(dep(c) is None for _, c in jobs.values())
    assert "no meval pending" in r.stdout and "no mpmeval pending" in r.stdout and not calls
    # without the PM2S arm's run: no mpmext
    r, jobs = run("pace/v2_data.sh", files, {"STAGE": "extend"})
    assert r.returncode == 0 and list(jobs) == ["mext", "mextl"], list(jobs)


def run_jobs(task: list, runs: dict, eval_newer: tuple = ()) -> tuple[subprocess.CompletedProcess, list]:
    """pace/v2_jobs.sh <task...> in a scratch repo whose outputs/runs/<name>/status.json are ``runs``
    (each with a best.pt; an eval_meter.json newer than it for those in ``eval_newer``), python stood in
    for (its -c calls run for real, the rest logged): (the run, the python calls)."""
    from tests.batch_env import batch_env
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        (tmp / "pace").mkdir()
        shutil.copy(ROOT / "pace" / "v2_jobs.sh", tmp / "pace")
        old = time.time() - 100
        for name, st in runs.items():
            d = tmp / "outputs" / "runs" / name
            d.mkdir(parents=True)
            (d / "status.json").write_text(st)
            (d / "best.pt").write_text("x")
            os.utime(d / "best.pt", (old, old))
            if name in eval_newer:
                (d / "eval_meter.json").write_text("{}")
        (tmp / "bin").mkdir()
        (tmp / "bin" / "python").write_text('#!/bin/bash\n[ "$1" = -c ] && exec "$REALPY" "$@"\n'
                                            'echo "python $*" >> "$CALLS"\nexit 0\n')
        (tmp / "bin" / "python").chmod(0o755)
        r = subprocess.run([shutil.which("bash"), "-c", 'export PATH="$PWD/bin:$PATH"; bash pace/v2_jobs.sh "$@"', "x"] + task,
                           cwd=tmp, capture_output=True, text=True,
                           env=batch_env(CALLS=str(tmp / "calls.txt"), REALPY=Path(sys.executable).as_posix(), PUBLISH="0"))
        calls = (tmp / "calls.txt").read_text().splitlines() if (tmp / "calls.txt").exists() else []
        return r, calls


def test_jobs_extend():
    """pace/v2_jobs.sh extend: an early-stopped run goes on (--resume --extend, its recipe's --patience 0) and
    is evaluated again (its best.pt newer than its evaluation); one that ran all its steps is left alone
    (evaluated after its best.pt: not again); one still training fails the task, untouched."""
    if shutil.which("bash") is None:
        print("  (skipped: no bash)")
        return
    runs = {"meter_v6": '{"phase": "done", "step": 22000, "total_steps": 80000, "best": 0.74, "best_step": 6000}',
            "meter_v6_s1": '{"phase": "done", "step": 80000, "total_steps": 80000, "best": 0.78, "best_step": 68000}',
            "meter_v6_noaria": '{"phase": "train", "step": 30000, "total_steps": 80000, "best": 0.75, "best_step": 10000}'}
    r, calls = run_jobs(["extend", "meter_v6", "meter_v6_s1", "meter_v6_noaria"], runs, eval_newer=("meter_v6", "meter_v6_s1"))
    assert r.returncode == 1, r.stdout + r.stderr
    train = [c for c in calls if "train_meter.py" in c]
    assert len(train) == 1 and "--name meter_v6 " in train[0], calls
    for flag in ("--resume --extend", "--patience 0", "--steps 80000", "--max-hours 7.5"):
        assert flag in train[0], flag
    assert "58000 steps short" in r.stdout and "meter_v6_s1: ran all its steps already" in r.stdout
    assert "meter_v6_noaria: not trained to its end" in r.stdout
    # the stand-in trains nothing: meter_v6's best.pt is older than its evaluation, so it is not evaluated again
    assert not [c for c in calls if "eval_meter.py" in c], calls
    # its best.pt moved (no evaluation newer): evaluated again
    r, calls = run_jobs(["extend", "meter_v6", "meter_v6_s1"], runs, eval_newer=("meter_v6_s1",))
    assert r.returncode == 0, r.stdout + r.stderr
    ev = [c for c in calls if "eval_meter.py" in c]
    assert len(ev) == 1 and "--run meter_v6 " in ev[0] + " ", calls


def test_meter_recipe():
    """meter_v6_pmhs: round 9's PM2S recipe on the v6 data, tuned with PM2S's errors, tested with its beats.
    Every v6 meter model runs all 80k steps (--patience 0)."""
    j = (ROOT / "pace" / "v2_jobs.sh").read_text(encoding="utf-8")
    v6 = [ln for ln in j.splitlines() if ln.startswith("    meter_v6") and "echo \"--" in ln]
    assert len(v6) == 9, len(v6)
    for ln in v6:
        assert "--steps 80000 --patience 0" in ln, ln
    line = next(ln for ln in j.splitlines() if ln.strip().startswith("meter_v6_pmhs)"))
    for flag in ("--tracked pm2s", "--beat-noise configs/beat_noise_pm2s_hos.json", "--steps 80000", "--gangqinpu-share 0.5"):
        assert flag in line, flag
    tune = next(ln for ln in j.splitlines() if "meter_v6_pmhs)" in ln and "--tune" in ln)
    assert "--tune-noise configs/beat_noise_pm2s_hos.json" in tune
    runs = next(ln for ln in j.splitlines() if ln.startswith("PM2S_RUNS="))
    assert " meter_v6_pmhs" in runs


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
