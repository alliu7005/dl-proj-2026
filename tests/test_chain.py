"""Tests for queueing the v6 stages behind each other (AFTER=<Slurm dependency> in pace/v2_data.sh and
pace/v2_btft.sh), pace/v2_data.sh's PM2S arm (in stage 3, or alone with STAGE=pm2s), its whole pieces
(PER_JOB systems a job; STAGE=evals) and its STAGE=extend (with pace/v2_jobs.sh's extend and beatdecode
tasks), run with stand-ins for sbatch, squeue (QUEUED="name=id ..." are the jobs queued; -n takes a
comma-separated list, as Slurm's) and scontrol (calls logged)."""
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
          'for kv in $QUEUED; do name=${kv%%=*}; case ",$n," in *",$name,"*) ;; *) continue ;; esac\n'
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
    assert list(jobs) == ["mtests", "mnl", "mnll", "mmeter", "mmeterl", "mresume"] + EVALS + \
        ["mpmtrack", "mpm", "mpmres", "mpmev1", "mpmev2", "mpmev3", "mfinal"], list(jobs)
    i = {k: v[0] for k, v in jobs.items()}
    assert dep(jobs["mtests"][1]) == "afterok:9001" and "--kill-on-invalid-dep=yes" in jobs["mtests"][1]
    for j in ("mnl", "mnll", "mmeter", "mmeterl", "mpmtrack"):
        assert dep(jobs[j][1]) == f"afterok:{i['mtests']}", j
    assert dep(jobs["mpm"][1]) == f"afterok:{i['mpmtrack']}"
    # the jobs waiting for others to end also need the tests to pass, and are cancelled if they fail
    g = f",afterok:{i['mtests']}"
    assert dep(jobs["mresume"][1]) == f"afterany:{i['mnl']}:{i['mnll']}:{i['mmeter']}:{i['mmeterl']}{g}"
    # mresume tunes each v6 labeller's beat decoding (every v6 system is _bd) before the whole pieces
    assert "beatdecode nl_v6 nl_v6_noaria nl_v6_large" in jobs["mresume"][1]
    assert "trackers meter_v6 meter_v6_s1" in jobs["mresume"][1]
    for j in EVALS:
        assert dep(jobs[j][1]) == f"afterany:{i['mresume']}{g}", j
    assert dep(jobs["mpmres"][1]) == f"afterany:{i['mpm']}{g}"
    for j in ("mpmev1", "mpmev2", "mpmev3"):
        assert dep(jobs[j][1]) == f"afterany:{i['mpmres']}:{i['mresume']}{g}", j
    assert dep(jobs["mfinal"][1]) == "afterany:" + ":".join(i[j] for j in EVALS + ["mpmev1", "mpmev2", "mpmev3"]) + g
    check_specs(jobs)
    for j in jobs:
        assert "--kill-on-invalid-dep=yes" in jobs[j][1], j
    assert sum("9001" in c for _, c in jobs.values()) == 1
    for j in ("mpmtrack", "mpm", "mpmres", "mpmev1", "mpmev2", "mpmev3"):
        c = jobs[j][1]
        assert "outputs/runs/pm2s_hos/best.pt" in c and "PM2S_TAG=hos" in c, j
    assert "track_meter_data.py --trackers pm2s" in jobs["mpmtrack"][1]
    assert "meters meter_v6_pmhs && bash pace/v2_jobs.sh trackers meter_v6_pmhs" in jobs["mpm"][1]
    for j in EVALS:
        assert "PM2S_WEIGHTS" not in jobs[j][1], j   # the Beat This! systems keep the released tracker


EVALS = ["mev1", "mev2", "mev3", "mevl1", "mevl2", "mevl3", "mevn1"]


def check_specs(jobs: dict, pm2s: bool = True):
    """Every v6 system in the whole-piece jobs, two a job, each on ASAP and Gangqinpu, ",missing" added (a job
    run again scores only what it has not); a job fails if either part does."""
    want = {"mev1": ["nl_v6+meter_v4_gq", "nl_v6+meter_v6"], "mev2": ["nl_v6+meter_v6_s1", "nl_v6+meter_v6_ne"],
            "mev3": ["nl_v6+meter_v6_large", "nl_v6+meter_v6_large_s1"],
            "mevl1": ["nl_v6_large+meter_v4_gq", "nl_v6_large+meter_v6"],
            "mevl2": ["nl_v6_large+meter_v6_s1", "nl_v6_large+meter_v6_ne"],
            "mevl3": ["nl_v6_large+meter_v6_large", "nl_v6_large+meter_v6_large_s1"],
            "mevn1": ["nl_v6_noaria+meter_v6_noaria", "nl_gq_mc+meter_v4_gq"]}
    for j, systems in want.items():
        c = jobs[j][1]
        for s in systems:
            assert c.count(f" {s}:tidy,d95,bd,missing") == 2, (j, s)   # ASAP and Gangqinpu
        assert c.count(":tidy,d95,bd,missing") == 4 and "-t 3:00:00" in c and "--gres=gpu:1" in c, j
        assert "|| rc=1" in c and "exit $rc" in c and "--conditions gangqinpu,gangqinpu_real" in c, j
    if pm2s:
        assert jobs["mpmev1"][1].count("nl_v6+meter_v6_pmhs:tidy,d95,bd,pm,rpm,missing") == 2
        assert jobs["mpmev1"][1].count("nl_v6+meter_v4_gq_pmhs:tidy,d95,bd,pm,rpm,missing") == 2
        assert jobs["mpmev2"][1].count("nl_gq_mc+meter_v4_gq_pmhs:tidy,d95,bd,pm,rpm,missing") == 2
        assert jobs["mpmev2"][1].count("nl_v6_large+meter_v6_pmhs:tidy,d95,bd,pm,rpm,missing") == 2
        assert jobs["mpmev3"][1].count("nl_v6_large+meter_v4_gq_pmhs:tidy,d95,bd,pm,rpm,missing") == 2


def test_data_train_without_pm2s_or_after():
    """Without pm2s_hos (or meter_v4_gq_pmhs) the PM2S arm is left out (with a note) and the scoring
    waits for meval alone; without AFTER and before stage 2, nothing is submitted."""
    if shutil.which("bash") is None:
        print("  (skipped: no bash)")
        return
    r, jobs = run("pace/v2_data.sh", DATA_FILES, {"STAGE": "train", "AFTER": "afterok:9001"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PM2S arm left out" in r.stdout
    assert "mpm" not in jobs and len(jobs) == 14
    assert dep(jobs["mfinal"][1]) == "afterany:" + ":".join(jobs[j][0] for j in EVALS) + f",afterok:{jobs['mtests'][0]}"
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
    assert list(jobs) == ["mpmtrack", "mpm", "mpmres", "mpmev1", "mpmev2", "mpmev3"], list(jobs)
    i = {k: v[0] for k, v in jobs.items()}
    assert dep(jobs["mpmtrack"][1]) == "afterok:7418933" and "--kill-on-invalid-dep=yes" in jobs["mpmtrack"][1]
    assert dep(jobs["mpm"][1]) == f"afterok:{i['mpmtrack']}"
    assert dep(jobs["mpmres"][1]) == f"afterany:{i['mpm']},afterok:7418933"
    for j in ("mpmev1", "mpmev2", "mpmev3"):
        assert dep(jobs[j][1]) == f"afterany:{i['mpmres']}:7418938,afterok:7418933", j
    for j in jobs:
        assert "outputs/runs/pm2s_hos/best.pt" in jobs[j][1] and "PM2S_TAG=hos" in jobs[j][1], j
    assert f"update JobId=7418940 Dependency=afterany:7418939,afterany:{i['mpmev1']}:{i['mpmev2']}:{i['mpmev3']}" in calls, calls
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
    assert list(jobs) == ["mpmtrack", "mpm", "mpmres", "mpmev1", "mpmev2", "mpmev3", "mfinal"], list(jobs)
    assert dep(jobs["mpmtrack"][1]) is None and not calls
    assert dep(jobs["mpmev1"][1]) == dep(jobs["mpmev2"][1]) == dep(jobs["mpmev3"][1]) == f"afterany:{jobs['mpmres'][0]}"
    assert dep(jobs["mfinal"][1]) == f"afterany:{jobs['mpmev1'][0]}:{jobs['mpmev2'][0]}:{jobs['mpmev3'][0]}"
    assert "beyer_dai.py score" in jobs["mfinal"][1]
    base = DATA_FILES + [done, "data/processed_pre_v6/x"]
    r, jobs = run("pace/v2_data.sh", base + PM2S_FILES[:2], {"STAGE": "pm2s"})
    assert r.returncode == 1 and "meter_v4_gq_pmhs" in r.stdout and not jobs
    r, jobs = run("pace/v2_data.sh", base + PM2S_FILES, {"STAGE": "pm2s", "QUEUED": STAGE3 + " mpm=5"})
    assert r.returncode == 1 and "submitted" in r.stdout and not jobs
    r, jobs = run("pace/v2_data.sh", base + PM2S_FILES, {"STAGE": "pm2s", "QUEUED": "mpmev2=5"})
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
    for j in ("btmeter", "btmeter2"):   # trained, never published: the whole-piece comparison decides that
        assert "PUBLISH=0 bash pace/v2_jobs.sh meters meter_v6_ft meter_v6_ftm" in jobs[j][1], j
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
        limit, hours = ("7:00:00", "6.5") if name.endswith("full") else ("4:00:00", "3.5")
        assert f"-t {limit}" in c and f"--max-hours {hours}" in c and "--finetune" in c, name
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
    # one resume queued already: kept, the others queued, btprep waits for all of them
    calls = []
    r, jobs = run("pace/v2_btft.sh", files, {"STAGE": "resume", "QUEUED": queued + " ftr0=5",
                                             "RUNNING": "ft01 ft23 ftmfull ftm01 ftm23"}, calls)
    assert r.returncode == 0 and "bt_ft_fold0: its resume is queued already (job 5): kept" in r.stdout
    assert "ftr0" not in jobs and len(jobs) == 8, list(jobs)
    new = ":".join(jobs[j][0] for j in jobs)
    assert calls[0] == f"update JobId=7448960 Dependency=afterany:{new}:5:7448953", calls
    # all of them queued (a second run): nothing new, btprep left as it is
    allq = queued + " ftrfull=11 ftr0=12 ftr1=13 ftr2=14 ftr3=15 ftmrfull=16 ftmr0=17 ftmr1=18 ftmr2=19"
    calls = []
    r, jobs = run("pace/v2_btft.sh", files, {"STAGE": "resume", "QUEUED": allq,
                                             "RUNNING": "ft01 ft23 ftmfull ftm01 ftm23"}, calls)
    assert r.returncode == 0 and not jobs and "nothing to resume" in r.stdout, r.stdout
    assert not [c for c in calls if c.startswith("update")], calls
    # the 2026-12-02 case: the other resumes and btprep (STAGE=use with AFTER) queued, ftmrfull cancelled
    # to resubmit it with more hours: it alone is queued, and btprep waits for it and the kept ones
    calls = []
    rest = "ftr0=12 ftr1=13 ftr2=14 ftr3=15 ftmr0=17 ftmr1=18 ftmr2=19 btprep=30"
    r, jobs = run("pace/v2_btft.sh", files, {"STAGE": "resume", "QUEUED": rest, "RUNNING": "ftr0 ftr1"}, calls)
    assert r.returncode == 0 and list(jobs) == ["ftrfull", "ftmrfull"], list(jobs)
    assert "-t 7:00:00" in jobs["ftmrfull"][1] and "--max-hours 6.5" in jobs["ftmrfull"][1]
    assert dep(jobs["ftmrfull"][1]) is None
    new = f"{jobs['ftrfull'][0]}:{jobs['ftmrfull'][0]}"   # (bt_ft_full unfinished here; finished on PACE)
    assert calls == [f"update JobId=30 Dependency=afterany:{new}:12:13:14:15:17:18:19"], calls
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


V6_DONE = [(f"outputs/runs/{r}/status.json", '{"phase": "done"}') for r in
           ("nl_v6", "nl_v6_large", "nl_v6_noaria", "meter_v6", "meter_v6_s1", "meter_v6_ne", "meter_v6_noaria",
            "meter_v6_large", "meter_v6_large_s1")]
PMHS_DONE = ("outputs/runs/meter_v6_pmhs/status.json", '{"phase": "done"}')


def test_data_evals():
    """STAGE=evals as on 2026-12-02 (meval and mpmeval had scored the release alone: no v6 labeller's beat
    decoding tuned): each labeller's tuned (PUBLISH=0) in its own job, its whole pieces after it, two
    systems a job, ",missing"; the PM2S ones after nl_v6's; mfinal after them all; a pending bteval made
    to wait for nl_v6's. Without the PM2S run: those left out. Refused with whole pieces queued or a
    model not done."""
    if shutil.which("bash") is None:
        print("  (skipped: no bash)")
        return
    files = DATA_FILES + PM2S_FILES + V6_DONE + [PMHS_DONE]
    calls = []
    r, jobs = run("pace/v2_data.sh", files, {"STAGE": "evals", "QUEUED": "btprep=7 bteval=8", "DEP_OF": "7"}, calls)
    assert r.returncode == 0, r.stdout + r.stderr
    assert list(jobs) == ["mbd", "mbdl", "mbdn"] + EVALS + ["mpmev1", "mpmev2", "mpmev3", "mfinal"], list(jobs)
    i = {k: v[0] for k, v in jobs.items()}
    for j, nl in (("mbd", "nl_v6"), ("mbdl", "nl_v6_large"), ("mbdn", "nl_v6_noaria")):
        c = jobs[j][1]
        assert dep(c) is None and f"PUBLISH=0 bash pace/v2_jobs.sh beatdecode {nl}" in c and c.endswith(nl), j
        assert "--gres=gpu:1" in c, j
    for j in ("mev1", "mev2", "mev3"):
        assert dep(jobs[j][1]) == f"afterany:{i['mbd']}", j
    for j in ("mpmev1", "mpmev2", "mpmev3"):   # nl_v6_large's PM2S systems among them: its decoding too
        assert dep(jobs[j][1]) == f"afterany:{i['mbd']}:{i['mbdl']}", j
    for j in ("mevl1", "mevl2", "mevl3"):
        assert dep(jobs[j][1]) == f"afterany:{i['mbdl']}", j
    assert dep(jobs["mevn1"][1]) == f"afterany:{i['mbdn']}"
    assert dep(jobs["mfinal"][1]) == "afterany:" + ":".join(i[j] for j in EVALS + ["mpmev1", "mpmev2", "mpmev3"])
    assert "beyer_dai.py score" in jobs["mfinal"][1]
    for name, (_, c) in jobs.items():
        assert "--kill-on-invalid-dep" not in c, name
    check_specs(jobs)
    assert calls == ["show job 8", f"update JobId=8 Dependency=afterany:7,afterany:{i['mbd']}"], calls
    # without the PM2S run (or meter_v6_pmhs not done): those left out, with a note; no bteval: a note
    r, jobs = run("pace/v2_data.sh", DATA_FILES + V6_DONE, {"STAGE": "evals"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "mpmev1" not in jobs and "PM2S whole pieces left out" in r.stdout and "no bteval pending" in r.stdout
    assert dep(jobs["mfinal"][1]) == "afterany:" + ":".join(jobs[j][0] for j in EVALS)
    # PER_JOB=3: three systems a job
    r, jobs = run("pace/v2_data.sh", DATA_FILES + V6_DONE, {"STAGE": "evals", "PER_JOB": "3"})
    assert r.returncode == 0 and ["mev1", "mev2", "mevl1", "mevl2", "mevn1"] == [j for j in jobs if j.startswith("mev")]
    assert jobs["mev1"][1].count(":tidy,d95,bd,missing") == 6
    # refused: whole pieces queued (by STAGE=evals, or stage 3's), or a model not done
    for q in ("mevl2=5", "meval=5", "mbd=5", "mfinal=5"):
        r, jobs = run("pace/v2_data.sh", files, {"STAGE": "evals", "QUEUED": q})
        assert r.returncode == 1 and "queued already" in r.stdout and not jobs, q
    r, jobs = run("pace/v2_data.sh", DATA_FILES + V6_DONE[1:], {"STAGE": "evals"})
    assert r.returncode == 1 and "outputs/runs/nl_v6 is not done" in r.stdout and not jobs



def test_data_pmlarge():
    """STAGE=pmlarge as on 2026-12-02 (STAGE=evals' PM2S jobs had nl_v6's systems alone): nl_v6_large's two
    PM2S systems in one job, with pm2s_hos, after a queued mbdl or none once its beat_decode.json is there; the
    pending mfinal made to wait for it. Refused a second time, without the PM2S files, a model not done, or
    neither the decoding nor mbdl."""
    if shutil.which("bash") is None:
        print("  (skipped: no bash)")
        return
    bdj = "outputs/runs/nl_v6_large/beat_decode.json"
    files = DATA_FILES + PM2S_FILES + V6_DONE + [PMHS_DONE, bdj]
    calls = []
    r, jobs = run("pace/v2_data.sh", files, {"STAGE": "pmlarge", "QUEUED": "mfinal=9", "DEP_OF": "7"}, calls)
    assert r.returncode == 0, r.stdout + r.stderr
    assert list(jobs) == ["mpmevl1"], list(jobs)
    i, c = jobs["mpmevl1"]
    assert dep(c) is None and "-t 3:00:00" in c and "outputs/runs/pm2s_hos/best.pt" in c and "PM2S_TAG=hos" in c
    for spec in ("nl_v6_large+meter_v6_pmhs", "nl_v6_large+meter_v4_gq_pmhs"):
        assert c.count(spec + ":tidy,d95,bd,pm,rpm,missing") == 2, spec   # ASAP and Gangqinpu
    assert calls == ["show job 9", f"update JobId=9 Dependency=afterany:7,afterany:{i}"], calls
    # mbdl still queued, no decoding yet: after it; no mfinal pending: a note
    r, jobs = run("pace/v2_data.sh", files[:-1], {"STAGE": "pmlarge", "QUEUED": "mbdl=5"})
    assert r.returncode == 0 and dep(jobs["mpmevl1"][1]) == "afterany:5" and "no mfinal pending" in r.stdout
    # refused
    r, jobs = run("pace/v2_data.sh", files, {"STAGE": "pmlarge", "QUEUED": "mpmevl1=5"})
    assert r.returncode == 1 and "queued already" in r.stdout and not jobs
    r, jobs = run("pace/v2_data.sh", files[:-1], {"STAGE": "pmlarge"})
    assert r.returncode == 1 and "STAGE=evals first" in r.stdout and not jobs
    r, jobs = run("pace/v2_data.sh", DATA_FILES + PM2S_FILES[:2] + V6_DONE + [PMHS_DONE, bdj], {"STAGE": "pmlarge"})
    assert r.returncode == 1 and not jobs
    r, jobs = run("pace/v2_data.sh", DATA_FILES + PM2S_FILES + V6_DONE + [bdj], {"STAGE": "pmlarge"})
    assert r.returncode == 1 and "meter_v6_pmhs is not done" in r.stdout and not jobs

def run_jobs(task: list, runs: dict, eval_newer: tuple = (), newer: dict | None = None,
             publish: str = "0", eval_older: tuple = ()) -> tuple[subprocess.CompletedProcess, list]:
    """pace/v2_jobs.sh <task...> in a scratch repo whose outputs/runs/<name>/status.json are ``runs``
    (each with a best.pt; an eval_meter.json newer than it for those in ``eval_newer``, and the file
    ``newer[name]``; one older than it for those in ``eval_older``: evaluated again), python stood in for (its -c calls run for real, the rest logged): (the run, the
    python calls)."""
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
            if newer and name in newer:
                (d / newer[name]).write_text("{}")
            if name in eval_older:
                (d / "eval_meter.json").write_text("{}")
                os.utime(d / "eval_meter.json", (old - 100, old - 100))
        (tmp / "bin").mkdir()
        (tmp / "bin" / "python").write_text('#!/bin/bash\n[ "$1" = -c ] && exec "$REALPY" "$@"\n'
                                            'echo "python $*" >> "$CALLS"\nexit 0\n')
        (tmp / "bin" / "python").chmod(0o755)
        r = subprocess.run([shutil.which("bash"), "-c", 'export PATH="$PWD/bin:$PATH"; bash pace/v2_jobs.sh "$@"', "x"] + task,
                           cwd=tmp, capture_output=True, text=True,
                           env=batch_env(CALLS=str(tmp / "calls.txt"), REALPY=Path(sys.executable).as_posix(), PUBLISH=publish))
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


def test_jobs_beatdecode():
    """pace/v2_jobs.sh beatdecode: a labeller tuned, then evaluated with its decoding (true grid, meter grids);
    one tuned after its best.pt was written left alone; one not finished fails the task."""
    if shutil.which("bash") is None:
        print("  (skipped: no bash)")
        return
    done = '{"phase": "done"}'
    r, calls = run_jobs(["beatdecode", "nl_v6", "nl_v6_large"], {"nl_v6": done, "nl_v6_large": '{"phase": "train"}'})
    assert r.returncode == 1 and "nl_v6_large: skipped, not finished" in r.stdout, r.stdout + r.stderr
    assert [c.split()[1] for c in calls] == ["scripts/tune_beat_decode.py", "scripts/eval_labeller.py",
                                             "scripts/eval_labeller.py"], calls
    assert "--run nl_v6 " in calls[0] and "--beat-decode" in calls[1] and "--grid meter:meter_v4_gq" in calls[2]
    # tuned after its best.pt: nothing to do
    r, calls = run_jobs(["beatdecode", "nl_v6"], {"nl_v6": done}, newer={"nl_v6": "beat_decode.json"})
    assert r.returncode == 0 and "nl_v6: beat decoding tuned already" in r.stdout and not calls, r.stdout + str(calls)


def test_jobs_no_v6_publish():
    """A finished, evaluated run is published (publish_model.py: archived, made the demo's default if not
    worse), but never a v6 one unless PUBLISH=v6: those wait for the whole-piece comparison (2026-12-02:
    the queued btmeter / btmeter2 ran without PUBLISH=0, and read pace/v2_jobs.sh when they start)."""
    if shutil.which("bash") is None:
        print("  (skipped: no bash)")
        return
    done = '{"phase": "done", "step": 80000, "total_steps": 80000}'
    runs = {"meter_v4_gq": done, "meter_v6_ft": done, "meter_v6_ftm": done}
    for publish, want in (("1", ["meter_v4_gq"]), ("v6", ["meter_v4_gq", "meter_v6_ft", "meter_v6_ftm"]), ("0", [])):
        r, calls = run_jobs(["meters", "meter_v4_gq", "meter_v6_ft", "meter_v6_ftm"], runs, publish=publish,
                            eval_older=tuple(runs))   # evaluated before best.pt was: evaluated again
        assert r.returncode == 0, r.stdout + r.stderr
        assert len([c for c in calls if "eval_meter.py" in c]) == 3, calls   # each evaluated
        pub = [c.split("outputs/runs/")[1] for c in calls if "publish_model.py" in c]
        assert pub == want, (publish, pub)
        if publish == "1":
            assert "meter_v6_ft: not published (a v6 model" in r.stdout, r.stdout


def test_meter_recipe():
    """meter_v6_pmhs: round 9's PM2S recipe on the v6 data, tuned with PM2S's errors, tested with its beats
    (and round 17's two more seeds of it). Every v6 meter model runs all 80k steps (--patience 0)."""
    j = (ROOT / "pace" / "v2_jobs.sh").read_text(encoding="utf-8")
    v6 = [ln for ln in j.splitlines() if ln.startswith("    meter_v6") and "echo \"--" in ln]
    assert len(v6) == 11, len(v6)
    for ln in v6:
        assert "--steps 80000 --patience 0" in ln, ln
    line = next(ln for ln in j.splitlines() if ln.strip().startswith("meter_v6_pmhs)"))
    for flag in ("--tracked pm2s", "--beat-noise configs/beat_noise_pm2s_hos.json", "--steps 80000", "--gangqinpu-share 0.5"):
        assert flag in line, flag
    tune = next(ln for ln in j.splitlines() if "|meter_v6_pmhs|" in ln and "--tune" in ln)
    assert "--tune-noise configs/beat_noise_pm2s_hos.json" in tune
    assert "|meter_v6_pmhs_s1|meter_v6_pmhs_s2)" in tune
    runs = next(ln for ln in j.splitlines() if ln.startswith("PM2S_RUNS="))
    assert " meter_v6_pmhs " in runs and " meter_v6_pmhs_s1 " in runs


SEQ_FILES = ["outputs/runs/sf_c128_gq30/best.pt", "outputs/runs/sf_c128_gq30/vocab.json",
             "outputs/runs/sf_c128_gq30/feature_stats.json", ("outputs/runs/sf_c128_gq30/status.json", '{"phase": "done"}')]


def test_data_seq2seq():
    """STAGE=seq2seq (2026-12-03: sf_c128_gq30 copied in from another account): it on ASAP and Gangqinpu with
    Beat This!'s beats (_sb) and with pm2s_hos's (_spm), each job --only-missing on both and failing if either
    does; the scoring after both, and a pending btfinal made to wait for it (a running one left alone). Without
    the PM2S weights: _sb alone. Refused a second time, or with the run folder incomplete or not done."""
    if shutil.which("bash") is None:
        print("  (skipped: no bash)")
        return
    files = DATA_FILES + PM2S_FILES + SEQ_FILES
    calls = []
    r, jobs = run("pace/v2_data.sh", files, {"STAGE": "seq2seq", "QUEUED": "btfinal=9 mfinal=8", "RUNNING": "mfinal",
                                             "DEP_OF": "7"}, calls)
    assert r.returncode == 0, r.stdout + r.stderr
    assert list(jobs) == ["sqsb", "sqpm", "sqfinal"], list(jobs)
    i = {k: v[0] for k, v in jobs.items()}
    sb, pm, fin = jobs["sqsb"][1], jobs["sqpm"][1], jobs["sqfinal"][1]
    for c, spec in ((sb, "sf_c128_gq30:meter:sb"), (pm, "sf_c128_gq30:meter:spm")):
        assert dep(c) is None and "--gres=gpu:1" in c and "-t 8:00:00" in c
        assert c.count("bash pace/v2_jobs.sh systems " + spec) == 2, c   # ASAP, then Gangqinpu
        assert "SYS_ARGS=--only-missing bash pace/v2_jobs.sh systems " + spec in c
        assert ('SYS_ARGS="--manifest outputs/system_eval_gangqinpu/manifest.json --out outputs/system_eval_gangqinpu '
                '--conditions gangqinpu,gangqinpu_real --only-missing" bash pace/v2_jobs.sh systems ' + spec) in c
        assert "|| rc=1" in c and c.rstrip().endswith("exit $rc")
    assert "PM2S_WEIGHTS" not in sb and "outputs/runs/pm2s_hos/best.pt" in pm and "PM2S_TAG=hos" in pm
    assert dep(fin) == f"afterany:{i['sqsb']}:{i['sqpm']}" and "--gres" not in fin
    assert fin.count("beyer_dai.py score") == 2 and fin.count("compare_systems.py") == 2
    assert calls == ["show job 9", f"update JobId=9 Dependency=afterany:7,afterany:{i['sqfinal']}"], calls
    # no PM2S weights: Beat This!'s beats alone, a note
    r, jobs = run("pace/v2_data.sh", DATA_FILES + SEQ_FILES, {"STAGE": "seq2seq"})
    assert r.returncode == 0 and list(jobs) == ["sqsb", "sqfinal"] and "on PM2S's beats left out" in r.stdout
    assert dep(jobs["sqfinal"][1]) == f"afterany:{jobs['sqsb'][0]}"
    # SEQ_NEW: another run
    other = [(f.replace("sf_c128_gq30", "sf_x") if isinstance(f, str) else (f[0].replace("sf_c128_gq30", "sf_x"), f[1]))
             for f in SEQ_FILES]
    r, jobs = run("pace/v2_data.sh", DATA_FILES + other, {"STAGE": "seq2seq", "SEQ_NEW": "sf_x"})
    assert r.returncode == 0 and "systems sf_x:meter:sb" in jobs["sqsb"][1]
    # refused
    for q in ("sqsb=5", "sqfinal=5"):
        r, jobs = run("pace/v2_data.sh", files, {"STAGE": "seq2seq", "QUEUED": q})
        assert r.returncode == 1 and "queued already" in r.stdout and not jobs, q
    r, jobs = run("pace/v2_data.sh", DATA_FILES + SEQ_FILES[1:], {"STAGE": "seq2seq"})
    assert r.returncode == 1 and "no outputs/runs/sf_c128_gq30/best.pt" in r.stdout and not jobs
    r, jobs = run("pace/v2_data.sh", DATA_FILES + SEQ_FILES[:3] + [("outputs/runs/sf_c128_gq30/status.json",
                                                                   '{"phase": "train"}')], {"STAGE": "seq2seq"})
    assert r.returncode == 1 and "is not done" in r.stdout and not jobs


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
