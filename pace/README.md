# Running on PACE ICE

Limits that matter: home 30 GB and scratch 300 GB (check with `pace-quota`); a job gets at most
8 h walltime and 16 GPU hours. Never run training or dataset builds on the login node.

## 0. Get the code onto GitHub

The `model` branch has to be pushed first (commit and push from your own machine).

## 1. One-time setup (login node)

Connect to the GT VPN (GlobalProtect), then `ssh <gtid>@login-ice.pace.gatech.edu` (or use the
dashboard: Files → Open in Terminal).

```bash
cd ~/scratch
git clone -b model https://github.com/alliu7005/dl-proj-2026.git
cd dl-proj-2026
bash pace/setup.sh          # conda env in scratch (~10 min), ASAP clones
```

## 2. Data

**Build it on PACE** (ASAP + PERiScoPe):

```bash
sbatch pace/data.sbatch     # CPU job, ~1 h: PianoCoRe download, build_dataset, integrity checks
```

Then the real ASAP transcriptions (section 4e): `bash pace/real_asap.sh`. Copying another build
of `data/processed` from someone else's machine is not recommended: a build made from different
data can have a different vocabulary, which no existing checkpoint can read.

If the job log says the compute node has no internet, run
`python scripts/fetch_pianocore_meta.py && python scripts/fetch_pianocore.py` on the login node
(after `module load anaconda3 && conda activate dl-proj`) and resubmit.

## 3. Smoke run (GPU, ~30–45 min)

```bash
sbatch pace/smoke.sbatch
squeue -u $USER                     # job status
tail -f slurm-pianoscore-smoke-*.out
```

It checks that torch sees the GPU, runs `tests/test_scoreformer.py`, trains the base model for
1,500 steps (validation every 500), and evaluates 10 test pieces in oracle and chained mode.
What to look for in the log: validation loss falling at each eval, and `note_f1` / `onset_f1`
above zero by step 1,500.

If it stops with "torch can't see the GPU", the node's driver is older than the CUDA 12.8 torch
build in `environment.yml`. Check `driver_version` at the top of the log, then install a matching
build into the env, e.g. `pip install --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu126`.

## 4. Full runs (GPU, up to 8 h each)

```bash
sbatch pace/train.sbatch                                                 # sf_base, 20 epochs
NAME=sf_clean ARGS="--no-noise" sbatch --export=ALL pace/train.sbatch    # clean-input ablation
NAME=s2s ARGS="--arch score2seq" sbatch --export=ALL pace/train.sbatch   # Michael's 10M model, same loop
```

`NAME` and `ARGS` are passed as environment variables with `--export=ALL` (the
`--export=ALL,NAME=..,ARGS=..` form splits at commas, which breaks arguments such as
`--modes guarded,meter`). Each job trains, then runs `scripts/evaluate_pieces.py` (all conditions, oracle/chained/none,
MusicXML for 5 pieces). A run that hits the 8 h limit is resumed by submitting the same command
again (it picks up `outputs/runs/<NAME>/last.pt`).

**Which GPU.** Every GPU job (the `.sbatch` files and the submit scripts) asks for one H100 or
H200, whichever frees up first: `--constraint=HX00`, a node feature both carry (`sinfo -h -o "%G | %f"
| sort -u` lists the features, and `sinfo -h -o "%G %t %D" | grep -i gpu` shows how many nodes of
each are idle / mixed / allocated). It has to be one feature: since November 2026 PACE adds
`&cuda13` to every GPU job's constraint, and Slurm leaves a job whose constraint mixes an OR list
with it (`gpu-h100|gpu-h200&cuda13`) pending forever as `BadConstraints` (`scontrol show job <id> |
grep Features` shows what the job ended up with). Asking for one exact GPU type left jobs waiting
while other fast nodes had free GPUs. Left out on purpose: `gpu-v100` and `gpu-rtx6000` (no bf16:
slower fp32; also only `cuda12`), `gpu-mi210` / `gpu-r9700` (AMD: the CUDA build of torch can't use
them); `gpu-a100` / `gpu-l40s` / `gpu-a40` work at about half the speed, which can push a 45M
training plus its evaluation past the 8 h limit. To choose another (one feature): `GPUS=gpu-a100
bash pace/...sh`, or `sbatch --constraint=gpu-a100 ...`. A job already pending with a constraint
that cannot be met takes a new one in place, keeping its dependencies: `scontrol update
JobId=<id> Features=HX00`.

Short GPU jobs (`pace/v2_round4.sh`: the labellers, about an hour each on an H100, the evaluations and
whole-piece systems) ask for `cuda13` instead, a feature every NVIDIA GPU with bf16 carries (A100,
A40, L40S, H100, H200; not V100 / RTX 6000, not the AMD cards). On 2026-11-23 the H100 / H200
queue was two days deep (`sbatch --test-only ...` gave a start on Nov 26), `cuda13` started the
next morning on an A100. To compare before submitting (nothing is submitted):
`for c in HX00 cuda13; do sbatch --test-only --gres=gpu:1 --constraint=$c -c 8 --mem=48G -t 4:00:00 --wrap=hostname; done`.

## 4b. Post-milestone experiments

```bash
bash pace/overnight.sh          # 1 short CPU check + 4 GPU runs (H100 / H200 / Blackwell)
```

| run | what it tests | compare with |
|---|---|---|
| `sf_small` | time-based encoder at equal size (9.7M vs 10.2M), same recipe | `s2s` |
| `s2s_ctx` | training with corrupted context (`--context-noise 0.5`) | `s2s` |
| `sf_small_ctx` | both | `sf_small`, `s2s_ctx` |
| `sf_base_reg` | 45M model: dropout 0.2, weight decay 0.1, lr 2e-4, 6 epochs | `sf_base` |

`sf_base` overfit: its mean validation loss bottomed out at step 20,000, in the 3rd of 20 epochs
(0.275), and rose to 0.317 by the end. Context noise targets the other milestone finding: in
chained evaluation every model scored below decoding with no context at all, because training only
ever showed it correct context.

Since then, every training run stops early (no validation improvement for 5 epochs, then a 1-epoch
learning-rate cooldown from the best checkpoint; see docs/experiments.md), and every evaluation also
runs the `guarded` mode, so new `pace/train.sbatch` jobs need no extra flags.

## 4c. Re-evaluate and test the regularization

```bash
bash pace/reevaluate.sh         # every finished run: whatever it lacks of all modes on all test sets
sbatch -J simguard -c 4 --mem=16G -t 0:45:00 -o slurm-simguard-%j.out --wrap="source pace/common.sh; python scripts/simulate_guard.py"
```

`reevaluate.sh` submits one `pace/evaluate.sbatch` job per run (evaluation only, merged into the
run's existing results), and only for what the run is missing: `python3 -m src.eval.plan` (standard
library, runs on the login node) compares the requested conditions and modes with the run's
`eval_pieces_best.json`. A result counts only if it has the same guard margin, all performances and
the current `EVAL_VERSION` (`src/eval/plan.py`; bumped whenever decoding changes, which makes every
older result missing, so all modes of a comparison always come from the same code). It skips:

| skipped | why |
|---|---|
| `nothing missing` | every requested result exists (`FORCE=1` recomputes anyway) |
| `training not finished (phase ...)` | `status.json` says `train` / `cooldown`: its `best.pt` is not final (not even with `FORCE=1`) |
| `already being evaluated (job ...)` | an `eval_<run>` job is queued: two would rewrite the same files |

Each submitted job gets `--only-missing` and prints `to compute: ...` at the top of its log. To check
what a run lacks without submitting anything:

```bash
python3 -m src.eval.plan --run s2s --conditions real
```

Two runs separate the causes of `sf_base_reg`'s improvement (it changed dropout, weight decay,
learning rate and run length at once, and stopped one epoch after its best, too early to show
whether its validation loss would climb):

```bash
NAME=sf_base_e6 ARGS="--size base --epochs 6" sbatch --export=ALL pace/train.sbatch
NAME=sf_base_reg20 ARGS="--size base --dropout 0.2 --weight-decay 0.1 --lr 2e-4 --epochs 20" sbatch --export=ALL pace/train.sbatch
```

`sf_base_e6` (original settings, 6 epochs) vs `sf_base_reg`: is the gain just the shorter schedule?
`sf_base_reg20` (regularized, up to 20 epochs): does its validation loss stay near its minimum where
`sf_base`'s climbed? With early stopping it ends 5 epochs after its best plus the cooldown, which
answers the question either way.

## 4d. Bar alignment: context notes, auxiliary metrical head, meter consistency

```bash
bash pace/bar_alignment.sh       # labels + tests on CPU, then 5 GPU runs (H100 / H200 / Blackwell)
```

A CPU job first builds the metrical labels for this data build (`scripts/build_metrical.py`, a few
minutes) and runs the new tests on it; the five training jobs only start if that passes. Every run
trains with early stopping and is then evaluated in all five modes (oracle, chained, none, guarded,
meter).

| run | what it adds to s2s | compare with |
|---|---|---|
| `s2s_c` | 64 context notes before / 32 after each window | `s2s` |
| `s2s_a` | auxiliary metrical head (downbeat + beat phase of every note) | `s2s` |
| `s2s_ca` | both | `s2s_c`, `s2s_a` |
| `s2s_m_ca` | both, 25.9M parameters, dropout 0.2, weight decay 0.1, lr 2e-4 | `s2s_ca` |
| `sf_base_reg_ca` | both, on the regularized 45M Scoreformer (best with the true context, behind without it: bar F1 0.42 vs 0.52 with no context) | `sf_base_reg`, `s2s_ca` |

Every finished run gets the new `meter` mode without retraining (only that mode is decoded and merged
into its results), so all of them can be compared in every mode:

```bash
ARGS="--modes meter" bash pace/reevaluate.sh
```

## 4e. Real transcriptions of the ASAP performances

```bash
bash pace/real_asap.sh           # one GPU job, ~2-4 h; waits until queued training jobs have started
```

Some ASAP performances also exist as audio in MAESTRO. `pace/real_asap.sbatch` downloads only that
audio (range requests, not the 108 GB archive), transcribes it with Transkun V2, and pairs each
transcription with its ASAP score using the same windows, targets and vocabulary as the clean
splits (`scripts/build_transcribed.py`), so every existing checkpoint can use it:

| split | performances | what for |
|---|---|---|
| `test_transcribed` | 24 (21 with audio Transkun was trained on) | the "real" test condition, on the same windows as the baselines' real-transcription numbers; `real_unseen_audio` reports the 3 unseen ones |
| `train_transcribed` | 85, audio Transkun never trained on | real errors paired with ASAP scores, mixed into training |
| `val_transcribed` | 22, same rule | an extra validation set |

This adds about 1% to the real-transcription training data (PERiScoPe has 6,714 performances); its
main value is the real test condition comparable with the baselines. Training runs that start
after it exists mix `train_transcribed` in and validate on `val_transcribed` too (each run's
`config.json` records its data under `"data"`), which is why the script waits until every queued
or running training job has started: a batch already in the queue keeps training on the same data.
When every job has finished, add the real condition to every run that does not have it yet
(evaluations that ran after the split existed already include it, and are skipped):

```bash
ARGS="--conditions real" bash pace/reevaluate.sh
```

## 4f. Beats as an input

```bash
bash pace/beats.sh                   # ground-truth beats + tests (CPU), Beat This! + noise fit (GPU), 3 runs
STAGE=beat-runs bash pace/beats.sh   # only the two beat runs, from scratch, on the beats and the
                                     # configs/beat_noise.json already there (after a refit)
```

| job / run | what | waits for |
|---|---|---|
| `beatprep` (CPU) | `scripts/build_beats.py --check`: ground-truth beats for every split, compared with the ASAP annotations; the beat, plan and pipeline tests on this data build | - |
| `beattrack` (GPU, `pace/track_beats.sbatch`) | installs Beat This!, tracks the MAESTRO audio of test / train / val _transcribed with the held-out fold models, fits `configs/beat_noise.json` | `beatprep` |
| `sf_base_reg_ca_r` | the best model's recipe with the real-transcription data (new in these runs): the control | `beatprep` |
| `sf_base_reg_cab` | the same + `--beats` | `beattrack` |
| `s2s_m_cab` | the runner-up (25.9M Score2Seq) + `--beats` | `beattrack` |
| `eval_<run>` | the new `piece` mode for every finished run (`pace/reevaluate.sh`) | the three trainings have started |

`sf_base_reg_cab` vs `sf_base_reg_ca_r` is the effect of the beats alone (same data, same recipe);
`sf_base_reg_ca_r` vs `sf_base_reg_ca` the effect of the real-transcription data. Compare everything
with `python3 scripts/compare_runs.py` (it shows the beat-only conditions too).

`configs/beat_noise.json` is committed (fitted from the first beattrack run's beats). A refit after
a change to the error model needs no GPU: copy the beats back
(`tar czf ~/scratch/beats_files.tgz data/processed/*_transcribed/beats_*` on PACE, scp, `tar xzf`),
run `python scripts/fit_beat_noise.py` and commit the file; on PACE, `git pull` (remove the
untracked `configs/beat_noise.json` beattrack wrote first), then restart the beat runs with
`STAGE=beat-runs bash pace/beats.sh`: it refuses while their run directories exist (they would
resume with the errors they started with), so cancel their jobs and `rm -rf` them first. The
training log's first line names the run (`run: <name>`).

## 4g. Time-signature search

```bash
bash pace/tsearch.sh               # the new decoding modes on the best models + 3 runs
```

| job / run | what | starts |
|---|---|---|
| `eval_<run>@<condition>` | `ts_true`, `tsearch`, `tsearch_beat` (docs/experiments.md: time-signature search) for `sf_base_reg_cab` and `s2s_m_cab` on real, clean, PERiScoPe, real_gt_beats: one job per test set (`PER_CONDITION=1 bash pace/reevaluate.sh`, 3 h each) | at once |
| `sf_base_reg_cab_s1` | the best recipe, seed 1: how much one run differs from the next | queued after those |
| `sf_base_reg_cabx` | the best recipe with exact beats in training, the real transcriptions too | " |
| `sf_base_reg_cab_c128` | the best recipe with 128 / 64 context notes | " |
| `eval_<run>@<condition>` | the remaining test sets of both, and `ts_true` / `tsearch` for `sf_base_reg_ca` (no beats) | once the trainings have started |

Each training evaluates itself afterwards with every mode; whatever its 8 h does not reach, and a
run that has to be resubmitted to finish training, the next morning:

```bash
PER_CONDITION=1 bash pace/reevaluate.sh sf_base_reg_cab_s1 sf_base_reg_cabx sf_base_reg_cab_c128
```

(A training that stopped at the time limit: resubmit it with the same NAME / ARGS as in
`pace/tsearch.sh`; it resumes from `last.pt`.) Compare with `python3 scripts/compare_runs.py`: the new
"Time-signature search per test set" tables put meter, ts_true, tsearch and tsearch_beat side by side.

## 4h. Beyer & Dai (Baseline 3) and the system-level comparison

```bash
bash pace/bd_setup.sh        # once, on the login node (~10 min): env bd311, their code, checkpoint
bash pace/system_eval.sh     # sysinputs (CPU) -> sys_<run> + bdpredict (GPU) -> sysscore (CPU)
```

`bd_setup.sh` ends with a smoke test (their code imports; MUSTER of a score against itself is 0).
`system_eval.sh` runs our systems (`RUNS="run:mode ..."`, default `sf_base_reg_cab:meter
sf_base_reg_cab:tsearch_beat s2s_m_cab:meter`) and theirs on the same whole-piece inputs and scores
everything with their metrics: `outputs/system_eval/results.md`, with their paper's Table 3 row next to
the clean results to check the reproduction. Bring it back with
`scp -r <gtid>@login-ice.pace.gatech.edu:~/scratch/dl-proj-2026/outputs/system_eval/results.md outputs/system_eval/`.

## 4i. v2 Phase 1: the note labeller with the true grid

```bash
bash pace/labeller.sh        # labelprep (CPU: labels + true grids for every split, then the label
                             # tests) -> nl_base + nl_large (GPU: train, then evaluate every test set)
```

`pace/train_labeller.sbatch` trains one labeller and evaluates it (`scripts/eval_labeller.py`, mode
`grid_true`); resubmitting the same NAME / ARGS resumes from `last.pt`, and a finished run only
evaluates. The comparison: `python3 scripts/compare_runs.py`, section "Note labeller (v2) per test set".

## 4j. v2 Phases 2 + 3: the meter model, and the labeller on its grids

```bash
bash pace/meter.sh           # metprep (CPU: whole performances, ASAP + PERiScoPe, the alignment check,
                             # tests) -> met_<meter> (GPU: train, tune the decoder, evaluate, save grids)
                             # + metev_meter_base -> v2_<labeller>@<meter> (GPU: labellers on the grids)
SKIP_PREP=1 bash pace/meter.sh                # the data is built already
METERS="meter_v2" LABELLERS="nl_base" LARGE_ON="" bash pace/meter.sh   # a subset
```

The second round (the first, `meter_base`, got a third of the test bars' time signatures right):
`meter_v2` (PERiScoPe's 971 works added, the note encoder, augmentation, longer chunks),
`meter_v2_s1` (seed 1), `meter_v2_nonote` (no note encoder), `meter_v2_asap` (no PERiScoPe), each
trained for up to 30k steps (early stopping on validation downbeat F + time signature), then
`eval_meter.py --tune`; `metev_meter_base` re-evaluates the first model with a tuned decoder and on
the PERiScoPe test. `nl_base` labels every meter model's grids, `nl_large` those of `meter_v2` and
`meter_base` (`LABELLERS`, `LARGE_ON`), on clean, synthetic, real and periscope.

The `v2_*` jobs also wait for any `labeller` job still queued or running, so submit this whenever.
`metprep` prints how well the alignment-derived ground truth matches ASAP's annotations
(`data/processed/meter/check.json`). `outputs/runs/<meter>/eval_meter.json` has each grid's beat /
downbeat F and time-signature accuracy next to the tracker's own, with the untuned decoder's and
per-piece numbers, the time-signature confusions (`meter_scores_<condition>.json`: per performance);
`decode.json` the tuned decoder. `python3 scripts/compare_runs.py` tables the meter models ("Meter
models (v2)") and puts each labeller's true-grid
and meter-grid results side by side ("Note labeller (v2)").

## 4j2. Rebuild the data with the 2026-11-22 fixes

The sweep of 2026-11-22 (docs/experiments.md, "Repo sweep") fixed three errors in how scores become training
data: ties in chords, pickups, and one piece in both train and val. They take effect once the data
is rebuilt:

```bash
bash pace/rebuild.sh                  # one CPU job (up to 8 h); the data in use is kept as data/processed_pre1122
AFTER=<its job id> bash pace/v2.sh    # 4k on the rebuilt data, starting when the rebuild has succeeded
```

The rebuild keeps the vocabulary (same token ids: every checkpoint reads the new data) and the
feature scaling, reuses the transcriptions and Beat This!'s tracked beats, and builds everything
that depends on the scores again (windows and targets, real-transcription splits, metrical labels,
annotated beats, note labels, meter data), then runs the data tests. To go back:
`rm -rf data/processed && mv data/processed_pre1122 data/processed`.

## 4k. v2, third round: the whole system end to end

After 4j (its data and runs) and 4h (`pace/bd_setup.sh`, `pace/system_eval.sh` once: the manifest and
Beyer & Dai's predictions):

```bash
bash pace/v2.sh                       # wave 1 (8 jobs); its last job submits wave 2 when the rest has finished
bash pace/v2.sh wave2                 # wave 2 by hand, if that job could not submit it (see its slurm-v2next log)
SKIP_SYSTEM=1 bash pace/v2.sh         # without the whole-piece comparison
METERS="meter_v3" METER_GROUPS="meter_v3" NEW_NLS="nl_base_gn" SYSTEMS="nl_base_gn+meter_v3" SEQ_SB="" bash pace/v2.sh   # a subset
```

PACE limits how many jobs a user may have submitted at once (a submission over the limit fails with
`QOSMaxSubmitJobPerUserLimit`), so models share GPU jobs and the batch comes in two waves of at most
8 jobs, each wave submitted when the one before has finished. `pace/v2_jobs.sh` does each job's work.
A job waiting on another's success is cancelled if that one fails (`--kill-on-invalid-dep=yes`), so
the waves never wait forever.

| wave | job | what | waits for |
|---|---|---|---|
| 1 | `v2tests` | the test suites, on PACE's Python (CPU) | - |
| 1 | `met_<a>+<b>` (x2 per group) | two meter models side by side on one GPU (`METER_GROUPS`: `meter_v3`+`_s1`, `_s2`+`_large`): no note encoder, up to 60k steps, 7.5 h per job; the second job resumes the first, then tunes the decoder and evaluates each model. It fails unless both are trained and evaluated | `v2tests` (2nd: the 1st) |
| 1 | `labellers` | `nl_base_gn` and `nl_base_gn_s1` (`--grid-noise 0.8`) side by side, then each on the true grid | `v2tests` |
| 1 | `v2grids` | the earlier meter models' grids decoded again (the fixed decoder), the oracle grids, then Beat This! on the clean test MIDI rendered to audio, each piece with the fold model that never heard it -> `outputs/system_eval/beats_synth.npz` (+ `.json`: its beat F next to the real audio's) (CPU) | `v2tests` |
| 1 | `v2next` | submits wave 2 | all of wave 1 (finished or not) |
| 2 | `evals_<nl>` (x3) | each labeller (`nl_base`, then also `nl_large`; the two new ones) on the true grid and every grid (the oracle, `meter_v2_nonote`, the new meter models), every test set | - |
| 2 | `sys_v2` | v2 on the whole test pieces (`SYSTEMS`; a system whose models are not finished is skipped) | the `evals_*` jobs |
| 2 | `sys_seq_a`, `sys_seq_b` | `sf_base_reg_cab` and `sf_base_reg_cab_c128` with the rendered-MIDI beats on clean MIDI, and the seq2seq systems scored before written again with the current export (spelling, overflow, per-bar fallbacks; the 4 real pieces they had no score for) | - |
| 2 | `v2final` | the onset-scale F1 for every run's saved predictions and `outputs/compare`, then every system in `outputs/system_eval` rated with Beyer & Dai's metrics -> `results.md` | all of wave 2 (finished or not) |

The meter runs take the longest (up to 16 h each; each model logs to `slurm-met_<run>-<job>.log`).
A meter pair not finished after its two jobs is continued with
`sbatch --gres=gpu:1 -c 16 --mem=120G -t 8:00:00 --wrap="source pace/common.sh; bash pace/v2_jobs.sh meters <a> <b>"`
(it resumes from `last.pt`), then `bash pace/v2.sh wave2`. A piece whose score cannot be written keeps
`<slug>.tokens.txt` and `<slug>.error.txt` in `outputs/system_eval/<system>/<condition>/`.

To bring everything back (PACE, then Windows):

```bash
cd ~/scratch/dl-proj-2026 && tar czf v2_round3.tgz outputs/compare outputs/system_eval/results.md outputs/system_eval/results.json outputs/system_eval/beats_synth.json outputs/system_eval/*/summary.json outputs/system_eval/*/*/*.error.txt outputs/system_eval/*/*/*.tokens.txt outputs/runs/meter_*/*.json outputs/runs/meter_*/log.csv outputs/runs/nl_*/*.json outputs/runs/nl_*/log.csv 2>/dev/null; ls -la v2_round3.tgz
```

```powershell
scp <gtid>@login-ice.pace.gatech.edu:~/scratch/dl-proj-2026/v2_round3.tgz .
```

```powershell
tar xzf v2_round3.tgz
```

## 4l. v2, fourth round: rhythm and the written score

After 4k (docs/experiments.md, "Fourth round"):

```bash
bash pace/v2_round4.sh                # 8 jobs
```

| job | what | waits for |
|---|---|---|
| `r4tests` | the test suites, on PACE's Python (CPU) | - |
| `r4lab` | `nl_base_gn_f1` (checkpoint kept and training stopped on validation onset F1, `--select onset_f1`) and `nl_base_gn1_f1` (the same, every training window on the tracker-timed grid, `--grid-noise 1`) side by side, then each on the true grid | `r4tests` (cancelled if they fail) |
| `r4tempo` | `meter_v3_tp`: `meter_v3`'s checkpoint (linked) with its decoder tuned again, the written-tempo prior included (`eval_meter.py --tune --tempo-prior`), evaluated, its grids saved (CPU) | `r4tests` (cancelled if they fail) |
| `r4evals` | the new labellers and `nl_base_gn` on the true grid, the oracle grid, `meter_v3` and `meter_v3_tp`, every test set | `r4lab`, `r4tempo` (finished or not) |
| `r4sys_a`, `r4sys_b` | v2 on whole pieces with the new models (`SYS_A`, `SYS_B`), the last of each with every change (`:tidy,d95`) | `r4lab`, `r4tempo` (finished or not) |
| `r4sys_c` | the round-3 system tidied (`:tidy`), at `:d95` and `:keepall` (`:missing`: what the threshold job wrote is kept), then the beat ablation (`ABLATION` on the clean test MIDI with the real recordings' beats, `outputs/system_eval_ablation`) | `r4tests` (cancelled if they fail) |
| `r4final` | `outputs/compare`, every system rated with Beyer & Dai's metrics (`outputs/system_eval/results.md`), the ablation on its shared pieces (`outputs/system_eval_ablation/results.md`) | all of the above (finished or not) |

A v2 system spec takes options after a colon, comma-separated (`pace/v2_jobs.sh systems`): `tidy`,
`d<percent>` (e.g. `d95`), `keepall`, `missing`. The labellers take about an hour each, the tempo
tuning about one on CPU, each whole-piece system about 25 minutes: the batch takes about half a day.

To bring everything back (PACE, then Windows):

```bash
cd ~/scratch/dl-proj-2026 && tar czf v2_round4.tgz outputs/compare outputs/system_eval/results.md outputs/system_eval/results.json outputs/system_eval/*/summary.json outputs/system_eval/*/*/*.error.txt outputs/system_eval/*/*/*.tokens.txt outputs/system_eval_ablation/results.md outputs/system_eval_ablation/results.json outputs/system_eval_ablation/*/summary.json outputs/runs/meter_v3_tp/*.json outputs/runs/nl_*/*.json outputs/runs/nl_*/log.csv slurm-r4*.out slurm-labeller_*.log 2>/dev/null; ls -la v2_round4.tgz
```

```powershell
scp <gtid>@login-ice.pace.gatech.edu:~/scratch/dl-proj-2026/v2_round4.tgz .
```

```powershell
tar xzf v2_round4.tgz
```

## 4m. The release

After 4l (docs/experiments.md, "Fourth round: results"):

```bash
bash pace/v2_release.sh               # 3 jobs
```

| job | what | waits for |
|---|---|---|
| `reltests` | the test suites, including the release's (CPU) | - |
| `relsys` | v2 on whole pieces in the released configuration (`nl_base_gn+meter_v3_tp:tidy,d95`), the same at `d80`, and with the labeller's second seed | `reltests` (cancelled if they fail) |
| `relfinal` | `models/` (`scripts/export_models.py`: each model without its optimizer state, its training vocabulary, the tempo-prior decoder, the model card, a manifest with sha256 sums; loaded once to check it), every system rated with Beyer & Dai's metrics, the paired comparisons (`outputs/system_eval/paired.md`) | `relsys` (finished or not) |

About 1.5 hours. `relfinal`'s log lists each model's size and ends with `wrote models (... MB)`;
if it shows a traceback instead, `models/` is left as it was (the export builds in
`models.partial/` and only replaces `models/` once the release loads).

**Upload** (from PACE: the models are already there). Once, a Hugging Face account and a token
with write access (huggingface.co, Settings, Access Tokens):

```bash
cd ~/scratch/dl-proj-2026 && module load anaconda3 && conda activate dl-proj && hf auth login
```

```bash
cd ~/scratch/dl-proj-2026 && module load anaconda3 && conda activate dl-proj && python scripts/download_models.py --check && python scripts/upload_models.py --repo dat-dev/scoreformer
```

`--private` keeps the repo to you (and an organization's members). The upload is tagged with the
release's name (`v2-round4`), so `download_models.py --revision v2-round4` always gets this
version. `HF_REPO` in `src/release.py` names this repo, so anyone gets the models with
`python scripts/download_models.py`.

**Publishing as training finishes (since 2026-11-26).** The `hf auth login` above, once, is all
it needs. Every run a job of `pace/v2_jobs.sh` finishes (meter models once evaluated, labellers,
seq2seq) goes to the repo through `scripts/publish_model.py`: kept under `runs/<run>/`, and made
the default of its folder when it scores at least as well as the one there on their shared test
sets. The demo then pulls it. A failed upload never fails a job. `PUBLISH=0 bash pace/<batch>.sh`
publishes nothing. By hand, for a run finished before:

```bash
cd ~/scratch/dl-proj-2026 && module load anaconda3 && conda activate dl-proj && python scripts/publish_model.py --run outputs/runs/meter_v4_gq
```

**The PM2S release (2026-12-03):** v2 on our retrained PM2S's beats (`docs/experiments.md`, "v6 on
PM2S's beats"). PM2S's weights have their own folder (`pm2s/`), and a meter model for PM2S's beats is
made the default only once that folder holds the PM2S run it was trained on, so the order matters:
`pm2s_hos` first (it fills the empty folder), then `nl_v6` and `meter_v4_gq_pmhs` with `--force` (the
whole pieces chose them: the gate's component scores do not, `nl_v6`'s onset F1 being 0.002 below
`nl_gq_mc`'s and the meter's scores being on other beats). Each with `--dry-run` first says what it
would do. The other v6 runs go up archived only (`--no-promote`: under `runs/`, not served).

To bring the results back (PACE, then Windows):

```bash
cd ~/scratch/dl-proj-2026 && tar czf v2_release.tgz outputs/system_eval/results.md outputs/system_eval/results.json outputs/system_eval/paired.md outputs/system_eval/*/summary.json models/manifest.json slurm-rel*.out 2>/dev/null; ls -la v2_release.tgz
```

```powershell
scp <gtid>@login-ice.pace.gatech.edu:~/scratch/dl-proj-2026/v2_release.tgz .
```

```powershell
tar xzf v2_release.tgz
```

## 4n. v2, fifth round: the note-value level (overnight)

After 4l (docs/experiments.md, "Fifth round"). With 4m: run the release first, then this with its
last job id, so the final scoring comes after both (3 + 4 = 7 jobs):

```bash
bash pace/v2_release.sh                       # prints 3 job ids; the last is relfinal
```

```bash
AFTER=<relfinal's job id> bash pace/v2_level.sh
```

| job | what | waits for |
|---|---|---|
| `lvtests` | the test suites (CPU) | - |
| `lvtrain` | `meter_v3_th` (a written-tempo head on `meter_v3`'s frozen trunk) and `meter_v3_ft` (`meter_v3` fine-tuned with it) side by side, then each tuned with the level choice and evaluated | `lvtests` (cancelled if they fail) |
| `lvsys` | `scripts/level_experiments.py` on `meter_v3_tp` (the priors and the labeller, every validation and test set), `nl_base_gn` on both new grids, v2 on whole pieces with each (`:tidy,d95`) | `lvtrain` (finished or not) |
| `lvfinal` | `outputs/compare`, every system rated with Beyer & Dai's metrics, `outputs/system_eval/paired.md` | `lvsys` and `AFTER` (finished or not) |

The training takes about 3 hours, the evaluations and systems about 2, the scoring about 1. To
bring it back (PACE, then Windows):

```bash
cd ~/scratch/dl-proj-2026 && tar czf v2_level.tgz outputs/compare outputs/system_eval/results.md outputs/system_eval/results.json outputs/system_eval/paired.md outputs/system_eval/*/summary.json outputs/level_experiments outputs/runs/meter_v3_th/*.json outputs/runs/meter_v3_th/log.csv outputs/runs/meter_v3_ft/*.json outputs/runs/meter_v3_ft/log.csv outputs/runs/nl_base_gn/eval_pieces_best.json slurm-lv*.out slurm-met_meter_v3_*.log 2>/dev/null; ls -la v2_level.tgz
```

```powershell
scp <gtid>@login-ice.pace.gatech.edu:~/scratch/dl-proj-2026/v2_level.tgz .
```

```powershell
tar xzf v2_level.tgz
```

## 4o. v2, sixth round: Gangqinpu, Beat This! vs PM2S vs both, beat times from the notes

After 4n (docs/experiments.md, "Sixth round"). What it does, in short:
- **Gangqinpu** (~18k web piano recordings of many genres, Transkun transcriptions aligned to scores)
  becomes half of every meter-model training batch.
- **Three meter models** alike but for the beat tracker(s) they read: `meter_v4_gq` (Beat This!),
  `meter_v4_gq_pm` (PM2S, beats from the notes) and `meter_v4_gq_both` (Beat This! with PM2S's beats
  as evidence). Each trains on its trackers' real beats in half of the draws that have them, and on
  their simulated errors (fitted on real output, not guessed) in the rest.
- **Beat times from the notes** (snap / fill after decoding) on the release's meter model.

**Before you start** (once; on the login node, from `~/scratch/dl-proj-2026`):
1. `git pull` (the `model` branch).
2. Earlier rounds' outputs must be there: `outputs/runs/meter_v3/best.pt`, `outputs/runs/meter_v3_tp/decode.json`,
   `outputs/system_eval/manifest.json` and Beyer & Dai's setup (`~/scratch/beyer_dai`, section 4h). The script
   stops with a message if one is missing.
3. Accept the dataset's licence at https://huggingface.co/datasets/Wayne42/gangqinpu (CC BY-NC-SA 4.0,
   non-commercial; tick both boxes), with the Hugging Face account whose token you use below.
4. Log in with the cache the jobs use (`hf` comes from the project environment; a token with read
   access, from huggingface.co -> Settings -> Access Tokens):
   ```bash
   module load anaconda3; eval "$(conda shell.bash hook)"; conda activate dl-proj
   HF_HOME=$HOME/scratch/.cache/huggingface hf auth login      # older huggingface_hub: huggingface-cli login
   ```
5. The recordings (not in the dataset; `scripts/fetch_gangqinpu_audio.py` fetches them from the URLs
   it lists, on gangqinpu.com's file host) belong to that site and its uploaders: look at its terms
   first. They are fetched at one request a second, for this project only, never redistributed.
   `AUDIO_TRAIN=0` fetches no training recordings (validation and test only), `AUDIO_TRAIN=<n>` n.

**Space and time.** About 13 GB on scratch (~660 MB of Parquet, ~12 GB of MP3s at the default
`AUDIO_TRAIN=3000`, plus the built data). End to end about 1.5-2 days if jobs start promptly:
`gqdata` 3-6 h (mostly the recordings), `gqtrack` 2-5 h, training 2 x 8 h, `gqeval` 5-7 h,
`gqfinal` ~1 h; `gqrefine` runs alongside from the start and is back within ~8 h.

```bash
bash pace/v2_gangqinpu.sh                    # 8 jobs (PACE's limit per batch); SNAP=0.05 FILL=0.25
AUDIO_TRAIN=0 bash pace/v2_gangqinpu.sh      # without training recordings (validation and test still)
```

| job | what | waits for |
|---|---|---|
| `gqtests` | the test suites (CPU) | - |
| `gqdata` | Gangqinpu's Parquet downloaded (`scripts/fetch_gangqinpu.py`, ~660 MB, pinned revision), its meter data built (`build_meter_data.py --gangqinpu ... --gangqinpu-only`: `train/val/test_gangqinpu.pkl`, `gangqinpu_report.json` says what the filters dropped), PM2S's errors fitted on it (`scripts/fit_pm2s_noise.py` -> `configs/beat_noise_pm2s.json`), `meter_v3_tp` evaluated on its test set; then the recordings downloaded (`scripts/fetch_gangqinpu_audio.py`: every validation and test one and `AUDIO_TRAIN` = 3,000 training ones, ~12 GB, 1 request/s, a few hours; resumable, a failed file skipped) | `gqtests` (cancelled if they fail) |
| `gqtrack` | Beat This! on the recordings and PM2S on the notes (Gangqinpu, and PM2S on PERiScoPe): their beats stored per performance for training and testing (`scripts/track_meter_data.py` -> `data/processed/meter/tracked_*.npz`); `tracked_report.json` compares the two trackers on the same recordings; Beat This!'s errors on Gangqinpu fitted from its real beats (`fit_pm2s_noise.py --from-stored beat_this` -> `configs/beat_noise_bt_gangqinpu.json`: its off-beat rate on this music, measured) | `gqdata` (cancelled if it fails) |
| `gqrefine` | `meter_v3_tp_rf` (snap + fill), `meter_v3_tp_fill` (fill only), `meter_oracle_rf`: the grids' beat times taken from the notes (`v2_jobs.sh refine`), `nl_base_gn` on them, v2 on whole pieces with the two refined decoders (`:tidy,d95`); PM2S's beats against Beat This!'s (`scripts/compare_beats.py` -> `outputs/system_eval/beats_compare.md`), the release with PM2S's beats on clean MIDI and the transcriptions (`:tidy,d95,pm,rpm`) | `gqtests` (cancelled if they fail) |
| `gqtrain`, `gqtrain2` | Three meter models alike but for the tracker(s) they read: `meter_v4_gq` (Beat This!), `meter_v4_gq_pm` (PM2S) and `meter_v4_gq_both` (Beat This!, with PM2S's beats as evidence: `--aux pm2s`). `meter_v3`'s recipe, Gangqinpu half of every batch; every one draws its tracker(s)' real beats in half of the draws that have them (`--tracked`, `--tracked-share 0.5`) and their fitted errors in the rest (Beat This!'s on Gangqinpu: `configs/beat_noise_bt_gangqinpu.json`; PM2S's: `configs/beat_noise_pm2s.json`). The second job resumes the first; then each is tuned with the tempo prior (`meter_v4_gq_pm` on PM2S's errors) and evaluated | `gqtrack` (cancelled if it fails); `gqtrain` (finished or not) |
| `gqeval` | Each new meter model with its own tracker(s) (`v2_jobs.sh trackers`): `meter_v4_gq_pm` with PM2S's beats on every test set (`<condition>_pm2s`), the others with Beat This!'s real beats of Gangqinpu's test recordings (`gangqinpu_real`; `meter_v4_gq_both` with PM2S's as evidence), `meter_v3_tp` there too; `nl_base_gn` on the new grids; v2 on whole pieces with each (`:tidy,d95`; `:tidy,d95,pm,rpm` for PM2S). Beat This! against PM2S against both | `gqtrain2` (finished or not) |
| `gqfinal` | `outputs/compare`, every system rated with Beyer & Dai's metrics, `outputs/system_eval/paired.md` | `gqrefine`, `gqeval` (finished or not) |

**What to check as it runs** (`squeue -u $USER`; each job's log is `slurm-<job>-<id>.out`):
- after `gqdata`: `data/processed/meter/gangqinpu_report.json` (how many recordings gave grids and
  what the filters dropped: about 98% of the recordings, 81% of the beats on validation) and
  `data/raw/gangqinpu/audio/fetch_summary.json` (fetched / failed; failures per file in
  `download_log.jsonl`);
- after `gqtrack`: `data/processed/meter/tracked_report.json` (how many performances each tracker
  has beats for, and Beat This! against PM2S on the same recordings) and
  `configs/beat_noise_bt_gangqinpu.json` (`p_offbeat`, `p_double`, `p_half`: Beat This!'s measured
  errors on this music; missing if fewer than 30 recordings were tracked);
- in each new run's `outputs/runs/<run>/config.json`: `tracked_by_source` / `tracked_aux_by_source`
  (how many training performances have real beats; 0 = trained on the simulated tracker only).

**If something goes wrong:**
- *The recordings cannot be fetched* (all failed in `fetch_summary.json`): the batch goes on. The
  Beat This! models train on its simulated errors only (a warning in their logs; Gangqinpu then
  uses the ASAP-fitted profile), PM2S needs no audio, and `gangqinpu_real` is skipped at test.
  `python scripts/fetch_gangqinpu_audio.py --release data/raw/gangqinpu --out data/raw/gangqinpu/audio`
  resumes later (only what is missing).
- *A job failed*: its log says why. `gqtests` failing cancels everything after it: fix, pull and
  run the batch again (downloads and finished training runs are kept; the data build, tracking and
  evaluations run again).
- *Training not finished after `gqtrain2`* (`gqeval`'s log says "not done yet"): one more training
  job (resuming), then the evaluation and the final scoring again:
  ```bash
  STAGE=train bash pace/v2_gangqinpu.sh      # gqtrain3 -> gqeval -> gqfinal
  ```
- *Only the evaluation again* (e.g. after a fix in it): `STAGE=eval bash pace/v2_gangqinpu.sh`.

The refined grids need no training and come back first (a few hours). To bring everything back
(PACE, then Windows):

```bash
cd ~/scratch/dl-proj-2026 && tar czf v2_gq.tgz outputs/compare outputs/system_eval/results.md outputs/system_eval/results.json outputs/system_eval/paired.md outputs/system_eval/*/summary.json outputs/system_eval/beats_compare.* data/processed/meter/gangqinpu_report.json outputs/runs/meter_v4_gq/*.json outputs/runs/meter_v4_gq/log.csv outputs/runs/meter_v4_gq_both/*.json outputs/runs/meter_v4_gq_both/log.csv configs/beat_noise_bt_gangqinpu.json outputs/runs/meter_v4_gq_pm/*.json outputs/runs/meter_v4_gq_pm/log.csv configs/beat_noise_pm2s.json data/processed/meter/tracked_report.json data/raw/gangqinpu/audio/fetch_summary.json outputs/runs/meter_v3_tp/eval_meter.json outputs/runs/*_rf/*.json outputs/runs/meter_v3_tp_fill/*.json outputs/runs/nl_base_gn/eval_pieces_best.json slurm-gq*.out slurm-met_meter_v*_gq*.log 2>/dev/null; ls -la v2_gq.tgz
```

```powershell
scp <gtid>@login-ice.pace.gatech.edu:~/scratch/dl-proj-2026/v2_gq.tgz .
```

```powershell
tar xzf v2_gq.tgz
```

## 4p. v2, seventh round: PM2S retrained without our test pieces

After 4o (docs/experiments.md, "Seventh round"). With PM2S's beats, v2 gained the most of any change
so far, but PM2S's released weights were trained on all of ASAP, our test pieces included.
`scripts/train_pm2s.py` trains its model again from scratch, by its own recipe, on our training
splits only: `pm2s_ho`. Every output made with it carries the tag `ho` (`PM2S_WEIGHTS` /
`PM2S_TAG`, `src/pm2s_beats.py weights_tag`), so the released PM2S's results stay as they are.

**Before you start:** `git pull`; the queue empty (8 jobs, PACE's limit); 4o's outputs there (the
script stops with a message if one is missing).

```bash
bash pace/v2_pm2s.sh
```

| job | what | waits for |
|---|---|---|
| `phtests` | the test suites (CPU) | - |
| `phtrain` | `pm2s_ho` trained (`scripts/train_pm2s.py`: ASAP's training pieces, their transcriptions, PERiScoPe and Gangqinpu, validation on their val splits; up to 7.5 h, about 2 h expected); fails unless finished | `phtests` (cancelled if they fail) |
| `phtrack` | its beats of Gangqinpu's and PERiScoPe's notes stored (`tracked_*_pm2s_ho.npz`, `tracked_report_ho.json`), its errors fitted (`configs/beat_noise_pm2s_ho.json`), its beats on the ASAP test inputs (`outputs/system_eval/beats_compare_ho.md`) | `phtrain` (cancelled if it fails) |
| `phsys` | the release and `meter_v4_gq_pm` on whole pieces with its beats (`..._pm_rpm_ho`); `meter_v4_gq_pm` at the meter level with them (`<condition>_pm2s_ho`) | `phtrain` (cancelled if it fails) |
| `phmeter`, `phmeter2` | `meter_v4_gq_pmho`: `meter_v4_gq_pm`'s recipe with `pm2s_ho`'s stored beats and fitted errors; tuned and evaluated; the second job resumes | `phtrack`; `phmeter` (finished or not) |
| `pheval` | `meter_v4_gq_pmho` with `pm2s_ho`'s beats on every test set, `nl_base_gn` on its grids, whole pieces (`:tidy,d95,pm,rpm`) | `phmeter2` (finished or not) |
| `phfinal` | `outputs/compare`, every system rated with Beyer & Dai's metrics, `outputs/system_eval/paired.md` | `phsys`, `pheval` (finished or not) |

**What to check:** after `phtrain`, `outputs/runs/pm2s_ho/log.csv` (validation beat / downbeat F
per source) and `status.json`; after `phtrack`, `outputs/system_eval/beats_compare_ho.md` next to
`beats_compare.md` (the released PM2S, same inputs) and `data/processed/meter/tracked_report_ho.json`
next to `tracked_report.json`.

**If something goes wrong:**
- *`phtrain` stopped before the end:* `bash pace/v2_pm2s.sh` again (it resumes from `last.pt`).
- *`meter_v4_gq_pmho` not done after `phmeter2`* (`pheval`'s log says "not done yet"):
  `STAGE=meter bash pace/v2_pm2s.sh`.
- *Only the evaluation again:* `STAGE=eval bash pace/v2_pm2s.sh`.

To bring the results back (PACE, then Windows, from the repo folder):

```bash
cd ~/scratch/dl-proj-2026 && tar czf v2_pm2s.tgz outputs/compare outputs/system_eval/results.md outputs/system_eval/results.json outputs/system_eval/paired.md outputs/system_eval/beats_compare_ho.* data/processed/meter/tracked_report_ho.json configs/beat_noise_pm2s_ho.json outputs/runs/pm2s_ho/*.json outputs/runs/pm2s_ho/log.csv outputs/runs/meter_v4_gq_pmho/*.json outputs/runs/meter_v4_gq_pmho/log.csv outputs/runs/meter_v4_gq_pm/eval_meter.json outputs/runs/nl_base_gn/eval_pieces_best.json slurm-ph*.out slurm-met_meter_v4_gq_pmho*.log 2>/dev/null; ls -la v2_pm2s.tgz
```

```powershell
scp <gtid>@login-ice.pace.gatech.edu:~/scratch/dl-proj-2026/v2_pm2s.tgz .
```

```powershell
tar xzf v2_pm2s.tgz
```

## 4q. v2, eighth round: the labeller on Gangqinpu's scores, whole pieces outside classical piano

After 4p (docs/experiments.md, "Eighth round"). The labeller has only seen classical scores, and
"more general" has only been measured on the meter model. This round trains the labeller with
Gangqinpu's written scores (`nl_gq`) and scores every system on 60 of Gangqinpu's test pieces as
whole pieces, with the ASAP benchmark's metrics (`outputs/system_eval_gangqinpu`). It also trains
`meter_v4_gq` longer (`meter_v4_gql`) and puts the release meter model's second seed through
whole pieces (`meter_v3_s1_tp`).

**Before you start:**
- `git pull`;
- the queue empty: 8 jobs, PACE's limit, so 4p's batch must have finished;
- 4o's outputs there: the Gangqinpu release, its test recordings, `meter_v4_gq`, `meter_v4_gq_pm`.
  The script stops with a message if one is missing.

```bash
bash pace/v2_gqlabel.sh
```

| job | what | waits for |
|---|---|---|
| `lbtests` | the test suites (CPU) | - |
| `lbdata` | Gangqinpu's scores as windows (`scripts/build_gangqinpu_windows.py` -> `data/processed/{train,val,test}_gangqinpu`, each with a `report.json`) and their labels (CPU); `meter_v3_s1` with the tempo-prior decoder (`meter_v3_s1_tp`) | `lbtests` |
| `lbinputs` | 60 whole test pieces, one per score (`scripts/gangqinpu_inputs.py`): the written score as reference, the aligned notes (`gangqinpu`), Transkun on the recording (`gangqinpu_real`), Beat This!'s beats of the recording | `lbtests` |
| `lbtrain` | `nl_base_gn` scored on Gangqinpu's windows first, so the gate that publishes `nl_gq` compares them on pop too; `nl_gq` trained (`nl_base_gn`'s recipe, Gangqinpu half of the windows) and evaluated on the true grid; `nl_gq` and `nl_base_gn` on `meter_v3_tp`'s and `meter_v4_gq`'s grids, Gangqinpu's windows included | `lbdata` (cancelled if it fails) |
| `lbmeter` | `meter_v4_gql` (`meter_v4_gq` with 100k steps) trained, tuned and evaluated | `lbtests` |
| `lbsys` | whole pieces: `nl_gq` with `meter_v3_tp` and `meter_v4_gq` (ASAP and Gangqinpu), `nl_base_gn` with `meter_v3_s1_tp` (ASAP) | `lbtrain`, `lbinputs` (finished or not) |
| `lbsys2` | whole pieces on Gangqinpu: the release, `meter_v4_gq`, `meter_v4_gq_pm` with PM2S, seq2seq; Beyer & Dai's predictions there | `lbinputs` (cancelled if it fails) |
| `lbfinal` | `meter_v4_gql` on whole pieces (if trained); `outputs/compare`; Beyer & Dai's metrics for every system on both test sets; `outputs/system_eval/paired.md`, `outputs/system_eval_gangqinpu/paired.md` | `lbsys`, `lbsys2`, `lbmeter` (finished or not) |

**What to check:**
- after `lbdata`: `data/processed/train_gangqinpu/report.json`. It should show about 98% of the
  performances kept, no tokens outside the vocabulary, and few windows dropped.
- after `lbinputs`: `outputs/system_eval_gangqinpu/inputs_report.json` (what was skipped). If
  Transkun is not installed in the environment, there is no `gangqinpu_real` and its log says so.
- after `lbtrain`: `outputs/runs/nl_gq/log.csv`. `val_gq_onset_f1` is the labeller on Gangqinpu's
  validation windows; `val_onset_f1` and `val_real_onset_f1` should stay near `nl_base_gn`'s.

**If something goes wrong:**
- *`nl_gq` not done after `lbtrain`:* `bash pace/v2_jobs.sh labellers nl_gq` in a GPU job resumes
  it, then `STAGE=eval bash pace/v2_gqlabel.sh`.
- *Only the whole pieces and the scoring again:* `STAGE=eval bash pace/v2_gqlabel.sh`.

To bring the results back (PACE, then Windows, from the repo folder):

```bash
cd ~/scratch/dl-proj-2026 && tar czf v2_gqlabel.tgz outputs/compare outputs/system_eval/results.md outputs/system_eval/results.json outputs/system_eval/paired.md outputs/system_eval_gangqinpu/results.md outputs/system_eval_gangqinpu/results.json outputs/system_eval_gangqinpu/paired.md outputs/system_eval_gangqinpu/manifest.json outputs/system_eval_gangqinpu/inputs_report.json data/processed/*_gangqinpu/report.json outputs/runs/nl_gq/*.json outputs/runs/nl_gq/log.csv outputs/runs/nl_base_gn/eval_pieces_best.json outputs/runs/meter_v4_gql/*.json outputs/runs/meter_v4_gql/log.csv outputs/runs/meter_v3_s1_tp/*.json slurm-lb*.out slurm-labeller_nl_gq*.log slurm-met_meter_v4_gql*.log 2>/dev/null; ls -la v2_gqlabel.tgz
```

```powershell
scp <gtid>@login-ice.pace.gatech.edu:~/scratch/dl-proj-2026/v2_gqlabel.tgz .
```

```powershell
tar xzf v2_gqlabel.tgz
```

## 4r. v2, ninth round: PM2S retrained with stable optimisation

After 4q (docs/experiments.md, "Ninth round"). The seventh round's PM2S without our test pieces
trained unstably and was best at step 10,000 of 60,000. Even so, it made v2 for MIDI input level
with seq2seq and Beyer & Dai on clean MIDI. This round trains it twice with stable settings
(learning rate 3e-4 and 1e-4) and picks the better one by its validation score, linked as
`pm2s_hos` (tag `hos`). Then it trains the meter model for it (`meter_v4_gq_pmhs`) and scores v2
with it and `nl_gq` on ASAP and Gangqinpu, against today's default and against Beat This! on the
rendered MIDI (what a MIDI upload gets now).

**Before you start:**
- `git pull`. PACE has `configs/beat_noise_pm2s_ho.json` untracked, so move it aside first (the
  command is below).
- The queue empty: 8 jobs.
- 4q's outputs there. The script stops with a message if one is missing.

```bash
cd ~/scratch/dl-proj-2026 && [ -f configs/beat_noise_pm2s_ho.json ] && mv configs/beat_noise_pm2s_ho.json configs/beat_noise_pm2s_ho.json.pace; git pull && squeue -u $USER
```

```bash
bash pace/v2_pm2s2.sh
```

| job | what | waits for |
|---|---|---|
| `p2tests` | the test suites (CPU) | - |
| `p2train_a`, `p2train_b` | `pm2s_ho2` (lr 3e-4) and `pm2s_ho3` (lr 1e-4): AdamW betas 0.9 / 0.999, eps 1e-8, clipping 1.0, warmup 1000, cosine; up to 7.5 h each (about 3 h expected) | `p2tests` |
| `p2track` | the better one picked (`scripts/pick_run.py` -> `outputs/runs/pm2s_hos`, `chosen.json`); its beats stored (`tracked_*_pm2s_hos.npz`), its errors fitted (`configs/beat_noise_pm2s_hos.json`), its beats on the ASAP test inputs (`beats_compare_hos.md`) | both trainings (finished or not) |
| `p2sys` | the release with its beats (`_pm_rpm_hos`); `meter_v4_gq_pm` at the meter level with them; on Gangqinpu, `nl_gq` + `meter_v4_gq` with Beat This! on the rendered MIDI (`_rsb`); `nl_gq` + `meter_v4_gq` with the timing check (`_tc`, `src/timing.py`) on ASAP and Gangqinpu | `p2track` |
| `p2meter` | `meter_v4_gq_pmhs` trained, tuned and evaluated | `p2track` |
| `p2eval` | `meter_v4_gq_pmhs` with its beats on every test set, `nl_gq` on its grids, whole pieces (`nl_gq+meter_v4_gq_pmhs:tidy,d95,pm,rpm`) on ASAP and Gangqinpu | `p2meter` (finished or not) |
| `p2final` | `outputs/compare`, Beyer & Dai's metrics for every system on both test sets, both `paired.md` | `p2sys`, `p2eval` (finished or not) |

**What to check:**
- after the trainings: `outputs/runs/pm2s_ho2/log.csv` and `pm2s_ho3/log.csv`. `loss_beat` should
  fall and stay down (pm2s_ho's rose after step 8,000), with `grad_norm` steady.
- after `p2track`: `outputs/runs/pm2s_hos/chosen.json` (which one won, both scores), then
  `outputs/system_eval/beats_compare_hos.md` next to `beats_compare_ho.md` and `beats_compare.md`.

**If something goes wrong:**
- *A training stopped before the end:* `bash pace/v2_pm2s2.sh` again (it resumes from `last.pt`).
- *`meter_v4_gq_pmhs` not done after `p2meter`:* `STAGE=meter bash pace/v2_pm2s2.sh`.
- *Only the evaluation again:* `STAGE=eval bash pace/v2_pm2s2.sh`.

To bring the results back (PACE, then Windows, from the repo folder):

```bash
cd ~/scratch/dl-proj-2026 && tar czf v2_pm2s2.tgz outputs/compare outputs/system_eval/results.md outputs/system_eval/results.json outputs/system_eval/paired.md outputs/system_eval/beats_compare_hos.* outputs/system_eval/*/summary.json outputs/system_eval_gangqinpu/results.md outputs/system_eval_gangqinpu/results.json outputs/system_eval_gangqinpu/paired.md outputs/system_eval_gangqinpu/*/summary.json data/processed/meter/tracked_report_hos.json configs/beat_noise_pm2s_hos.json outputs/runs/pm2s_ho2/*.json outputs/runs/pm2s_ho2/log.csv outputs/runs/pm2s_ho3/*.json outputs/runs/pm2s_ho3/log.csv outputs/runs/pm2s_hos/chosen.json outputs/runs/meter_v4_gq_pmhs/*.json outputs/runs/meter_v4_gq_pmhs/log.csv outputs/runs/meter_v4_gq_pm/eval_meter.json outputs/runs/nl_gq/eval_pieces_best.json slurm-p2*.out slurm-met_meter_v4_gq_pmhs*.log 2>/dev/null; ls -la v2_pm2s2.tgz
```

```powershell
scp <gtid>@login-ice.pace.gatech.edu:~/scratch/dl-proj-2026/v2_pm2s2.tgz .
```

```powershell
tar xzf v2_pm2s2.tgz
```

## 4s. The timing check on whole pieces (if 4r was submitted before it)

`pace/v2_pm2s2.sh` measures the timing check in its `p2sys` job. If that batch was submitted before
the timing check existed, `pace/v2_timing.sh` does the same in 3 jobs. Submit it once the queue has
room, since PACE allows about 8 jobs:

```bash
bash pace/v2_timing.sh
```

| job | what | waits for |
|---|---|---|
| `tctests` | the test suites (CPU) | - |
| `tcsys` | `nl_gq` + `meter_v4_gq:tidy,d95,tc` on ASAP and Gangqinpu's whole pieces | `tctests` |
| `tcfinal` | Beyer & Dai's metrics for every system (ASAP, Gangqinpu), both `paired.md` | `tcsys` (finished or not) |

To bring the results back:

```bash
cd ~/scratch/dl-proj-2026 && tar czf v2_timing.tgz outputs/system_eval/results.md outputs/system_eval/results.json outputs/system_eval/paired.md outputs/system_eval/*/summary.json outputs/system_eval_gangqinpu/results.md outputs/system_eval_gangqinpu/results.json outputs/system_eval_gangqinpu/paired.md outputs/system_eval_gangqinpu/*/summary.json slurm-tc*.out 2>/dev/null; ls -la v2_timing.tgz
```

## 4t. Tenth round: the model-side fixes, and every rule measured

`pace/v2_decode.sh` tests the deep-learning side of the rhythm problems the demo's rules patch, and
scores each rule on its own (whole pieces, ASAP and Gangqinpu). It needs the queue empty (8 jobs):

```bash
bash pace/v2_decode.sh
```

| job | what | waits for |
|---|---|---|
| `dctests` | the test suites (CPU) | - |
| `dcaudit` | the label audit (`scripts/audit_labels.py`): how often Gangqinpu's and ASAP's scores write a beat as triplets that was played straight | `dctests` |
| `dctune` | `nl_gq`'s beat decoding tuned on validation (`beat_decode.json`), the labeller evaluated with it, published (the demo pulls it); `meter_v4_gq_lt`: the meter decoder's local tempo term tuned and evaluated | `dctests` |
| `dctrain` | `nl_gq_mc`: `nl_gq` retrained with the contradicted labels left out of the loss (`--mask-contradicted`), evaluated, published if better | `dctests` |
| `dceval` | `nl_gq_mc` on `meter_v4_gq`'s grids; its beat decoding tuned | `dctrain` |
| `dcasap` | whole pieces on ASAP: `nl_gq` + `meter_v4_gq:tidy,d95,tc` alone and with `tb`, `rd`, `jf`, `bd`, the rules together, all of them; `nl_gq_mc`; `meter_v4_gq_lt` (systems already scored are kept) | `dctune`, `dceval` (finished or not) |
| `dcgq` | the same on Gangqinpu's whole pieces | `dctune`, `dceval` (finished or not) |
| `dcfinal` | Beyer & Dai's metrics for every system (ASAP, Gangqinpu), both `paired.md` | `dcasap`, `dcgq` (finished or not) |

To bring the results back:

```bash
cd ~/scratch/dl-proj-2026 && tar czf v2_decode.tgz outputs/label_audit.json outputs/runs/nl_gq/beat_decode.json outputs/runs/nl_gq/eval_pieces_best.json outputs/runs/nl_gq_mc/config.json outputs/runs/nl_gq_mc/status.json outputs/runs/nl_gq_mc/log.csv outputs/runs/nl_gq_mc/eval_pieces_best.json outputs/runs/nl_gq_mc/beat_decode.json outputs/runs/meter_v4_gq_lt/decode.json outputs/runs/meter_v4_gq_lt/eval_meter.json outputs/system_eval/results.md outputs/system_eval/results.json outputs/system_eval/paired.md outputs/system_eval/*/summary.json outputs/system_eval_gangqinpu/results.md outputs/system_eval_gangqinpu/results.json outputs/system_eval_gangqinpu/paired.md outputs/system_eval_gangqinpu/*/summary.json slurm-dc*.out slurm-labeller_nl_gq_mc-*.log 2>/dev/null; ls -la v2_decode.tgz
```

## 4u. The rule verdict (after or alongside 4t)

`pace/v2_decode2.sh` measures each correction rule added to the models alone (labeller + its
tuned beat decoding), for `nl_gq` and the retrained `nl_gq_mc`, and lets the benchmark decide which
rules the demo keeps (`scripts/rule_verdict.py`). It waits for 4t's jobs that are still queued
(found by name), so it can be submitted while they run (4 jobs):

```bash
bash pace/v2_decode2.sh
```

| job | what | waits for |
|---|---|---|
| `d2tests` | the test suites (CPU) | - |
| `d2asap` | whole pieces on ASAP: `nl_gq` + decoding (+ `tb` / `jf`); `nl_gq_mc` alone, + decoding, + `tc` / `tb` / `jf`, every rule | `d2tests`; `dctune`, `dceval` if queued |
| `d2gq` | the same on Gangqinpu's whole pieces | the same |
| `d2final` | Beyer & Dai's metrics, both `paired.md`, the rule verdict (`outputs/rule_verdict.md`), published to the release | `d2asap`, `d2gq`; `dcfinal` if queued |

The verdict, for the labeller the release serves: the beat decoding stays on unless it makes the
system significantly worse; a correction rule (`timing_check`, `timing_beats`, `fix_jumps`) stays
on only if it makes it significantly better on real recordings (ASAP or Gangqinpu) and worse on
neither. `publish_model.py --settings` puts the decisions in the release manifest; the demo reads
them at its next check (`PUBLISH=0 bash pace/v2_decode2.sh`: decided, not published).

To bring the results back:

```bash
cd ~/scratch/dl-proj-2026 && tar czf v2_decode2.tgz outputs/rule_verdict.json outputs/rule_verdict.md outputs/system_eval/results.md outputs/system_eval/results.json outputs/system_eval/paired.md outputs/system_eval_gangqinpu/results.md outputs/system_eval_gangqinpu/results.json outputs/system_eval_gangqinpu/paired.md slurm-d2*.out 2>/dev/null; ls -la v2_decode2.tgz
```

## 4ai. The piece-tempo prior and two voices (after or alongside 4t / 4u)

`pace/v2_tempo.sh` tunes the meter decoder's piece-tempo prior on validation (`meter_v4_gq_pt`,
the same checkpoint) and measures it on whole pieces, with the two-voice score writer (`_tv`) in
the demo's configuration. It waits for 4t's tuning and both earlier scoring jobs if still queued
(5 jobs):

```bash
bash pace/v2_tempo.sh
```

| job | what | waits for |
|---|---|---|
| `pttests` | the test suites (CPU) | - |
| `pttune` | `piecetempo meter_v4_gq`: `eval_meter.py --piece-tempo`, then its evaluation | `pttests` |
| `ptasap` | whole pieces on ASAP: `nl_gq+meter_v4_gq_pt` alone, `bd`; the demo's configuration with `tv`, on both meters | `pttune`; `dctune` if queued |
| `ptgq` | the same on Gangqinpu's whole pieces | the same |
| `ptfinal` | Beyer & Dai's metrics, both `paired.md` | `ptasap`, `ptgq`; `dcfinal`, `d2final` if queued |

To bring the results back:

```bash
cd ~/scratch/dl-proj-2026 && tar czf v2_tempo.tgz outputs/runs/meter_v4_gq_pt/decode.json outputs/runs/meter_v4_gq_pt/eval_meter.json outputs/system_eval/results.md outputs/system_eval/results.json outputs/system_eval/paired.md outputs/system_eval_gangqinpu/results.md outputs/system_eval_gangqinpu/results.json outputs/system_eval_gangqinpu/paired.md slurm-pt*.out 2>/dev/null; ls -la v2_tempo.tgz
```

## 4aj. Compound meters in the meter's training (eleventh round)

`pace/v2_compound.sh` fits the tracker's level per stretch on the real tracked beats (ASAP and
Gangqinpu), trains `meter_v5_lv` (those levels replayed), `meter_v5_cw` (compound meters weighted
x3) and `meter_v5_lvcw` (both), evaluates them (also on the real recordings), measures them on
whole pieces with `nl_gq`, and reports them per true time signature (`outputs/meter_ts.md`). It
waits for the earlier batches' scoring jobs if still queued (6 jobs):

```bash
bash pace/v2_compound.sh
```

| job | what | waits for |
|---|---|---|
| `cmfit` | tests; `fit_beat_noise.py --levels`, `fit_pm2s_noise.py --from-stored beat_this --levels` (CPU) | - |
| `cmtrain` | the three meters on one GPU | `cmfit` |
| `cmtrain2` | resumes them if needed, tunes, evaluates, publishes a better one; `trackers` (the real recordings) | `cmtrain` |
| `cmasap` | whole pieces on ASAP: `nl_gq` + each new meter | `cmtrain2` |
| `cmgq` | the same on Gangqinpu's whole pieces | the same |
| `cmfinal` | Beyer & Dai's metrics, both `paired.md`, `outputs/meter_ts.md` | `cmasap`, `cmgq`; `dcfinal`, `d2final`, `ptfinal` if queued |

To bring the results back:

```bash
cd ~/scratch/dl-proj-2026 && tar czf v2_compound.tgz configs/beat_noise_levels.json configs/beat_noise_bt_gangqinpu_levels.json outputs/meter_ts.md outputs/meter_ts.json outputs/runs/meter_v5_*/eval_meter.json outputs/runs/meter_v5_*/decode.json outputs/runs/meter_v5_*/config.json outputs/runs/meter_v5_*/log.csv outputs/runs/meter_v5_*/meter_scores_*.json outputs/runs/meter_v4_gq/eval_meter.json outputs/runs/meter_v4_gq/meter_scores_*.json outputs/system_eval/results.md outputs/system_eval/results.json outputs/system_eval/paired.md outputs/system_eval/*/summary.json outputs/system_eval_gangqinpu/results.md outputs/system_eval_gangqinpu/results.json outputs/system_eval_gangqinpu/paired.md outputs/system_eval_gangqinpu/*/summary.json slurm-cm*.out slurm-met_meter_v5_*.log 2>/dev/null; ls -la v2_compound.tgz
```

## Run order for 4ak-4am: v6 data, our Beat This!, the models retrained

**Step by step, with the exact commands and a "done when" check for each: [V6_RUNBOOK.md](V6_RUNBOOK.md).**

The last rounds build on each other: the models must not train on data or beats from a stage that
has not run yet (e.g. a meter model on the released Beat This!'s beats when ours is meant). Each
step after the ones in its "needs" have finished (their jobs gone from `squeue -u $USER`, their
outputs there); steps that need different things run side by side (PACE allows 50 queued jobs):

| step | command | makes | needs |
|---|---|---|---|
| 0 | once on the login node: `pip install yt-dlp pytorch-lightning`, `conda install -c conda-forge fluidsynth`, SoundFonts into `data/raw/soundfonts/` | the tools | - |
| 1 | `bash pace/v2_data.sh` (4al, stage fetch); and `STAGE=base bash pace/v2_btft.sh` (the base Beat This!, `bt_noasap`: needs no v6 data) | PianoCoRe rows (more PERiScoPe, ATEPP / GiantMIDI-Piano, Aria-MIDI's new works); their YouTube recordings; every Gangqinpu recording; Beat This!'s data without ASAP and `bt_noasap` | - |
| 2 | `STAGE=build bash pace/v2_data.sh` | the recordings re-transcribed with Transkun; the **v6 data** (`data/processed`, the old kept as `data/processed_pre_v6`); the released Beat This! on every Gangqinpu recording | step 1 |
| 3a | `STAGE=train bash pace/v2_data.sh` | the v6 labeller `nl_v6` (+ `_large`, `_noaria`) and meter models (`meter_v6*`, on the released Beat This!'s beats: the baseline) | step 2 |
| 3b | `bash pace/v2_btft.sh` (4am, stage train), with 3a | the v6 data in its format (`data/beat_this_ft`); the base model too if step 1 did not start it (finished or queued, it is kept) | step 2 (it refuses before) |
| 4 | `STAGE=finetune bash pace/v2_btft.sh` | the plain and multi-task fine-tunes, each on every fold and with each fold left out (10 models) | step 3b, `bt_noasap` (not 3a) |
| 5 | `STAGE=use bash pace/v2_btft.sh` | both trackers' beats of every training performance (cross-fitted) and of the test recordings; `meter_v6_ft`, `meter_v6_ftm` trained on them; whole pieces | step 4; step 3a's `nl_v6` for its whole-piece scores |

- The order with the most side by side: step 1 with the base model; step 2; 3a with 3b; step 4 as soon
  as 3b and the base model are done (3a may still be training); step 5 once step 4 and 3a's `nl_v6` are.
  One after another the steps take 7-8 days; this way about 5.
- The labeller is trained once (3a): it never reads tracked beats (it trains on score grids with simulated
  tracker timing), so `nl_v6` serves all three trackers; the meter model is retrained for each.
- 4ak (`pace/v2_render.sh`, the released Beat This! on renders) is a separate experiment, not a step of this order.
- The results to compare at the end (`outputs/system_eval/paired.md`, the Gangqinpu one too): `nl_v6 + meter_v6`
  (released tracker) against `nl_v6 + meter_v6_ft` (`_btft`) and `nl_v6 + meter_v6_ftm` (`_btftm`); the
  tracker alone: `nl_gq_mc + meter_v4_gq` on each one's beats; and `nl_v6_noaria + meter_v6_noaria` for Aria-MIDI.
- **PM2S, the tracker to beat** (rounds 11-14's results, docs/experiments.md): round 9's `pm2s_hos` with
  `meter_v4_gq_pmhs` beat the release by 2.33 MUSTER on real ASAP and 0.33 on Gangqinpu. Step 3a measures
  it on the v6 data beside the Beat This! systems (jobs `mpmtrack`, `mpm`, `mpmres`, `mpmeval`, 4al):
  `nl_v6 + meter_v6_pmhs` (the v6 meter for PM2S's beats), `nl_v6 + meter_v4_gq_pmhs` and
  `nl_gq_mc + meter_v4_gq_pmhs`, all on PM2S's beats (`_pm_rpm_hos`). A fine-tuned Beat This! has to beat
  these, not only the release.

**Queued all at once** (`AFTER=<Slurm dependency>`: a stage's jobs that wait for nothing wait for that
instead, and its checks that the earlier stage finished are left to the jobs). Once step 2 is queued,
steps 3a-5 can be queued behind it, each stage behind the jobs it needs, so nothing waits for anyone to
log in:

```bash
cd ~/scratch/dl-proj-2026 && git pull && ids() { squeue -h -u "$USER" -n "$1" -o %i | paste -sd: -; }  && [ -n "$(ids dtrack)" ] && [ -n "$(ids drebuild)" ]  && AFTER=afterok:$(ids dtrack) STAGE=train bash pace/v2_data.sh  && AFTER=afterok:$(ids drebuild) bash pace/v2_btft.sh  && AFTER=afterok:$(ids btexport) STAGE=finetune bash pace/v2_btft.sh  && AFTER=afterany:$(ids ftres):$(ids ftmres):$(ids mresume),afterok:$(ids btexport):$(ids mtests) STAGE=use bash pace/v2_btft.sh  && squeue -u "$USER"
```

A stage whose `afterok` job fails is cancelled with it (`--kill-on-invalid-dep`), not left waiting.

## 4ak. Rendered beats: Beat This! on renders of every training performance

`pace/v2_render.sh` gives every meter-model training performance with no recording Beat This!'s
real beats of a render of it (FluidSynth and a sampled piano, `src/render.py`), in place of the
simulated tracker, and trains two meter models on them. Once, on the login node:

```bash
module load anaconda3 && conda activate dl-proj && conda install -y -c conda-forge fluidsynth
mkdir -p data/raw/soundfonts   # copy the SoundFonts there: MuseScore's "MS Basic.sf3", Salamander's .sf2, ...
bash pace/v2_render.sh         # 8 jobs, the queue empty
```

| job | what | waits for |
|---|---|---|
| `rrtests` | FluidSynth and every SoundFont render; the tests; the renders against MAESTRO's recordings (`outputs/render_check/render_check.md`) | - |
| `rrtrack0`-`2` | a third each of the training performances rendered and tracked (ASAP by its held-out fold model), saved as they go | `rrtests` |
| `rrmeter`, `rrmeter2` | the shards joined; `meter_v4_gq_rb` (recordings' or renders' beats only) and `meter_v4_gq_rbm` (half of the draws) trained, tuned, evaluated | the shards (finished or not) |
| `rreval` | both with the real beats of Gangqinpu's test recordings; whole pieces, ASAP and Gangqinpu, against `meter_v4_gq` (labeller `nl_gq_mc` with its beat decoding) | `rrmeter2` |
| `rrfinal` | Beyer & Dai's metrics, both `paired.md` | `rreval` |

A shard that ran out of time: `STAGE=track bash pace/v2_render.sh` (the shards go on where they stopped).
Read `render_check.md` first: a SoundFont whose renders do not track like the recordings should be left out.

To bring the results back:

```bash
cd ~/scratch/dl-proj-2026 && tar czf v2_render.tgz outputs/render_check data/processed/meter/tracked_report_render.json outputs/runs/meter_v4_gq_rb*/config.json outputs/runs/meter_v4_gq_rb*/log.csv outputs/runs/meter_v4_gq_rb*/eval_meter.json outputs/runs/meter_v4_gq_rb*/decode.json outputs/system_eval/results.md outputs/system_eval/results.json outputs/system_eval/paired.md outputs/system_eval_gangqinpu/results.md outputs/system_eval_gangqinpu/results.json outputs/system_eval_gangqinpu/paired.md slurm-rr*.out 2>/dev/null; ls -la v2_render.tgz
```

## 4al. v6 data: a larger, balanced classical side, and the models retrained (larger ones too)

`pace/v2_data.sh` grows the classical half of the training data without overfitting by work or by
performance, then retrains the labeller and meter model on it, base and large, two seeds for the
meter model. Steps 1, 2 and 3a of the run order above; `pace/v2_btft.sh` (4am) then exports this data, its
downloaded recordings included, for Beat This!. Once, on the login node: `pip install yt-dlp`.

```bash
bash pace/v2_data.sh                  # stage 1, fetch (7 jobs)
STAGE=build bash pace/v2_data.sh      # stage 2, re-transcription and the rebuild (4 jobs)
STAGE=train bash pace/v2_data.sh      # stage 3, the v6 models and whole pieces (12 jobs with the PM2S arm)
STAGE=pm2s bash pace/v2_data.sh       # the PM2S arm alone (4 jobs), if stage 3 went in without it
STAGE=extend bash pace/v2_data.sh     # the meter models early stopping ended too soon: on to their last step (2-3 jobs)
STAGE=evals bash pace/v2_data.sh      # the whole pieces again, the labellers' beat decoding tuned first (11-13 jobs)
STAGE=pmlarge bash pace/v2_data.sh    # nl_v6_large on PM2S's beats (1 job), when STAGE=evals ran without it; mfinal waits for it
STAGE=seq2seq bash pace/v2_data.sh    # sf_c128_gq30 (seq2seq trained with Gangqinpu) on the whole pieces against the release (2-3 jobs)
bash pace/bundle_results.sh > r.tgz   # the scores, paired comparisons, meter evaluations, fine-tune status, queue: one .tgz
COOKIES=cookies.txt bash pace/v2_data.sh   # if YouTube asks PACE to confirm it is not a bot
```

- **More classical data** (PianoCoRe, best-aligned, never a Beyer & Dai test work): PERiScoPe up to 30
  performances per work (`periscope_more`, ~10,400 more, 776 h); ATEPP and GiantMIDI-Piano (`atepp`,
  ~4,700, 390 h, 794 works), their recordings fetched from YouTube (`scripts/fetch_pianocore_audio.py`)
  and re-transcribed with Transkun V2 (`scripts/retranscribe_pianocore.py`: the original transcription
  keeps giving the score map, ours becomes the input; a recording that does not match is dropped).
- **Aria-MIDI's new works** (`aria`, ~220 works no other source has, 10 performances each, ~63 h): its
  own transcriptions as they are (no recordings are linked), source `aria_real`, never given the
  Transkun-like noise. `nl_v6_noaria` / `meter_v6_noaria` train without them (`--exclude-sources aria_real`),
  to see what they bring.
- **Every Gangqinpu training recording** (17.6k; 3,000 before): real tracked beats, real pop audio.
- **Against overfitting:** splits by work across every source, and the new sources never add to
  `test_periscope`; at most 30 performances per work over all sources, different pianists first;
  every work weighed as one performance in training (meter `--balance piece`, labeller `--piece-balance`).
- **Models:** `nl_v6`, `nl_v6_large`, `nl_v6_noaria`; `meter_v6` (+ `_s1`), `meter_v6_large` (+ `_s1`), `meter_v6_ne`, `meter_v6_noaria`
  (note encoder). Not published (`PUBLISH=0`) until compared: whole pieces against `nl_gq_mc + meter_v4_gq`.
  `pace/v2_jobs.sh` publishes no v6 model at all unless `PUBLISH=v6` (since 2026-12-02, when `pace/v2_btft.sh`'s
  `btmeter` / `btmeter2` were queued without `PUBLISH=0`: `scripts/publish_model.py` would have made
  `meter_v6_ft` the demo's default on its component scores alone); one is published by hand once the whole
  pieces pick it.
- **The PM2S arm** (stage 3, when `outputs/runs/pm2s_hos/best.pt` is here): PM2S (`pm2s_hos`) on the v6
  training data's notes (`mpmtrack`), `meter_v6_pmhs` trained for its beats (`mpm`, `mpmres`: round 9's
  `meter_v4_gq_pmhs` recipe, 80k steps), whole pieces on PM2S's beats (`mpmev1`-`2`). It needs
  `outputs/runs/pm2s_hos/best.pt`, `configs/beat_noise_pm2s_hos.json` and `outputs/runs/meter_v4_gq_pmhs/best.pt`
  (trained on Michael's account: copied in). If stage 3 went in without them, `STAGE=pm2s` adds only the arm,
  behind the stage 3 jobs still queued (`mtests`, `mresume`, found by name), and makes a pending `mfinal`
  wait for it too (`scontrol update`; with none pending it submits one).
- **All 80k steps for every v6 meter model** (`--patience 0`; `--patience 8` until 2026-12-01, when it ended
  four of the six at 22-26k, their best a validation spike at 6-10k, while `meter_v6_s1` ran on and climbed
  from ~0.72 to 0.776 at 68k as the learning rate came down). `STAGE=extend` takes the early-stopped ones on
  to their last step (`pace/v2_jobs.sh extend`: `train_meter.py --resume --extend`, on their own
  learning-rate schedule, as if they had never stopped; a run that ran all its steps is left alone):
  `mext` (`meter_v6`, `_s1`, `_ne`, `_noaria`) and `mextl` (`_large`, `_large_s1`) after a queued
  `mresume`, `mpmext` (`meter_v6_pmhs`, then its PM2S evaluation) after `mpmres` when `mpm` started with
  the old recipe; a pending `meval` is made to wait for `mext` / `mextl`, a pending `mpmeval` for `mpmext`.
- **The whole pieces, two systems a job, each labeller's beat decoding tuned first.** Every v6 system is
  `_bd` (the labeller's tuned beat decoding, as the release), and no v6 labeller had `beat_decode.json`:
  on 2026-12-02 `meval` and `mpmeval` skipped every v6 system and scored the release alone; and 13 systems
  at 50-75 min each, on ASAP and Gangqinpu, do not fit one 8 h job. (Measured on 2026-12-02: ~20 min a v6 system for both test sets, two to a job in 21-40 min; each job now asks for PER_JOB + 1 hours, not 8, so they do not hold the GPU-minutes cap.) Stage 3's `mresume` now tunes the three
  (`pace/v2_jobs.sh beatdecode`, which leaves a labeller tuned after its `best.pt` alone), and the whole
  pieces go `PER_JOB` (2) systems a job: `mev1`-`3` (`nl_v6` on each v6 meter model and on `meter_v4_gq`),
  `mevl1`-`3` (`nl_v6_large` the same), `mevn1` (`nl_v6_noaria + meter_v6_noaria`, the release),
  `mpmev1`-`2` (PM2S's beats), each system `,missing` (a job run again scores only what it has not).
  `STAGE=evals`, with the models done, runs them again: `mbd`, `mbdl`, `mbdn` tune `nl_v6`, `nl_v6_large`,
  `nl_v6_noaria`; each labeller's whole pieces after its own; `mfinal` after them all; a pending
  `bteval` (`pace/v2_btft.sh`, `nl_v6`'s systems on the fine-tuned trackers' beats) made to wait for `mbd`.
- **The seq2seq model trained with Gangqinpu, on the whole pieces** (`STAGE=seq2seq`, since 2026-12-03).
  `sf_c128_gq30` was trained on Michael's account, and its whole-piece scores came from that account; it was never
  paired with the release (`nl_v6 + meter_v4_gq_pmhs` on `pm2s_hos`'s beats). Copy its run folder in first
  (`unzip -o pmp105_windows.zip` at the repo root gives `outputs/runs/sf_c128_gq30/`: `best.pt`, `vocab.json`,
  `feature_stats.json`, `status.json` done). `sqsb` scores it on Beat This!'s beats (`sf_c128_gq30:meter:sb`, as the
  seq2seq model before), and `sqpm` on PM2S's beats (`:spm`, when `outputs/runs/pm2s_hos/best.pt` is here). Both cover
  ASAP and Gangqinpu, `--only-missing`. `sqfinal` (`afterany`) then runs Beyer & Dai's metrics and the paired
  comparisons (`scripts/compare_systems.py`): the new seq2seq against the classical-only one, the release, the
  release before it and Beyer & Dai, plus PM2S's beats against Beat This!'s. A pending `btfinal` / `mfinal` is made to wait for
  `sqfinal`, so two scorings never write `results.json` at once. `SEQ_NEW=<run>` scores another seq2seq run the
  same way.
- The current `data/processed` is kept as `data/processed_pre_v6`.
- To read the results on a laptop without copying terminal output: `pace/bundle_results.sh` writes them as one
  .tgz to stdout (its header has the PowerShell line: one ssh connection, unpacked under `outputs/pace_pull/`).

To bring the results back:

```bash
cd ~/scratch/dl-proj-2026 && tar czf v2_data.tgz data/raw/pianocore/atepp/audio/fetch_report.json data/raw/pianocore/atepp_tk/retranscribe_report.json data/processed/report.json data/processed/meter/*report*.json outputs/runs/*_v6*/config.json outputs/runs/*_v6*/log.csv outputs/runs/*_v6*/eval_*.json outputs/system_eval/results.md outputs/system_eval/paired.md outputs/system_eval_gangqinpu/results.md outputs/system_eval_gangqinpu/paired.md slurm-d*.out slurm-m*.out 2>/dev/null; ls -la v2_data.tgz
```

## 4am. Our Beat This!: retrained without ASAP, fine-tuned on piano, plain and multi-task, cross-fitted

`pace/v2_btft.sh` retrains Beat This! from scratch on its published data without ASAP, fine-tunes it on
the v6 data (classical and modern, recordings and renders, the four cells balanced) in two versions,
cross-fitted so the meter model's training beats come from a model that never heard the piece, then
retrains the meter model on each version's beats. Run it as steps 3b, 4 and 5 of the run order above.

- **Plain** (`bt_ft`) and **multi-task** (`bt_ftm`, `src/bt_multitask.py`: also learning each frame's
  time signature from the score alignment, which fixes the notated beat level; the head is dropped
  after training): the same base, data, folds and recipe otherwise.
- Each: a model on every fold (`*_full`: tracks the test recordings, would serve the demo) and one
  leaving each fold out (`*_fold0`-`3`: the training performances' beats, each piece by the model that
  never heard it).
- Fine-tuning data (`scripts/export_beat_this.py`): ASAP (renders, its MAESTRO recordings), PianoCoRe
  (PERiScoPe and Aria-MIDI renders, ATEPP / GiantMIDI-Piano's downloaded recordings), Gangqinpu
  (recordings, renders); never a test piece; folds by piece. Recordings count twice as much as
  renders (`--shares`): renders add pieces with no recording, but the meter model's training beats of
  those pieces (PERiScoPe, clean ASAP, Aria-MIDI: about 40% of its draws) come from renders, so the
  tracker must not become better on renders than on recordings.
- Once, on the login node: FluidSynth and the SoundFonts as for 4ak, and `pip install pytorch-lightning`.
  Space: ~108 GB for Beat This!'s data without ASAP (`EXCLUDE="asap,harmonix"`: ~63 GB) plus ~25 GB.

```bash
bash pace/v2_btft.sh                    # stage 1, train (4 jobs): refuses before pace/v2_data.sh's build
STAGE=finetune bash pace/v2_btft.sh     # stage 2, the 10 fine-tunes (8 jobs)
STAGE=resume bash pace/v2_btft.sh       # stage 2 queued: one resume job per unfinished fine-tune instead of ftres / ftmres
STAGE=use bash pace/v2_btft.sh          # stage 3, beats, meter models, whole pieces (8 jobs)
# compute nodes without internet: fetch on the login node first (tmux), then FETCHED=1 bash pace/v2_btft.sh
python scripts/fetch_beat_this_data.py --exclude asap
```

| job | what | waits for |
|---|---|---|
| `btfetch` | the tests; Beat This!'s published data without ASAP (`scripts/fetch_beat_this_data.py`) | - |
| `btexport` | the v6 data in its format, K = 4 folds by piece, recordings twice the weight of renders, each beat's time signature (`.meter`) for the multi-task version (`export_report.json`: the mix and each fold model's hours per cell) | - |
| `btbase`, `btbase2` | Beat This! from scratch without ASAP, its recipe (`bt_noasap`) | `btfetch` |
| `ftfull`, `ft01`, `ft23`, `ftres` (stage 2) | `bt_ft_full`, `bt_ft_fold0`-`3`; any not finished resumed | stage 1 |
| `ftmfull`, `ftm01`, `ftm23`, `ftmres` | the same for the multi-task `bt_ftm_*` | stage 1 |
| `ftrfull`, `ftr0`-`3`, `ftmr...` (`STAGE=resume`) | each unfinished fine-tune resumed, up to 3.5 h (a full one 6.5 h; `--max-hours` counts the job's own hours); a run whose resume is queued is kept (cancel a pending one and run again to resubmit it alone); the pending `ftres` / `ftmres` cancelled, a pending `btprep` made to wait for these, the kept ones and `mresume` | the job training that run |
| `btprep` (stage 3) | both model sets (`outputs/beat_this/bt_ft*/models.json`); Gangqinpu's recordings tracked by both, the evaluation's by both full models (tags `ft`, `ftm`); renders against recordings for the released tracker and both new ones (`outputs/render_check_*/render_check.md`: read them before trusting `meter_v6_ft*`, whose rendered training beats should be no cleaner than real ones) | stage 2 |
| `bttrack0`-`2` | every training performance rendered once and tracked by both sets, each piece by its fold's models | `btprep` |
| `btmeter`, `btmeter2` | `meter_v6_ft`, `meter_v6_ftm` (the v6 recipe, each on its tracker's beats only) | the shards |
| `bteval`, `btfinal` | whole pieces (ASAP real, Gangqinpu): `nl_v6 + meter_v6_ft` on `bt_ft`'s beats (`_btft`), `nl_v6 + meter_v6_ftm` on `bt_ftm`'s (`_btftm`); the release `nl_gq_mc + meter_v4_gq` on each one's beats (the tracker alone); Beyer & Dai's metrics | `btmeter2` |

The fine-tuning recipe is 10 epochs (`scripts/train_beat_this.py` `FT_RECIPE`; 20 until 2026-12-01: `bt_ft_full`
gained 0.008 beat / downbeat F from epoch 4 to 9 while its validation loss rose, at 0.75 h an epoch). A run
already at or past the recipe's epochs is finished with its weights as they are.

To bring the results back:

```bash
cd ~/scratch/dl-proj-2026 && tar czf v2_btft.tgz data/beat_this_ft/export_report.json data/beat_this_ft/pieces.json outputs/beat_this/*/status.json outputs/beat_this/*/metrics.csv outputs/beat_this/bt_ft*/models.json outputs/beat_this/bt_ft*/eval_beats_*.json data/processed/meter/tracked_report*ft*.json outputs/runs/meter_v6_ft*/config.json outputs/runs/meter_v6_ft*/log.csv outputs/runs/meter_v6_ft*/eval_meter.json outputs/system_eval/results.md outputs/system_eval/results.json outputs/system_eval/paired.md outputs/system_eval_gangqinpu/results.md outputs/system_eval_gangqinpu/results.json outputs/system_eval_gangqinpu/paired.md slurm-bt*.out slurm-ft*.out 2>/dev/null; ls -la v2_btft.tgz
```

**Shipping it, if its whole pieces win** (since 2026-12-04). `btfinal`'s `paired.md` pairs `nl_v6 +
meter_v6_ft` (and `_ftm`) against the release on PM2S (`v2_nl_v6_meter_v4_gq_pmhs_d95_tidy_bd_pm_rpm_hos`),
ASAP real and Gangqinpu. If one is better beyond chance on a condition and worse on none, publish
its tracker, then its meter (on the login node, `hf auth login` once):

```bash
cd ~/scratch/dl-proj-2026 && git pull && source pace/common.sh && python scripts/publish_model.py --run outputs/beat_this/bt_ft_full && python scripts/publish_model.py --run outputs/runs/meter_v6_ft --force
```

(`bt_ftm_full` and `meter_v6_ftm` for the multi-task one.) The tracker goes into the release's
`beat_this_ft` slot (its `final.ckpt` as `model.pt`; only a model trained on every fold); the meter is
made the default only once the slot holds its set's model, not even with `--force`. The demo then
tracks recordings and MIDI uploads (rendered, as the meter was trained) with it (`src/pipeline.py
meter_beats`: `beat_source` `beat_this_ft`). Clean MIDI is not in `bteval`'s scores. To go back:
`python scripts/publish_model.py --run outputs/runs/meter_v4_gq_pmhs --force` (the slot then sits unused).

Neither won (2026-12-04), so neither is the default. The demo still offers the multi-task one as an
extra system to compare by ear (`v2_btft`, `src/release.py EXTRA_SYSTEMS`; docs/demo.md). Its two runs
are archived without touching the release, and `scripts/download_models.py` then fetches them with it:

```bash
cd ~/scratch/dl-proj-2026 && git pull && source pace/common.sh && python scripts/publish_model.py --run outputs/beat_this/bt_ftm_full --no-promote && python scripts/publish_model.py --run outputs/runs/meter_v6_ftm --no-promote
```

## 4w. The pilot: every idea at small scale (before 4v)

Before any full-scale run, `pace/v2_pilot.sh` tries each idea for beating the release cheaply, and
`outputs/pilot/report.md` gives each a go / no go (`scripts/pilot_report.py`):

| | idea | at pilot scale |
|---|---|---|
| A | meter ensembles | no training: the release's meter model on 5 views of each performance; round 7's three PM2S meter models averaged |
| B | synthetic performances of written scores (PDMX) | 3,000 scores; meter_v4_gq's recipe for 12k steps without and with them |
| C | PM2S retrained with stable optimisation | 16k steps at two rates: does the loss stay down |
| D | deleting above p 0.8 | on the release |
| E | choosing seq2seq or v2 per piece | its ceiling, from the scores |

**Before you start:** `git fetch && git checkout michael && git pull`; the queue empty (8 jobs). For
B, the scores once, on the login node (compute nodes may have no internet; about 2 GB):

```bash
python scripts/fetch_pdmx.py --list          # the Zenodo record's files
python scripts/fetch_pdmx.py --max 20000     # the scores' archive -> data/raw/pdmx/mxl/
bash pace/v2_pilot.sh
```

Without the scores, B is skipped (the script says so) and the rest runs. Nothing is published.
About 4-6 hours; `q1final` writes the report.

To bring the results back:

```bash
cd ~/scratch/dl-proj-2026 && tar czf v2_pilot.tgz outputs/pilot outputs/system_eval/results.md outputs/system_eval/results.json outputs/system_eval/paired.md outputs/system_eval_gangqinpu/results.md outputs/system_eval_gangqinpu/results.json outputs/system_eval_gangqinpu/paired.md outputs/runs/meter_v4_gq*/eval_meter.json outputs/runs/meter_v4_gq*/decode.json outputs/runs/meter_v4_gq_*p12k/log.csv outputs/runs/pm2s_pilot*/log.csv slurm-r2*.out slurm-p3*.out data/processed/meter/synthetic_report.json slurm-q1*.out slurm-met_meter_v4_gq_*p12k*.log slurm-pm2s_pilot*.log 2>/dev/null; ls -la v2_pilot.tgz
```

```bash
scp <gtid>@login-ice.pace.gatech.edu:~/scratch/dl-proj-2026/v2_pilot.tgz . && tar xzf v2_pilot.tgz
```

## 4x. The pilot, part 2: 2/4 against 4/4 (alongside 4w)

The demo writes one piece in two bar lengths (Lemon: 45 bars of 4/4 and 23 of 2/2; Maple Leaf Rag:
46 of 2/4 and 19 of 4/4). `pace/v2_pilot2.sh` tries three fixes at small scale; its jobs wait for
4w's still queued, so both fit the queue:

| | fix | at pilot scale |
|---|---|---|
| F | one meter per piece after decoding (`src/meter.py consistent_meter`, `decode.json` `one_meter`) | no training: the release's meter model with the rule at 0.5 and 0.6 (`meter_v4_gq_om5`, `_om6`), meter scores and whole pieces |
| G | the repetition features (`rep_features`, `train_meter.py --rep-features`) | 12k steps against 4w's `meter_v4_gq_p12k` |
| H | bar-length-tolerant training (`--tolerant`) | 12k steps, judged on the time signature with 2/4 = 4/4 = 2/2 |

```bash
git pull && bash pace/v2_pilot2.sh
```

Every meter evaluation now also reports `ts_acc_equiv` (2/4 = 4/4 = 2/2, 6/8 = 12/8) and
`ts_changes_per_100_bars`. `outputs/pilot/report.md` gets sections F-H. Bring the results back with
4w's command (it includes them).

## 4y. The pilot, part 3: spelling, stems and swing (alongside 4w, 4x)

Three rules on the written score, each its own system against the release (`nl_gq` + `meter_v4_gq`,
`tidy,d95`). `pace/v2_pilot3.sh` waits for 4w's and 4x's jobs still queued:

| suffix | rule | why |
|---|---|---|
| `_ps` | PKSpell's key signature and spellings (`src/pkspell.py`; Foscarin et al., ISMIR 2021, MIT) | spelling error ~12% against Beyer & Dai's 8.6%; on music21's corpus it spells 97.5% of notes right against v2's 84.9% |
| `_eg` | clefs from each staff's range, one-voice stems by the engraver's rule (`src/readable.py engrave_score`) | stem error ~51% against 25%: v2 set stems only where a staff has two voices |
| `_sw` | swung pairs written straight under a swing marking (`src/swing.py`) | Lemon: 78% -> 96% of the sheet's right-hand onsets in bars 2-7 |

```bash
module load anaconda3 && conda activate dl-proj    # the login node fetches PKSpell's weights
git pull && bash pace/v2_pilot3.sh
```

`_ps` and `_eg` are applied to the release's scores as written already
(`scripts/postprocess_scores.py`); `_sw` and all three together run through the pipeline. Section I
of `outputs/pilot/report.md` has the MUSTER and the score-similarity spelling, stem and staff
errors, with a go / no go. PKSpell was trained on ASAP's scores, our ASAP test pieces included:
Gangqinpu is its honest test.

## 4z. Headroom tests: what an idea could gain at most (no training)

Before building a proposed improvement, `pace/v2_headroom.sh` (`scripts/headroom.py`) measures its
ceiling with the released models:
- **A learned duration / position chooser** (picking each note's written length from the
  surrounding notes among the labeller's own top candidates): `nl_gq`'s heads with the best of
  their top 2 / 4, the windows rendered and scored. If even that oracle barely lifts duration
  accuracy, the chooser is not worth training.
- **Local meter repair** (a ranker over alternative grids where the decoder is unsure):
  `meter_v4_gq`'s grid against the best of the decoded one, bar lines shifted by 1-3 beats, note
  values halved or doubled, each of the 3 likeliest time signatures, and one meter per piece. Per
  piece and per 8 bars.

```bash
git pull && bash pace/v2_headroom.sh       # 4 jobs, about an hour or two
```

`outputs/headroom/report.md`; bring it back with `scp` (it is small).

## 4aa. Twelfth round: everything the pilots said to scale, one stage after another

The pilot (4w-4y) and the headroom tests (4z) left four things worth a full run. `pace/v2_round12.sh`
submits them all at once, each stage waiting for every job of the one before (`afterany`), so they
run in turn and never compete for the queue:
1. **ensemble**: round 11 (4v, `pace/v2_ensemble.sh`). Averaging three seeds beat one seed by
   0.5-0.7 MUSTER on real ASAP with the PM2S meters (the pilot's A); this is the same for the
   release's Beat This! meter, which the pilot did not test.
2. **chooser**: the duration chooser (`src/dur_chooser.py`): each note's written length picked among
   the labeller's top 4 from the notes placed around it (`scripts/train_dur_chooser.py`, trained on
   the validation windows, measured on the test windows). The headroom test found the right
   length in the top 4 for 95% of notes, and a perfect pick would raise rendered duration accuracy
   from 0.87 to 0.97. Whole pieces with it (`_dc`) and with the new defaults: one meter per piece
   (`meter_v4_gq_om6`), swing (`_sw`), and d80, MIDI input's setting.
3. **seq2seq**: the seq2seq recipe (`sf_base_reg_cab_c128`) retrained on the rebuilt data with 30% of
   its windows from Gangqinpu (`train_model.py --gangqinpu-share 0.3`, run `sf_c128_gq30`; Gangqinpu
   data was v2's biggest single gain, -1.93 MUSTER on pop). Up to 3 x 8 h jobs, each resuming the
   last; whole pieces on ASAP and Gangqinpu.
4. **pm2s**: round 9 (`pace/v2_pm2s2.sh`), PM2S retrained with stable settings (the pilot's C).

```bash
git pull && bash pace/v2_round12.sh                       # all four stages, ~27 jobs, 2-3 days
STAGES="chooser seq2seq" bash pace/v2_round12.sh          # only some, in this order
```

Reports: `outputs/round11/report.md` (ensembles), `outputs/round12/report.md` (the chooser on the
windows and on whole pieces, the new defaults, seq2seq with Gangqinpu against seq2seq before and
against v2), and round 9's `outputs/compare` and `paired.md`. If `sf_c128_gq30` is not finished after
its three jobs, `STAGES=seq2seq bash pace/v2_round12.sh` resumes it. Nothing is published (`PUBLISH=0`).

## 4ab. Thirteenth round: what a better grid is worth, and meter pretraining

The grid is v2's bottleneck (onset F1 0.78-0.86 on the true grid, 0.26-0.49 on the meter models'),
and every meter idea so far moved it little. `pace/v2_round13.sh`:
- **grid** (starts at once, ~4 GPU hours): whole pieces of the release with a perfect meter model on
  its tracked beats (`_og`, the ceiling of any meter fix), with the annotated beats too (`_ogt`), on
  the seq2seq system's score aligned to the performance (`_s2g`: seq2seq is ~2 MUSTER better on
  ASAP and writes its bar lines from the notes), and with the labeller's bar lines fed back to the
  decoder (`_rf`). `src/grid_sources.py`; `system_scores.py --grid / --refine`.
- **pretrain** (waits for every job already queued, round 12, unless `PRETRAIN_AFTER=now`):
  Aria-MIDI's unique subset (32,522 solo-piano transcriptions, CC-BY-NC-SA 4.0,
  `scripts/fetch_aria_midi.py`), PM2S's beats of each, the meter model pretrained to rebuild masked
  beats (`scripts/pretrain_meter.py`), then the pilot's 12k-step recipe from it
  (`meter_v4_gq_pt_p12k`) against the same recipe from scratch (`meter_v4_gq_p12k`).

```bash
git pull && bash pace/v2_round13.sh        # 9 jobs
```

`outputs/round13/report.md`: section 1 (the grid) after `g1final`, section 2 (pretraining) after `p1final`.

## 4ac. Simpler rhythms (any time; 4 jobs)

v2 writes the rhythm it hears: a detached off-beat eighth as a 1/6-beat note and rests, a rushed run
as 32nds or a quintuplet, where an arrangement writes plain eighths and sixteenths (the Lemon demo:
28 of its 69 bars had a rare rhythm). `pace/v2_simplicity.sh` measures, on whole pieces:
- `_sp10`, `_sp20`: rarer rhythms cost 1 or 2 times their complexity in the labeller's choice
  (`src/labeller.py rhythm_complexity`);
- `_sl`: rare written lengths made plain (`src/readable.py simplify_lengths`);
- `_sp20_sl`: both (Lemon: 28 -> 8 bars);
- `_jf`: the demo's jump fix, where Lemon's 3/4 and 2/4 bars came from.

```bash
git pull && bash pace/v2_simplicity.sh
```

`outputs/simplicity/report.md`: how often each writes a rare rhythm against the reference scores,
MUSTER (onset / offset parts), score similarity's duration error, and MUSTER against the release.

## 4ad. Articulation pilot (any time; 6 jobs)

The labeller writes the length it hears: a detached off-beat eighth comes out as a 1/6-beat note and
rests (Lemon: 124 rare written lengths). Training varies played lengths by only ~15%, so it never
learned that written lengths do not follow played ones. `src/dataset.py articulate` plays training
windows detached, legato or held, stretch by stretch and hand by hand, with the targets unchanged
(`train_labeller.py --articulation`). `pace/v2_articulation.sh` trains `nl_gq`'s recipe for 20k
steps without and with it on half the windows (`nl_gq_p20k`, `nl_gq_art_p20k`), evaluates both on
the test windows and on whole pieces with `meter_v4_gq`.

```bash
git pull && bash pace/v2_articulation.sh
```

`outputs/articulation/report.md`: duration accuracy on the windows, rare rhythms against the
reference scores, MUSTER paired, and a go / no go for `nl_gq`'s full recipe with it.

## 4ae. Fourteenth round: pretrained meters, more pretraining data, beat errors, a pretrained labeller

Round 13: a perfect meter model would gain ~1 MUSTER on ASAP, perfect beats as well ~4 (real) and 6
(clean); the meter's Aria-MIDI pretraining lifted its 12k pilot on every real test set. Four
experiments side by side (`pace/v2_round14.sh`, 19 jobs), none waiting for another:
- **A:** `meter_v4_gq`'s full recipe from the pretraining, three seeds (`meter_v4_gq_ptr*`), their
  ensembles (`_ens3`, `_ens3t`), whole pieces against the release and round 11's ensemble.
- **B:** Aria-MIDI's deduped subset (~150k files), the pretraining on them (`meter_pt150`), the
  12k pilot from it (`meter_v4_gq_pt150_p12k`) against round 13's from 32k files.
- **C:** which beat-tracking errors cost the most (`scripts/beat_errors.py`, CPU):
  `outputs/beat_errors/report.md`.
- **D:** the labeller's masked-note pretraining (`scripts/pretrain_labeller.py`), `nl_gq`'s recipe for
  20k steps from it (`nl_gq_ptl_p20k`) against the same from scratch (`nl_gq_p20k`, 4ad's).

```bash
git pull && bash pace/v2_round14.sh
```

`outputs/round14/report.md` (A, B, D) after `r4final`.

## 4af. Fifteenth round: the release candidate on PM2S's beats

Round 9's stably retrained PM2S (`pm2s_hos`) with its meter model (`meter_v4_gq_pmhs`) beat the
release by 2.3 MUSTER on real ASAP and 4.3 on clean MIDI; round 12's seq2seq with Gangqinpu
(`sf_c128_gq30`) beat it everywhere. Four experiments side by side (`pace/v2_round15.sh`, 12 jobs;
every PM2S job gets `PM2S_WEIGHTS` / `PM2S_TAG=hos`):
- **A:** the candidate, no training: `nl_gq+meter_v4_gq_pmhs:tidy,d95,jf,pm,rpm` (and d80 on clean).
- **B:** its meter from the Aria-MIDI pretraining, three seeds (`meter_v4_gq_pmhs_ptr*`), their
  ensemble (`_ptr_ens3`) and the four with `meter_v4_gq_pmhs` (`meter_v4_gq_pmhs_ens4`), each in A.
- **C:** seq2seq given PM2S's beats of the notes (`sf_c128_gq30:meter:spm`; system `_spm_hos`).
- **D:** v2 on the new seq2seq's grid (`s2gq`: `--grid seq2seq --grid-run sf_c128_gq30`).

```bash
git pull && bash pace/v2_round15.sh
```

`outputs/round15/report.md` after `r5final`: each against the release and against seq2seq, and the
best system per condition.

**Part b** (`pace/v2_round15b.sh`, 5 jobs, after `v2_round15.sh`): the team's published release from
Hugging Face (`nl_gq_mc + meter_v4_gq`, beat decoding and `_jf`) scored on our test pieces, and the
candidate with `model`'s beat decoding (nl_gq's tuned `beat_decode.json` from the same release). Its
files are fetched on the login node (`outputs/runs/nl_gq_mc_hf`); `x5final` scores everything again
after `r5final` and adds both, and every system's share of rare rhythms, to the round 15 report.

```bash
bash pace/v2_round15b.sh
```

## 4ag. The rhythm prior pilot: fewer stray triplets (any time; 6 jobs)

v2 writes triplets the playing does not support (Lemon: 62% of bars with a rare rhythm), because
the labeller places each note on its own; a global penalty on rare rhythms cost 0.3-0.7 MUSTER on
classical. `pace/v2_rhythm.sh`: the beat decoding (`src/beat_decode.py`) decodes the beats' families
(straight / triplet / other) as a sequence with a prior learned from the written scores
(`scripts/fit_rhythm_prior.py`: how rare a triplet beat is, that triplets come in runs); its weight
tuned on the validation windows with the rest (`tune_beat_decode.py --prior-file`), against the same
tuning without it, then round 15's candidate with each on whole pieces. Go: rare rhythms down on
Gangqinpu, MUSTER not worse beyond chance anywhere.

```bash
git pull && bash pace/v2_rhythm.sh
```

`outputs/rhythm/report.md` after `rpfinal`.

## 4ah. Sixteenth round, part A: a time-signature prior (any time after round 15's meters; 5 jobs)

Two of round 15's three pretrained meter seeds (`meter_v4_gq_pmhs_ptr_s1`, `_s2`) lose 10-21 points
of time-signature accuracy on ASAP, PM2S's beats. The tolerant accuracy drops too, so this is more
than bars halved or doubled: they read 4/4 as 12/8, which is not among `meter_v4_gq_pmhs`'s most
common errors. Their downbeats hold. `pace/v2_round16.sh` adds a prior from the written scores' meters
to the decoder (`src/meter.py ts_logprior`, `DecodeConfig.ts_prior_weight`). It is the share of the
training scores' beats in each time signature (ASAP, PERiScoPe and Gangqinpu averaged), added at
every beat. Its weight is tuned on validation on top of each meter's own tuned decoder
(`eval_meter.py --ts-prior`). Each of the six round 15 meters gets a copy, `<meter>_tsp` (the same
checkpoint, `pace/v2_jobs.sh tsprior`), tested on PM2S's beats. No training, and no new systems, so
it can run while round 15's scoring does.

```bash
git pull && bash pace/v2_round16.sh
```

`outputs/round16/report.md` after `r6final` lists each meter against its `_tsp` copy, the bars each
reads wrong, and the performances written in 6/4 (6/4 read as 6/8 is every meter's costliest error).
Part B, the prior in the candidate's systems or a seq2seq-led round, is commented out at the end of
the script until round 15's report decides which.

## 4ai. Seventeenth round: the labeller for PM2S's beats, and meter ensembles (13 jobs)

The release (`nl_v6 + meter_v4_gq_pmhs`, PM2S `pm2s_hos`'s beats) gives `nl_v6` beats from a tracker it
was not trained for: its training grid and its beat decoding used Beat This!'s errors
(`configs/beat_noise.json`). On the whole pieces the grid is still the bottleneck (onset F1 0.857 on the
true grid, 0.697 on the tracked beats, 0.488 on the meter model's grid), and meter seeds differ by up to
~0.9 MUSTER. `pace/v2_round17.sh` does both fixes at once:

- **A** `nl_v6_pmhs`: `nl_v6`'s recipe with PM2S's fitted errors (`configs/beat_noise_pm2s_hos.json`),
  then its beat decoding tuned on those errors (`tune_beat_decode.py` now takes the labeller's own
  training noise from its `config.json`; `beat_noise` is recorded in `beat_decode.json`).
- **B** two more seeds of `meter_v6_pmhs` (`_s1`, `_s2`), then three ensembles, each with its own
  decoder tuned on PM2S's errors: `meter_pmhs_ens3` (`meter_v4_gq_pmhs` + `meter_v6_pmhs` + `_s1`),
  `meter_pmhs_ens4` (the same + `_s2`) and `meter_v6_pmhs_ens3` (the three v6 seeds).
  `scripts/export_models.py` now packs an ensemble into one `model.pt`, so one can be published.

**Before you start:** `pm2s_hos`, `meter_v4_gq_pmhs`, `meter_v6_pmhs` and `nl_v6` done, and PM2S's
tracked beats of the v6 data (`data/processed/meter/tracked_*_pm2s_hos.npz`, from `pace/v2_data.sh`).
The script checks these and stops if any is missing, or if round 17 is queued already. 13 jobs.

```bash
cd ~/scratch/dl-proj-2026 && git pull && bash pace/v2_round17.sh && squeue -u $USER
```

| job | what | waits for |
|---|---|---|
| `p17tests` | the test suites (CPU) | - |
| `p17nl` | `nl_v6_pmhs` trained, evaluated on the true grid | `p17tests` (ok) |
| `p17nlres` | resumed if not finished; beat decoding tuned on PM2S's errors, evaluated | `p17nl` (any) |
| `p17met1`, `p17met2` | `meter_v6_pmhs_s1`, `_s2` trained, tuned, evaluated with PM2S's beats | `p17tests` (ok) |
| `p17metres` | either resumed if not finished, then evaluated | `p17met1`, `p17met2` (any) |
| `p17ens1` | `meter_pmhs_ens3`, `meter_pmhs_ens4` made, decoders tuned, evaluated | `p17metres` (any) |
| `p17ens2` | `meter_v6_pmhs_ens3` the same | `p17metres` (any) |
| `p17sys1` | whole pieces: `nl_v6_pmhs + meter_v4_gq_pmhs` (A alone) | `p17nlres` |
| `p17sys2` | `nl_v6 + meter_v6_pmhs_s1`, `_s2` (the seed spread) | `p17metres` |
| `p17sys3` | `nl_v6 + meter_pmhs_ens3`, `+ meter_pmhs_ens4` (B alone) | `p17ens1` |
| `p17sys4` | `nl_v6 + meter_v6_pmhs_ens3`; `nl_v6_pmhs + meter_pmhs_ens4` (A and B) | `p17ens1`, `p17ens2`, `p17nlres` |
| `p17final` | Beyer & Dai's metrics, `paired.md` (ASAP, Gangqinpu) | `p17sys1-4`, and any queued `sqfinal` / `btfinal` / `mfinal` |

Every systems job uses the release's configuration (`tidy,d95,bd,pm,rpm`, PM2S's beats) on ASAP (real,
clean) and Gangqinpu (recordings, aligned notes), with `--only-missing`, so running one again scores
only what it has not. Nothing is published (`PUBLISH=0`).

**What to check:** `outputs/system_eval/paired.md` and `outputs/system_eval_gangqinpu/paired.md`, the
round 17 pairs (`scripts/compare_systems.py R17_PAIRS`), each against the release
`v2_nl_v6_meter_v4_gq_pmhs_d95_tidy_bd_pm_rpm_hos`: `nl_v6_pmhs` alone, each ensemble alone, both
together, `nl_v6_pmhs` against `nl_v6` on `ens4`, each new seed alone (how far chance alone moves it),
the v6 ensemble against its seed 0, and `nl_v6 + meter_pmhs_ens4` against the best seq2seq. A winner is better
beyond chance on a condition and worse on none (`*` = the 95% interval clears 0). The meter scores are
in `outputs/runs/meter_*/eval_meter*.json` (`python3 scripts/compare_runs.py`).

**If something goes wrong:**
- *A training did not finish in 8 h:* its resume job (`p17nlres`, `p17metres`) continues from `last.pt`.
  If that one also ran out, submit the same `--wrap` again (`PUBLISH=0 bash pace/v2_jobs.sh labellers
  nl_v6_pmhs`, or `meters` / `trackers` for the seeds), then the systems jobs.
- *A systems job failed or ran out:* submit its line from the script again (`,missing` skips what is
  scored), then `p17final`'s line.

**Publishing the winner** (`pm2s_hos` is the release's `pm2s` slot since 4af): a labeller with
`python scripts/publish_model.py --run outputs/runs/nl_v6_pmhs --force`; an ensemble with
`python scripts/publish_model.py --run outputs/runs/meter_pmhs_ens4 --force`. Each member is checked
(trained for PM2S's beats, all for the same beats, its decoder and evaluation present); the slot then
holds the packed `model.pt`, which `load_meter` reads as an ensemble. `--force` because the gate
compares component scores, and the whole pieces decide.

To bring the results back (Windows PowerShell, from the repo folder; `pace/bundle_results.sh` includes
the ensembles' and the v6 labellers' files):

```powershell
New-Item -ItemType Directory -Force outputs\pace_pull | Out-Null; Set-Location outputs\pace_pull; cmd /c "ssh <gtid>@login-ice.pace.gatech.edu bash scratch/dl-proj-2026/pace/bundle_results.sh > bundle.tgz"; tar xzf bundle.tgz; Remove-Item bundle.tgz; Set-Location ..\..
```

## 4v. Eleventh round: meter ensembles (any time after 4q)

The grid is v2's bottleneck: the labeller's window onset F1 is 0.78-0.86 on the true grid and
0.26-0.49 on the meter models' grids. And meter models of one recipe differ a lot from seed to seed
(time-signature accuracy up to 0.09 apart; ~0.9 MUSTER on whole pieces), more than most changes
measured, while a larger model overfits. This round averages several meter models' probabilities
before the decoder (`src/meter.py` MeterEnsemble, `scripts/make_ensemble.py`), each ensemble with its
own decoder tuned on validation, and measures them on whole pieces against the release's
`nl_gq` + `meter_v4_gq`. Nothing is published (`PUBLISH=0`).

**Before you start:** `git fetch && git checkout michael && git pull` (this round's code is on `michael`), and the pilot (4w) first;
room for 7 jobs in the queue. The script lists any earlier round's file it needs and stops if one is
missing. `nl_gq` and `meter_v4_gq` come from the model repo (`scripts/install_run.py`) when this
account has not trained them; when this account's `meter_v4_gq` is a different training of the same
recipe, the published one joins as a fourth member (`meter_v4_gq_ens4`).

```bash
bash pace/v2_ensemble.sh
```

| job | what | waits for |
|---|---|---|
| `e1tests` | the test suites (CPU) | - |
| `e1prep` | models from the repo where missing; Gangqinpu's whole test pieces if missing; `meter_v4_gq_tta` (the release's model on 5 views: as is, -3 / +3 semitones, x0.9 / x1.1 time) | `e1tests` |
| `e1train` | `meter_v4_gq_s1`, `meter_v4_gq_s2` (the release's recipe, seeds 1 and 2), about 3 h | `e1tests` |
| `e1ens` | `meter_v4_gq_ens3` (3 seeds), `meter_v4_gq_ens3t` (3 seeds x 5 views), `meter_v4_gq_ens4` (if made) | `e1train`, `e1prep` |
| `e1asap`, `e1gq` | whole pieces with `nl_gq` at the release's settings (`tidy,d95`), every meter model above; and `d80` on the release and on `ens3t` | `e1ens` (finished or not), `e1prep` |
| `e1final` | Beyer & Dai's metrics on both test sets, `paired.md`, `outputs/round11/report.md` | `e1asap`, `e1gq` (finished or not) |

**What to check:** `outputs/round11/report.md`: the meter scores of every seed and ensemble, the
whole pieces paired against the release, and the verdict (better beyond chance on a condition and
worse on none). The single seeds against the release show how far chance alone moves it.

**If something goes wrong:**
- *A seed did not finish in 7.5 h* (`e1ens` and after are cancelled): `bash pace/v2_ensemble.sh` again
  (it resumes from `last.pt`; what finished is kept).
- *Only the ensembles and the evaluation again:* `STAGE=eval bash pace/v2_ensemble.sh`.
- *`e1prep` failed on the download* (a private repo needs `hf auth login` once): log in and run again.

To bring the results back (PACE, then your machine, from the repo folder):

```bash
cd ~/scratch/dl-proj-2026 && tar czf v2_ensemble.tgz outputs/round11 outputs/system_eval/results.md outputs/system_eval/results.json outputs/system_eval/paired.md outputs/system_eval_gangqinpu/results.md outputs/system_eval_gangqinpu/results.json outputs/system_eval_gangqinpu/paired.md outputs/runs/meter_v4_gq*/eval_meter.json outputs/runs/meter_v4_gq*/decode.json outputs/runs/meter_v4_gq_*/config.json outputs/runs/meter_v4_gq_s*/log.csv slurm-e1*.out slurm-met_meter_v4_gq_s*.log 2>/dev/null; ls -la v2_ensemble.tgz
```

```bash
scp <gtid>@login-ice.pace.gatech.edu:~/scratch/dl-proj-2026/v2_ensemble.tgz . && tar xzf v2_ensemble.tgz
```

## 5. Compare the runs and bring results back

```bash
python3 scripts/compare_runs.py      # every evaluated run -> outputs/compare/ (login node, seconds)
```

It writes three files to `outputs/compare/` and prints the first:

| file | what |
|---|---|
| `summary.md` | the runs (size, context notes, aux head, regularization, best validation loss, epochs, how training ended, whether it trained on real transcriptions), then per test set the system output (meter mode, what the demo runs) and onset / bar F1 in every context mode; best value per column in bold |
| `margins.md` | the guard-margin sweeps, per run and test set, with chained / none as the two extremes |
| `results.csv` | every number, one row per run, test set and mode |

Copy the folder to the Windows machine (run in PowerShell from the repo folder) and open the `.md`
files in VS Code with Ctrl+Shift+V to see the tables rendered:

```powershell
scp -r <gtid>@login-ice.pace.gatech.edu:~/scratch/dl-proj-2026/outputs/compare ./outputs/
```

```bash
scp -r <gtid>@login-ice.pace.gatech.edu:~/scratch/dl-proj-2026/outputs/runs/sf_base ./outputs/runs/
```

Skip the `*.pt` files if you only need the logs and metrics (`log.csv`, `eval_pieces_*.json`,
`musicxml/`). The checkpoints are what goes to Hugging Face.
