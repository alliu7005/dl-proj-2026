#!/bin/bash
# v2, sixteenth round, part A: the time-signature prior (on the login node from the repo root, after
# git pull; 5 jobs; safe while round 15's r5final / x5final score: it adds no systems):
#   bash pace/v2_round16.sh
#
# Why: the Aria-MIDI pretrained meters (round 15 B) lose 10-21 points of time-signature accuracy on
# ASAP (clean and real, PM2S's beats) for two of their three seeds, the bar-length-tolerant accuracy
# too: they read 4/4 as 12/8 (absent from meter_v4_gq_pmhs's most common errors) and 2/4 as 4/4 more
# often; their downbeats hold. The decoder weighs the time-signature head alone. Part A adds a prior
# from the written scores' meters (src/meter.py ts_logprior; ASAP / PERiScoPe / Gangqinpu training
# averaged) at every beat, its weight tuned on validation on top of each meter's tuned decoder
# (pace/v2_jobs.sh tsprior: <meter>_tsp, the same checkpoint), for the six round 15 meters, then
# evaluated on PM2S's beats. No training. outputs/round16/report.md after r6final: each meter against
# its _tsp copy, the bars each reads wrong, and the performances written in 6/4 (6/4 read as 6/8 is
# every meter's costliest confusion).
#
# Part B (after round 15's report, outputs/round15/report.md): commented out at the end; which of its
# blocks to run depends on that report (v2's candidate against seq2seq, the pretrained meters' MUSTER).
set -euo pipefail
GPUS=${GPUS:-cuda13}
G=(--gres=gpu:1 "--constraint=$GPUS")
PM_RUN=${PM_RUN:-pm2s_hos}
PM_TAG=${PM_TAG:-hos}
METERS_A="meter_v4_gq_pmhs meter_v4_gq_pmhs_ptr meter_v4_gq_pmhs_ptr_s1 meter_v4_gq_pmhs_ptr_s2 meter_v4_gq_pmhs_ptr_ens3 meter_v4_gq_pmhs_ens4"
for f in "outputs/runs/$PM_RUN/best.pt" configs/beat_noise_pm2s_hos.json; do
  [ -e "$f" ] || { echo "no $f: round 9 (PM2S retrained) makes it"; exit 1; }
done
for m in $METERS_A; do
  [ -e "outputs/runs/$m/decode.json" ] || { echo "no outputs/runs/$m/decode.json: round 15 (pace/v2_round15.sh) tunes it"; exit 1; }
done
export PUBLISH=0
JOBS="PUBLISH=0 bash pace/v2_jobs.sh"
# PM2S's stably retrained weights and their tag (as round 15); every meter here was tuned with its errors
PMENV="source pace/common.sh; export PM2S_WEIGHTS=\"\$SLURM_SUBMIT_DIR/outputs/runs/$PM_RUN/best.pt\" PM2S_TAG=$PM_TAG"
TSP="TSP_NOISE=configs/beat_noise_pm2s_hos.json"
n=0
ID=""
submit() {
  local name=$1
  shift
  local kill=()
  case " $* " in *" --dependency=afterok:"*) kill=(--kill-on-invalid-dep=yes) ;; esac
  ID=$(sbatch --parsable -J "$name" -o "slurm-$name-%j.out" ${kill[@]+"${kill[@]}"} "$@")
  n=$((n + 1))
}
submit r6tests -c 8 --mem=32G -t 1:00:00 --wrap="source pace/common.sh; python -m tests.test_round16"
tests=$ID
ends=""

# A: the time-signature prior, two meters per job (an ensemble decodes three or four models)
submit t6single "${G[@]}" -c 8 --mem=48G -t 8:00:00 "--dependency=afterok:$tests" --wrap="$PMENV; $TSP $JOBS tsprior meter_v4_gq_pmhs meter_v4_gq_pmhs_ptr"
ends="$ends:$ID"
submit t6seeds "${G[@]}" -c 8 --mem=48G -t 8:00:00 "--dependency=afterok:$tests" --wrap="$PMENV; $TSP $JOBS tsprior meter_v4_gq_pmhs_ptr_s1 meter_v4_gq_pmhs_ptr_s2"
ends="$ends:$ID"
submit t6ens "${G[@]}" -c 8 --mem=64G -t 12:00:00 "--dependency=afterok:$tests" --wrap="$PMENV; $TSP $JOBS tsprior meter_v4_gq_pmhs_ptr_ens3 meter_v4_gq_pmhs_ens4"
ends="$ends:$ID"
echo "A, the time-signature prior:${ends//:/ }"

submit r6final -c 4 --mem=16G -t 0:30:00 "--dependency=afterany${ends}" --wrap="source pace/common.sh; python3 scripts/round16_report.py"
echo "outputs/round16/report.md: job $ID ($n jobs); watch: squeue -u \$USER"

# ---- Part B: after outputs/round15/report.md (uncomment what the report supports) ------------------
# B1  the prior in the candidate: where a <meter>_tsp beats its meter on real ASAP and Gangqinpu,
#     its systems (as round 15's c5asap / c5gq / m5asap / m5gq, with <meter>_tsp):
#   SPECS="nl_gq+meter_v4_gq_pmhs_tsp:tidy,d95,jf,pm,rpm,missing"
#   submit c6asap "${G[@]}" -c 8 --mem=48G -t 10:00:00 --wrap="$PMENV; $JOBS systems $SPECS"
#   submit c6gq "${G[@]}" -c 8 --mem=48G -t 6:00:00 --wrap="$PMENV; SYS_ARGS=\"--manifest outputs/system_eval_gangqinpu/manifest.json --out outputs/system_eval_gangqinpu --conditions gangqinpu,gangqinpu_real\" $JOBS systems $SPECS"
# B2  if seq2seq (sf_c128_gq30, _spm) beat the candidate: round 16 builds on seq2seq instead
#     (its beats from PM2S, the s2gq grid); written once the report says which.
# then Beyer & Dai's metrics on the new systems, as round 15's r5final.
