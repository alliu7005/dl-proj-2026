#!/bin/bash
# v2, seventeenth round (2026-12-03): the labeller trained for the beats the release gives it, and meter
# ensembles for PM2S's beats. On the login node, from the repo root, after git pull (13 jobs):
#   bash pace/v2_round17.sh
#
# Why (docs/experiments.md, "Seventeenth round"):
#   A  nl_v6_pmhs: nl_v6's recipe, its training grid timed with PM2S (pm2s_hos)'s fitted errors
#      (configs/beat_noise_pm2s_hos.json) instead of Beat This!'s. The release (nl_v6 + meter_v4_gq_pmhs)
#      gives nl_v6 PM2S's beats, but nl_v6 was trained and its beat decoding tuned on Beat This!'s errors;
#      matching the labeller's grid noise to the tracker was round 3's largest gain. On "A Cruel Angel's
#      Thesis" nl_v6 writes triplets in 23% of the beats (4% on Gangqinpu's references), most of them notes
#      played on straight positions. Its beat decoding is tuned on PM2S's errors too (tune_beat_decode.py
#      takes the labeller's own training noise since round 17).
#   B  meter ensembles for PM2S's beats. Round 12's pilot: three seeds averaged beat one by 0.49-0.71 MUSTER
#      on real ASAP with the PM2S meter models; round 11's ens3t -0.90 real. Never shipped: the release
#      held single checkpoints (scripts/export_models.py now packs an ensemble into one model.pt). Two
#      more seeds of meter_v6_pmhs (the v6 data for PM2S's beats), then three ensembles:
#        meter_pmhs_ens3     meter_v4_gq_pmhs (the release's) + meter_v6_pmhs + meter_v6_pmhs_s1
#        meter_pmhs_ens4     the same + meter_v6_pmhs_s2
#        meter_v6_pmhs_ens3  meter_v6_pmhs + _s1 + _s2 (one recipe, three seeds)
#      each with its own decoder tuned on PM2S's errors, evaluated with PM2S's beats.
#   Whole pieces (ASAP real and clean, Gangqinpu; tidy, d95, bd, PM2S's beats: the release's configuration)
#   for each change alone, both together, and each new seed alone (the seed spread). p17final: Beyer & Dai's
#   metrics and the paired comparisons (scripts/compare_systems.py R17_PAIRS, paired.md) against the
#   release, v2_nl_v6_meter_v4_gq_pmhs_d95_tidy_bd_pm_rpm_hos. Nothing is published (PUBLISH=0): the
#   whole pieces decide, then scripts/publish_model.py --run outputs/runs/<the winner> --force by hand
#   (pace/README.md, 4ai).
#
#   job          what                                                                    waits for
#   p17tests     the test suites (CPU)                                                   -
#   p17nl        nl_v6_pmhs trained, evaluated on the true grid                          p17tests (ok)
#   p17nlres     resumed if not finished; its beat decoding tuned (PM2S's errors)        p17nl (any)
#   p17met1, 2   meter_v6_pmhs_s1, _s2 trained, tuned, evaluated with PM2S's beats       p17tests (ok)
#   p17metres    either resumed if not finished, then evaluated                          p17met1, 2 (any)
#   p17ens1      meter_pmhs_ens3, meter_pmhs_ens4 made, tuned, evaluated                 p17metres (any)
#   p17ens2      meter_v6_pmhs_ens3 the same                                             p17metres (any)
#   p17sys1-4    whole pieces, two systems a job, ASAP and Gangqinpu                     their models' jobs (any)
#   p17final     Beyer & Dai's metrics, paired.md (ASAP, Gangqinpu)                      every job above, and any
#                                                                                        queued sqfinal / btfinal /
#                                                                                        mfinal (one scoring at a time)
# Every systems job passes --only-missing (",missing"): run again, it scores only what it has not.
set -euo pipefail
GPUS=${GPUS:-cuda13}
G=(--gres=gpu:1 "--constraint=$GPUS")
PM_RUN=${PM_RUN:-pm2s_hos}
PM_TAG=${PM_TAG:-hos}
BD=${BD:-$HOME/scratch/beyer_dai}
NL=nl_v6_pmhs
SEEDS="meter_v6_pmhs_s1 meter_v6_pmhs_s2"
ENS3="meter_v4_gq_pmhs meter_v6_pmhs meter_v6_pmhs_s1"
ENS4="meter_v4_gq_pmhs meter_v6_pmhs meter_v6_pmhs_s1 meter_v6_pmhs_s2"
ENSV6="meter_v6_pmhs meter_v6_pmhs_s1 meter_v6_pmhs_s2"
done_run() { grep -qs '"phase": *"done"' "outputs/runs/$1/status.json"; }

# what this round builds on
for f in data/processed/vocab.json data/processed/meter/train_gangqinpu.pkl "outputs/runs/$PM_RUN/best.pt" \
         configs/beat_noise_pm2s_hos.json outputs/runs/meter_v4_gq_pmhs/best.pt outputs/runs/meter_v4_gq_pmhs/decode.json \
         outputs/runs/meter_v6_pmhs/best.pt outputs/runs/meter_v6_pmhs/decode.json outputs/runs/nl_v6/best.pt \
         outputs/runs/nl_v6/beat_decode.json; do
  [ -e "$f" ] || { echo "no $f: the v6 stages (pace/v2_data.sh) and the PM2S files make it"; exit 1; }
done
for r in meter_v4_gq_pmhs meter_v6_pmhs nl_v6; do
  done_run "$r" || { echo "outputs/runs/$r is not done (status.json): it must be, to be built on"; exit 1; }
done
compgen -G "data/processed/meter/tracked_*_pm2s_$PM_TAG.npz" > /dev/null \
  || { echo "no data/processed/meter/tracked_*_pm2s_$PM_TAG.npz: PM2S's beats of the v6 data (pace/v2_data.sh mpmtrack)"; exit 1; }
q=$(squeue -h -u "$USER" -o %j | grep '^p17' | paste -sd' ' - || true)
[ -z "$q" ] || { echo "round 17 is queued already ($q): bash pace/v2_round17.sh ran"; exit 1; }

ENV="source pace/common.sh"
JOBS="PUBLISH=0 bash pace/v2_jobs.sh"
# every job that runs PM2S gets the stably retrained weights and their tag (as pace/v2_data.sh)
PMENV="$ENV; export PM2S_WEIGHTS=\"\$SLURM_SUBMIT_DIR/outputs/runs/$PM_RUN/best.pt\" PM2S_TAG=$PM_TAG"
ENS="ENS_KIND=pm2s ENS_NOISE=configs/beat_noise_pm2s_hos.json"
GQOUT=outputs/system_eval_gangqinpu
GQSYS="SYS_ARGS=\"--manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real\""
BDENV="module load anaconda3; eval \"\$(conda shell.bash hook)\"; conda activate bd311; export PYTHONUNBUFFERED=1; cd \"\$SLURM_SUBMIT_DIR\""
SCORE="python scripts/beyer_dai.py score --repo $BD/MIDI2ScoreTransformer --jobs 16 --systems all"
FINAL="$ENV; python3 scripts/compare_runs.py --quiet; $BDENV; $SCORE; $SCORE --manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real; python3 scripts/compare_systems.py; python3 scripts/compare_systems.py --results $GQOUT/results.json --out $GQOUT/paired.md --ablation ''"
n=0
ID=""
submit() {
  local name=$1
  shift
  local kill=() a
  # a job needing another to succeed is cancelled when that one fails, rather than pending forever
  for a in "$@"; do case $a in --dependency=*afterok:*) kill=(--kill-on-invalid-dep=yes) ;; esac; done
  ID=$(sbatch --parsable -J "$name" -o "slurm-$name-%j.out" ${kill[@]+"${kill[@]}"} "$@")
  n=$((n + 1))
}
# sys_job <name> <dependency> <spec>...: the specs on ASAP and Gangqinpu (",missing" added), with PM2S's beats;
# fails if either fails
sys_job() {
  local name=$1 dep=$2 s list=""
  shift 2
  for s in "$@"; do list="$list $s,missing"; done
  submit "$name" "${G[@]}" -c 8 --mem=48G -t 4:00:00 "--dependency=$dep" \
    --wrap="$PMENV; rc=0; $JOBS systems$list || rc=1; $GQSYS $JOBS systems$list || rc=1; exit \$rc"
}
CFG="tidy,d95,bd,pm,rpm"   # the release's configuration on the benchmark

submit p17tests -c 8 --mem=32G -t 1:00:00 \
  --wrap="$ENV; python -m tests.test_round17 && python -m tests.test_ensemble && python -m tests.test_pm2s && python -m tests.test_beat_decode"
tests=$ID

# A: the labeller for PM2S's beats
submit p17nl "${G[@]}" -c 16 --mem=96G -t 8:00:00 "--dependency=afterok:$tests" --wrap="$ENV; $JOBS labellers $NL"
nl0=$ID
submit p17nlres "${G[@]}" -c 16 --mem=96G -t 8:00:00 "--dependency=afterany:$ID" \
  --wrap="$ENV; grep -qs '\"phase\": *\"done\"' outputs/runs/$NL/status.json || $JOBS labellers $NL; $JOBS beatdecode $NL"
nl=$ID
echo "A: $NL trained (job $nl0), resumed if needed and its beat decoding tuned: job $nl"

# B: two more seeds of meter_v6_pmhs, then the ensembles
mets=""
for s in $SEEDS; do
  submit "p17met${s##*_s}" "${G[@]}" -c 16 --mem=128G -t 8:00:00 "--dependency=afterok:$tests" \
    --wrap="$PMENV; $JOBS meters $s && $JOBS trackers $s"
  mets="$mets:$ID"
done
submit p17metres "${G[@]}" -c 16 --mem=128G -t 8:00:00 "--dependency=afterany$mets" \
  --wrap="$PMENV; $JOBS meters $SEEDS && $JOBS trackers $SEEDS"
met=$ID
submit p17ens1 "${G[@]}" -c 8 --mem=64G -t 8:00:00 "--dependency=afterany:$met" \
  --wrap="$PMENV; rc=0; $ENS $JOBS ensemble meter_pmhs_ens3 none $ENS3 || rc=1; $ENS $JOBS ensemble meter_pmhs_ens4 none $ENS4 || rc=1; exit \$rc"
ens1=$ID
submit p17ens2 "${G[@]}" -c 8 --mem=64G -t 8:00:00 "--dependency=afterany:$met" \
  --wrap="$PMENV; $ENS $JOBS ensemble meter_v6_pmhs_ens3 none $ENSV6"
ens2=$ID
echo "B: seeds (jobs ${mets//:/ }), resumed (job $met); ensembles: jobs $ens1, $ens2"

# whole pieces
sys_job p17sys1 "afterany:$nl" "$NL+meter_v4_gq_pmhs:$CFG"
s1=$ID
sys_job p17sys2 "afterany:$met" "nl_v6+meter_v6_pmhs_s1:$CFG" "nl_v6+meter_v6_pmhs_s2:$CFG"
s2=$ID
sys_job p17sys3 "afterany:$ens1" "nl_v6+meter_pmhs_ens3:$CFG" "nl_v6+meter_pmhs_ens4:$CFG"
s3=$ID
sys_job p17sys4 "afterany:$ens1:$ens2:$nl" "nl_v6+meter_v6_pmhs_ens3:$CFG" "$NL+meter_pmhs_ens4:$CFG"
s4=$ID
echo "whole pieces: jobs $s1 $s2 $s3 $s4"

# the scoring: after this round's systems and after any other scoring queued, so two never write results.json at once
others=$(squeue -h -u "$USER" -o "%i %j" | awk '$2 == "sqfinal" || $2 == "btfinal" || $2 == "mfinal" {print $1}' | paste -sd: - || true)
submit p17final -c 16 --mem=64G -t 6:00:00 "--dependency=afterany:$s1:$s2:$s3:$s4${others:+:$others}" --wrap="$FINAL"
echo "Beyer & Dai's metrics, paired comparisons: job $ID${others:+ (after the scoring queued already: ${others//:/ })}"
echo "($n jobs) watch: squeue -u \$USER; results: bash pace/bundle_results.sh (pace/README.md 4ai)"
