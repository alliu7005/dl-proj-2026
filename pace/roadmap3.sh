#!/bin/bash
# Roadmap phase 6, audio fusion (on the login node from the repo root, after git pull):
#   bash pace/roadmap3.sh
#
# The labeller also reads the recording: for every transcribed note, the onset energy and level of the 25 semitones
# around its pitch in a constant-Q spectrogram (src/audio_feats.py), so it can tell a real note from a transcription
# error and see the chord tones Transkun missed. Clean MIDI and context notes get zeros.
#   r3_feats      scripts/audio_features.py: <split>/audio_feats.npy for the transcribed and Gangqinpu splits
#                 (the MAESTRO and Gangqinpu recordings in data/raw), the lag of each performance found from the audio
#   r3_au a, b    nl_gq_tpgs_au, _au_s1: nl_gq_tpgs with --audio (two 8-hour parts; the second resumes)
#   r3_{val,asap,gq}  the whole-piece systems (the recording read again at inference), r3_score, r3_report
# -> outputs/roadmap3/{val,test,gangqinpu}.md: _au against nl_gq_tpgs on the same seed, same meter and options.
# Cut off by a time limit: run it again once none of its jobs is queued (finished parts are skipped).
set -euo pipefail
BD=${BD:-$HOME/scratch/beyer_dai}
V=outputs/system_eval_val
GQOUT=outputs/system_eval_gangqinpu
OUT=outputs/roadmap3
for f in "$BD/MIDI2ScoreTF.ckpt" outputs/runs/pm2s_hos/best.pt outputs/runs/nl_gq_tpgs/best.pt \
  outputs/runs/nl_gq_tpgs_s1/best.pt data/raw/asap/metadata.csv outputs/system_eval/manifest.json \
  "$GQOUT/manifest.json" "$V/manifest.json"; do
  [ -s "$f" ] || { echo "no $f: an earlier round makes it (pace/README.md)"; exit 1; }
done
[ -n "$(ls data/raw/maestro/*/*.wav 2>/dev/null | head -1)" ] || { echo "no MAESTRO audio in data/raw/maestro"; exit 1; }
if squeue -u "$USER" -h -o %j | grep -qE '^r3_'; then echo "these jobs are queued or running already"; exit 1; fi
mkdir -p "$OUT"
G=(--gres=gpu:1 "--constraint=${GPUS:-cuda13}")
JOBS="PUBLISH=0 bash pace/v2_jobs.sh"
PMENV="source pace/common.sh; export PM2S_WEIGHTS=\"\$SLURM_SUBMIT_DIR/outputs/runs/pm2s_hos/best.pt\" PM2S_TAG=hos"
GQSYS="SYS_ARGS=\"--manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real\""
VALSYS="SYS_ARGS=\"--manifest $V/manifest.json --out $V --conditions clean,real --tracked data/processed/val_transcribed --synth-beats $V/beats_synth.npz\""
BDENV="module load anaconda3; eval \"\$(conda shell.bash hook)\"; conda activate bd311; export PYTHONUNBUFFERED=1; cd \"\$SLURM_SUBMIT_DIR\""
SCORE="python scripts/beyer_dai.py score --repo $BD/MIDI2ScoreTransformer --jobs 16 --systems all"
submit() {  # name, sbatch arguments -> ID
  local name=$1
  shift
  ID=$(sbatch --parsable -J "$name" -o "slurm-$name-%j.out" --kill-on-invalid-dep=yes "$@")
  echo "$name: job $ID"
}

submit r3_feats -c 24 --mem=128G -t 8:00:00 --wrap="source pace/common.sh; python scripts/audio_features.py --workers 24"
dep=("--dependency=afterok:$ID")
for part in a b; do
  submit "r3_au${part}" "${G[@]}" -c 16 --mem=96G -t 8:00:00 "${dep[@]}" \
    --wrap="source pace/common.sh; $JOBS labellers nl_gq_tpgs_au nl_gq_tpgs_au_s1 && $JOBS beatdecode nl_gq_tpgs_au nl_gq_tpgs_au_s1"
  dep=("--dependency=afterany:$ID")
done

M=meter_v4_gq_pmhs
J="tidy,d95,jf,bd,pm,rpm,missing"
SYS=" nl_gq_tpgs_au+$M:$J nl_gq_tpgs_au_s1+$M:$J nl_gq_tpgs+$M:$J nl_gq_tpgs_s1+$M:$J"   # the bases: done ones are skipped
ids=""
for set in val asap gq; do
  case $set in val) A="$VALSYS " ;; asap) A="" ;; gq) A="$GQSYS " ;; esac
  submit "r3_${set}" "${G[@]}" -c 8 --mem=48G -t 8:00:00 "${dep[@]}" --wrap="$PMENV; $A$JOBS systems$SYS"
  ids="$ids:$ID"
done
submit r3_score -c 16 --mem=64G -t 6:00:00 "--dependency=afterany$ids" \
  --wrap="$BDENV; $SCORE --manifest $V/manifest.json --out $V --conditions clean,real; $SCORE; $SCORE --manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real"
S() { echo "v2_${1}_${M}_d95_tidy_jf_bd_pm_rpm_hos"; }
P=""
for s in "" _s1; do P="$P --pair $(S nl_gq_tpgs_au$s) $(S nl_gq_tpgs$s)"; done
CMP="python scripts/compare_systems.py --ablation ''$P"
submit r3_report -c 2 --mem=8G -t 1:00:00 "--dependency=afterany:$ID" \
  --wrap="source pace/common.sh; for r in data/processed/*/audio_report.json; do echo \$r; head -c 400 \$r; echo; done > $OUT/audio_report.txt; $CMP --results $V/results.json --out $OUT/val.md; $CMP --out $OUT/test.md; $CMP --results $GQOUT/results.json --out $OUT/gangqinpu.md"
echo "$OUT/val.md (the decision), test.md, gangqinpu.md after r3_report"
