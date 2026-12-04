"""The released models: what is in models/ (the layout of the Hugging Face model repo), and where
the demo and scripts/audio_to_score.py look for a model: models/ first (scripts/download_models.py),
else the training run it came from (outputs/runs/, what a training machine has).

    models/
      README.md                  the model card (docs/model_card.md)
      manifest.json              what each file is, the run it came from, its sha256
      v2_labeller/  model.pt  config.json  vocab.json
      v2_meter/     model.pt  config.json  decode.json    (the tuned decoder, tempo prior included)
      pm2s/         model.pt  config.json                 (PM2S's beat tracker as we retrained it: the beats a
                                                         meter model trained for PM2S reads, src/pipeline.py
                                                         meter_beats; since 2026-12-03)
      beat_this_ft/ model.pt  config.json                 (our fine-tuned Beat This!, pace/v2_btft.sh: the beats a
                                                         meter model trained on its beats reads; filled only
                                                         when such a meter is published, since 2026-12-04)
      seq2seq/      model.pt  config.json  vocab.json  feature_stats.json

scripts/export_models.py makes it from the training runs; scripts/download_models.py fetches it.
scripts/publish_model.py puts one finished run in its slot on the Hugging Face repo when it beats the
model there (pace/v2_jobs.sh calls it after every training run), and keeps every run under runs/;
the demo pulls the repo's current default when it starts and every hour (download_models.update).
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path("models")

# The Hugging Face model repo the release is uploaded to (scripts/download_models.py --repo overrides it).
HF_REPO = "dat-dev/scoreformer"

# name -> its file in models/, and the training run's checkpoint used when models/ does not have it.
# The release's sources (export_models.py defaults; the local fallbacks: what a training machine has):
# since 2026-12-03 the v6 labeller nl_v6 with round 9's meter model for PM2S's beats, meter_v4_gq_pmhs,
# on the stably retrained PM2S, pm2s_hos (docs/experiments.md, "v6 on PM2S's beats": 2.4-4.5 MUSTER
# points better than the Beat This! release on ASAP, 0.6 on Gangqinpu's aligned notes, level on its
# recordings); before, nl_gq_mc + meter_v4_gq on Beat This!'s beats.
RELEASE = {
    "v2_labeller": {"file": "v2_labeller/model.pt", "run": "outputs/runs/nl_v6/best.pt",
                    "what": "v2 note labeller (nl_v6)"},
    "v2_meter": {"file": "v2_meter/model.pt", "run": "outputs/runs/meter_v4_gq_pmhs/best.pt",
                 "what": "v2 meter model (meter_v4_gq_pmhs: trained with Gangqinpu for PM2S's beats, its tempo-prior decoder)"},
    "pm2s": {"file": "pm2s/model.pt", "run": "outputs/runs/pm2s_hos/best.pt",
             "what": "PM2S beat tracker (pm2s_hos: retrained without our test pieces)"},
    # our Beat This! retrained without ASAP and fine-tuned on piano (pace/v2_btft.sh): its model trained on every
    # fold; the release holds it only once a meter model for its beats is published (scripts/publish_model.py)
    "beat_this_ft": {"file": "beat_this_ft/model.pt", "run": "outputs/beat_this/bt_ft_full/final.ckpt",
                     "what": "fine-tuned Beat This! beat tracker (bt_ft_full: retrained without ASAP, fine-tuned on piano)"},
    "seq2seq": {"file": "seq2seq/model.pt", "run": "outputs/runs/sf_base_reg_cab/best.pt",
                "what": "seq2seq score model (sf_base_reg_cab_c128)"},
}

# Systems the demo offers beside the release's own (v2, seq2seq), each chosen per upload on the page. Each is a
# v2 pipeline whose models are release slots (a slot name) or published runs (runs/<run>: scripts/publish_model.py
# archives every run it is given, --no-promote for these), downloaded with the release (scripts/download_models.py)
# into models/; a training machine without them uses the runs in outputs/ ("local").
# v2_btft (2026-12-04): our fine-tuned Beat This! with its meter model, the multi-task one (11.98 MUSTER on ASAP's
# real recordings against 12.26 for the plain one, level on Gangqinpu's: docs/experiments.md, "Seventeenth round
# and the fine-tuned Beat This!"); worse than the release (10.12) beyond chance, offered to compare by ear.
EXTRA_SYSTEMS = {
    "v2_btft": {
        "what": "v2 on our fine-tuned Beat This!'s beats (meter_v6_ftm, bt_ftm_full)",
        "labeller": "v2_labeller",
        "meter": "runs/meter_v6_ftm", "beat_this_ft": "runs/bt_ftm_full",
        "local": {"meter": "outputs/runs/meter_v6_ftm/best.pt", "beat_this_ft": "outputs/beat_this/bt_ftm_full/final.ckpt"},
    },
}


def extra_runs() -> list[str]:
    """The published runs (runs/<run>) the extra systems need: what download_models.py fetches beside the slots."""
    return sorted({v for sysd in EXTRA_SYSTEMS.values() for k, v in sysd.items()
                   if k in ("labeller", "meter", "beat_this_ft") and v.startswith("runs/")})


def extra_paths(name: str) -> dict:
    """{"labeller", "meter", "beat_this_ft": path} of an extra system: models/<slot or runs/<run>>/model.pt when
    it is there, else the training run's checkpoint (a slot's RELEASE run, the system's "local")."""
    sysd = EXTRA_SYSTEMS[name]
    out = {}
    for k in ("labeller", "meter", "beat_this_ft"):
        v = sysd[k]
        if v in RELEASE:
            out[k] = default_path(v)
            continue
        rel = MODELS / v / "model.pt"
        out[k] = str(rel if (ROOT / rel).exists() else Path(sysd["local"][k]))
    return out


# The settings the release is meant to run with (the demo's and audio_to_score.py's defaults): keep a
# note unless the labeller is at least this sure it is not in the score, trim written lengths
# that run just past the next onset (src/pipeline.py tidy_lengths), write glissandos as glissandos.
DELETE_ABOVE = 0.95
# MIDI input (no transcription errors to keep out): 0.8 (the pilot's D on the michael branch: -0.15
# MUSTER on clean MIDI beyond chance, level on real audio, where 0.95 stays: by ear, leaving real notes
# out of a recording's score was the problem)
DELETE_ABOVE_MIDI = 0.8
# one meter per piece (src/meter.py consistent_meter at this share of the piece): 2/4 bars of a 4/4 piece
# paired into 4/4, 2/2 written as 4/4 (the pilot's F: whole pieces level, time-signature changes ~1 per
# 100 bars instead of many, and Maple / Lemon written in one meter); a meter decode.json that sets
# one_meter itself wins
ONE_METER = 0.6
# swung playing written straight under a swing marking (src/swing.py; the pilot's I: level on the
# benchmark, Lemon bars 2-7 78% -> 96% of the sheet's onsets)
SWING = True
# each written length chosen among the labeller's top 4 from the notes placed around it
# (src/dur_chooser.py; on only where a chooser was trained for the labeller, and the benchmark decides)
DUR_CHOOSER = False
TIDY = True
# glissandos written as a "gliss." line between their first and last note (src/glissando.py)
GLISSANDO = True
# a triplet the timing contradicts written as the straight eighth / sixteenth it was played on (src/timing.py)
TIMING_CHECK = True
# the score's tempo from the meter model's grid (src/tempo.py): tempo marks printed in the MusicXML,
# and the score MIDI played bar by bar at the performer's tempo (not one tempo for the whole piece)
TEMPO_MARKS = True
GRID_TEMPO = True
# readability: short rests closed, small overlaps trimmed, stems by voice; bars the decoder stretched
# with a jump shortened (src/readable.py)
READABLE = True
# whole beats written straight where the timing fits straight sixteenths better than the labeller's
# triplets (src/timing.py check_beats)
TIMING_BEATS = True
# the labeller's splits of the quarter decoded a beat at a time, fused with the timing (src/beat_decode.py;
# the parameters tuned on validation windows, beat_decode.json next to the labeller)
BEAT_DECODE = True
FIX_JUMPS = True
# two voices to a staff at most, ordered by pitch, held notes tied, a pitch struck again ending the
# held one (src/preprocessing/detokenize.py _two_voices); engraving, not a model correction
TWO_VOICES = True

# The rules that correct a model's output (as opposed to how a rhythm is engraved) are decided by the
# benchmark (scripts/rule_verdict.py: on only when they make the whole system significantly better;
# the beat decoding, the model side, on unless it makes it worse), published in the release
# manifest's settings (publish_model.py --settings). These are the defaults above, overridden by it.
DECIDED_RULES = {"timing_check": TIMING_CHECK, "timing_beats": TIMING_BEATS, "fix_jumps": FIX_JUMPS,
                 "beat_decode": BEAT_DECODE}


def rule_settings(models: Path | None = None) -> dict:
    """{rule: on?} for DECIDED_RULES: the defaults, overridden by models/manifest.json's
    settings["rules"] (the benchmark's verdict, pulled with the models)."""
    import json
    out = dict(DECIDED_RULES)
    mf = Path(models or ROOT / MODELS) / "manifest.json"
    try:
        rules = json.loads(mf.read_text()).get("settings", {}).get("rules", {})
    except (OSError, ValueError):
        rules = {}
    out.update({k: bool(v) for k, v in rules.items() if k in out})
    return out


def default_path(name: str) -> str:
    """models/<file> if it is there, else the training run's checkpoint (paths relative to the repo)."""
    rel = MODELS / RELEASE[name]["file"]
    return str(rel if (ROOT / rel).exists() else Path(RELEASE[name]["run"]))
