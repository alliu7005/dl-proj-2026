"""Piano recording (or performance MIDI) -> MusicXML, from the command line. Same pipelines as the
web demo (demo/app.py): Transkun V2, then v2 (the meter model's grid of the piece, then the note
labeller) or the seq2seq score model decoding window by window.

    python scripts/audio_to_score.py recording.wav --v2                  # -> outputs/demo/recording/
    python scripts/audio_to_score.py recording.wav --v2 --labeller outputs/runs/nl_base/best.pt \\
                                     --meter outputs/runs/meter_v2_nonote/best.pt
    python scripts/audio_to_score.py recording.mp3 --ckpt outputs/runs/sf_base_reg_cab/best.pt --out my_dir
    python scripts/audio_to_score.py performance.mid --mode chained      # skip transcription; unguarded context
    python scripts/audio_to_score.py performance.mid --v2 --beats beat_this   # Beat This! on the MIDI
                                                                         # rendered to audio, not the meter's own

v2's beats (--beats auto, the default): the tracker the meter model was trained for (src/pipeline.py
meter_beats): the release's meter (since 2026-12-03) reads PM2S's beats of the notes, PM2S as we
retrained it (--pm2s: models/pm2s/, else outputs/runs/pm2s_hos/); a meter for Beat This! its beats; a
meter for our fine-tuned Beat This! that model's (--beat-this-ft: models/beat_this_ft/, else
outputs/beat_this/<its run>/final.ckpt).

Writes transcription.mid, tokens.txt, score.musicxml, score.mid and result.json (timings, counts).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import BEAT_SOURCES, GUARD_MARGIN, MODES, ScorePipeline, V2Pipeline  # noqa: E402
from src.release import (DELETE_ABOVE, DELETE_ABOVE_MIDI, DUR_CHOOSER, GLISSANDO, GRID_TEMPO, ONE_METER,  # noqa: E402
                         EXTRA_SYSTEMS, READABLE, SWING, TEMPO_MARKS, TIDY, TWO_VOICES, default_path, extra_paths,
                         rule_settings)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="audio file (wav, mp3, flac, ...) or .mid")
    ap.add_argument("--v2", action="store_true", help="v2: meter model + note labeller (else the seq2seq model)")
    ap.add_argument("--system", default=None, choices=list(EXTRA_SYSTEMS),
                    help="v2 with another set of models (src/release.py EXTRA_SYSTEMS; implies --v2): v2_btft, the "
                         "meter model trained on our fine-tuned Beat This!'s beats (meter_v6_ftm, bt_ftm_full); "
                         "scripts/download_models.py fetches its models. --labeller / --meter / --beat-this-ft "
                         "given explicitly still win")
    ap.add_argument("--labeller", default=default_path("v2_labeller"),
                    help="v2: the note labeller (default: models/, else outputs/runs/)")
    ap.add_argument("--meter", default=default_path("v2_meter"), help="v2: the meter model")
    ap.add_argument("--ckpt", default=default_path("seq2seq"), help="the seq2seq model")
    ap.add_argument("--vocab", default=None, help="default: next to the checkpoint, else data/processed")
    ap.add_argument("--out", default=None, help="default: outputs/demo/<input name>")
    ap.add_argument("--mode", default=MODES[0], choices=list(MODES),
                    help="seq2seq: meter (default): guarded + consistent time signatures; guarded: previous output "
                         "as context, degenerate windows redone without it; chained: previous output as context, "
                         "unguarded; none: no context")
    ap.add_argument("--guard-margin", type=float, default=GUARD_MARGIN)
    ap.add_argument("--delete-above", type=float, default=None,
                    help="v2: leave a note out only when the labeller's p(delete) is above this (0.5: as "
                         f"trained, 1: keep every note; default {DELETE_ABOVE} for audio, {DELETE_ABOVE_MIDI} for MIDI, as the demo)")
    ap.add_argument("--beats", default="auto", choices=["auto", *BEAT_SOURCES],
                    help="v2: where the beats come from: auto (default: the tracker the meter model was trained for), "
                         "Beat This! (the recording; a MIDI file rendered to audio), PM2S on the notes (src/pm2s_beats.py) "
                         "or our fine-tuned Beat This! (beat_this_ft)")
    ap.add_argument("--pm2s", default=default_path("pm2s"),
                    help="v2: PM2S's weights (default: the release's, models/pm2s/; PM2S's published ones if missing; "
                         "'released': the published ones, downloaded once from Zenodo)")
    ap.add_argument("--beat-this-ft", default=None,
                    help="v2: our fine-tuned Beat This!, for a meter model trained on its beats (default: the "
                         "release's, models/beat_this_ft/, else outputs/beat_this/<the meter's run>/final.ckpt)")
    ap.add_argument("--no-tidy", action="store_true",
                    help="v2: keep written lengths that run just past the next onset (default: trim them)")
    ap.add_argument("--no-glissando", action="store_true", help="v2: write each note of a glissando, not its first and last joined by a gliss. line")
    ap.add_argument("--timing-check", action=argparse.BooleanOptionalAction, default=None,
                    help="v2: a note the labeller wrote on a triplet position but played on a straight eighth or sixteenth "
                         "is written there (src/timing.py); --no-timing-check keeps the labeller's triplets. Default: the "
                         "release manifest's verdict (off since 2026-12-03: no better on the benchmark's average); "
                         "worth turning on for pop songs, where the labeller writes triplets the playing does not have")
    ap.add_argument("--no-beat-decode", action="store_true", help="v2: take each note's likeliest split of the quarter, not one decoded a beat at a time with the timing (src/beat_decode.py)")
    ap.add_argument("--timing-beats", action=argparse.BooleanOptionalAction, default=None,
                    help="v2: a whole beat written in triplets whose timing fits straight sixteenths better is written "
                         "straight (src/timing.py check_beats); --no-timing-beats keeps the labeller's triplets. Default: "
                         "the release manifest's verdict (off since 2026-12-03); with --timing-check, for pop songs")
    ap.add_argument("--no-readable", action="store_true", help="v2: keep rests of a 16th or less, overlaps of a 16th or less, and stems as written (src/readable.py)")
    ap.add_argument("--no-fix-jumps", action="store_true", help="v2: keep the meter model's stretched bars (a jump of beats in one beat's time) as decoded")
    ap.add_argument("--no-two-voices", action="store_true", help="v2: each note into the first voice free when it starts, however many voices that takes (not two to a staff, ordered by pitch)")
    ap.add_argument("--no-tempo-marks", action="store_true", help="v2: print no tempo marks in the MusicXML (src/tempo.py)")
    ap.add_argument("--constant-tempo", action="store_true", help="v2: play the score MIDI at one tempo for the whole piece, not the grid's tempo bar by bar")
    ap.add_argument("--pkspell", action="store_true", help="v2: key signature and spellings from PKSpell (src/pkspell.py)")
    ap.add_argument("--engraving", action="store_true", help="v2: clefs from each staff's range, one-voice stems by the engraver's rule (src/readable.py engrave_score)")
    ap.add_argument("--no-swing", action="store_true", help="v2: write swung playing as played (default: straight under a swing marking, src/swing.py)")
    ap.add_argument("--no-one-meter", action="store_true", help="v2: keep the decoder's changes between 2/4 and 4/4 (default: one meter per piece, src/meter.py consistent_meter)")
    ap.add_argument("--dur-chooser", action=argparse.BooleanOptionalAction, default=DUR_CHOOSER,
                    help="v2: each written length chosen among the labeller's top 4 from the notes around it (src/dur_chooser.py; needs dur_chooser.pt next to the labeller)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if args.system:   # an extra system: its models, unless given explicitly
        args.v2 = True
        xp = extra_paths(args.system)
        for k in ("labeller", "meter", "beat_this_ft"):
            if getattr(args, k) == ap.get_default(k):
                setattr(args, k, xp[k])
        missing = [getattr(args, k) for k in ("labeller", "meter", "beat_this_ft") if not Path(getattr(args, k)).exists()]
        if missing:
            ap.error(f"{args.system}: {', '.join(missing)} missing (python scripts/download_models.py fetches them "
                     f"once they are published)")
    if args.v2:
        rules = rule_settings()   # the benchmark's verdict on the correction rules (src/release.py)
        pipe = V2Pipeline(args.labeller, args.meter, args.vocab, args.device, tidy=TIDY and not args.no_tidy,
                          glissando=GLISSANDO and not args.no_glissando,
                          timing_check=rules["timing_check"] if args.timing_check is None else args.timing_check,
                          readable=READABLE and not args.no_readable, fix_jumps=rules["fix_jumps"] and not args.no_fix_jumps,
                          two_voices=TWO_VOICES and not args.no_two_voices,
                          timing_beats=rules["timing_beats"] if args.timing_beats is None else args.timing_beats,
                          beat_decode=rules["beat_decode"] and not args.no_beat_decode,
                          tempo_marks=TEMPO_MARKS and not args.no_tempo_marks,
                          grid_tempo=GRID_TEMPO and not args.constant_tempo,
                          pkspell=args.pkspell, engraving=args.engraving, swing=SWING and not args.no_swing,
                          dur_chooser=args.dur_chooser, one_meter=None if args.no_one_meter else ONE_METER,
                          beat_source=args.beats, pm2s_weights=args.pm2s if args.pm2s == "released" or Path(args.pm2s).exists() else None,
                          bt_ft_weights=args.beat_this_ft)
    else:
        pipe = ScorePipeline(args.ckpt, args.vocab, args.device)
    print(f"model: {pipe.info}", flush=True)
    out = Path(args.out or Path("outputs/demo") / Path(args.input).stem)

    def progress(stage, frac, msg):
        print(f"  [{stage}] {msg}", end="\r" if stage == "score" else "\n", flush=True)

    if args.v2:
        delete = args.delete_above
        if delete is None:
            from src.pipeline import MIDI_EXT
            delete = DELETE_ABOVE_MIDI if Path(args.input).suffix.lower() in MIDI_EXT else DELETE_ABOVE
        res = pipe.run(args.input, out, progress=progress, delete_above=delete)
    else:
        res = pipe.run(args.input, out, mode=args.mode, progress=progress, guard_margin=args.guard_margin)
    print()
    for k, v in res.stats.items():
        print(f"  {k:16s} {v}")
    for e in res.errors:
        print(f"  warning: {e}")
    for k, v in res.files.items():
        print(f"  {k:20s} {v}")


if __name__ == "__main__":
    main()
