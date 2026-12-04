"""Web demo: upload a piano recording, get the transcribed score back.

    python demo/app.py                                    # then open http://127.0.0.1:7860
    python demo/app.py --device cpu --port 8000
    python demo/app.py --labeller outputs/runs/nl_base_gn/best.pt --meter outputs/runs/meter_v4_gq/best.pt
    python demo/app.py --no-update                        # models/ as it is (no Hugging Face check)
    python demo/app.py --pm2s released                    # v2 on PM2S's published weights, not our retrained ones
    python demo/app.py --timing-check --timing-beats      # triplets the timing does not support written straight (pop)

The models: models/, else the training runs in outputs/runs/ (src/release.py default_path). At
start the demo brings models/ to the Hugging Face repo's current default (src/release.py HF_REPO,
scripts/download_models.py update: only when the repo's manifest differs), and checks again every
--update-every minutes while it runs: a newer default (scripts/publish_model.py promotes a better
run when its training finishes) is downloaded and swapped in between jobs. Offline, it runs on what
is there. --no-update: never check. Models given with --labeller / --meter / --pm2s / --beat-this-ft / --ckpt
stay as given.

Two systems, chosen per upload on the page (each loaded if its checkpoints exist):
  v2       (default) the meter model's grid of the whole piece from the beats of the tracker it was
           trained for, then the note labeller on every note (src/pipeline.py V2Pipeline, meter_beats;
           --labeller, --meter): the release's meter (since 2026-12-03) reads the beats of our
           retrained PM2S on the transcribed notes (--pm2s; models/pm2s/), a meter for Beat This!'s
           its beats of the recording, a meter for our fine-tuned Beat This!'s that model's beats of the
           recording (--beat-this-ft; models/beat_this_ft/, since 2026-12-04)
  seq2seq  the Scoreformer writing the score window by window (ScorePipeline; --ckpt), with its
           context modes
and the extra systems of src/release.py EXTRA_SYSTEMS, each a v2 pipeline with its own models (downloaded
with the release: published runs, models/runs/<run>/; else the training runs in outputs/), loaded when
they are there (--no-extra-systems: not):
  v2_btft  v2 on our fine-tuned Beat This!'s beats (its meter model meter_v6_ftm, the tracker bt_ftm_full;
           the release's labeller): worse than v2 on the benchmark, there to compare by ear
Everything runs in this process (Transkun, Beat This!, the models; on the GPU if there is one, else
the CPU); the page only uploads the file and shows the result. Jobs run one at a time in a
background thread; outputs go to outputs/demo/<job id>/ (input, transcription.mid, tokens.txt,
score.musicxml, score.mid, result.json). Also accepts .mid files (no transcription; v2 takes PM2S's
beats of its notes, or for a Beat This! meter, ours or the released one, tracks the MIDI rendered to
audio: what a meter for our fine-tuned Beat This! was trained on too, beat_this_render_<set>).
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import uvicorn  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse  # noqa: E402

from src.pipeline import AUDIO_EXT, MIDI_EXT, MODES, ScorePipeline, V2Pipeline  # noqa: E402
from src.release import (BEAT_DECODE, DELETE_ABOVE_MIDI, DUR_CHOOSER, FIX_JUMPS, GLISSANDO, GRID_TEMPO,  # noqa: E402
                         EXTRA_SYSTEMS, MODELS, ONE_METER, READABLE, RELEASE, SWING, TEMPO_MARKS, TIDY, TIMING_BEATS,
                         TIMING_CHECK, TWO_VOICES, default_path, extra_paths)  # the decided rules' defaults; their published verdict: rule_settings

MAX_MB = 100
STAGES = {"transcribe": (0.0, 0.45), "beats": (0.45, 0.5), "grid": (0.5, 0.55), "score": (0.55, 0.95),
          "engrave": (0.95, 1.0)}
SYSTEMS = ("v2", "seq2seq")  # in order of preference for the default; then EXTRA_SYSTEMS (src/release.py)
ALL_SYSTEMS = (*SYSTEMS, *EXTRA_SYSTEMS)


def is_v2(system: str) -> bool:
    """A v2 pipeline (the release's, or an extra system's): its options are v2's."""
    return system == "v2" or system in EXTRA_SYSTEMS
# v2: when to leave a performed note out as a transcription error (the labeller's p(delete) above it).
# Transkun adds a note that was not played for 0.19% of notes (configs/noise_stats.json halluc_rate);
# at the trained 0.5 the labeller leaves out 4.6% of a real recording's notes, a third of them score
# notes on clean MIDI. Above 0.95 it leaves out about as many as Transkun adds (0.2% on clean MIDI,
# 4% of them score notes), the default.
DELETE = {"off": 1.0, "sure": 0.95, "trained": 0.5}
DOWNLOAD_NAMES = {"musicxml": "score.musicxml", "score_midi": "score.mid",
                  "transcription_midi": "transcription.mid", "tokens": "tokens.txt"}


def create_app(pipes: dict, out_root: Path, default: str | None = None) -> FastAPI:
    """``pipes``: {"v2": V2Pipeline, "seq2seq": ScorePipeline, and any of EXTRA_SYSTEMS: V2Pipeline}, any of them."""
    if not pipes:
        raise ValueError("no system to serve")
    default = default if default in pipes else next(s for s in (*ALL_SYSTEMS, *pipes) if s in pipes)
    app = FastAPI(title="Piano to score demo")
    jobs: dict[str, dict] = {}
    todo: queue.Queue = queue.Queue()
    lock = threading.Lock()

    def update(jid, **kw):
        with lock:
            jobs[jid].update(kw)

    def worker():
        while True:
            jid = todo.get()
            job = jobs[jid]
            update(jid, status="running", started=time.time())

            def progress(stage, frac, msg):
                lo, hi = STAGES.get(stage, (0, 1))
                update(jid, stage=stage, message=msg, progress=round(lo + (hi - lo) * frac, 3))

            try:
                pipe = pipes[job["system"]]
                if is_v2(job["system"]):
                    d = DELETE[job["delete"]]
                    if job["delete"] == "sure" and job.get("is_midi"):   # no transcription errors to keep out
                        d = DELETE_ABOVE_MIDI
                    res = pipe.run(job["input"], job["dir"], progress=progress, delete_above=d)
                else:
                    res = pipe.run(job["input"], job["dir"], mode=job["mode"], progress=progress)
                update(jid, status="done", progress=1.0, stage="done", message="done", stats=res.stats,
                       errors=res.errors, files={k: str(v) for k, v in res.files.items()},
                       elapsed=round(time.time() - job["started"], 1))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                update(jid, status="error", message=f"{type(e).__name__}: {e}")
            finally:
                todo.task_done()

    threading.Thread(target=worker, daemon=True).start()

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")

    @app.get("/api/info")
    def info():
        return {"systems": {k: p.info for k, p in pipes.items()}, "default": default, **pipes[default].info,
                "audio": sorted(AUDIO_EXT), "midi": sorted(MIDI_EXT), "max_mb": MAX_MB}

    @app.post("/api/jobs")
    async def submit(file: UploadFile = File(...), mode: str = Form(MODES[0]), system: str = Form(""),
                     delete: str = Form("sure")):
        ext = Path(file.filename or "").suffix.lower()
        system = system or default
        if ext not in AUDIO_EXT | MIDI_EXT:
            raise HTTPException(400, f"unsupported file type {ext or '(none)'}; use audio or .mid")
        if system not in pipes:
            raise HTTPException(400, f"system must be one of {', '.join(pipes)}")
        if mode not in MODES:
            raise HTTPException(400, f"mode must be one of {', '.join(MODES)}")
        if delete not in DELETE:
            raise HTTPException(400, f"delete must be one of {', '.join(DELETE)}")
        data = await file.read()
        if len(data) > MAX_MB * 2**20:
            raise HTTPException(413, f"file larger than {MAX_MB} MB")
        jid = uuid.uuid4().hex[:12]
        d = out_root / jid
        d.mkdir(parents=True)
        src = d / f"input{ext}"
        src.write_bytes(data)
        with lock:
            jobs[jid] = {"id": jid, "status": "queued", "stage": "queued", "progress": 0.0,
                         "message": "waiting for the previous job", "name": file.filename, "mode": mode, "system": system,
                         "delete": delete,
                         "input": str(src), "dir": str(d), "is_midi": ext in MIDI_EXT, "created": time.time()}
        todo.put(jid)
        return {"id": jid}

    @app.get("/api/jobs/{jid}")
    def status(jid: str):
        with lock:
            job = jobs.get(jid)
            if job is None:
                raise HTTPException(404, "unknown job")
            ahead = sum(j["status"] == "queued" and j["created"] < job["created"] for j in jobs.values())
            out = {k: v for k, v in job.items() if k not in ("input", "dir", "files")}
            out["downloads"] = sorted(job.get("files", {}).keys() & DOWNLOAD_NAMES.keys())
            out["queue_ahead"] = ahead
        return out

    @app.get("/api/jobs/{jid}/files/{kind}")
    def download(jid: str, kind: str):
        job = jobs.get(jid)
        if job is None or kind not in job.get("files", {}) or kind not in DOWNLOAD_NAMES:
            raise HTTPException(404, "no such file")
        stem = Path(job["name"] or "score").stem
        return FileResponse(job["files"][kind], filename=f"{stem}_{DOWNLOAD_NAMES[kind]}")

    @app.get("/api/jobs/{jid}/input")
    def original(jid: str):
        job = jobs.get(jid)
        if job is None:
            raise HTTPException(404, "unknown job")
        return FileResponse(job["input"])

    return app


def load_pipes(paths: dict, vocab, device, tidy: bool, log=print, glissando: bool = GLISSANDO,
               timing_check: bool = TIMING_CHECK, readable: bool = READABLE, fix_jumps: bool = FIX_JUMPS,
               timing_beats: bool = TIMING_BEATS, beat_decode: bool = BEAT_DECODE, two_voices: bool = TWO_VOICES,
               tempo_marks: bool = TEMPO_MARKS, grid_tempo: bool = GRID_TEMPO, swing: bool = SWING,
               one_meter: float | None = ONE_METER, dur_chooser: bool = DUR_CHOOSER, extras: bool = True) -> dict:
    """{"v2": V2Pipeline, "seq2seq": ScorePipeline} for the checkpoints that exist. v2's beats: the
    tracker its meter model was trained for (beat_source auto), PM2S with paths["pm2s"] when it
    exists, PM2S's published weights with paths["pm2s"] == "released" (else $PM2S_WEIGHTS / the published
    weights), our fine-tuned Beat This! with paths["beat_this_ft"] when it exists (else the meter's run in
    outputs/beat_this/); weights other than the meter model's are said in the log and in every result's
    errors. ``extras``: also each of src/release.py EXTRA_SYSTEMS whose models are here (extra_paths),
    with the same settings; one that fails to load is left out (said in the log), the others still serve."""
    pipes = {}
    settings = dict(tidy=tidy, glissando=glissando, timing_check=timing_check, readable=readable, fix_jumps=fix_jumps,
                    timing_beats=timing_beats, beat_decode=beat_decode, two_voices=two_voices,
                    tempo_marks=tempo_marks, grid_tempo=grid_tempo, swing=swing, one_meter=one_meter,
                    dur_chooser=dur_chooser, beat_source="auto")

    def beats_log(name, p):
        log(f"{name} beats: {p.beat_source}" + (f" ({p.info['pm2s']})" if p.beat_source == "pm2s" else "")
            + (f" ({p.info['beat_this_ft']})" if p.beat_source == "beat_this_ft" else "")
            + (f"; WARNING: {p.beat_warning}" if p.beat_warning else ""))
    if Path(paths["labeller"]).exists() and Path(paths["meter"]).exists():
        pm2s = paths.get("pm2s")
        pm2s = pm2s if pm2s == "released" or (pm2s and Path(pm2s).exists()) else None
        log(f"loading v2: {paths['labeller']} + {paths['meter']} ...")
        pipes["v2"] = V2Pipeline(paths["labeller"], paths["meter"], vocab, device, pm2s_weights=pm2s,
                                 bt_ft_weights=paths.get("beat_this_ft"), **settings)
        beats_log("v2", pipes["v2"])
    else:
        log(f"no v2 ({paths['labeller']} / {paths['meter']} missing)")
    for name in (EXTRA_SYSTEMS if extras else ()):
        xp = extra_paths(name)
        missing = [p for p in xp.values() if not Path(p).exists()]
        if missing:
            log(f"no {name} ({', '.join(missing)} missing: scripts/publish_model.py --no-promote publishes its runs)")
            continue
        try:
            log(f"loading {name}: {xp['labeller']} + {xp['meter']}, beats from {xp['beat_this_ft']} ...")
            pipes[name] = V2Pipeline(xp["labeller"], xp["meter"], vocab, device, bt_ft_weights=xp["beat_this_ft"],
                                     **settings)
            pipes[name].info["what"] = EXTRA_SYSTEMS[name]["what"]
            beats_log(name, pipes[name])
        except Exception as e:  # noqa: BLE001  (the release's systems still serve)
            pipes.pop(name, None)
            log(f"no {name}: {type(e).__name__}: {e}")
    if Path(paths["ckpt"]).exists():
        log(f"loading seq2seq: {paths['ckpt']} ...")
        pipes["seq2seq"] = ScorePipeline(paths["ckpt"], vocab, device)
    else:
        log(f"no seq2seq ({paths['ckpt']} missing)")
    return pipes


def default_paths() -> dict:
    return {"labeller": default_path("v2_labeller"), "meter": default_path("v2_meter"), "pm2s": default_path("pm2s"),
            "beat_this_ft": str(MODELS / RELEASE["beat_this_ft"]["file"]),   # missing: the pipeline finds the meter's run
            "ckpt": default_path("seq2seq")}


def keep_updated(pipes: dict, minutes: float, reload, check=None, sleep=time.sleep, log=print) -> None:
    """Every ``minutes``: bring models/ to the repo's default (``check``: download_models.update) and,
    when it changed, load the new models (``reload``) and swap them into ``pipes`` (a job running
    keeps the models it started with; the next one gets the new ones). Runs forever (a thread)."""
    if check is None:
        from scripts.download_models import update as check
    while True:
        sleep(minutes * 60)
        try:
            if check(log=log):
                new = reload()
                if new:
                    pipes.update(new)
                    log("models: now serving " + ", ".join(f"{k}: {p.info.get('meter', p.info.get('ckpt', ''))}"
                                                           for k, p in new.items()))
        except Exception as e:  # noqa: BLE001  (a failed update leaves the models being served)
            log(f"models: update failed ({type(e).__name__}: {e}); keeping the current ones")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None, help="the seq2seq model (default: the release's)")
    ap.add_argument("--labeller", default=None, help="v2: the note labeller (default: the release's)")
    ap.add_argument("--meter", default=None, help="v2: the meter model (default: the release's)")
    ap.add_argument("--pm2s", default=None,
                    help="v2: PM2S's weights, for a meter model trained for PM2S's beats (default: the release's, "
                         "models/pm2s/; 'released': PM2S's published weights, downloaded once from Zenodo)")
    ap.add_argument("--beat-this-ft", default=None,
                    help="v2: our fine-tuned Beat This!, for a meter model trained on its beats (default: the "
                         "release's, models/beat_this_ft/; else outputs/beat_this/<its run>/final.ckpt)")
    ap.add_argument("--update-every", type=float, default=60,
                    help="minutes between checks for a newer default on Hugging Face (0 = only at start)")
    ap.add_argument("--no-update", action="store_true", help="never check Hugging Face: models/ as it is")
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
    ap.add_argument("--system", default="v2", choices=list(ALL_SYSTEMS), help="the page's default system")
    ap.add_argument("--no-extra-systems", action="store_true",
                    help="serve only the release's systems (v2, seq2seq), not src/release.py EXTRA_SYSTEMS (v2_btft)")
    ap.add_argument("--vocab", default=None, help="default: next to the checkpoint, else data/processed")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to allow other machines on the network")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--out", default="outputs/demo")
    args = ap.parse_args(argv)
    import os
    os.chdir(ROOT)  # data/processed and outputs/ are relative to the repo

    def log(msg):
        print(msg, flush=True)
    if not args.no_update:
        from scripts.download_models import update
        update(log=log)
    given = {k: getattr(args, k) for k in ("labeller", "meter", "pm2s", "beat_this_ft", "ckpt") if getattr(args, k)}
    tidy = TIDY and not args.no_tidy
    gliss = GLISSANDO and not args.no_glissando
    rd = READABLE and not args.no_readable
    tv = TWO_VOICES and not args.no_two_voices
    tempo = {"tempo_marks": TEMPO_MARKS and not args.no_tempo_marks, "grid_tempo": GRID_TEMPO and not args.constant_tempo}

    def rules():   # the benchmark's verdict (models/manifest.json, src/release.py rule_settings); --no-* still turn off,
        from src.release import rule_settings   # --[no-]timing-check / --[no-]timing-beats set those either way
        r = rule_settings()
        r = {"timing_check": r["timing_check"] if args.timing_check is None else args.timing_check,
             "timing_beats": r["timing_beats"] if args.timing_beats is None else args.timing_beats,
             "fix_jumps": r["fix_jumps"] and not args.no_fix_jumps,
             "beat_decode": r["beat_decode"] and not args.no_beat_decode}
        log("rules: " + ", ".join(f"{k} {'on' if v else 'off'}" for k, v in r.items()))
        return r

    def paths():
        return {**default_paths(), **given}
    extras = not args.no_extra_systems
    pipes = load_pipes(paths(), args.vocab, args.device, tidy, log, gliss, readable=rd, two_voices=tv, extras=extras,
                       **rules(), **tempo)
    if not pipes:
        raise SystemExit("no checkpoints found: give --labeller and --meter (v2) and/or --ckpt (seq2seq)")
    for k, p in pipes.items():
        print(f"{k}: {p.info}", flush=True)
    app = create_app(pipes, Path(args.out), args.system)
    if not args.no_update and args.update_every > 0 and len(given) < len(default_paths()):
        def reload():   # only the models not given on the command line come from the release
            return load_pipes(paths(), args.vocab, args.device, tidy, log, gliss, readable=rd, two_voices=tv,
                              extras=extras, **rules(), **tempo)
        threading.Thread(target=keep_updated, args=(pipes, args.update_every, reload), kwargs={"log": log},
                         daemon=True).start()
        log(f"checking for a newer release every {args.update_every:g} min (--update-every, --no-update)")
    print(f"open http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
