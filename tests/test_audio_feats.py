import numpy as np

from src import audio_feats as af


def _fake_spectrogram(times, pitches, lag, seconds=60.0):
    """[frames, 88]: quiet noise, each note's key bright from its onset (+ lag) for 10 frames."""
    rng = np.random.default_rng(0)
    T = int(seconds * af.SR / af.HOP)
    L = rng.normal(0, 0.1, (T, af.N_BINS))
    for t, p in zip(times, pitches):
        f = int(round((t + lag) * af.SR / af.HOP))
        L[f:f + 10, int(p) - 21] += 3.0
    return L


def test_performance_features_finds_the_lag(monkeypatch):
    rng = np.random.default_rng(1)
    times = np.sort(rng.uniform(1, 40, 300))
    pitches = rng.integers(40, 90, 300)
    lag = 3.25
    monkeypatch.setattr(af, "key_spectrogram", lambda path, sr=af.SR: _fake_spectrogram(times, pitches, lag))
    feats, info = af.performance_features("x.wav", times, pitches)
    assert info["trusted"], info
    assert abs(info["lag"] - lag) < 2 * af.HOP / af.SR
    assert feats.shape == (300, af.DIM) and np.all(feats[:, -1] == 1)
    centre = af.SPAN   # the note's own semitone in the flux block: a clear rise
    assert np.median(feats[:, centre]) > 1.0
    assert np.median(feats[:, centre]) > np.median(np.abs(feats[:, centre + 5])) + 1.0


def test_untrusted_alignment_is_zeros(monkeypatch):
    rng = np.random.default_rng(2)
    times = np.sort(rng.uniform(1, 40, 200))
    pitches = rng.integers(40, 90, 200)
    noise = np.random.default_rng(3).normal(0, 1, (int(60 * af.SR / af.HOP), af.N_BINS))
    monkeypatch.setattr(af, "key_spectrogram", lambda path, sr=af.SR: noise)
    feats, info = af.performance_features("x.wav", times, pitches)
    assert not info["trusted"]
    assert not feats.any()


def test_recording_lookup(tmp_path):
    (tmp_path / "asap").mkdir()
    (tmp_path / "asap" / "metadata.csv").write_text(
        "midi_performance,maestro_audio_performance\n"
        "Bach/Fugue/bwv_846/Shi05M.mid,{maestro}/2006/a.wav\n"
        "Bach/Fugue/bwv_846/Other.mid,\n")
    (tmp_path / "gq" / "test").mkdir(parents=True)
    (tmp_path / "gq" / "test" / "1000735.mp3").write_bytes(b"")
    maps = (af.asap_audio(tmp_path / "asap", tmp_path / "maestro"), af.gangqinpu_audio(tmp_path / "gq"))
    assert af.recording("Bach/Fugue/bwv_846/Shi05M.mid", *maps) == tmp_path / "maestro" / "2006" / "a.wav"
    assert af.recording("Bach/Fugue/bwv_846/Other.mid", *maps) is None
    assert af.recording("gangqinpu/1000735", *maps) == tmp_path / "gq" / "test" / "1000735.mp3"
