"""Checks for the Scoreformer and the chained (own-prompt) evaluation, on real val windows.

    python -m tests.test_scoreformer

1. decoder is causal: changing token t changes no logits before t
2. padding invariance: an item alone == the same item inside a padded batch
3. KV-cached generation == step-by-step generation (left-padded prefixes of different lengths)
4. bf16 autocast runs (the dtype path used on GPU), checked here with CPU autocast
5. chained prompts: prompt_from_output(stitched ground-truth windows) == the stored training
   prompt, token for token, for every window that directly follows its predecessor
6. the attention switches (--pitch-bias, --beat-rope, --alignment-bias): test_* below, on made-up
   notes, so they run without the data (also: python -m pytest tests/test_scoreformer.py)
"""
from __future__ import annotations

import itertools
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.decoding import stitch  # noqa: E402
from src.dataset import ScoreSegmentDataset, collate  # noqa: E402
from src.model import token_loss  # noqa: E402
from src.preprocessing.segment import prompt_from_output  # noqa: E402
from src.scoreformer import PRESETS, Scoreformer, ScoreformerConfig, build_model, load_model  # noqa: E402

D = Path("data/processed")


def model_checks():
    torch.manual_seed(0)
    ds = ScoreSegmentDataset(str(D / "val"), str(D / "vocab.json"))
    st = json.loads((D / "feature_stats.json").read_text())
    cfg = ScoreformerConfig(vocab_size=len(ds.vocab), feat_mean=st["mean"], feat_std=st["std"], dropout=0.0,
                            **PRESETS["small"])
    m = Scoreformer(cfg).eval()
    items = [ds[i] for i in (0, 5, 17, 40)]
    b = collate(items)
    dec = b["target"][:, :-1]
    lg = m(b["notes"], b["note_mask"], dec)
    loss = token_loss(lg, b["target"], b["loss_mask"]).item()
    assert abs(loss - torch.log(torch.tensor(float(len(ds.vocab)))).item()) < 0.5, f"initial loss {loss}"

    t = 50
    d2 = dec.clone()
    d2[:, t] = 7
    lg2 = m(b["notes"], b["note_mask"], d2)
    assert torch.allclose(lg[:, :t], lg2[:, :t], atol=1e-5), "decoder is not causal"

    i = 1
    n, T = len(items[i]["notes"]), len(items[i]["target"]) - 1
    solo = m(b["notes"][i:i + 1, :n], b["note_mask"][i:i + 1, :n], b["target"][i:i + 1, :T])
    assert torch.allclose(solo[0], lg[i, :T], atol=1e-4), "padding changes the output"

    pre = [it["target"][:it["prompt_len"]] for it in items]
    assert len({len(p) for p in pre}) > 1
    g1 = m.generate(b["notes"], b["note_mask"], pre, eos_id=2, max_new=30)
    g2 = m.generate_naive(b["notes"], b["note_mask"], pre, eos_id=2, max_new=30)
    assert g1 == g2, "KV-cached generation differs from step-by-step generation"

    with torch.autocast("cpu", dtype=torch.bfloat16):
        lg_bf = m(b["notes"], b["note_mask"], dec)
        g3 = m.generate(b["notes"], b["note_mask"], pre, eos_id=2, max_new=5)
    assert torch.isfinite(lg_bf.float()).all() and len(g3) == len(pre)
    print("model checks: causal, padding-invariant, KV cache == naive, bf16 ok")


# ---------------------------------------------------------------------------------------------
# the attention switches, on made-up notes
# ---------------------------------------------------------------------------------------------

SWITCHES = ("pitch_bias", "beat_rope", "alignment_bias")
TINY = dict(vocab_size=40, d_model=64, n_heads=4, enc_layers=2, dec_layers=2, ff=128, dropout=0.0, max_tokens=64,
            n_features=15, beat_features=True)


def tiny(seed=0, scale=4.0, **on):
    """``scale``: the initial weights times this, so that the logits are of order 1 and a difference shows."""
    torch.manual_seed(seed)
    m = Scoreformer(ScoreformerConfig(**{**TINY, **on})).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.mul_(scale)
    return m


def example(beat_rope=False, beats=True, B=3, N=20, seed=0):
    """notes [B, N, 15 (+ 2)], mask, decoder input: chords of two, padded to different lengths."""
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(B, N, 15)
    x[..., 0] = torch.randint(30, 100, (B, N), generator=g).float()
    x[..., 1] = (torch.arange(N) // 2) * 0.4 - 1.0
    x[..., 2:5] = torch.rand(B, N, 3, generator=g) * 0.3
    mask = torch.arange(N)[None] < torch.tensor([N, N - 4, N - 7][:B])[:, None]
    if beat_rope:
        pos = x[..., 1:2] / 0.5 * (1 + 0.2 * torch.arange(B)[:, None, None])
        x = torch.cat([x, pos * float(beats), torch.full((B, N, 1), float(beats))], -1)
    x = x * mask[..., None]
    return x, mask, torch.randint(5, 40, (B, 12), generator=g)


def test_switches_default_off():
    """Off: the checkpoint and the numbers of before. On: the same initial weights for everything shared."""
    base = tiny()
    assert not any(getattr(base.cfg, k) for k in SWITCHES)
    old = {k: v for k, v in base.cfg.to_dict().items() if k not in SWITCHES}      # a config saved before the switches
    with tempfile.TemporaryDirectory() as t:
        torch.save({"model": base.state_dict(), "arch": "scoreformer", "config": old}, Path(t) / "best.pt")
        again = load_model(Path(t) / "best.pt", "cpu")                             # load_state_dict is strict
        x, m, d = example()
        assert torch.equal(again(x, m, d), base(x, m, d))
        full = tiny(**dict.fromkeys(SWITCHES, True))
        torch.save({"model": full.state_dict(), "arch": "scoreformer", "config": full.cfg.to_dict()}, Path(t) / "best.pt")
        back = load_model(Path(t) / "best.pt", "cpu")
        assert all(getattr(back.cfg, k) for k in SWITCHES)
        x, m, d = example(True)
        assert torch.equal(back(x, m, d), full(x, m, d))
    names = set(base.state_dict())
    for k in SWITCHES:
        sd = tiny(**{k: True}).state_dict()
        assert all(torch.equal(sd[n], base.state_dict()[n]) for n in names), k
        assert (set(sd) == names) == (k == "beat_rope"), k                         # only the biases have parameters


def test_pitch_bias():
    from src.scoreformer import pitch_intervals
    p = torch.tensor([[60.0, 72.0, 60.0, 0.0]])
    m = torch.tensor([[True, True, True, False]])
    r = pitch_intervals(p, m)
    assert r[0, 0, 2] == r[0, 1, 1] == 87                                          # unison
    assert r[0, 1, 0] == 99 and r[0, 0, 1] == 75                                   # query minus key: an octave up / down
    assert torch.equal(pitch_intervals(p + 5, m)[0, :3, :3], r[0, :3, :3])         # transposition
    assert r.min() >= 0 and r.max() <= 174
    assert pitch_intervals(torch.tensor([[200.0, -50.0]]), torch.ones(1, 2, dtype=torch.bool)).max() == 174
    base, on = tiny(), tiny(pitch_bias=True)
    x, m, d = example()
    assert all((e.pitch_bias == 0).all() and e.pitch_bias.shape == (4, 175) for e in on.enc)
    assert torch.allclose(on(x, m, d), base(x, m, d), atol=1e-5)                   # zero table: A0
    with torch.no_grad():
        for e in on.enc:
            e.pitch_bias.normal_()
    out = on(x, m, d)
    assert not torch.allclose(out, base(x, m, d), atol=1e-2)
    n = int(m[2].sum())
    assert torch.allclose(on(x[2:, :n], m[2:, :n], d[2:]), out[2:], atol=1e-4)     # padding changes nothing
    on.train()
    on(x, m, d).square().mean().backward()
    for e in on.enc:
        assert e.pitch_bias.grad.isfinite().all() and e.pitch_bias.grad.abs().sum() > 0


def test_beat_rope():
    base, on = tiny(), tiny(beat_rope=True)                                        # the same weights
    x, m, d = example()
    xb, _, _ = example(True)
    x0, _, _ = example(True, beats=False)
    assert torch.allclose(on(x0, m, d), base(x, m, d), atol=1e-6)                  # no grid: A0
    out = on(xb, m, d)
    assert all(not torch.allclose(out[i], base(x, m, d)[i], atol=1e-3) for i in range(3))
    part = xb.clone()
    part[1, 3, -1] = 0.0                                                           # one note without a position:
    mixed = on(part, m, d)
    assert torch.allclose(mixed[1], base(x, m, d)[1], atol=1e-5)                   # its whole window goes by seconds,
    assert torch.allclose(mixed[[0, 2]], out[[0, 2]], atol=1e-5)                   # the others are as they were
    moved = xb.clone()
    moved[..., -2] += 3.0 * m                                                      # only beat distances count
    assert torch.allclose(on(moved, m, d), out, atol=1e-3)
    n = int(m[2].sum())
    assert torch.allclose(on(xb[2:, :n], m[2:, :n], d[2:]), out[2:], atol=1e-4)
    try:
        on(x, m, d)
    except ValueError as e:
        assert "beat positions" in str(e)
    else:
        raise AssertionError("notes without the beat position columns were taken")


def test_alignment_bias():
    from src.scoreformer import AlignmentBias
    al = AlignmentBias(64, 4)
    assert torch.allclose(F.softplus(al.raw_g), torch.full((2,), 0.01), atol=1e-6)
    t = torch.tensor([[0.0, 0.5, 1.0, 0.0]])
    m = torch.tensor([[True, True, True, False]])[:, None, None]
    h = torch.randn(1, 3, 64)
    b = al(h, t, m)                                                                # untrained: the centre is the middle
    assert b.shape == (1, 4, 3, 4)
    assert (b[:, :2, :, 1] > b[:, :2, :, 0]).all() and (b[:, :2, :, 1] > b[:, :2, :, 2]).all()
    assert (b[:, 2:, :, :3] == 0).all() and torch.isinf(b[..., 3]).all()           # global heads free, padding masked
    from src.scoreformer import window_times
    on = torch.tensor([[-1.0, 3.0, 7.0, 0.0], [2.0, 2.0, 0.0, 0.0]])
    mm = torch.tensor([[True, True, True, False], [True, True, False, False]])
    assert window_times(on, mm).tolist() == [[0.0, 0.5, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]   # simultaneous notes: no span
    on_ = tiny(alignment_bias=True)
    with torch.no_grad():
        for layer in on_.dec:
            layer.align.center.weight.normal_(std=0.5)
            layer.align.raw_g.fill_(1.0)
    x, m, d = example()
    out = on_(x, m, d)
    d2 = d.clone()
    d2[:, 6:] = 7
    assert torch.allclose(on_(x, m, d2)[:, :6], out[:, :6], atol=1e-5)             # later tokens change nothing before them
    n = int(m[2].sum())
    assert torch.allclose(on_(x[2:, :n], m[2:, :n], d[2:]), out[2:], atol=1e-4)
    on_.train()
    on_(x, m, d).square().mean().backward()
    for layer in on_.dec:
        assert layer.align.center.weight.grad.abs().sum() > 0 and layer.align.raw_g.grad.abs().sum() > 0


def test_all_combinations():
    """Every combination: cached == step by step with unequal prefixes, missing beats, bf16, backward, reload."""
    for on in itertools.product((False, True), repeat=3):
        kw = dict(zip(SWITCHES, on))
        m = tiny(seed=3, **kw)
        with torch.no_grad():                                                      # biases that matter
            for n, p in m.named_parameters():
                if "pitch_bias" in n or "align" in n:
                    p.add_(0.5 * torch.randn_like(p))
        for beats in (True, False):
            x, mask, d = example(kw["beat_rope"], beats)
            pre = [torch.tensor([1, 7, 9, 11, 4]), torch.tensor([1]), torch.tensor([1, 8, 4])]
            assert m.generate(x, mask, pre, eos_id=2, max_new=25) == m.generate_naive(x, mask, pre, eos_id=2, max_new=25), kw
        # the cached logits themselves, not only their argmax
        ids, lps = m.generate(x, mask, pre, eos_id=2, max_new=8, return_logp=True)
        for b, p in enumerate(pre):
            seq = torch.cat([p, torch.tensor(ids[b], dtype=torch.long)])[None]
            lp = m(x[b:b + 1], mask[b:b + 1], seq)[0].log_softmax(-1)
            for j, tok in enumerate(ids[b]):
                assert abs(lp[len(p) - 1 + j, tok].item() - lps[b][j]) < 1e-3, kw
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert m(x, mask, d).float().isfinite().all() and len(m.generate(x, mask, pre, eos_id=2, max_new=4)) == 3
        m.train()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = m(x, mask, d).float().square().mean()
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()), kw
        again = build_model("scoreformer", m.cfg.to_dict())
        again.load_state_dict(m.state_dict())
        assert torch.equal(again.eval()(x, mask, d), m.eval()(x, mask, d))


def test_overfit():
    """Each arm learns a fixed batch."""
    for kw in ({}, {"pitch_bias": True}, {"beat_rope": True}, {"alignment_bias": True}, dict.fromkeys(SWITCHES, True)):
        m = tiny(seed=1, scale=1.0, **kw).train()
        x, mask, d = example(kw.get("beat_rope", False))
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
        losses = []
        for _ in range(60):
            loss = F.cross_entropy(m(x, mask, d[:, :-1]).flatten(0, 1), d[:, 1:].flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        assert all(v == v and v < 1e4 for v in losses) and losses[-1] < 0.2 * losses[0], (kw, losses[0], losses[-1])


def prompt_checks(split: str):
    ds = ScoreSegmentDataset(str(D / split), str(D / "vocab.json"))
    perfs = defaultdict(list)
    for i, meta in enumerate(ds.store.meta):
        perfs[meta["performance"]].append(i)
    checked = 0
    for idx in perfs.values():
        idx.sort(key=lambda i: ds.store.meta[i]["win"])
        hist = []
        for j, i in enumerate(idx):
            if j and ds.store.meta[idx[j - 1]].get("s_hi") == ds.store.meta[i].get("s_lo"):
                built = prompt_from_output(hist)
                stored = ds.vocab.decode(ds.store.get_prompt(i).tolist())
                assert built == stored, f"{ds.store.meta[i]['performance']} win {ds.store.meta[i]['win']}:\n{built}\n{stored}"
                checked += 1
            hist = stitch(hist, ds.vocab.decode(ds.store.get(i)[2].tolist()))
    print(f"chained prompts ({split}): {checked}/{checked} identical to the training prompts")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"  ok  {name}", flush=True)
    if (D / "val" / "index.npy").exists():
        model_checks()
    for s in ("val", "test"):
        if (D / s / "index.npy").exists():
            prompt_checks(s)
