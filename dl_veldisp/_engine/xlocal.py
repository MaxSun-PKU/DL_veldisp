"""Two population windows with robust consensus velocity. V21-inspired
feature control using the selected v22 usable pixel definition."""

from functools import lru_cache

import numpy as np

from .kinematics20 import BROAD, OFF, SIGMA, TYPES, B, D, K, get_grid
from .responses21 import (
    SPEED,
    WIDTH,
    at_velocity,
    curve,
    k,
    parabola,
)
from .xmask import design, protect


@lru_cache(maxsize=16)
def setup(mask, j):
    index, poly = design(mask, j)
    q = get_grid()
    model = (
        q["bank"][:, :, index[None, :] - OFF[:, None]].reshape(-1, len(index)).T.astype("f8")
    )
    model -= poly @ (np.linalg.pinv(poly) @ model)
    model /= np.maximum(np.sqrt((model**2).sum(0, keepdims=True)), 1e-10)
    return (
        index,
        poly,
        model.astype("f4"),
        (model**2).astype("f4"),
        q["template_sigma"][index] ** 2,
    )


def band(d, j, mask):
    idx, poly, t, t2, template2 = setup(mask, j)
    f, iv, s = [np.asarray(d[k])[:, idx].astype("f8") for k in ("flux", "ivar", "lsf")]
    good = (
        np.asarray(d["valid"])[:, idx].astype(bool)
        & np.isfinite(f + iv + s)
        & (iv > 0)
        & (s > 0)
    )
    parent = good.sum(1)
    # Fractional coverage and polynomial rank guard. Reject a severely one-sided band.
    norm = np.maximum(parent, 1)
    var = (good @ poly[:, 1] ** 2) / norm - ((good @ poly[:, 1]) / norm) ** 2
    use = (parent >= max(15, 0.27 * len(idx))) & (var > 0.068)
    n = len(good)
    scores = np.zeros((n, TYPES, K, D), "f4")
    aux = np.zeros((n, 17), "f4")
    if not use.any():
        return scores, aux
    f, iv, s = [np.where(good[use], a[use], 0.0) for a in (f, iv, s)]
    count = parent[use, None].astype(float)
    w = np.minimum(iv, 4 * iv.sum(1, keepdims=True) / count)
    sw = w.sum(1, keepdims=True)
    # Weighted Frisch-Waugh residualization of both template and data.
    A = w[:, :, None] * poly
    mat = poly.T @ A
    inv = np.linalg.inv(mat + np.eye(poly.shape[1])[None, :, :] * sw[:, :, None] * 1e-9)
    coeff = (inv @ ((w * f) @ poly)[:, :, None]).squeeze(-1)
    res = f - coeff @ poly.T
    rss = (res**2 * w).sum(1, keepdims=True)
    sig = np.sqrt(rss / np.maximum(count - poly.shape[1], 1))
    # Robust cap for narrow residual emission or bad pixels, in whitened coordinates.
    snr = np.sqrt((f**2 * w).sum(1, keepdims=True) / count)
    wh = res * np.sqrt(w)
    limit = np.maximum(5.0, 3.8 * sig)
    clean = np.clip(wh, -1.8 * limit, limit) * np.sqrt(w)
    clean -= ((inv @ (clean @ poly)[:, :, None]).squeeze(-1) @ poly.T) * w
    scale = np.maximum(sw / count, 1.0e-30)
    # Scale out an overall flux convention before the float32 matrix products.
    w = w / scale
    clean = clean / np.sqrt(scale)
    inv = inv * scale[:, :, None]
    corr = clean.astype("f4") @ t
    gram = w.astype("f4") @ t2
    z = (w[:, None, :] * poly.T).astype("f4")
    z = (z.reshape(-1, len(idx)) @ t).reshape(len(w), poly.shape[1], -1)
    proj = inv.astype("f4") @ z
    norm2 = gram - np.einsum("nkt,nkt->nt", z, proj)
    raw = np.divide(
        corr,
        np.sqrt(np.maximum(norm2, 1e-6)),
        where=norm2 > 2e-4,
        out=np.zeros_like(corr),
    )
    raw = raw.reshape(len(w), TYPES, -1, D)
    inst2 = np.sum(s * s * w, 1) / np.sum(w, 1)
    add = inst2 - (w @ template2) / np.sum(w, 1)
    b2 = BROAD**2
    r = np.clip(SIGMA[None, :] ** 2 + add[:, None], 0, b2[-1])
    hi = np.searchsorted(b2, r).clip(1, len(b2) - 1)
    lo = hi - 1
    a = ((r - b2[lo]) / (b2[hi] - b2[lo])).astype("f4")[:, None, :, None]
    sc = (
        np.take_along_axis(raw, lo[:, None, :, None], axis=2) * (1 - a)
        + np.take_along_axis(raw, hi[:, None, :, None], axis=2) * a
    )
    scores[use] = np.clip(sc, -2000, 2000)
    aux[use, :7] = np.column_stack(
        [
            count / len(idx),
            np.log1p(snr),
            np.log1p(sig),
            np.sqrt(inst2) / 100,
            np.log1p(np.maximum(sc.max((1, 2, 3)), 0)),
            np.min(wh, 1) / np.maximum(1.0, sig[:, 0]),
            np.max(wh, 1) / np.maximum(1.0, sig[:, 0]),
        ]
    )
    # Residual autocorrelation and contrast on resolved scales. Skip gaps.
    rw = wh.clip(-1.8 * limit, limit)
    scale_r = np.maximum(1.0, np.sqrt((rw * rw).sum(1, keepdims=True) / count))
    rw = rw / scale_r
    for col, lag in enumerate([1, 2, 3, 5, 8, 13]):
        pairs = good[use, :-lag] & good[use, lag:] & ((idx[lag:] - idx[:-lag]) == lag)
        aux[use, 7 + col] = (pairs * rw[:, lag:] * rw[:, :-lag]).sum(1) / np.maximum(
            pairs.sum(1), 1.0
        )
    noise = np.sqrt(scale[:, 0])
    aux[use, 13:] = np.column_stack(
        [
            (rw**3).sum(1) / count[:, 0],
            (rw**4).sum(1) / count[:, 0],
            np.arcsinh(coeff[:, 1] * noise),
            np.arcsinh(coeff[:, 2] * noise),
        ]
    )
    return scores, aux


def raw(batch, mask):
    fits = [band(batch, j, mask) for j in range(B)]
    return np.stack([x[0] for x in fits], 1), np.stack([x[1] for x in fits], 1)


def process(batch, mask):
    S, aux = raw(protect(batch, mask), mask)
    n = len(S)
    valid = aux[..., 0] > 0
    # Score differences between independent linear template fits. These are
    # imperfect likelihood proxies because of covariance and template mismatch.
    best = S.max(2).clip(0.0)
    val = 0.5 * best**2
    cost = np.maximum(0.0, val.max((2, 3), keepdims=True) - val)
    residual = np.maximum(1.0, np.expm1(aux[:, :, 2]))
    # Two choices of pooling. One downweights strong isolated mismatches,
    # the second limits high per-pixel residual bands in high-S/N spectra.
    robust = -(5.0 * np.log1p(cost / 5.0)).sum(1)
    simple = -(cost / (residual**2)[:, :, None, None]).sum(1)
    robust -= robust.max((1, 2), keepdims=True)
    simple -= simple.max((1, 2), keepdims=True)
    shape = np.stack([np.arcsinh(robust), np.arcsinh(simple)], 1)
    peaks = best.max(2)
    top = peaks.max(-1, keepdims=True)
    ballot = ((peaks - top) * top.clip(0.0, 12.0)).clip(-8.0, 0.0).sum(1)
    vvote, evote = parabola(SPEED, ballot)
    v1, e1 = parabola(SPEED, robust.max(1))
    v2, e2 = parabola(SPEED, simple.max(1))
    # At low significance, avoid chasing the noisiest local velocity maximum.
    vr = v1
    centered = at_velocity(S, vr)
    weighted = at_velocity(S, v2)
    s2 = (weighted.max(2).clip(0.0) / residual[:, :, None]) ** 2
    s2 *= 0.5
    sw, esw = parabola(WIDTH, s2.sum(1))
    moved = at_velocity(S, vvote)
    sv, esv = parabola(
        WIDTH, 0.5 * ((moved.max(2).clip(0.0) / residual[:, :, None]) ** 2).sum(1)
    )
    vbest = 0.5 * centered.max(2).clip(0.0) ** 2
    s1 = -(5.0 * np.log1p((vbest.max(2, keepdims=True) - vbest) / 5.0)).sum(1)
    srob, esrob = parabola(WIDTH, s1)
    sz, esz = parabola(WIDTH, simple[:, :, k.POS])
    p = at_velocity(best, vr)
    q = best.max((2, 3))
    peak1, h1 = curve(centered)
    diff = np.stack([q - p.max(2), q - best[..., k.POS].max(2), q, aux[..., 4]], -1)
    # Two sets of shifted width profiles and a pooled velocity score.
    peaks = S.max((2, 3)).clip(0.0)
    best_v = np.arcsinh(
        (peaks - peaks.max(2, keepdims=True)) * peaks.max(2, keepdims=True).clip(1.0, 30.0)
    )
    x = np.concatenate([aux, peak1, h1, best_v, np.arcsinh(diff[:, :, :1])], 2)
    assert x.shape == (n, B, 63)
    meta = np.column_stack(
        [
            srob,
            sw,
            sv,
            sz,
            v1,
            v2,
            vvote,
            np.log1p(esrob),
            np.log1p(esw),
            np.log1p(esv),
            np.log1p(esz),
            np.log1p(e1),
            np.log1p(e2),
            np.log1p(evote),
            np.log1p(q.max(1)),
            np.log1p(np.sqrt((q * q).sum(1))),
            valid.sum(1),
            np.arcsinh(-ballot[:, k.POS] + ballot.max(1)),
            np.arcsinh(-s1.min(1)),
            np.arcsinh(s2.sum(1).max(1) - s2.sum(1).min(1)),
            np.arcsinh(s1 - s1.max(1, keepdims=True)),
            np.arcsinh(s2.sum(1) - s2.sum(1).max(1, keepdims=True)),
        ]
    )
    if not all(np.isfinite(v).all() for v in (x, shape, meta)):
        raise ValueError("Invalid responses")
    return {
        "x": x.astype("f2"),
        "surface": shape.astype("f2"),
        "meta": meta.astype("f4"),
        "nwin": valid.sum(1).astype("i2"),
    }
