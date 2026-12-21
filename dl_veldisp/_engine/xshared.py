"""V22 common star-bank response and local window evidence, derived from v21.
The exposed input fields are flux, inverse variance, valid and LSF only.
"""

from functools import lru_cache

import numpy as np

from . import kinematics20 as k
from .pooled21 import T, bank
from .responses21 import FIELDS, SPEED, WIDTH, at_velocity, concatenate, parabola
from .xmask import design, protect


@lru_cache(maxsize=24)
def setup(mask, j):
    index, poly = design(mask, j)
    template2 = k.get_grid()["template_sigma"][index] ** 2
    m = bank()[:, :, index[None, :] - k.OFF[:, None]].reshape(-1, len(index)).T.astype("f8")
    m -= poly @ (np.linalg.pinv(poly) @ m)
    # Keep physical template amplitudes across bands.
    m = np.ascontiguousarray(m, dtype="f4")
    return index, poly, m, m * m, template2


def add_band(d, j, global_num, global_den, free, evidence, local, aux, mask):
    idx, poly, t, t2, tpl = setup(mask, j)
    f, w, s = [d[key][:, idx].astype("f8") for key in ["flux", "ivar", "lsf"]]
    ok = d["valid"][:, idx].astype(bool) & np.isfinite(f + w + s) & (w > 0) & (s > 0)
    count = ok.sum(1)
    norm = np.maximum(count, 1)
    var = (ok @ poly[:, 1] ** 2) / norm - ((ok @ poly[:, 1]) / norm) ** 2
    use = (count >= max(15, 0.27 * len(idx))) & (var > 0.068)
    if not use.any():
        return
    f, w, s = [np.where(ok[use], v[use], 0.0) for v in [f, w, s]]
    n = len(f)
    length = count[use, None].astype(float)
    w = np.minimum(w, 4.0 * w.sum(1, keepdims=True) / length)
    sw = w.sum(1, keepdims=True)
    # The scale is removed before float32 projection then restored, so
    # flux units cannot affect the shape or cross-band amplitude.
    scale = np.maximum(sw / length, 1.0e-30)
    f = f * np.sqrt(scale)
    w = w / scale
    mat = poly.T @ (w[:, :, None] * poly)
    inv = np.linalg.inv(mat + np.eye(poly.shape[1])[None, :, :] * length[:, :, None] * 1.0e-9)
    coeff = (inv @ ((w * f) @ poly)[:, :, None]).squeeze(-1)
    wh = (f - coeff @ poly.T) * np.sqrt(w)
    dof = np.maximum(length - poly.shape[1], 1.0)
    std = np.sqrt((wh**2).sum(1, keepdims=True) / dof)
    limit = np.maximum(4.0, 3.6 * std)
    wh = np.clip(wh, -1.8 * limit, limit)
    residual = wh * np.sqrt(w)
    residual -= ((inv @ (residual @ poly)[:, :, None]).squeeze(-1) @ poly.T) * w
    corr = residual.astype("f4") @ t
    gram = w.astype("f4") @ t2
    z = (w[:, None, :] * poly.T).astype("f4")
    z = (z.reshape(-1, len(idx)) @ t).reshape(n, poly.shape[1], -1)
    norm2 = gram - np.einsum("nkt,nkt->nt", z, inv.astype("f4") @ z)
    q = (w @ (tpl)) / length[:, 0]
    add = (s * s * w).sum(1) / length[:, 0] - q
    r = np.clip(WIDTH[None, :] ** 2 + add[:, None], 0.0, k.BROAD[-1] ** 2)
    b2 = k.BROAD**2
    hi = np.searchsorted(b2, r).clip(1, len(b2) - 1)
    lo = hi - 1
    a = ((r - b2[lo]) / (b2[hi] - b2[lo])).astype("f4")[:, None, :, None]

    def interpolate(x):
        r = x.reshape(n, T, -1, k.D)
        return (1.0 - a) * np.take_along_axis(
            r, lo[:, None, :, None], 2
        ) + a * np.take_along_axis(r, hi[:, None, :, None], 2)

    # Interpolate the matched S/N and the template norm separately.
    nrm = np.sqrt(np.maximum(norm2, 1.0e-8))
    score = interpolate(np.where(norm2 > 1.0e-7, corr / nrm, 0.0)).clip(-2500.0, 2500.0)
    nm = interpolate(nrm)
    ss = score.clip(0.0) ** 2
    best = ss.max((1, 2, 3))
    # Penalize unexplained residual structure without suppressing good deep
    # absorption bands just because they depart strongly from the continuum.
    unexplained = np.maximum(1.0, ((wh * wh).sum(1) - best) / np.maximum(1.0, dof[:, 0] - 1))
    wt = (1.0 / unexplained).astype("f4")[:, None, None, None]
    coef = np.sqrt(scale).astype("f4")[:, :, None, None]
    global_num[use] += score * nm * wt * coef
    global_den[use] += nm**2 * wt * coef**2
    free[use] += 0.5 * ss * wt
    evidence[use, j] = best / unexplained
    panel = 0.5 * ss.max(1) * wt[:, 0]
    local[use, j] = panel
    pv, pe = parabola(SPEED, panel.max(1))
    base = at_velocity(panel, pv)
    width, we = parabola(WIDTH, base)
    # Include local cross-population preference and residual asymmetry.
    aux[use, j] = np.column_stack(
        [
            length / len(idx),
            np.arcsinh((w * f).sum(1) / length[:, 0]),
            np.log1p(np.sqrt(q + add)),
            np.log1p(std),
            np.log1p(unexplained),
            np.log1p(best),
            pv,
            np.log1p(pe),
            width,
            np.log1p(we),
            np.arcsinh(wh.max(1)),
            np.arcsinh(wh.min(1)),
            np.arcsinh((ss.max((2, 3)) - best[:, None]) / unexplained[:, None]),
        ]
    )


def process(d, mask):
    d = protect(d, mask)
    n = len(d["flux"])
    g1 = np.zeros((n, T, k.K, k.D), "f4")
    g2 = np.zeros_like(g1)
    f = np.zeros_like(g1)
    e = np.zeros((n, k.B), "f4")
    local = np.zeros((n, k.B, k.K, k.D), "f4")
    aux = np.zeros((n, k.B, 20), "f4")
    for j in range(k.B):
        add_band(d, j, g1, g2, f, e, local, aux, mask)
    g = 0.5 * g1.clip(0.0) ** 2 / np.maximum(g2, 1e-30)
    # Semi-shared amplitude accommodates more tolerant band ratios.
    a = np.stack([g.max(1), f.max(1), (0.52 * g + 0.48 * f).max(1)], 1)
    peak = a.max((2, 3))
    a = a - peak[:, :, None, None]
    vel = []
    ev = []
    means = []
    errs = []
    curves = []
    for j in range(3):
        v, err = parabola(SPEED, a[:, j].max(1))
        b = at_velocity(a[:, j], v)
        b -= b.max(1, keepdims=True)
        s, u = parabola(WIDTH, b)
        vel.append(v)
        ev.append(err)
        means.append(s)
        errs.append(u)
        curves.append(b)
    s0, e0 = parabola(WIDTH, a[:, 2, :, k.POS])
    gmax = g.max((2, 3))
    fmax = f.max((2, 3))
    meta = np.column_stack(
        [
            *means,
            s0,
            *vel,
            *[np.log1p(s) for s in errs],
            np.log1p(e0),
            *[np.log1p(v) for v in ev],
            np.log1p(np.sqrt(e.max(1))),
            np.log1p(np.sqrt(e.sum(1))),
            (e > 0.0).sum(1),
            np.arcsinh(-a[:, 2, :, k.POS].max(1)),
            np.arcsinh(peak[:, 1] - peak[:, 0]),
            np.log1p(np.maximum(0.0, 0.5 * e.sum(1) - peak[:, 1])),
            np.arcsinh(curves[2]),
            np.arcsinh(gmax - gmax.max(1, keepdims=True)),
            np.arcsinh(fmax - fmax.max(1, keepdims=True)),
        ]
    )
    assert meta.shape == (n, 52) and np.isfinite(meta).all()
    peak = local.max((2, 3))
    vresp = local.max(2) - peak[:, :, None]
    pooled = at_velocity(local, vel[2])
    zero = local[:, :, :, k.POS]
    x = np.concatenate(
        [
            aux,
            np.arcsinh(pooled - peak[:, :, None]),
            np.arcsinh(zero - peak[:, :, None]),
            np.arcsinh(vresp),
        ],
        2,
    )
    assert np.isfinite(x).all() and x.shape == (n, k.B, 63)
    return {
        "meta": meta.astype("f4"),
        "surface": np.arcsinh(a[:, :2]).astype("f2"),
        "x": x.astype("f2"),
        "nwin": (aux[:, :, 0] > 0).sum(1).astype("i1"),
    }


def extract(d, mask, bs=96):
    return concatenate(
        [
            process({k: d[k][i : i + bs] for k in FIELDS}, mask)
            for i in range(0, len(d["flux"]), bs)
        ]
    )
