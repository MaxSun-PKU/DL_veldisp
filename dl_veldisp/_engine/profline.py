from .._templates import table

"""Iterative template likelihood adjustment of a neural starting value.

Only the interpolated spectrum, dispersion, velocity, and pixel mask enter.
This file is also used for CPU-only inference when the branch is selected.
"""
from functools import lru_cache

import numpy as np

from . import lineweight as lw
from . import xphysics as ph
from .responses21 import FIELDS

W = lw.W
ASSET = table("stellar_modes.npz")
TAG = "wideband"
OPTIONS = ("profile_tight", "profile_open", "profile_coherent")


@lru_cache(1)
def grid():
    from scipy.fft import dct, idct
    from scipy.interpolate import CubicSpline

    with np.load(ASSET, allow_pickle=False) as f:
        a = dict(f)
    np.testing.assert_array_equal(a["wave"], W)
    z = a.pop("z").astype("f8")
    m = z.shape[1]
    coef = dct(z, type=2, norm="ortho", axis=1)
    freq = -0.5 * (np.arange(m) * np.pi / (m * float(a["step"]))) ** 2
    i = np.arange(m)
    data = np.empty((len(a["variance"]), m, 2, z.shape[0]), "f4")
    for k, sq in enumerate(a["variance"]):
        t = idct(coef * np.exp(sq * freq), type=2, norm="ortho", axis=1).T
        data[k, :, 0] = t
        data[k, :, 1] = CubicSpline(i, t, axis=0)(i, 1)
    a["bank"] = data
    return a


def templates(idx, lsf, sigma, velocity):
    a = grid()
    v = a["variance"]
    step = float(a["step"])
    xpos = a["loc"][idx][None, :] - np.asarray(velocity)[:, None] / step
    l = np.floor(xpos).astype("i4")
    assert np.min(l) >= 0 and np.max(l) + 1 < a["bank"].shape[1]
    f = (xpos - l)[:, :, None].astype("f4")
    variance = np.asarray(sigma)[:, None] ** 2 + lsf**2 - a["template"][idx] ** 2
    good = (variance >= 0.0) & (variance < v[-1])
    variance = np.clip(variance, v[0], v[-1])
    j = np.searchsorted(v, variance).clip(1, len(v) - 1) - 1
    h = v[j + 1] - v[j]
    u = ((variance - v[j]) / h).astype("f4")[:, :, None]
    # Velocity interpolation uses cubic Hermite polynomials on the dense grid.
    # Width interpolation is linear between finely spaced variances.
    coeff = (
        (1.0 + 2.0 * f) * (1.0 - f) ** 2,
        f * (1.0 - f) ** 2,
        (3.0 - 2.0 * f) * f * f,
        f * f * (f - 1.0),
    )
    deriv = (
        6.0 * f * (f - 1.0),
        (1.0 - f) * (1.0 - 3.0 * f),
        6.0 * f * (1.0 - f),
        f * (3.0 * f - 2.0),
    )

    def add(c, p, r):
        return c[0] * p[:, :, 0] + c[1] * p[:, :, 1] + c[2] * r[:, :, 0] + c[3] * r[:, :, 1]

    def one(k):
        p = a["bank"][k, l]
        r = a["bank"][k, l + 1]
        return add(coeff, p, r), add(deriv, p, r)

    left, b = one(j)
    right, c = one(j + 1)
    y = left + (right - left) * u
    grad_s = (right - left) * (2.0 * np.asarray(sigma)[:, None] * good / h).astype("f4")[
        :, :, None
    ]
    grad_v = -(b + (c - b) * u) / step
    return y, grad_s, grad_v


def postprocess(a):
    """Three predeclared updates. Return a location, not a scale regression."""
    y = a["initial"]
    # Small power or a large formal width argues against a likelihood step.
    power = a["power"].clip(0.0)
    prior = power / (power + 55.0)
    limit = np.minimum(100.0, 0.55 * y)
    dx = limit * np.tanh((a["proposed"] - y) / limit)

    def use(cap, stability=False):
        t = prior / (1.0 + (a["precision"] / cap) ** 4)
        if stability:
            t = t / (1.0 + (a["tension"] / 2.35) ** 4)
        return np.clip(y + dx * t, 30.5, 699.5)

    return {OPTIONS[0]: use(24.0), OPTIONS[1]: use(50.0), OPTIONS[2]: use(50.0, True)}


def _step(idx, bases, w, ww, lsf, f, s, v, color, nb, final):
    axis = np.log(W[idx] / 5100.0)
    tilt = np.exp(color[:, None] * axis)
    # Derivative of the color term is taken before the continuum projection.
    t, ds, dv = templates(idx, lsf, s, v)
    block = ph.project(np.concatenate([f[:, :, None], t * tilt[:, :, None]], 2), ww, bases)
    c = ph.mixture(block)
    star = block[:, :, 1:]
    signal = (star @ c[:, :, None])[:, :, 0]
    err = block[:, :, 0] - signal
    r = np.stack([np.einsum("ijk,ik->ij", m, c) for m in [ds, dv, t]], axis=2)
    r[:, :, 2] *= axis
    J = ph.project(r * tilt[:, :, None], ww, bases)
    mat = star * (c > 1.0e-5 * c.max(1, keepdims=True).clip(1.0e-15))[:, None, :]
    mt = mat.transpose(0, 2, 1)
    h = mt @ mat
    reg = np.trace(h, axis1=1, axis2=2) * 1.0e-6
    h += np.eye(h.shape[-1])[None, :, :] * reg.clip(1.0e-25)[:, None, None]
    J -= mat @ np.linalg.solve(h, mt @ J)
    jt = J.transpose(0, 2, 1)
    H = jt @ J
    b = (jt @ err[:, :, None])[:, :, 0]
    # The added curvature limits updates in directions with little information.
    floor = np.array([1.0 / 100.0**2, 1.0 / 100.0**2, 1.0 / 0.75**2])
    A = np.linalg.inv(H + np.diag(floor)[None, :, :])
    b[:, 2] -= color * floor[2]
    step = (A @ b[:, :, None])[:, :, 0]
    p = 1.0 / np.sqrt(np.maximum(A[:, 0, 0], 1.0e-12))
    se = 1.0 / np.sqrt((p**2 - floor[0]).clip(1.0e-6))
    # Compute residuals in the original weights so that spikes are not toggled
    # in and out of the next iteration by their current low weight.
    orig = err * np.sqrt(np.divide(w, ww, out=np.zeros_like(w), where=ww > 0))
    wt = ph.robust(orig, bases, w)
    nu = (w > 0.0).sum(1) - nb @ np.array([a.shape[1] for a in bases]) - (c > 0.0).sum(1) - 3.0
    red = np.sum(err**2, 1) / nu.clip(1.0)
    out = {
        "power": (signal**2).sum(1),
        "precision": se,
        "red": red,
        "nu": nu,
        "windows": nb.sum(1),
        "downweighted": np.sum((wt < 0.5) & (w > 0), 1) / (w > 0).sum(1).clip(1),
        "projected_step": step[:, 0],
        "shift_v": step[:, 1],
    }
    if final:
        # Efficient score for local change in width, conditional on velocity,
        # color and stellar mixture. Region sums are diagnostics only.
        eff = (J @ A[:, :, :1])[:, :, 0] / A[:, 0, 0, None]
        info = []
        grad = []
        for col, keep in zip(
            ["blue", "metal", "redwin"],
            [W[idx] < 5000.0, (W[idx] >= 5000.0) & (W[idx] < 6000.0), W[idx] > 6000.0],
        ):
            i = np.sum(eff[:, keep] ** 2, 1)
            q = np.sum(eff[:, keep] * err[:, keep], 1)
            info.append(i)
            grad.append(q)
            out["ds_" + col] = q / (i + 1.0 / 95.0**2)
            out["se_" + col] = 1.0 / np.sqrt(i + 1.0e-6)
        info = np.column_stack(info)
        grad = np.column_stack(grad)
        use = info > 1.0 / 90.0**2
        common = (use * grad).sum(1) / (use * info).sum(1).clip(1.0e-12)
        chisq = np.sum(use * (grad - common[:, None] * info) ** 2 / info.clip(1.0e-12), 1)
        out["tension"] = np.sqrt(chisq / (use.sum(1) - 1).clip(1))
    return step, wt, out


def refine(d, initial, v0, weight=None):
    if weight is None:
        weight = lw.multiplier(d)
    dd = dict(d, ivar=d["ivar"] * weight)
    idx, w, bases, nb = ph.windows(dd, TAG)
    f = np.where(w > 0.0, dd["flux"][:, idx], 0.0).astype(float)
    lsf = np.where(w > 0.0, dd["lsf"][:, idx], 90.0).astype(float)
    # Scalar preconditioning keeps flux-unit changes from affecting the fit.
    scale = np.sqrt(w.sum(1) / (w > 0).sum(1).clip(1)).clip(1.0e-20)
    w /= scale[:, None] ** 2
    f *= scale[:, None]
    s = initial.astype(float).copy()
    v = np.clip(v0, -420.0, 420.0).astype(float)
    color = np.zeros(len(f))
    ww = w
    for k in range(4):
        dc, wt, out = _step(idx, bases, w, ww, lsf, f, s, v, color, nb, k == 3)
        damp = out["power"] / (out["power"] + 18.0)
        limit = np.minimum(80.0, 0.45 * s)
        s = np.clip(s + damp * limit * np.tanh(dc[:, 0] / limit), 30.0, 700.0)
        v = np.clip(v + damp * 85.0 * np.tanh(dc[:, 1] / 85.0), -420.0, 420.0)
        color = np.clip(color + damp * 0.7 * np.tanh(dc[:, 2] / 0.7), -1.65, 1.65)
        ww = w * wt
    out.update(initial=initial, proposed=s, proposed_v=v, color=color, start_v=v0)
    return out


def batch(d, s, v, size=16):
    results = []
    for i in range(0, len(s), size):
        ix = slice(i, i + size)
        results.append(refine({k: d[k][ix] for k in FIELDS}, s[ix], v[ix]))
    z = {k: np.concatenate([a[k] for a in results]) for k in results[0]}
    assert all(np.isfinite(u).all() for u in z.values())
    return z
