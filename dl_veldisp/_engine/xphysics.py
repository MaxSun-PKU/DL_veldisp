"""A local likelihood calculation at a neural location, in rest-frame vacuum A.
The amplitudes are profiled from the measured spectrum. All returned quantities
are computed before any use of a reference dispersion."""

import numpy as np
from scipy.optimize import nnls

from . import kinematics20 as k
from . import xmask

OS = 4


def windows(d, mask):
    d = xmask.protect(d, mask)
    ok = d["valid"] & (d["ivar"] > 0) & (d["lsf"] > 0)
    keep = []
    weights = []
    bases = []
    nb = []
    for j in range(k.B):
        ix, p = xmask.design(mask, j)
        valid = ok[:, ix]
        n = valid.sum(1)
        var = (valid @ p[:, 1] ** 2) / n.clip(1) - ((valid @ p[:, 1]) / n.clip(1)) ** 2
        use = (n >= max(15.0, 0.27 * len(ix))) & (var > 0.068)
        w = np.where(valid & use[:, None], d["ivar"][:, ix], 0.0).astype(float)
        w = np.minimum(w, 4.0 * w.sum(1, keepdims=True) / n[:, None].clip(1))
        keep.append(ix)
        weights.append(w)
        bases.append(p)
        nb.append(use)
    idx = np.concatenate(keep)
    return idx, np.column_stack(weights), bases, np.column_stack(nb)


def project(matrix, w, bases):
    out = []
    at = 0
    for p in bases:
        ix = slice(at, at + len(p))
        at += len(p)
        u = w[:, ix]
        z = matrix[:, ix]
        wp = u[:, :, None] * p[None, :, :]
        r = p.T @ wp
        lam = np.trace(r, axis1=1, axis2=2) * 1.0e-10
        inv = np.linalg.inv(
            r + np.eye(p.shape[1])[None, :, :] * np.maximum(1.0e-30, lam)[:, None, None]
        )
        q = wp.transpose(0, 2, 1) @ z
        out.append((z - p @ (inv @ q)) * np.sqrt(u)[:, :, None])
    return np.concatenate(out, axis=1)


def mixture(u):
    # The NNLS problem is reduced to the Gram matrix before the solve.
    a = u[:, :, 1:]
    y = u[:, :, 0]
    at = a.transpose(0, 2, 1)
    gram = at @ a
    b = (at @ y[:, :, None])[:, :, 0]
    mag = np.trace(gram, axis1=1, axis2=2) / gram.shape[1]
    data = np.zeros_like(b)
    eye = np.eye(len(b[0]))
    for j in np.where(mag > 1.0e-15)[0]:
        r = np.linalg.cholesky(gram[j] / mag[j] + 2.0e-6 * eye)
        try:
            data[j] = nnls(r.T, np.linalg.solve(r, b[j] / mag[j]), maxiter=150)[0]
        except RuntimeError:
            r = np.linalg.cholesky(gram[j] / mag[j] + 3.0e-4 * eye)
            data[j] = nnls(r.T, np.linalg.solve(r, b[j] / mag[j]), maxiter=150)[0]
    return data


def robust(e, bases, w):
    # Per-window residual variance and a robust pixel weight for spikes.
    out = np.ones_like(e)
    start = 0
    for p in bases:
        j = slice(start, start + len(p))
        start += len(p)
        r = e[:, j]
        dof = ((w[:, j] > 0).sum(1) - p.shape[1]).clip(1)[:, None]
        u = np.sqrt(np.sum(np.minimum(r * r, 25.0), 1, keepdims=True) / dof).clip(1.0)
        s = np.sqrt(np.sum(np.minimum(r * r, 25.0 * u * u), 1, keepdims=True) / dof).clip(1.0)
        out[:, j] = np.minimum(1.0, (3.8 * s / np.maximum(1.0e-10, abs(r))) ** 2) / (s * s)
    return out
