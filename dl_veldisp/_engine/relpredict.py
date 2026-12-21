"""v22.2 deployment functions. No catalog or reference input in the location rule."""

import numpy as np

from . import gate22, lensencode, profline, xstep
from . import lineweight as lw
from . import sensfeat as sf
from . import xinterval as it
from . import xpredict as xp
from .responses21 import FIELDS


def load(point, locate):
    out = {}
    for key, r in point["models"].items():
        p = locate(key, r["type"])
        if xp.digest(p) != r["sha"]:
            raise ValueError("Model integrity check failed " + key)
        if r["type"] == "pt":
            out[key] = gate22.load(p)
        elif r["type"] == "npz":
            with np.load(p, allow_pickle=False) as a:
                out[key] = dict(a)
        else:
            raise ValueError(r)
    return out


def skills(point):
    return sorted({r["name"] for r in point["params"]} - {"v221"})


def needs_profile(point):
    return any(k.startswith(("profile_", "rich_")) for k in skills(point))


def one(d, base, nets, point, aux, scope=0, debug=False):
    p, q0, w = sf.carrier(d, base, nets)
    orig = p["median"]
    rich = needs_profile(point) or scope >= 3
    if rich:
        profile = profline.batch(d, w["pilot"], w["v"])
        w["rich"] = sf.physical(profile, w)
    mem = {"v221": {0.0: q0}}
    for name in skills(point):
        names = point["groups"][name]
        if name in lensencode.METHODS:
            att = lensencode.pair(d, name)
            masses = [xp.m.individual(att, aux[key])[0] for key in names]
            mem[name] = {
                a: np.mean([xp.toq(xp.flatten(z, a)) for z in masses], axis=0)
                for a in {t["alpha"] for t in point["params"] if t["name"] == name}
            }
        elif name in profline.OPTIONS:
            pos = profline.postprocess(profile)[name]
            mem[name] = {0.0: xstep.apply(q0, pos - orig)}
        else:
            pos = np.mean([sf.predict(w, aux[key]) for key in names], 0)
            mem[name] = {0.0: xstep.apply(q0, pos - orig)}
    q = 0.0
    count = 0.0
    sq = 0.0
    for r in point["params"]:
        a = p["gate"] * r["sharp"] + (1.0 - p["gate"]) * r["wide"]
        assert a.min() >= 0.0
        u = mem[r["name"]][r["alpha"]]
        q = q + a[:, None] * u
        sq = sq + a * (u[:, it.I50] - orig) ** 2
        count = count + a
    np.testing.assert_allclose(count, 1.0, atol=1.0e-9)
    assert np.min(np.diff(q, axis=1)) >= -1.0e-8 and np.isfinite(q).all()
    a = xp.summarize(q)
    a.update(
        sigma_star=a["median"],
        carrier=orig,
        change=a["median"] - orig,
        raw_spread=p["between"],
        adjustment_rms=np.sqrt(sq),
        nwin=p["nwin"],
        nwin_max=p["nwin_max"],
        gate=p["gate"],
        velocity=p["velocity"],
        velocity_sd=p["velocity_sd"],
    )
    if debug:
        for k, members in mem.items():
            for alpha, u in members.items():
                a[k + ("_flat" if alpha else "")] = u[:, it.I50]
    features = quality(d, q, a, w, scope)
    return a, q, features


def window_signals(d):
    # Three broad wavelength zones, counted on supported kinematic pixels.
    # Estimate residual line activity and noise after a smooth background fit.
    weight = lw.multiplier(d)
    idx, w, bases, _avail = profline.ph.windows(d, profline.TAG)
    f = np.where(w > 0.0, d["flux"][:, idx], 0.0).astype(float)
    z = profline.ph.project(f[:, :, None], w, bases)[:, :, 0]
    usable = w > 0.0
    reg = lw.W[idx]
    out = []
    for use in [reg < 5000.0, (reg >= 5000.0) & (reg <= 5800.0), reg > 6000.0]:
        n = usable[:, use].sum(1)
        sel = usable[:, use]

        def avg(x, sel=sel, n=n):
            return np.sum(np.where(sel, x, 0.0), 1) / n.clip(1)

        sn = avg(f[:, use] * np.sqrt(w[:, use]))
        down = avg(1.0 - weight[:, idx[use]])
        neg = avg(np.minimum(z[:, use], 0.0).clip(-9.0) ** 2)
        pos = avg(np.maximum(z[:, use], 0.0).clip(0.0, 9.0) ** 2)
        out.extend(
            [
                n / use.sum(),
                np.arcsinh(sn / 16.0),
                np.log1p(neg),
                np.log1p(pos),
                np.log1p(25.0 * down),
            ]
        )
    return np.column_stack(out)


def quality(d, q, a, w, scope):
    if not scope:
        return {}
    half = it.widths(q).clip(2.0)
    m = a["median"]
    # Keep spectral information and mask disagreement assessable at inference.
    g = np.column_stack(
        [
            np.log(m / 150.0),
            np.log(half / 25.0),
            np.log1p(a["sd"] / half),
            np.log1p(a["velocity_sd"] / 12.0),
            np.arcsinh(a["velocity"] / 70.0),
            np.arcsinh(a["raw_spread"] / half),
            a["gate"],
            a["nwin"] / 12.0,
            np.arcsinh((a["mu"] - m) / half),
            np.arcsinh((a["q95"] - a["q05"]) / half),
        ]
    )
    out = {"shape": g}
    if scope >= 2:
        # Separate differences to local and common stellar profiles,
        # starting at the 11 global and seven times six member features.
        v = np.abs(w["cheap"][:, 53:].reshape(len(q), -1, 5)[:, :, :3])
        out["window"] = np.column_stack([g, window_signals(d), v.mean(1)])
    if scope >= 3:
        out["profile"] = np.column_stack([out["window"], w["rich"]])
    assert all(np.isfinite(x).all() for x in out.values())
    return out


def forecast(d, base, nets, point, aux, scope=0, debug=False, bs=128):
    z = []
    for i in range(0, len(d["flux"]), bs):
        z.append(
            one(
                {k: d[k][i : i + bs] for k in FIELDS},
                base,
                nets,
                point,
                aux,
                scope,
                debug,
            )
        )

    def stack(j):
        return {k: np.concatenate([r[j][k] for r in z]) for k in z[0][j]}

    return stack(0), np.concatenate([r[1] for r in z]), stack(2)
