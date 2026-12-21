"""Fixed v22.1 feature extractor for independent, simulated-only response training."""

import numpy as np
from scipy.special import expit

from . import xinterval as it
from . import xmix
from . import xpredict as xp
from .responses21 import FIELDS


def carrier(d, point, nets):
    attrs = xp.encode(d, xmix.groups(point))
    assert not any("step" in r for r in point["groups"])
    t = [point["gate"]["group"]] + point["groups"]
    raw = [xp.predict_group(attrs, g, nets) for g in t]
    assert t[0]["name"] == "joint2"
    q0 = xp.toq(raw[0][0])
    half = it.widths(q0)
    gate = point["gate"]
    prob = 1.0 / (1.0 + (half / gate["center"]) ** gate["power"])
    v0 = raw[0][1]
    q = 0.0
    v = 0.0
    v2 = 0.0
    sq = 0.0
    nwin = []
    total = 0.0
    parts = []
    for group, (p, a, b) in zip(t, raw):
        z = xp.m.measure(p)
        parts.append(
            {
                "y": z["median"],
                "half": 0.5 * (z["q84"] - z["q16"]),
                "v": a,
                "sd": z["sd"],
                "delta": z["mu"] - z["median"],
                "v_sd": np.sqrt((b - a * a).clip(0.0)),
            }
        )
        if "variants" not in group:
            continue
        for r in group["members"]:
            nwin.append(attrs[r["input"]]["nwin"])
        for c in group["variants"]:
            w = prob * c["weight"] + (1.0 - prob) * c.get("weight2", 0.0)
            total = total + w
            qq = xp.toq(xp.flatten(p, c["alpha"]))
            q = q + w[:, None] * qq
            sq = sq + w * qq[:, it.I50] ** 2
            v = v + w * a
            v2 = v2 + w * b
    np.testing.assert_allclose(total, 1.0, atol=1.0e-8)
    a = xp.summarize(q)
    a.update(
        sigma_star=a["median"],
        velocity=v,
        velocity_sd=np.sqrt((v2 - v * v).clip(0.0)),
        gate=prob,
        nwin=np.min(nwin, 0),
        nwin_max=np.max(nwin, 0),
        between=np.sqrt((sq - a["median"] ** 2).clip(0.0)),
    )
    y = a["median"]
    u = it.widths(q).clip(2.0)
    features = [
        np.log(y / 150.0),
        np.log(u / 25.0),
        np.log1p(a["sd"] / u),
        np.log1p(a["velocity_sd"]),
        np.arcsinh(v / 55.0),
        np.arcsinh((a["mu"] - y) / u),
        np.arcsinh(a["between"] / u),
        np.arcsinh((a["q95"] - y) / u),
        np.arcsinh((y - a["q05"]) / u),
        a["gate"],
        a["nwin"] / 12.0,
    ]
    for r in parts:
        features.extend(
            [
                np.arcsinh((r["y"] - y) / u),
                np.log(r["half"].clip(1.0) / u),
                np.arcsinh((r["v"] - v) / (a["velocity_sd"] + 3.0)),
                np.log(r["sd"].clip(1.0) / u),
                np.arcsinh(r["delta"] / u),
                np.log((r["v_sd"] + 1.0) / (a["velocity_sd"] + 1.0)),
            ]
        )
    # Compare the common-template and separate-window evidence in the red,
    # wider and nuisance-projected masks. The neural posterior remains fixed.
    for key in sorted({r["input"] for g in t for r in g["members"]}):
        m = attrs[key]["meta"].astype(float)
        features.extend(
            [
                np.arcsinh((m[:, 0] - y) / (u + 5.0)),
                np.arcsinh((m[:, 2] - y) / (u + 5.0)),
                np.arcsinh((m[:, 4] - v) / (a["velocity_sd"] + 4.0)),
                m[:, 7],
                m[:, 9],
            ]
        )
    cheap = np.column_stack(features)
    assert np.isfinite(cheap).all() and np.isfinite(q).all()
    return a, q, {"pilot": y, "v": v0, "width": u, "cheap": cheap, "nwin": a["nwin"]}


def physical(raw, w):
    y = w["pilot"]
    u = w["width"]
    v = w["v"]
    np.testing.assert_allclose(y, raw["initial"], atol=0.001)
    np.testing.assert_allclose(v, raw["start_v"], atol=0.0001)
    z = [
        np.arcsinh((raw["proposed"] - y) / u),
        np.arcsinh((raw["proposed_v"] - v) / 35.0),
        raw["color"],
        np.log1p(raw["power"]),
        np.log1p(raw["precision"]),
        np.arcsinh(raw["projected_step"] / u),
        np.arcsinh(raw["shift_v"] / 35.0),
        np.log1p(raw["red"]),
        np.log1p(raw["tension"]),
        np.log1p(25 * raw["downweighted"]),
        np.log1p(raw["nu"].clip(0.0)),
    ]
    for k in ["blue", "metal", "redwin"]:
        z.extend([np.arcsinh(raw["ds_" + k] / u), np.log1p(raw["se_" + k])])
    return np.column_stack(z)


def features(d, point, nets, profile=True, n=128):
    rows = []
    for j in range(0, len(d["flux"]), n):
        raw = {k: d[k][j : j + n] for k in FIELDS}
        a, _q, t = carrier(raw, point, nets)
        if profile:
            from . import profline

            z = profline.batch(raw, t["pilot"], t["v"])
            t["rich"] = physical(z, t)
        rows.append(t)
    a = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    assert all(np.isfinite(v).all() for v in a.values())
    return a


def limit(width):
    w = np.asarray(width, dtype=float)
    return np.minimum(85.0, 1.15 * w + 4.0) / (1.0 + (w / 95.0) ** 4)


def predict(f, state):
    x = f["cheap"]
    if bool(state["use_profile"]):
        x = np.column_stack([x, f["rich"]])
    x = ((x - state["mean"]) / state["scale"]).clip(-4.0, 4.0).astype("f4")
    for i in range(3):
        x = x @ state["w" + str(i)] + state["b" + str(i)]
        if i < 2:
            x = x * expit(x)
    return np.clip(f["pilot"] + np.tanh(x[:, 0]) * limit(f["width"]), 30.5, 699.5)
