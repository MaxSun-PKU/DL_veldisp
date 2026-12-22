"""Observed stellar-absorption indices. No network or black-hole labels enter measurement.

CaT A&Z and DTT bandpasses: Cenarro+2001 Table 3. A weighted linear
pseudo-continuum is used (therefore these are passband-based pilot indices,
not claimed as a calibrated reproduction of the published index systems).
No pixels are interpolated, no missing line flux is filled by a model.
"""

from pathlib import Path

import numpy as np
from astropy.io import fits

INDICES = {
    "ca8498": ((8490.0, 8506.0), [(8474.0, 8489.0), (8521.0, 8531.0)]),
    "ca8542": ((8532.0, 8552.0), [(8521.0, 8531.0), (8555.0, 8595.0)]),
    "ca8662": ((8653.0, 8671.0), [(8626.0, 8650.0), (8695.0, 8725.0)]),
    "ca8542_dtt": ((8527.0, 8557.0), [(8447.5, 8462.5), (8842.5, 8857.5)]),
    # Trager+1998 bandpasses; no Lick resolution/zero-point calibration applied.
    "fe5270": ((5245.650, 5285.650), [(5233.150, 5248.150), (5285.650, 5318.150)]),
    "fe5335": ((5312.125, 5352.125), [(5304.625, 5315.875), (5353.375, 5363.375)]),
    # Local, purpose-defined diagnostics; not standard published indices.
    "cak": ((3923.0, 3944.0), [(3905.0, 3915.0), (3948.0, 3958.0)]),
    "pa14": ((8589.0, 8609.0), [(8577.0, 8585.0), (8626.0, 8640.0)]),
    "oi8446": ((8436.0, 8456.0), [(8415.0, 8428.0), (8460.0, 8470.0)]),
}


def vac_to_air(w):
    return w / (1 + 2.735182e-4 + 131.4182 / w**2 + 2.76249e8 / w**4)


def overlap(edges, band):
    return np.maximum(0.0, np.minimum(edges[1:], band[1]) - np.maximum(edges[:-1], band[0]))


def measure(spec, line, sidebands, flux_override=None):
    w, f, iv, valid, edges = spec
    if flux_override is not None:
        f = flux_override
    dw = overlap(edges, line)
    lm = dw > 0
    coverage = (dw * valid).sum() / (line[1] - line[0])
    geometric = dw.sum() / (line[1] - line[0])
    sidecov = []
    cm = np.zeros(len(w), bool)
    for band in sidebands:
        weights = overlap(edges, band)
        sidecov.append(float((weights * valid).sum() / (band[1] - band[0])))
        cm |= (w >= band[0]) & (w <= band[1])
    cm &= valid
    out = {
        "line_coverage": float(coverage),
        "geometric_coverage": float(geometric),
        "min_cont_coverage": float(min(sidecov)),
        "ew": np.nan,
        "ew_err": np.nan,
        "ew_err_formal": np.nan,
        "significance": np.nan,
        "snr": np.nan,
        "cont_chi2_red": np.nan,
        "measurable": False,
    }
    if coverage < 0.999 or min(sidecov) < 0.8 or cm.sum() < 6:
        return out
    x = np.column_stack([np.ones(len(w)), (w - np.mean(line)) / 100])
    xc = x[cm]
    wc = iv[cm]
    cov = np.linalg.inv(xc.T @ (wc[:, None] * xc))
    beta = cov @ (xc.T @ (wc * f[cm]))
    cont = x @ beta
    if np.any(cont[lm] <= 0) or np.any(cont[cm] <= 0):
        return out
    chi = float(np.sum((f[cm] - cont[cm]) ** 2 * iv[cm]) / (cm.sum() - 2))
    ew = float(np.sum(dw[lm] * (1 - f[lm] / cont[lm])))
    gradient = np.sum((dw[lm] * f[lm] / cont[lm] ** 2)[:, None] * x[lm], axis=0)
    # Differentiate the complete estimator w.r.t. every flux pixel. This includes
    # covariance where a line and a continuum band overlap (e.g. Fe Lick bands).
    jac = np.zeros(len(w))
    jac[lm] = -dw[lm] / cont[lm]
    jac[cm] += gradient @ cov @ (xc.T * wc)
    used = jac != 0
    var = float(np.sum(jac[used] ** 2 / iv[used]))
    err = np.sqrt(var) * np.sqrt(max(1.0, chi))
    out.update(
        ew=ew,
        ew_err=float(err),
        ew_err_formal=float(np.sqrt(var)),
        significance=float(ew / err),
        snr=float(np.median(cont[cm] * np.sqrt(iv[cm]))),
        cont_chi2_red=chi,
        measurable=True,
    )
    return out


FEATURES = ["ca8498", "ca8542", "ca8662", "cak", "fe5270", "fe5335"]


def measure_all(spec):
    row = {}
    for name in FEATURES + ["pa14", "oi8446"]:
        row.update({name + "_" + k: v for k, v in measure(spec, *INDICES[name]).items()})
    return row


C = 299792.458
CAT = {"ca8498", "ca8542", "ca8662"}
# The common optical part of the v22.2 stellar windows (vacuum Angstroms).
# Exclude the union of base and guard masks plus the fixed-mask line cores.
OPTICAL = [
    (3660, 3850),
    (3850, 3910),
    (3910, 3955),
    (3990, 4060),
    (4125, 4240),
    (4240, 4325),
    (4390, 4620),
    (4705, 4800),
    (5070, 5250),
    (5250, 5480),
    (5480, 5800),
]
SKIP = [
    (3716, 3742),
    (3860, 3879),
    (3883, 3898),
    (3959, 3985),
    (4137, 4149),
    (4707, 4724),
    (5571, 5586),
    (5710, 5736),
    (3750, 3758),
    (3769, 3777),
    (3795, 3804),
    (3832, 3842),
    (4021, 4034),
    (4413, 4422),
    (4467, 4478),
    (5153, 5166),
    (5171, 5184),
    (5194, 5208),
    (5273, 5286),
    (5301, 5313),
    (5406, 5422),
    (5513, 5527),
    (5532, 5546),
    (5750, 5764),
]


def optical_support(w, good):
    """Native coadd support for fallback LSF and S/N."""
    use = np.ones(len(w), bool)
    for left, right in SKIP:
        use &= (w < left) | (w >= right)
    support = np.zeros(len(w), bool)
    n = 0
    for left, right in OPTICAL:
        band = (w >= left) & (w < right) & use
        x = 2 * (w[band & good] - left) / (right - left) - 1
        # Avoid small fragments near the blue or red end of the observed wavelength range.
        if len(x) >= max(15, 0.27 * band.sum()) and np.var(x) > 0.068:
            support |= band
            n += 1
    return support, n


def _median(v, default=0.0):
    return float(np.median(v)) if len(v) else float(default)


def native_features(path, z):
    """Count absorption detections on native pixels and estimate the instrumental width."""
    with fits.open(path, memmap=False) as hdus:
        d = hdus["COADD"].data
        ll, f, iv, wd = [np.asarray(d[k], float) for k in ("loglam", "flux", "ivar", "wdisp")]
        good = (d["and_mask"] == 0) & np.isfinite(f) & np.isfinite(iv) & (iv > 0)
        plate = "unknown"
        for hdu in hdus[1:]:
            if (
                isinstance(hdu, fits.BinTableHDU)
                and "PLATEQUALITY" in map(str.upper, hdu.columns.names)
                and len(hdu.data)
            ):
                value = str(hdu.data["PLATEQUALITY"][0]).strip().lower()
                if value in {"good", "marginal", "bad"}:
                    plate = value
                    break
    wvac = 10.0**ll / (1 + z)
    w = vac_to_air(wvac)
    mid = (w[:-1] + w[1:]) / 2
    edges = np.r_[2 * w[0] - mid[0], mid, 2 * w[-1] - mid[-1]]
    q = measure_all((w, f, iv, good, edges))
    veto = bool(abs(q["pa14_significance"]) >= 3 or q["oi8446_significance"] <= -3)
    usable = [
        k
        for k in FEATURES
        if not (veto and k in CAT)
        and np.isfinite(q[k + "_significance"])
        and np.isfinite(q[k + "_snr"])
    ]
    clean = [k for k in usable if q[k + "_significance"] >= 3 and q[k + "_snr"] >= 10]
    strengths = sorted((max(q[k + "_significance"], 0.0) for k in usable), reverse=True)
    lsf = wd * (C * np.log(10.0) * ((ll[-1] - ll[0]) / (len(ll) - 1)))
    ok = good & np.isfinite(lsf) & (lsf > 0)
    optical, _ = optical_support(wvac, ok)
    optgood = optical & ok
    selected = np.zeros(len(w), bool)
    for k in usable:
        lo, hi = INDICES[k][0]
        selected |= (w >= lo) & (w < hi) & ok
    fallback = not selected.any()
    if fallback:
        selected = optgood
    snr = _median(
        [q[k + "_snr"] for k in usable], _median(np.abs(f[optgood]) * np.sqrt(iv[optgood]))
    )
    return {
        "platequality": plate,
        "clean_n": len(clean),
        "clean_lines": ",".join(clean),
        "cat_veto": veto,
        "abs_strength": float(strengths[1]) if len(strengths) > 1 else 0.0,
        "snr": snr,
        "inst_fallback": fallback,
        "inst_sigma_kms": _median(lsf[selected]) if selected.any() else None,
    }


wave = vac_to_air(np.load(Path(__file__).resolve().parent / "grid.npz")["wave"].astype(float))
middle = (wave[1:] + wave[:-1]) * 0.5
edges = np.r_[2 * wave[0] - middle[0], middle, 2 * wave[-1] - middle[-1]]
bands = {name: INDICES[name] for name in ["cak", "fe5270", "fe5335"]}
bands["g4300"] = ((4281.375, 4316.375), [(4266.375, 4282.625), (4318.875, 4335.125)])
broad = (wave > 3900) & (wave < 5500)
near = np.logical_or.reduce([(wave >= lo) & (wave <= hi) for (lo, hi), s in bands.values()])


def diagnostic(d):
    f, iv, lsf = [np.asarray(d[k], float) for k in ("flux", "ivar", "lsf")]
    valid = d["valid"].astype(bool) & np.isfinite(f + iv + lsf) & (iv > 0) & (lsf > 0)
    use = valid & near
    if use.sum() < 10:
        use = valid & broad
    if use.sum() < 10:
        use = valid
    if not use.any():
        raise ValueError("No usable pixels")
    obs = {"grid_lsf": float(np.median(lsf[use]))}
    terms = []
    for (lo, hi), s in bands.values():
        q = measure((wave, f, iv, valid, edges), (lo, hi), s)
        if q["measurable"] and np.isfinite(q["significance"]):
            terms.append(np.clip(q["significance"], 0, 25))
    return dict(
        **obs,
        grid_abs=float(np.sqrt(np.mean(np.square(terms)))) if terms else 0.0,
        grid_n=len(terms),
    )
