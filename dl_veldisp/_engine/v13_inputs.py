import numpy as np

HA = (5900.0, 7250.0)
GREENE_SIGMA_WINDOWS = {
    "ca_hk": (3910.0, 4060.0),
    "fe_5250_5820": (5250.0, 5820.0),
    "cat": (8470.0, 8700.0),
}
GREENE_INTERNAL_MASKS = ((3955.0, 3985.0), (5710.0, 5735.0))
AGN_EMISSION_MASKS = (
    (3869.0, 18.0),
    (4102.9, 35.0),
    (4341.6, 45.0),
    (4686.0, 35.0),
    (4862.7, 90.0),
    (4959.0, 35.0),
    (5007.0, 40.0),
    (5721.0, 20.0),
)
PARK_CONTINUUM_WINDOWS = ((4170.0, 4260.0), (4430.0, 4720.0), (5080.0, 5500.0))


def ha_mask(w):
    return (w >= HA[0]) & (w <= HA[1])


def masks(w, valid):
    valid = np.asarray(valid, bool) & ~ha_mask(w)
    fit = valid.copy()
    for center, width in AGN_EMISSION_MASKS:
        fit &= np.abs(w - center) > width
    cont = np.zeros_like(valid)
    for a, b in PARK_CONTINUUM_WINDOWS:
        cont |= (w >= a) & (w <= b)
    use = np.zeros_like(valid)
    for a, b in GREENE_SIGMA_WINDOWS.values():
        use |= (w >= a) & (w <= b)
    for a, b in GREENE_INTERNAL_MASKS:
        use &= (w < a) | (w > b)
    use &= valid
    code = 3
    for i, key in enumerate(["cat", "fe_5250_5820", "ca_hk"]):
        a, b = GREENE_SIGMA_WINDOWS[key]
        if np.mean(use & (w >= a) & (w <= b)) > 0.002:
            code = i
            break
    return valid, fit, use, cont & fit, code
