"""Native SDSS to rest-frame Ca II operator, shared by real data and simulations.

For data, call op.apply(native_flux). For a mock already synthesized at op.lsf
on op.wave, add op.apply(native_noise) only. Do not convolve that model twice.
The Gaussian equivalent width matches the second moment of the actual sparse
operator. It does not reproduce every non-Gaussian detail of the instrumental LSF.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

C = 299792.458
K, H = 3934.777, 3969.588  # rest-frame vacuum Angstroms


@dataclass(frozen=True)
class BlueOperator:
    """Invalid output rows have zero flux, variance and LSF. Always use valid."""

    wave: np.ndarray
    valid: np.ndarray
    lsf: np.ndarray
    A: csr_matrix

    def _native(self, values, *, variance=False):
        x = np.asarray(values, dtype=np.float64)
        if x.ndim == 0 or x.shape[-1] != self.A.shape[1]:
            raise ValueError("Expected native pixels along the last axis")
        # Missing entries outside the accepted stencil are allowed. No invalid
        # or negative variances may contribute to an output advertised as valid.
        if not np.isfinite(x).all() or (variance and np.any(x < 0)):
            used = x[..., np.unique(self.A.indices)]
            if not np.isfinite(used).all() or (variance and np.any(used < 0)):
                raise ValueError("Bad native value on the active stencil")
        return x

    @staticmethod
    def _project(matrix, x):
        if x.ndim == 1:
            return matrix @ x
        y = matrix @ x.reshape(-1, x.shape[-1]).T
        return y.T.reshape(x.shape[:-1] + (matrix.shape[0],))

    def apply(self, native_flux):
        """Map (..., native pixels) flux or additive noise to the blue grid."""
        return self._project(self.A, self._native(native_flux))

    def variance(self, native_var):
        """Diagonal of A diag(native_var) A.T for independent native samples."""
        v = self._native(native_var, variance=True)
        return self._project(self.A.power(2), v)

    def covariance(self, native_var):
        """Full blue pixel covariance as CSR for one native variance vector."""
        v = self._native(native_var, variance=True)
        if v.ndim != 1:
            raise ValueError("Covariance expects one native variance vector")
        return (self.A.multiply(v[None, :]) @ self.A.T).tocsr()


def prepare(wave, valid, inst, z, grid, floor=82.0):
    """Build a label-independent map on 3910–4060 Å (vacuum), LSF in km/s.

    Pass the native observed wavelength, data mask and Gaussian instrumental σ.
    Include finite flux and positive IVAR in the supplied native validity mask.
    Never use a truth-dependent mask. Blending with Hε is handled downstream.
    """
    wave, inst, grid = (np.asarray(x, dtype=float) for x in (wave, inst, grid))
    valid = np.asarray(valid, dtype=bool)
    if wave.ndim != 1 or len(wave) < 2 or inst.shape != wave.shape or valid.shape != wave.shape:
        raise ValueError("Expected equal one-dimensional native wavelength, LSF and mask")
    if not (
        np.isfinite(wave).all()
        and (wave > 0).all()
        and (np.diff(wave) > 0).all()
        and np.isfinite(z)
        and z > -1
    ):
        raise ValueError("Invalid wavelength solution or redshift")
    if grid.ndim != 1 or not np.isfinite(grid).all() or not (np.diff(grid) > 0).all():
        raise ValueError("Invalid rest grid")
    if not 82.0 <= floor <= 110.0:
        raise ValueError("Blue floor must be 82–110 km/s for this template and kernel")
    grid = grid[(grid >= 3910.0) & (grid <= 4060.0)]
    if len(grid) == 0:
        raise ValueError("Empty Ca II grid")
    logw = C * np.log(wave)
    dv = (logw[-1] - logw[0]) / (len(wave) - 1)
    if not (60.0 < dv < 80.0 and np.max(abs(np.diff(logw) / dv - 1.0)) < 0.025):
        raise ValueError("Expected a contiguous SDSS log-lambda grid")

    ok = (
        valid
        & np.isfinite(inst)
        & (inst >= 20.0)
        & (inst <= 160.0)
        & (wave >= 3800.0)
        & (wave <= 9200.0)
    )
    target = grid * (1.0 + float(z))
    right = np.searchsorted(wave, target).clip(1, len(wave) - 1)
    left = right - 1
    frac = np.clip((target - wave[left]) / (wave[right] - wave[left]), 0.0, 1.0)
    pos, inv = np.unique(np.r_[left, right], return_inverse=True)
    s0 = np.where(ok, inst, floor)
    sigma_extra = np.sqrt(np.maximum(floor**2 - s0[pos] ** 2, 0.0))
    radius = np.ceil(4.0 * sigma_extra / dv).astype(int)
    delta = np.arange(-radius.max(), radius.max() + 1)
    cols = pos[:, None] + delta
    ix = cols.clip(0, len(wave) - 1)
    keep = abs(delta) <= radius[:, None]
    supported = (~keep | ((ix == cols) & ok[ix])).all(axis=1)

    # Fit discrete second moments. A nominal Gaussian narrower than one
    # native pixel can otherwise deliver substantially less than its target.
    moment = (logw[ix] - logw[pos, None]) ** 2 + s0[ix] ** 2

    def kernel(width):
        taps = np.exp(-0.5 * (delta / width[:, None]) ** 2) * keep
        return taps / taps.sum(axis=1, keepdims=True)

    upper = np.full(len(pos), 4.0)
    if radius.max() > 0:
        lower = np.full(len(pos), 0.001)
        for _ in range(27):
            mid = (lower + upper) / 2.0
            small = (kernel(mid) * moment).sum(axis=1) < floor**2
            lower = np.where(small, mid, lower)
            upper = np.where(small, upper, mid)
    taps = kernel(upper)
    supported &= (moment * taps).sum(axis=1) >= (floor - 0.0001) ** 2

    # Compose smoothing and interpolation before propagating variance so
    # shared native neighbours contribute their cross terms.
    smooth = csr_matrix(
        (taps.ravel(), (np.repeat(np.arange(len(pos)), len(delta)), ix.ravel())),
        shape=(len(pos), len(wave)),
    )
    n = len(grid)
    mask = (target >= 3800.0) & (target <= 9200.0) & (target >= wave[0]) & (target <= wave[-1])
    mask &= ((frac == 1.0) | supported[inv[:n]]) & ((frac == 0.0) | supported[inv[n:]])
    mix = csr_matrix(
        (np.r_[(1.0 - frac) * mask, frac * mask], (np.tile(np.arange(n), 2), inv)),
        shape=(n, len(pos)),
    )
    A = (mix @ smooth).tocsr()
    A.eliminate_zeros()
    rows = np.repeat(np.arange(n), np.diff(A.indptr))
    offset = logw[A.indices] - C * np.log(target[rows])
    values = A.data * (s0[A.indices] ** 2 + offset**2)
    lsf = np.sqrt(np.bincount(rows, weights=values, minlength=n))
    return BlueOperator(grid, mask, lsf, A)
