"""Matched local profiles and pooled likelihood encoder, 6 shared components.
Based on v21 JointNet. Only registered pixel-derived features may enter.
"""

import numpy as np
import torch
from scipy.special import expit, softmax
from torch import nn
from torch.nn import functional as F

EDGES = np.arange(30.0, 701.0, 2.0)
WIDTH = (EDGES[1:] + EDGES[:-1]) * 0.5
N = len(WIDTH)


def columns(mode):
    if mode == "full":
        return np.arange(63)
    if mode == "both":
        return np.arange(52)
    if mode == "move":
        return np.r_[0:36, 52:63]
    if mode == "single":
        return np.r_[0:20, 36:63]
    raise ValueError(mode)


def anchors(meta):
    # Sample-specific anchors include no label information. Uncertain spectra
    # can use the unanchored mixture components regardless of the peak.
    s = np.median(meta[:, :3], axis=1)
    v = np.median(meta[:, 4:7], axis=1)
    es = np.expm1(np.median(meta[:, 7:10], axis=1)).clip(7.0, 145.0)
    ev = np.expm1(np.median(meta[:, 11:14], axis=1)).clip(5.0, 120.0)
    return np.column_stack([s, v, es, ev]).astype("f4")


def unpack(data, mode, surface):
    b = np.take(data["x"], columns(mode), axis=2).astype("f4")
    if mode == "control":
        return b, np.zeros((len(b), 1), "f4"), np.zeros((len(b), 4), "f4")
    m = data["meta"].astype("f4")
    an = anchors(m)
    if surface:
        m = np.concatenate([m, data["surface"].reshape(len(b), -1).astype("f4")], 1)
    return b, m, an


def statistics(iterable, mode, surface):
    num, one, two, mn, m1, m2 = 0, 0, 0, 0, 0, 0
    for d in iterable:
        b, x, _ = unpack(d, mode, surface)
        ok = b[:, :, :1] > 0
        num = num + ok.sum(0)
        one = one + (b * ok).sum(0, dtype="f8")
        two = two + (b * b * ok).sum(0, dtype="f8")
        mn += len(x)
        m1 = m1 + x.sum(0, dtype="f8")
        m2 = m2 + (x * x).sum(0, dtype="f8")
    if (num < 1).any():
        raise ValueError("No spectra in one band")
    av = one / num
    u = m1 / mn
    return tuple(
        np.asarray(a, "f4")
        for a in (
            av,
            (two / num - av**2).clip(0.05**2) ** 0.5,
            u,
            (m2 / mn - u**2).clip(0.05**2) ** 0.5,
        )
    )


def normalize(data, stat, mode, surface):
    b, x, an = unpack(data, mode, surface)
    valid = b[:, :, :1] > 0
    b = np.concatenate(
        [valid, np.where(valid, ((b - stat[0]) / stat[1]).clip(-6.0, 6.0), 0.0)], -1
    )
    z = np.concatenate([an, ((x - stat[2]) / stat[3]).clip(-6.0, 6.0)], 1)
    return np.ascontiguousarray(b, "f4"), np.ascontiguousarray(z, "f4")


class JointNet(nn.Module):
    def __init__(self, mode="full", surface=True, local=True, hidden=96, depth=192, drop=0.045):
        super().__init__()
        self.mode = mode
        self.surface = surface
        self.local = local
        self.control = mode == "control"
        if self.control and (surface or local):
            raise ValueError("Control uses zero-shift curves only")
        self.read = nn.Linear(len(columns(mode)) + 1, hidden)
        self.tag = nn.Parameter(torch.randn(1, 12, hidden) * 0.13)
        self.band = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 32)
        )
        if not self.control:
            self.global_branch = nn.Sequential(
                nn.Linear(52 + int(surface) * 352, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Linear(128, 80),
                nn.SiLU(),
            )
        self.body = nn.Sequential(
            nn.Linear(396 + (0 if self.control else 80), depth),
            nn.LayerNorm(depth),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(depth, depth),
            nn.SiLU(),
        )
        self.head = nn.Linear(depth, 30)
        self.register_buffer("edges", torch.as_tensor(EDGES, dtype=torch.float32))
        nn.init.normal_(self.head.weight, mean=0.0, std=0.009)
        # First three modes are tied to the measured response peaks if local=True.
        with torch.no_grad():
            init = torch.tensor(
                [
                    [0.25, 0.06, -0.4, 0.1, -0.1, -0.75],
                    [0.0, 0.10, -0.10, -2.0, -1.35, 0.05],
                    [-0.6, 0.05, 0.45, -1.35, -0.83, -0.24],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [-0.65, 0.0, 0.45, -1.38, -0.81, -0.2],
                ]
            )
            if not local:
                init[1, :3] = torch.tensor([-2.5, -1.67, -0.72])
            self.head.bias.copy_(init.reshape(-1))

    def forward(self, x, z):
        mask = x[:, :, :1]
        b = self.band(self.read(x) + self.tag)
        flat = torch.cat((mask, b * mask), dim=-1).flatten(1)
        if not self.control:
            flat = torch.cat((flat, self.global_branch(z[:, 4:])), dim=1)
        y = self.head(self.body(flat))
        logits, cm, cs, vm, vs = y.chunk(5, dim=1)
        if self.local:
            a, v, es, ev = z[:, :4].chunk(4, dim=1)
            centre = torch.cat(
                (
                    (a + es * cm[:, :3]).clamp(30.0, 700.0),
                    30.0 + 670.0 * torch.sigmoid(cm[:, 3:]),
                ),
                1,
            )
            velocity = torch.cat(
                (
                    (v + ev * vm[:, :3]).clamp(-350.0, 350.0),
                    310.0 * torch.tanh(vm[:, 3:]),
                ),
                1,
            )
            sw = torch.cat((es.expand(-1, 3), torch.ones_like(cs[:, 3:]) * 82.0), 1)
            vw = torch.cat((ev.expand(-1, 3), torch.ones_like(vs[:, 3:]) * 68.0), 1)
        else:
            centre = 30.0 + 670.0 * torch.sigmoid(cm)
            velocity = 310.0 * torch.tanh(vm)
            sw = 82.0
            vw = 68.0
        scale = 1.0 + sw * torch.exp(cs.clamp(-5.5, 1.3))
        vscale = 1.5 + vw * torch.exp(vs.clamp(-5.5, 1.3))
        return logits, centre, scale, velocity, vscale

    def objective(self, out, y, weight=0.23):
        logits, mu, scale, v, vs = out
        logw = F.log_softmax(logits, dim=1)
        u = (y[:, 0:1] - mu) / scale
        norm = torch.sigmoid((700.0 - mu) / scale) - torch.sigmoid((30.0 - mu) / scale)
        logs = logw - F.softplus(-u) - F.softplus(u) - scale.log() - norm.log()

        # Factorized proper log scores: p(sigma) and p(v | sigma).
        def logsum(d):
            hi = d.amax(1, keepdim=True)
            return hi[:, 0] + (d - hi).exp().sum(1).log()

        ls = logsum(logs)
        if self.control or weight == 0.0:
            return -ls.mean()
        z = (y[:, 1:2] - v) / vs
        lj = logsum(logs - F.softplus(z) - F.softplus(-z) - vs.log())
        return -((1.0 - weight) * ls + weight * lj).mean()

    def distribution(self, out):
        logits, m, s, v, _vs = out
        a = torch.sigmoid((self.edges[None, None, :] - m[:, :, None]) / s[:, :, None])
        p = (a[:, :, 1:] - a[:, :, :-1]) / (a[:, :, -1:] - a[:, :, :1])
        w = logits.softmax(1)
        return (p * w[:, :, None]).sum(1).clamp_min(0.0), (w * v).sum(1)


def normalize_mass(p):
    p = np.maximum(0.0, np.asarray(p, dtype="f8"))
    s = p.sum(1, keepdims=True)
    if not np.isfinite(s).all() or (s <= 0.0).any():
        raise ValueError("Invalid probabilities")
    return p / s


def distributions(out):
    logit, m, s, v, vs = [np.asarray(a, "f8") for a in out]
    x = (EDGES[None, None, :] - m[:, :, None]) / s[:, :, None]
    p = np.where(
        x[:, :, 1:] > 0.0, -np.diff(expit(-x), axis=2), np.diff(expit(x), axis=2)
    ).clip(0.0)
    w = softmax(logit, axis=1)
    p = (p / p.sum(2, keepdims=True) * w[:, :, None]).sum(1)
    return (
        normalize_mass(p),
        (w * v).sum(1),
        (w * (v * v + np.pi**2 / 3.0 * vs**2)).sum(1),
    )


def cdf(p):
    u = normalize_mass(p).cumsum(1).clip(0.0, 1.0)
    u[:, -1] = 1.0
    return np.column_stack((np.zeros(len(p)), u))


def pit(p, y):
    a = normalize_mass(p)
    x = np.clip((y - 30.0) / 2.0, 0.0, N)
    k = x.astype(int).clip(0, N - 1)
    i = np.arange(len(y))
    return cdf(a)[i, k] + (x - k) * a[i, k]


def calibrate(p, y):
    x = np.linspace(0.0, 1.0, 21)
    n = np.histogram(pit(p, y), x)[0]
    f = (n + 1.0) / (len(y) + len(n))
    return {
        "x": x.tolist(),
        "y": np.r_[0.0, f.cumsum()].tolist(),
        "n": len(y),
        "counts": n.tolist(),
    }


def apply(p, cal):
    if not cal:
        return normalize_mass(p)
    return normalize_mass(np.diff(np.interp(cdf(p), cal["x"], cal["y"]), axis=1))


def measure(p):
    p = normalize_mass(p)
    mu = p @ WIDTH
    sd = np.sqrt(np.maximum(0.0, p @ (WIDTH**2 + 1.0 / 3.0) - mu**2))
    q = np.array([np.interp([0.05, 0.16, 0.50, 0.84, 0.95], u, EDGES) for u in cdf(p)])
    return {
        "mu": mu,
        "sd": sd,
        "q05": q[:, 0],
        "q16": q[:, 1],
        "median": q[:, 2],
        "q84": q[:, 3],
        "q95": q[:, 4],
    }


def scores(p, y):
    a = normalize_mass(p)
    t = (np.arange(1, N + 1)[None, :] - (y[:, None] - 30.0) * 0.5).clip(0.0, 1.0)
    u = a.cumsum(1)
    crps = 2.0 * (u * u - u * a + a * a / 3.0 + t * (1.0 - 2.0 * u) + a * t * t).sum(1)
    nll = -np.log(
        np.maximum(
            a[np.arange(len(a)), ((y - 30.0) / 2.0).astype(int).clip(0, N - 1)] * 0.5,
            1.0e-35,
        )
    )
    return crps, nll


def load(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    net = JointNet(**d["arch"])
    net.load_state_dict(d["weights"], strict=True)
    net.eval()
    return net, tuple(a.cpu().numpy() for a in d["statistics"])


@torch.inference_mode()
def individual(data, member, bs=256):
    net, stats = member
    items = []
    for j in range(0, len(data["x"]), bs):
        b = {k: data[k][j : j + bs] for k in ["meta", "surface", "x"]}
        x, z = normalize(b, stats, net.mode, net.surface)
        a = net(torch.from_numpy(x), torch.from_numpy(z))
        items.append(distributions(tuple(d.cpu().numpy() for d in a)))
    return tuple(np.concatenate(x) for x in zip(*items))


def predict(data, members, weights=None, cal=None):
    if weights is None:
        weights = np.ones(len(members)) / len(members)
    if len(weights) != len(members) or min(weights) < 0 or not np.isclose(sum(weights), 1.0):
        raise ValueError("Bad mixture")
    out = [0.0, 0.0, 0.0]
    for w, m in zip(weights, members):
        for j, r in enumerate(individual(data, m)):
            out[j] += w * r
    p, v, vv = out
    return apply(p, cal), v, np.sqrt(np.maximum(vv - v * v, 0.0))
