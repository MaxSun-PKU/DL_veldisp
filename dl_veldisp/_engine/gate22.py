"""Optional evidence-conditioned readout with reliability per stellar window."""

import torch

from . import model22 as m


def load(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    arch = d["arch"]
    net = m.JointNet(**arch)
    net.load_state_dict(d["weights"], strict=True)
    net.eval()
    return net, tuple(a.cpu().numpy() for a in d["statistics"])
