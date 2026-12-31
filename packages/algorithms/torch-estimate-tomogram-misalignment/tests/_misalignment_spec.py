"""The scoring network in plain torch, one step per operation: the parity tests' spec.

Frozen: it changes only with the network's intended behaviour, never for speed.
"""

import torch
import torch.nn.functional as F

STRIDES = (1, 2, 2, 2, 2, 2)


def score(state, x):
    """``(score, log_precision)`` of ``(n, 1, d, h, w)`` patches for a state dict."""
    for i, stride in enumerate(STRIDES):
        conv, norm = f"blocks.{i}.conv", f"blocks.{i}.norm"
        x = F.conv3d(x, state[f"{conv}.weight"], state[f"{conv}.bias"], stride, 1)
        x = F.group_norm(x, 8, state[f"{norm}.weight"], state[f"{norm}.bias"], 1e-5)
        x = x * torch.sigmoid(x)
    x = x.mean(dim=(2, 3, 4))
    x = x @ state["fc.weight"].T + state["fc.bias"]
    x = F.layer_norm(x, (16,), state["fc_norm.weight"], state["fc_norm.bias"], 1e-5)
    x = x * torch.sigmoid(x)
    score = x @ state["score_head.weight"].T
    log_precision = x @ state["log_precision_head.weight"].T
    return score[:, 0], log_precision[:, 0] + state["log_precision_head.bias"]
