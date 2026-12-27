"""How an error is taught: the likelihood of squared errors that only products of two halves show.

What a sky leaves in an exposure that it was not given is its own error and the noise of the exposure. Two halves of such
exposures share no noise, so the expectation of the product of what it leaves in both is the squared error of the sky.
``sure.py`` teaches the error of single cells with it, and ``sums.py`` that of the mean light of a block.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache

import torch
from torch import Tensor, nn


def surprise(
    variance: Tensor,
    error2: Tensor,
    information: Tensor,
    share: Tensor | float,
    row: Tensor,
    log_shape: Tensor,
) -> Tensor:
    """Minus the logarithm of the likelihood, for the mean row of examples.

    Some fields are far harder than the others, and nothing that a network is told gives them away. If all examples counted
    alike, these few would set the error that is stated everywhere. So the error of every row, such as all examples of one
    field, telescope and class of brightness, is the stated one times a factor of its own. The inverse of its square has a
    gamma law with the median one, whose shape is learned, and is integrated out. What is stated is then the error in the
    middle field.

    Args:
        variance: ``(N,)``, stated.
        error2: ``(N,)``, the product of what is left in the two halves.
        information: ``(2, N)``, the inverse of the variance of the noise of each half.
        share: how much each example tells of its own, where neighbours share their error.
        row: ``(N,)``, the row of each example.
        log_shape: the logarithm of the shape of the gamma law of every row.
    """
    # a product is as noisy as (1 / w1 + v) (1 / w2 + v) says
    t = information * variance.detach()
    counts, shape = (t / (1 + t)).prod(0) * share, log_shape.exp()
    n, log_v, square = (
        torch.zeros_like(shape).index_add(0, row, counts * x)
        for x in (torch.ones_like(variance), variance.log(), error2 / variance)
    )
    log_rate = _log_median(log_shape)
    rate = log_rate.exp()
    # a square without noise is positive, a product of two halves need not be
    left = torch.log((rate + square / 2).clamp(min=rate / 10))
    loss = log_v / 2 - shape * log_rate + (shape + n / 2) * left
    loss = loss + torch.lgamma(shape) - torch.lgamma(shape + n / 2)
    return (loss / (1 + n / 2)).mean()


@lru_cache(maxsize=1)
def _medians() -> tuple[Tensor, Tensor]:
    """The logarithms of some shapes, and of the medians of the gamma laws that have them and the rate one."""
    shape = torch.logspace(-1, 2, 61, dtype=torch.float64)
    low, high = torch.zeros_like(shape), 20 * shape + 5
    for _ in range(80):
        middle = (low + high) / 2
        below = torch.special.gammainc(shape, middle) < 0.5
        low, high = torch.where(below, middle, low), torch.where(below, high, middle)
    return shape.log(), low.log()


def _log_median(log_shape: Tensor) -> Tensor:
    x, y = (m.to(log_shape) for m in _medians())
    i = (torch.searchsorted(x, log_shape.detach().contiguous()) - 1).clamp(
        0, len(x) - 2
    )
    return torch.lerp(y[i], y[i + 1], (log_shape - x[i]) / (x[i + 1] - x[i]))


def ratios(
    variance: Tensor, error2: Tensor, information: Tensor, row: Tensor
) -> Tensor:
    """The squared error over the stated ``variance`` for every row that tells it. In the middle row it should be one. The
    arguments are those of :func:`surprise`."""
    t = information * variance
    weight = (t / (1 + t)).prod(0)
    n, square = (
        weight.new_zeros(int(row.max()) + 1).index_add(0, row, m)
        for m in (weight, weight * error2 / variance)
    )
    return (square / n)[n > 0.5]


def teach(
    net: nn.Module, classes: int, steps: int, loss: Callable[[Tensor], Tensor]
) -> Tensor:
    """Teaches ``net`` with a ``loss`` of fresh examples in every step. It gets the logarithm of the shape of the gamma law of
    each class. Leaves the mean weights of the later steps in the network, and returns the mean shapes."""
    logs = torch.zeros(classes, requires_grad=True)
    opt = torch.optim.AdamW(
        [
            {"params": net.parameters(), "top": 3e-3, "weight_decay": 1e-4},
            {"params": [logs], "top": 3e-2, "weight_decay": 0.0},
        ]
    )
    state = net.state_dict() | {"shape": logs.data}
    mean = {k: v.clone() for k, v in state.items()}
    for step in range(steps):
        rate = 0.02 + 0.49 * (1 + math.cos(math.pi * step / steps))
        for g in opt.param_groups:
            g["lr"] = g["top"] * min(1, step / 50) * rate
        opt.zero_grad()
        loss(logs).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        for k, x in state.items():
            mean[k].lerp_(x, max(0.01, 1 / (step + 1)))
    shape = torch.exp(mean.pop("shape"))
    net.load_state_dict(mean)
    return shape
