"""How an error is taught: the likelihood of squared errors that only products of two halves show.

What a sky leaves in an exposure that it was not given is its own error and the noise of the exposure. Two halves of such
exposures share no noise, so the expectation of the product of what it leaves in both is the squared error of the sky.
``sure.py`` teaches the error of single cells with it, and ``sums.py`` that of the mean light of a block.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn


def surprise(
    variance: Tensor,
    error2: Tensor,
    information: Tensor,
    share: Tensor | float,
    row: Tensor,
    shape: Tensor,
) -> Tensor:
    """Minus the logarithm of the likelihood, for the mean row of examples.

    Some fields are far harder than the others, and nothing that a network is told gives them away. If all examples counted
    alike, these few would set the error that is stated everywhere. So the error of every row (one filter and class of
    brightness in one draw) is the stated one times a factor of its own. The inverse of its square has a gamma law with the
    mean one, whose ``shape`` is learned, and is integrated out. What is stated is then the error in a usual field.

    Args:
        variance: ``(N,)``, stated.
        error2: ``(N,)``, the product of what is left in the two halves.
        information: ``(2, N)``, the inverse of the variance of the noise of each half.
        share: how much each example tells of its own, where neighbours share their error.
        row: ``(N,)``, the row of each example.
        shape: that of the gamma law of every row.
    """
    # a product is as noisy as (1 / w1 + v) (1 / w2 + v) says
    t = information * variance.detach()
    counts = (t / (1 + t)).prod(0) * share
    n, log_v, square = (
        torch.zeros_like(shape).index_add(0, row, counts * x)
        for x in (torch.ones_like(variance), variance.log(), error2 / variance)
    )
    # a square without noise is positive, a product of two halves need not be
    left = torch.log((shape + square / 2).clamp(min=shape / 10))
    loss = log_v / 2 - shape * torch.log(shape) + (shape + n / 2) * left
    loss = loss + torch.lgamma(shape) - torch.lgamma(shape + n / 2)
    return (loss / (1 + n / 2)).mean()


def factor(variance: Tensor, error2: Tensor, information: Tensor, row: Tensor) -> float:
    """The number that has to multiply a stated ``variance`` so that this likelihood would not change it any more. One is
    right, for the middle of the rows. The arguments are those of :func:`surprise`."""
    count, more = int(row.max()) + 1, 0.0
    shapes = torch.logspace(-0.6, 1.6, 23, dtype=torch.float64)
    steps = torch.linspace(-1.2, 1.2, 49, dtype=torch.float64)

    def loss(n: Tensor, square: Tensor, step: Tensor, shape: Tensor) -> Tensor:
        """For all steps of the logarithm of the variance, or all shapes."""
        change, s = torch.broadcast_tensors(step[:, None], shape[:, None])
        square = square * torch.exp(-change)
        out = n * change / 2 - s * torch.log(s) + torch.lgamma(s)
        out = out + (s + n / 2) * torch.log((s + square / 2).clamp(min=s / 10))
        return ((out - torch.lgamma(s + n / 2)) / (1 + n / 2)).mean(1)

    for _ in range(60):
        v = variance.double() * math.exp(more)
        t = information * v
        weight = (t / (1 + t)).prod(0)
        n, square = (
            v.new_zeros(count).index_add(0, row, weight * x)
            for x in (torch.ones_like(v), error2 / v)
        )
        shape = shapes[loss(n, square, steps.new_zeros(1), shapes).argmin()][None]
        step = float(steps[loss(n, square, steps, shape).argmin()])
        more += 0.6 * step
        if abs(step) < 0.03:
            break
    return math.exp(more)


def teach(
    net: nn.Module, classes: int, steps: int, loss: Callable[[Tensor], Tensor]
) -> Tensor:
    """Teaches ``net`` with a ``loss`` of fresh examples in every step, which gets the shape of the gamma law of each class.
    Leaves the mean weights of the later steps in the network, and returns the mean shapes."""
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
        loss(torch.exp(logs)).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        for k, x in state.items():
            mean[k].lerp_(x, max(0.01, 1 / (step + 1)))
    shape = torch.exp(mean.pop("shape"))
    net.load_state_dict(mean)
    return shape
