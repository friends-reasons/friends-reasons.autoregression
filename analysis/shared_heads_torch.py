"""Joint refinement of the shared encoder and the subject heads, in PyTorch.

The closed-form encoder of `analysis/shared_heads.py` is fitted before the
heads. Here both are optimised together, starting from that solution. The loss
of a subject is a quadratic in its sufficient statistics,

    ‖Y − XWH‖² = tr(YᵀY) − 2·tr(Hᵀ Wᵀ XᵀY) + tr(Hᵀ Wᵀ XᵀX W H),

so the full-batch loss and its gradient need no time series. L-BFGS minimises
the summed training loss with the ridge penalties of the heads, and stops on
the summed validation loss.

The encoder is written `W = A·L⁻ᵀ`, with `L` the Cholesky factor of
`AᵀG A / n` on the pooled training data. The encoded signal therefore keeps
unit variance and no correlation, as in the closed form. Without this the
penalty of the heads could be escaped by scaling `W` up and the heads down.

Only the refined encoder is returned. Heads are then refitted in closed form by
the same code as for the first encoder, which also re-selects their penalties.
"""

import numpy as np
import torch

from analysis.ridge import FullRidge
from analysis.scores import FullScorer, choose_alphas
from analysis.shared_heads import project


def initial_heads(encoder, trains, validations, alphas):
    """Closed-form heads (H, k, P) and their penalties (H, P), per subject."""
    heads, penalties = [], []
    for train, validation in zip(trains, validations):
        model = FullRidge(project(train, encoder))
        scorer = FullScorer(model, project(validation, encoder)) if validation is not None else None
        chosen = choose_alphas(model.rotated_coefficients, scorer, alphas, train.target_sq.shape)
        heads.append(model.coefficients(chosen))
        penalties.append(chosen)
    return heads, penalties


class _Subject:
    """One subject's statistics as tensors."""

    def __init__(self, statistics, device, dtype):
        self.gram = torch.as_tensor(statistics.gram, dtype=dtype, device=device)
        self.cross = torch.as_tensor(statistics.cross, dtype=dtype, device=device)
        self.target_sq = float(statistics.target_sq.sum())
        self.n_samples = statistics.n_samples

    def squared_error(self, encoder, head):
        linear = (head * torch.einsum("fk,hfp->hkp", encoder, self.cross)).sum()
        quadratic = (head * ((encoder.T @ self.gram @ encoder) @ head)).sum()
        return self.target_sq - 2.0 * linear + quadratic


def _whitened(free, pooled_gram, n_samples):
    """`A·L⁻ᵀ`, with `L·Lᵀ = AᵀGA / n`."""
    factor = torch.linalg.cholesky(free.T @ pooled_gram @ free / n_samples)
    return torch.linalg.solve_triangular(factor, free.T, upper=False).T


def refine_encoder(encoder, trains, validations, alphas, max_steps=20, iterations_per_step=10,
                   patience=3, device=None, dtype=torch.float32):
    """Refine `encoder` (F, k) jointly with the heads of every subject.

    `trains` and `validations` are lists of statistics, one per subject (a
    validation may be None). Each step is `iterations_per_step` L-BFGS
    iterations followed by one validation loss. The encoder with the lowest
    validation loss is returned, with the validation losses, starting point
    included. Refinement stops after `patience` steps without improvement.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    heads, penalties = initial_heads(encoder, trains, validations, alphas)
    fit = [_Subject(train, device, dtype) for train in trains]
    held_out = [_Subject(validation, device, dtype) if validation is not None else None
                for validation in validations]
    n_total = sum(subject.n_samples for subject in fit)
    pooled_gram = sum(subject.gram for subject in fit)
    scale = sum(subject.target_sq for subject in fit)
    weights = [torch.as_tensor(penalty[:, None, :] * subject.n_samples, dtype=dtype, device=device)
               for penalty, subject in zip(penalties, fit)]
    free = torch.tensor(encoder, dtype=dtype, device=device, requires_grad=True)
    heads = [torch.tensor(head, dtype=dtype, device=device, requires_grad=True) for head in heads]

    parameters = [free, *heads]

    def training_loss():
        shared = _whitened(free, pooled_gram, n_total)
        loss = sum(subject.squared_error(shared, head) + (weight * head ** 2).sum()
                   for subject, head, weight in zip(fit, heads, weights))
        return loss / scale

    def validation_loss():
        with torch.no_grad():
            shared = _whitened(free, pooled_gram, n_total)
            terms = [subject.squared_error(shared, head)
                     for subject, head in zip(held_out, heads) if subject is not None]
            return float(sum(terms)) if terms else float(training_loss())

    def closure():
        optimizer.zero_grad()
        loss = training_loss()
        loss.backward()
        # L-BFGS flattens gradients with `view`, which needs them contiguous.
        for parameter in parameters:
            parameter.grad = parameter.grad.contiguous()
        return loss

    history = [validation_loss()]
    best, best_free, stale = history[0], free.detach().clone(), 0
    for _ in range(max_steps):
        optimizer = torch.optim.LBFGS(parameters, max_iter=iterations_per_step,
                                      line_search_fn="strong_wolfe")
        optimizer.step(closure)
        history.append(validation_loss())
        if np.isfinite(history[-1]) and history[-1] < best:
            best, best_free, stale = history[-1], free.detach().clone(), 0
        else:
            stale += 1
            if stale >= patience:
                break
    with torch.no_grad():
        refined = _whitened(best_free, pooled_gram, n_total)
    return refined.double().cpu().numpy(), history
