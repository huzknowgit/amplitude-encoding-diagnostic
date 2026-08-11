"""Finite-shot and depolarizing variants of the two encodings -- A2 Phase 4.

Every result in this study and its companion uses *exact* expectation values,
which is standard in simulated QML and also a standing objection to it: a real
device estimates each expectation from a finite number of measurement shots, and
the estimator's variance could plausibly wash out a diagnostic calibrated on
noiseless numbers. These subclasses let the headline conditions be re-run under
a realistic measurement model, with the verified circuit simulation itself left
untouched -- only :meth:`_apply_measurement_model` is overridden.

Two effects are modelled, in the order a device applies them.

**Global depolarizing noise.** With probability ``depolarizing`` the register is
replaced by the maximally mixed state, so the outcome distribution becomes
``(1 - lam) * p + lam / 2**n``. This is the standard single-parameter stand-in
for accumulated gate error, and for a global-depolarizing channel it is exact
rather than an approximation.

**Finite shots.** The outcome distribution is sampled ``shots`` times and the
empirical frequencies replace ``p``. This is the actual estimator a device uses.

*Gradient convention, disclosed.* Sampling is not differentiable, so the forward
pass uses the sampled frequencies while gradients flow through the exact
probabilities (a straight-through estimator: ``p + (p_hat - p).detach()``). The
consequence is that training sees noisy *values* but noise-free *gradients*,
which is optimistic relative to hardware, where the parameter-shift rule
estimates each gradient component from its own finite-shot runs. The claim these
models support is therefore the narrower one -- that the encoding ceiling and the
diagnostic survive a noisy readout -- not a full hardware emulation. Evaluation
is unaffected by the convention, since no gradients are taken at test time.
"""

from __future__ import annotations

import torch

from .models import AmplitudeQNN
from .models_angle import AngleQNN


class NoisyMeasurementMixin:
    """Adds depolarizing noise and finite-shot sampling to the Z readout."""

    def __init__(
        self, *args, shots: int | None = None, depolarizing: float = 0.0, **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        if shots is not None and shots < 1:
            raise ValueError("shots must be a positive integer or None")
        if not 0.0 <= depolarizing <= 1.0:
            raise ValueError("depolarizing must lie in [0, 1]")
        self.shots = shots
        self.depolarizing = float(depolarizing)

    def _apply_measurement_model(self, probabilities: torch.Tensor) -> torch.Tensor:
        dim = probabilities.shape[-1]

        if self.depolarizing > 0.0:
            probabilities = (
                1.0 - self.depolarizing
            ) * probabilities + self.depolarizing / dim

        if self.shots is None:
            return probabilities

        # Renormalize defensively: float32 circuit simulation leaves the row
        # sums within ~1e-6 of one, which torch.multinomial does tolerate, but
        # the estimator should divide by the exact shot count.
        exact = probabilities / probabilities.sum(dim=-1, keepdim=True)
        with torch.no_grad():
            counts = torch.multinomial(exact, self.shots, replacement=True)
            sampled = torch.zeros_like(exact)
            sampled.scatter_add_(1, counts, torch.ones_like(counts, dtype=exact.dtype))
            sampled /= self.shots
        # Straight-through: noisy forward values, exact gradients (see module docstring).
        return exact + (sampled - exact).detach()


class NoisyAmplitudeQNN(NoisyMeasurementMixin, AmplitudeQNN):
    """:class:`AmplitudeQNN` with a finite-shot, depolarizing readout."""


class NoisyAngleQNN(NoisyMeasurementMixin, AngleQNN):
    """:class:`AngleQNN` with a finite-shot, depolarizing readout."""
