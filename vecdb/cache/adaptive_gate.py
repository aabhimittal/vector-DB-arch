"""Self-tuning cache-hit gate.

A fixed ``hit_threshold`` is a guess: set it too low and the cache returns wrong
context (a false hit); too high and it misses reusable answers.  The right value
depends on the embedder, the domain and the query distribution, and it drifts.

:class:`AdaptiveGate` learns it online.  Each time a hit is *verified* (the caller
reports whether the reused answer was actually correct -- e.g. by occasionally
recomputing, or from a thumbs-up/down signal), the gate nudges the threshold to
hold a target precision: false hits push it up, a stream of correct hits slowly
relaxes it back down to recover hit-rate.  It is a tiny controller (an
exponential-decay estimate of hit precision plus a proportional update), so it is
cheap, deterministic and easy to reason about.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AdaptiveGate:
    threshold: float = 0.9
    target_precision: float = 0.95
    min_threshold: float = 0.5
    max_threshold: float = 0.999
    step: float = 0.02          # max per-update change in threshold
    ema: float = 0.9            # smoothing for the precision estimate
    warmup: int = 20            # verifications before adapting

    def __post_init__(self) -> None:
        self._precision = self.target_precision
        self._verified = 0

    @property
    def precision(self) -> float:
        """Current smoothed estimate of hit precision."""
        return self._precision

    def should_hit(self, score: float) -> bool:
        """Whether a candidate at similarity ``score`` counts as a hit *now*."""
        return score >= self.threshold

    def record(self, correct: bool) -> None:
        """Report whether the last verified hit was actually correct, and adapt.

        The threshold moves proportionally to how far measured precision sits from
        the target: below target (too many false hits) tightens it; comfortably
        above target loosens it to win back hit-rate.
        """
        self._verified += 1
        self._precision = self.ema * self._precision + (1 - self.ema) * (1.0 if correct else 0.0)
        if self._verified < self.warmup:
            return
        error = self.target_precision - self._precision
        # error > 0  -> precision too low  -> raise threshold (be stricter)
        # error < 0  -> precision too high -> lower threshold (be looser)
        delta = max(-self.step, min(self.step, error))
        self.threshold = float(
            min(self.max_threshold, max(self.min_threshold, self.threshold + delta))
        )
