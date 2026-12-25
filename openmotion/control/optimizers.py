"""Small NumPy sampling optimizers for finite-horizon control sequences.

The module deliberately stops at open-loop sequence optimization.  A caller owns
the dynamics rollout, receding-horizon shift, state estimation, and safety layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np


Array = np.ndarray
RolloutCost = Callable[[Array], Array]
Selection = Literal["best_sample", "mean"]


@dataclass(frozen=True)
class OptimizationResult:
    """Result shared by CEM and MPPI.

    ``control_sequence`` follows the optimizer's documented selection policy.
    Both alternatives remain available so an experiment can pre-register its own
    policy instead of silently treating a distribution mean as a sampled optimum.
    """

    algorithm: str
    selection: Selection
    control_sequence: Array
    best_sample_sequence: Array
    best_sample_cost: float
    proposal_mean: Array
    proposal_std: Array
    proposal_mean_cost: float
    cost_history: Array
    proposal_cost_history: Array
    samples_evaluated: int

    @property
    def mean_sequence(self) -> Array:
        """Alias spelling out that the proposal mean is a control sequence."""

        return self.proposal_mean

    @property
    def proposal_variance(self) -> Array:
        return self.proposal_std**2


def _positive_int(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _finite_scalar(value: float, name: str, *, positive: bool = False) -> float:
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0.0:
        raise ValueError(f"{name} must be > 0")
    return value


def _sequence(value: Array, name: str) -> Array:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must have non-empty shape [horizon, action_dim]")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array.copy()


def _broadcast(value: float | Array, shape: tuple[int, int], name: str) -> Array:
    try:
        result = np.broadcast_to(np.asarray(value, dtype=np.float64), shape).copy()
    except ValueError as exc:
        raise ValueError(f"{name} is not broadcastable to {shape}") from exc
    if np.any(np.isnan(result)):
        raise ValueError(f"{name} must not contain NaN")
    return result


def _prepare_problem(
    initial_mean: Array,
    std: float | Array,
    lower_bound: float | Array,
    upper_bound: float | Array,
) -> tuple[Array, Array, Array, Array]:
    mean = _sequence(initial_mean, "initial_mean")
    shape = mean.shape
    scale = _broadcast(std, shape, "std")
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
        raise ValueError("std must be finite and strictly positive")
    lower = _broadcast(lower_bound, shape, "lower_bound")
    upper = _broadcast(upper_bound, shape, "upper_bound")
    if np.any(lower >= upper):
        raise ValueError("lower_bound must be strictly less than upper_bound")
    if np.any(mean < lower) or np.any(mean > upper):
        raise ValueError("initial_mean must satisfy the control bounds")
    return mean, scale, lower, upper


def _generator(seed: int | None, rng: np.random.Generator | None) -> np.random.Generator:
    if seed is not None and rng is not None:
        raise ValueError("pass either seed or rng, not both")
    if rng is not None:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be numpy.random.Generator")
        return rng
    return np.random.default_rng(seed)


def _costs(rollout_cost: RolloutCost, sequences: Array) -> Array:
    values = np.asarray(rollout_cost(sequences), dtype=np.float64)
    expected = (sequences.shape[0],)
    if values.shape != expected:
        raise ValueError(
            f"rollout_cost must return one scalar per candidate with shape {expected}; "
            f"got {values.shape}"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("rollout_cost returned NaN or infinite values")
    return values


def _selection(value: str) -> Selection:
    if value not in ("best_sample", "mean"):
        raise ValueError("selection must be 'best_sample' or 'mean'")
    return value  # type: ignore[return-value]


class CEMOptimizer:
    """Cross-entropy optimization using unweighted elite moments.

    The Gaussian mean and standard deviation are updated from the best fixed
    fraction of the sampled population.  Bounds are enforced by projection.
    By default the returned control is the lowest-cost complete evaluated
    sequence; the final elite mean is also returned separately.
    """

    def __init__(
        self,
        *,
        population_size: int = 512,
        iterations: int = 8,
        elite_fraction: float = 0.1,
        update_rate: float = 1.0,
        min_std: float = 1e-3,
        lower_bound: float | Array = -np.inf,
        upper_bound: float | Array = np.inf,
        selection: Selection = "best_sample",
    ) -> None:
        self.population_size = _positive_int(population_size, "population_size", 2)
        self.iterations = _positive_int(iterations, "iterations")
        self.elite_fraction = _finite_scalar(elite_fraction, "elite_fraction", positive=True)
        if self.elite_fraction > 1.0:
            raise ValueError("elite_fraction must be <= 1")
        self.update_rate = _finite_scalar(update_rate, "update_rate", positive=True)
        if self.update_rate > 1.0:
            raise ValueError("update_rate must be <= 1")
        self.min_std = _finite_scalar(min_std, "min_std", positive=True)
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.selection = _selection(selection)

    def optimize(
        self,
        rollout_cost: RolloutCost,
        initial_mean: Array,
        std: float | Array,
        *,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> OptimizationResult:
        mean, scale, lower, upper = _prepare_problem(
            initial_mean, std, self.lower_bound, self.upper_bound
        )
        generator = _generator(seed, rng)
        elite_count = max(1, int(np.ceil(self.population_size * self.elite_fraction)))

        initial_cost = float(_costs(rollout_cost, mean[None, ...])[0])
        best_sequence = mean.copy()
        best_cost = initial_cost
        incumbent_history = [best_cost]
        proposal_history = [initial_cost]
        evaluations = 1

        for _ in range(self.iterations):
            candidates = mean + generator.normal(size=(self.population_size, *mean.shape)) * scale
            candidates = np.clip(candidates, lower, upper)
            # Retain the incumbent proposal in the population.  This makes a
            # worsening iteration observable without discarding a known control.
            candidates[0] = mean
            costs = _costs(rollout_cost, candidates)
            evaluations += self.population_size

            sample_index = int(np.argmin(costs))
            if float(costs[sample_index]) < best_cost:
                best_cost = float(costs[sample_index])
                best_sequence = candidates[sample_index].copy()

            elite_indices = np.argpartition(costs, elite_count - 1)[:elite_count]
            elite = candidates[elite_indices]
            elite_mean = np.mean(elite, axis=0)
            elite_std = np.std(elite, axis=0, ddof=0)
            rate = self.update_rate
            mean = np.clip((1.0 - rate) * mean + rate * elite_mean, lower, upper)
            scale = np.maximum((1.0 - rate) * scale + rate * elite_std, self.min_std)

            mean_cost = float(_costs(rollout_cost, mean[None, ...])[0])
            evaluations += 1
            proposal_history.append(mean_cost)
            incumbent_history.append(best_cost)

        selected = best_sequence if self.selection == "best_sample" else mean
        return OptimizationResult(
            algorithm="cem",
            selection=self.selection,
            control_sequence=selected.copy(),
            best_sample_sequence=best_sequence.copy(),
            best_sample_cost=best_cost,
            proposal_mean=mean.copy(),
            proposal_std=scale.copy(),
            proposal_mean_cost=proposal_history[-1],
            cost_history=np.asarray(incumbent_history),
            proposal_cost_history=np.asarray(proposal_history),
            samples_evaluated=evaluations,
        )


class MPPIOptimizer:
    """Finite-horizon information-theoretic MPPI sequence update.

    Samples are drawn around a nominal sequence, scored with exponentially
    transformed costs, and the nominal control is updated by the weighted
    perturbations.  With ``importance_sampling=True`` the score includes the
    likelihood-ratio correction ``lambda * u.T @ Sigma^-1 @ epsilon`` for the
    zero-control base distribution.  The sampling covariance remains fixed, as
    in the standard MPPI update.

    Projection supplies practical box constraints.  Projection makes the
    Gaussian importance-sampling identity approximate at active bounds; this
    class therefore does not claim the unconstrained convergence result there.
    """

    def __init__(
        self,
        *,
        population_size: int = 1024,
        iterations: int = 5,
        temperature: float = 1.0,
        update_rate: float = 1.0,
        lower_bound: float | Array = -np.inf,
        upper_bound: float | Array = np.inf,
        importance_sampling: bool = True,
        selection: Selection = "mean",
    ) -> None:
        self.population_size = _positive_int(population_size, "population_size", 2)
        self.iterations = _positive_int(iterations, "iterations")
        self.temperature = _finite_scalar(temperature, "temperature", positive=True)
        self.update_rate = _finite_scalar(update_rate, "update_rate", positive=True)
        if self.update_rate > 1.0:
            raise ValueError("update_rate must be <= 1")
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        if not isinstance(importance_sampling, (bool, np.bool_)):
            raise TypeError("importance_sampling must be bool")
        self.importance_sampling = bool(importance_sampling)
        self.selection = _selection(selection)

    def optimize(
        self,
        rollout_cost: RolloutCost,
        initial_mean: Array,
        std: float | Array,
        *,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> OptimizationResult:
        mean, scale, lower, upper = _prepare_problem(
            initial_mean, std, self.lower_bound, self.upper_bound
        )
        generator = _generator(seed, rng)
        variance = scale**2

        initial_cost = float(_costs(rollout_cost, mean[None, ...])[0])
        best_sequence = mean.copy()
        best_cost = initial_cost
        incumbent_history = [best_cost]
        proposal_history = [initial_cost]
        evaluations = 1

        for _ in range(self.iterations):
            sampled_noise = generator.normal(size=(self.population_size, *mean.shape)) * scale
            sampled_noise[0] = 0.0
            candidates = np.clip(mean + sampled_noise, lower, upper)
            effective_noise = candidates - mean
            costs = _costs(rollout_cost, candidates)
            evaluations += self.population_size

            sample_index = int(np.argmin(costs))
            if float(costs[sample_index]) < best_cost:
                best_cost = float(costs[sample_index])
                best_sequence = candidates[sample_index].copy()

            scores = costs.copy()
            if self.importance_sampling:
                correction = self.temperature * np.sum(
                    mean[None, ...] * effective_noise / variance[None, ...], axis=(1, 2)
                )
                scores += correction

            baseline = float(np.min(scores))
            unnormalized = np.exp(-(scores - baseline) / self.temperature)
            normalizer = float(np.sum(unnormalized))
            if not np.isfinite(normalizer) or normalizer <= 0.0:
                raise FloatingPointError("MPPI importance weights could not be normalized")
            weights = unnormalized / normalizer
            update = np.tensordot(weights, effective_noise, axes=(0, 0))
            mean = np.clip(mean + self.update_rate * update, lower, upper)

            mean_cost = float(_costs(rollout_cost, mean[None, ...])[0])
            evaluations += 1
            proposal_history.append(mean_cost)
            incumbent_history.append(best_cost)

        selected = best_sequence if self.selection == "best_sample" else mean
        algorithm = "mppi" if self.importance_sampling else "mppi_style_shooting"
        return OptimizationResult(
            algorithm=algorithm,
            selection=self.selection,
            control_sequence=selected.copy(),
            best_sample_sequence=best_sequence.copy(),
            best_sample_cost=best_cost,
            proposal_mean=mean.copy(),
            proposal_std=scale.copy(),
            proposal_mean_cost=proposal_history[-1],
            cost_history=np.asarray(incumbent_history),
            proposal_cost_history=np.asarray(proposal_history),
            samples_evaluated=evaluations,
        )


__all__ = ["CEMOptimizer", "MPPIOptimizer", "OptimizationResult", "RolloutCost"]
