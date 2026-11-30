"""Evaluate leaf expressions in normalized curve coordinates."""

from collections.abc import Callable

import numpy as np

from ..sample.types import Points

type Evaluator = Callable[[Points, tuple[float, ...], list[Points] | None], Points]
type Derivative = Callable[[Points, tuple[float, ...]], Points]


def _linear(
    x: Points, parameters: tuple[float, ...], _branches: list[Points] | None
) -> Points:
    """Evaluate the linear family at the requested x positions.

    Args:
        x: Normalized x positions for this evaluation.
        parameters: Values in the family's declared parameter order.
        _branches: Unused branch output for continuous evaluation.

    Returns:
        The linear response on the input grid.
    """
    (slope,) = parameters
    return slope * (2 * x - 1)


def _quadratic(
    x: Points, parameters: tuple[float, ...], _branches: list[Points] | None
) -> Points:
    """Evaluate the quadratic family at the requested x positions.

    Args:
        x: Normalized x positions for this evaluation.
        parameters: Values in the family's declared parameter order.
        _branches: Unused branch output for continuous evaluation.

    Returns:
        The quadratic response on the input grid.
    """
    amplitude, center = parameters
    return amplitude * (2 * x - 2 * center) ** 2 - 0.4


def _exponential(
    x: Points, parameters: tuple[float, ...], _branches: list[Points] | None
) -> Points:
    """Evaluate the exponential family at the requested x positions.

    Args:
        x: Normalized x positions for this evaluation.
        parameters: Values in the family's declared parameter order.
        _branches: Unused branch output for continuous evaluation.

    Returns:
        The exponential response on the input grid.
    """
    (rate,) = parameters
    return np.asarray(np.expm1(rate * (x - 0.5)) / np.expm1(rate / 2), dtype=np.float64)


def _sigmoid(
    x: Points, parameters: tuple[float, ...], _branches: list[Points] | None
) -> Points:
    """Evaluate the sigmoid family at the requested x positions.

    Args:
        x: Normalized x positions for this evaluation.
        parameters: Values in the family's declared parameter order.
        _branches: Unused branch output for continuous evaluation.

    Returns:
        The sigmoid response on the input grid.
    """
    slope, center = parameters
    return np.tanh(6 * slope * (x - center))


def _spectral(
    x: Points, parameters: tuple[float, ...], _branches: list[Points] | None
) -> Points:
    """Evaluate the spectral family at the requested x positions.

    Args:
        x: Normalized x positions for this evaluation.
        parameters: Values in the family's declared parameter order.
        _branches: Unused branch output for continuous evaluation.

    Returns:
        The spectral response on the input grid.
    """
    frequency, phase = parameters
    return np.sin(2 * np.pi * frequency * x + phase) + 0.25 * np.cos(5 * np.pi * x)


def _step(
    x: Points, parameters: tuple[float, ...], branches: list[Points] | None
) -> Points:
    """Evaluate the step family at the requested x positions.

    Args:
        x: Normalized x positions for this evaluation.
        parameters: Values in the family's declared parameter order.
        branches: Optional list to receive the branch labels.

    Returns:
        The step response on the input grid.
    """
    (threshold,) = parameters
    side = (x >= threshold).astype(float)
    if branches is not None:
        branches.append(side)
    return 1.4 * side - 0.7 + 0.2 * x


def _peak(
    x: Points, parameters: tuple[float, ...], _branches: list[Points] | None
) -> Points:
    """Evaluate the peak family at the requested x positions.

    Args:
        x: Normalized x positions for this evaluation.
        parameters: Values in the family's declared parameter order.
        _branches: Unused branch output for continuous evaluation.

    Returns:
        The peak response on the input grid.
    """
    width, center = parameters
    return 1.4 * np.exp(-0.5 * ((x - center) / (0.025 * width)) ** 2) - 0.4


def _stochastic(
    x: Points, parameters: tuple[float, ...], _branches: list[Points] | None
) -> Points:
    """Evaluate the stochastic family at the requested x positions.

    Args:
        x: Normalized x positions for this evaluation.
        parameters: Values in the family's declared parameter order.
        _branches: Unused branch output for continuous evaluation.

    Returns:
        The stochastic response on the input grid.
    """
    phases = np.asarray(parameters)
    frequencies = np.arange(1, len(phases) + 1)
    return np.asarray(
        np.sum(
            np.sin(2 * np.pi * x[..., None] * frequencies + phases) / frequencies,
            axis=-1,
        )
        / 1.8,
        dtype=np.float64,
    )


def _damped(
    x: Points, parameters: tuple[float, ...], _branches: list[Points] | None
) -> Points:
    """Evaluate the damped family at the requested x positions.

    Args:
        x: Normalized x positions for this evaluation.
        parameters: Values in the family's declared parameter order.
        _branches: Unused branch output for continuous evaluation.

    Returns:
        The damped response on the input grid.
    """
    frequency, decay = parameters
    return np.exp(-decay * x) * np.sin(2 * np.pi * frequency * x)


def _sawtooth(
    x: Points, parameters: tuple[float, ...], branches: list[Points] | None
) -> Points:
    """Evaluate the sawtooth family at the requested x positions.

    Args:
        x: Normalized x positions for this evaluation.
        parameters: Values in the family's declared parameter order.
        branches: Optional list to receive the branch labels.

    Returns:
        The sawtooth response on the input grid.
    """
    (frequency,) = parameters
    cycles = frequency * x
    phase = np.floor(cycles)
    if branches is not None:
        branches.append(phase)
    return 2 * (cycles - phase) - 1


def _reciprocal(
    x: Points, parameters: tuple[float, ...], _branches: list[Points] | None
) -> Points:
    """Evaluate the reciprocal family at the requested x positions.

    Args:
        x: Normalized x positions for this evaluation.
        parameters: Values in the family's declared parameter order.
        _branches: Unused branch output for continuous evaluation.

    Returns:
        The reciprocal response on the input grid.
    """
    (pole,) = parameters
    return 0.2 / (x - pole)


def _growth(
    x: Points, parameters: tuple[float, ...], _branches: list[Points] | None
) -> Points:
    """Evaluate the growth family at the requested x positions.

    Args:
        x: Normalized x positions for this evaluation.
        parameters: Values in the family's declared parameter order.
        _branches: Unused branch output for continuous evaluation.

    Returns:
        The growth response on the input grid.
    """
    rate, midpoint = parameters
    return 1 / (1 + np.exp(-5 * rate * (x - midpoint)))


def _chaotic(
    x: Points, parameters: tuple[float, ...], _branches: list[Points] | None
) -> Points:
    """Evaluate the chaotic family at the requested x positions.

    Args:
        x: Normalized x positions for this evaluation.
        parameters: Values in the family's declared parameter order.
        _branches: Unused branch output for continuous evaluation.

    Returns:
        The chaotic response on the input grid.
    """
    rate, initial_state = parameters
    states = [initial_state]
    for _ in range(63):
        states.append(rate * states[-1] * (1 - states[-1]))
    return 2 * np.interp(x, np.linspace(0, 1, len(states)), states) - 1


def _linear_derivative(x: Points, parameters: tuple[float, ...]) -> Points:
    """Evaluate the linear derivative on the input grid.

    Args:
        x: Normalized x positions for this evaluation.
        parameters: Values in the family's declared parameter order.

    Returns:
        An array containing the slope at every x position.
    """
    (slope,) = parameters
    return np.full_like(x, 2 * slope)


def _quadratic_derivative(x: Points, parameters: tuple[float, ...]) -> Points:
    """Evaluate the quadratic derivative on the input grid.

    Args:
        x: Normalized x positions for this evaluation.
        parameters: Values in the family's declared parameter order.

    Returns:
        The slope at each x position.
    """
    amplitude, center = parameters
    return 8 * amplitude * (x - center)


EVALUATORS: dict[str, Evaluator] = {
    "linear": _linear,
    "quadratic": _quadratic,
    "exponential": _exponential,
    "sigmoid": _sigmoid,
    "spectral": _spectral,
    "step": _step,
    "peak": _peak,
    "stochastic": _stochastic,
    "damped": _damped,
    "sawtooth": _sawtooth,
    "reciprocal": _reciprocal,
    "growth": _growth,
    "chaotic": _chaotic,
}
DERIVATIVES: dict[str, Derivative] = {
    "linear": _linear_derivative,
    "quadratic": _quadratic_derivative,
}
