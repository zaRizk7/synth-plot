"""Differentiable chart losses on Array API inputs."""

from .utils import masks
from .utils.statistics import reduce_loss_terms
from .utils.types import Array, ArrayNamespace, LossReduction, aligned_arrays


def soft_dice_loss(
    y_true: object,
    y_pred: object,
    *,
    valid: object | None = None,
    instance_valid: object | None = None,
    axis: tuple[int, ...] = (-2, -1),
    reduction: LossReduction = "batchmean",
) -> Array:
    """Measure one minus soft Dice on aligned probabilities.

    Args:
        y_true: Boolean targets or values in [0, 1].
        y_pred: Floating probabilities in [0, 1], on the same device and grid.
        valid: Boolean cell support that broadcasts to the input shape.
        instance_valid: Compact Boolean term eligibility after spatial
            reduction. When given, skip the spatial support scan.
        axis: Axes of each mask to reduce. With two or more remaining axes,
            the first is the chart axis. Use a singleton instance axis for
            a batch of single masks.
        reduction: Divide by charts, divide by eligible terms, or keep the
            term grid with zero in excluded slots.

    Returns:
        Losses on the input device and graph. A valid zero-mass pair has zero
        loss. Reduced empty support gives a graph-connected zero.

    Raises:
        TypeError: The inputs or validity masks have unsupported types.
        ValueError: The shapes, axes, or reduction are invalid.
    """
    xp, truth, prediction = aligned_arrays(y_true, y_pred, same_shape=True)
    if not xp.isdtype(prediction.dtype, "real floating") or not xp.isdtype(
        truth.dtype, ("bool", "integral", "real floating")
    ):
        raise TypeError("Dice requires real targets and floating probabilities")
    rank = len(truth.shape)
    if not axis or any(index < -rank or index >= rank for index in axis):
        raise ValueError("axis must contain valid spatial axes")
    axes = tuple(index % rank for index in axis)
    if len(set(axes)) != len(axes):
        raise ValueError("axis must contain distinct spatial axes")
    shape = tuple(size for i, size in enumerate(truth.shape) if i not in axes)
    eligible, support = _validity(
        xp, prediction, shape, axes, valid=valid, instance_valid=instance_valid
    )
    dtype = xp.float64 if prediction.dtype == xp.float64 else xp.float32
    truth = xp.astype(truth, dtype)
    prediction = xp.astype(prediction, dtype)
    if support is not None:
        truth = xp.where(support, truth, 0)
        prediction = xp.where(support, prediction, 0)
    intersection = xp.sum(truth * prediction, axis=axes)
    mass = xp.sum(truth, axis=axes) + xp.sum(prediction, axis=axes)
    remaining = xp.where(mass > 0, mass, 1)
    terms = xp.where(mass > 0, (mass - intersection * 2) / remaining, 0)
    charts = shape[0] if len(shape) >= 2 else 1
    return reduce_loss_terms(
        xp, terms, eligible, chart_count=charts, reduction=reduction
    )


def _validity(
    xp: ArrayNamespace,
    prediction: Array,
    shape: tuple[int, ...],
    axes: tuple[int, ...],
    *,
    valid: object | None,
    instance_valid: object | None,
) -> tuple[Array, Array | None]:
    """Find term eligibility and cell support, retaining shared grids.

    Returns:
        One flag per term, and a support mask that broadcasts to the input, or
        None when every cell counts.

    Raises:
        ValueError: The cell support does not broadcast to the input shape.
    """
    rank = len(prediction.shape)
    support = None if valid is None else masks.boolean_support(prediction, valid)
    if support is not None:
        padded = (1,) * (rank - len(support.shape)) + support.shape
        if len(padded) != rank or any(
            size not in (1, extent)
            for size, extent in zip(padded, prediction.shape, strict=True)
        ):
            raise ValueError("Validity must broadcast to the prediction shape")
        support = xp.reshape(support, padded)
    if instance_valid is not None:
        flags = masks.boolean_support(prediction, instance_valid)
        eligible = xp.broadcast_to(flags, shape)
        sizes = tuple(
            1 if i in axes else size for i, size in enumerate(prediction.shape)
        )
        slots = xp.reshape(eligible, sizes)
        return eligible, slots if support is None else slots & support
    if support is None:
        nonempty = all(prediction.shape[index] for index in axes)
        eligible = xp.full(shape, nonempty, dtype=xp.bool, device=prediction.device)
        return eligible, None
    return masks.instance_support(xp, support, shape, axes), support
