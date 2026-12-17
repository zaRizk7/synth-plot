"""Evaluate loader predictions against the corresponding original charts."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import cmp_to_key, partial
from math import hypot, isclose
from typing import TYPE_CHECKING, Protocol

import numpy as np
from array_api_compat import is_numpy_array, is_torch_array
from msgspec import Struct, field
from msgspec.structs import replace

from ..loading.definition import (
    FLOAT_INK_FIELDS,
    MASK_INSTANCE_FIELDS,
    SERIES_MAPS,
    BoxOptions,
    CoordinateOptions,
    Loading,
    MapOptions,
    PlotBoxOptions,
    option_of,
)
from ..loading.frames import (
    FrameContext,
    boxes_to_source,
    points_from_source,
    points_to_source,
)
from ..loading.prepare import has_paths, source_dense_fields
from ..loading.records import (
    KEYPOINT_KINDS,
    FieldMap,
    Item,
    SourceRef,
    box_record,
    keypoint_record,
)
from ..sample.localization import Anatomy
from ..sample.records import Sample
from ..sample.types import JSON
from ..sample.types import Array as HostArray
from ..utils.assignment.types import Match
from ..utils.boxes import convert_boxes
from ..utils.statistics import Contribution, ReducedMetric
from ..utils.types import (
    Array,
    BatchReduction,
    LabelAverage,
    MetricScalar,
    aligned_arrays,
    array_of,
    floating_dtype,
)
from . import boxes, curves, dense, keypoints, types
from .curves import Curve, Nearest
from .inputs import (
    BoxPrediction,
    ChartPrediction,
    CurvePrediction,
    DensePrediction,
    KeypointPrediction,
    SourceChartPrediction,
    check_dense,
    dense_to_source,
    map_predictions,
    to_source,
)
from .matching import Counts, Ranked
from .reference import REFERENCE_VERSION, ReferenceCurves, reference_curves
from .reporting import (
    ChartRow,
    EvaluationReport,
    InstanceLossBatch,
    InstanceRow,
    MeasuredChart,
    Measurement,
    Part,
    ReferenceRow,
    build_report,
    measured,
    measured_terms,
    report_scalar,
)
from .settings import MetricsSettings, metrics_settings

if TYPE_CHECKING:
    from ..torch.batch import Batch, Chart

_THIN = "centerline"
_LABEL_GRIDS = frozenset(("semantic", "instance", "panoptic", "field_instance"))
_OVERLAP_SCORES = {"iou": dense.mask_iou_score, "dice": dense.mask_dice_score}
_THIN_SCORES = {
    "tolerance_precision": dense.tolerance_precision_score,
    "tolerance_recall": dense.tolerance_recall_score,
    "tolerance_f1": dense.tolerance_f1_score,
}
_PANOPTIC_SCORES = {
    "panoptic_quality": dense.panoptic_quality_score,
    "recognition_quality": dense.recognition_quality_score,
    "segmentation_quality": dense.segmentation_quality_score,
}
_DIAGNOSTICS = {
    "distance": ("mae_px",),
    "offset": ("endpoint_error_px",),
    "tangent": ("angle_error_rad",),
    "affinity": ("average_precision", "brier"),
    "landmark_heatmap": ("mae",),
}
_DETECTION_SCORES = {
    "precision": curves.series_precision_score,
    "recall": curves.series_recall_score,
    "f1": curves.series_f1_score,
}
_BREAK_SCORES = {
    "break_precision": curves.break_precision_score,
    "break_recall": curves.break_recall_score,
    "break_f1": curves.break_f1_score,
}
_KEYPOINT_SCORES = {
    "precision": keypoints.keypoint_precision_score,
    "recall": keypoints.keypoint_recall_score,
}
_PATH_METRICS = (
    "chamfer_px",
    "hausdorff_px",
    "y_mae_px",
    "coverage",
    "overextension",
    "chamfer_plot_area",
    "hausdorff_plot_area",
    "y_mae_plot_area",
    "y_mae_data",
)
_RECORD_COLUMNS = {
    "points": (
        "precision",
        "recall",
        "f1",
        "count_accuracy",
        "count_error",
        "ap",
        *_PATH_METRICS,
        *_BREAK_SCORES,
    ),
    "keypoints": (
        "precision",
        "recall",
        "distance_px",
        "distance_plot_area",
        "pck",
    ),
    "boxes": (
        "ap",
        "ap50",
        "ap75",
        "ar",
        "iou",
        "center_error_px",
        "legend_entry_ap",
        "legend_sample_ap",
        "legend_association_accuracy",
        "oracle_legend_association_accuracy",
    ),
    "plot_box": ("iou", "corner_error_px"),
}


class IndexedSource(Protocol):
    """An original chart dataset that can resolve a loader index."""

    def __getitem__(self, index: int, /) -> Sample: ...


class _Side(Struct, frozen=True):
    """The original slots of one side of a pairing."""

    slots: types._SideSlots
    size: types._SideSize
    geometry: types._SideGeometry
    confidence: types._SideConfidence = None


class _Native(Struct, frozen=True):
    """A loaded target in the frame of the raw predictions."""

    values: types._NativeValues
    valid: types._NativeValid
    slots: types._NativeSlots = None
    predicted_valid: types._NativePredicted = None


class _Pairing(Struct, frozen=True):
    """A chart-local assignment with its eligibility and native loss inputs."""

    truth: types._PairingSide[_Side]
    prediction: types._PairingSide[_Side]
    pairs: types._PairingMatches
    policy: types._InstancePolicy
    score: types._PairingScore = ""
    native: types._PairingNative[_Native] = None
    raw: types._PairingRaw = None
    scores: types._PairingScores = field(default_factory=dict)
    delta_reference: types._PairingReference = None

    def links(self) -> tuple[tuple[int, int], ...]:
        """Return the matched zero-based slots for related targets.

        Returns:
            Truth and prediction slots in match order.
        """
        return tuple((i, j) for i, j, _ in self.pairs)

    def results(
        self,
    ) -> list[tuple[types._Status, int | None, int | None, float | None]]:
        """List the matches, misses, extras, and ineligible records.

        Returns:
            Status, truth slot, prediction slot, and match score of each row.
        """
        actual = {i for i, _, _ in self.pairs}
        predicted = {j for _, j, _ in self.pairs}
        truth, prediction = self.truth, self.prediction
        return [
            *(("matched", i, j, value) for i, j, value in self.pairs),
            *(("missed", i, None, None) for i in truth.slots if i not in actual),
            *(("extra", None, j, None) for j in prediction.slots if j not in predicted),
            *(("unscored", i, None, None) for i in truth.geometry.keys() - truth.slots),
            *(
                ("unscored", None, j, None)
                for j in prediction.geometry.keys() - prediction.slots
            ),
        ]

    def row(
        self,
        chart: int,
        source: SourceRef,
        target: str,
        status: types._Status,
        *,
        slots: tuple[int | None, int | None],
        value: float | None = None,
        losses: types._Scores,
        policy: str | None = None,
    ) -> InstanceRow:
        """Link one result to its chart and keep both original IDs.

        Args:
            chart: Row of the chart in the report.
            source: Identity of the chart.
            target: Target name, with the stride of a grid.
            status: Result of the match policy.
            slots: Truth and prediction slots, None for the missing side.
            value: Match score of a matched pair.
            losses: Registered loss values of the pair.
            policy: Policy name of supplied training pairs.

        Returns:
            The report row.
        """
        i, j = slots
        missing = (None, None)
        kind, series = missing if i is None else self.truth.slots.get(i, missing)
        other_kind, other_series = (
            missing if j is None else self.prediction.slots.get(j, missing)
        )
        confidence = self.prediction.confidence
        scores = self.scores.get((i, j), {}) if i is not None and j is not None else {}
        observed: types._Scores = (
            {self.score: value} if self.score and value is not None else {}
        )
        return InstanceRow(
            chart,
            source,
            target,
            policy or self.policy,
            status,
            None if i is None else i + 1,
            None if j is None else j + 1,
            other_kind if kind is None else kind,
            None if series is None or series < 0 else series + 1,
            None if other_series is None or other_series < 0 else other_series + 1,
            None if confidence is None or j is None else report_scalar(confidence[j]),
            None if i is None else self.truth.geometry.get(i),
            None if j is None else self.prediction.geometry.get(j),
            observed | scores if policy is None else {},
            losses,
        )


class _Grid(Struct, frozen=True):
    """One dense level on the source grid."""

    name: types._GridName
    key: types._GridKey
    level: types._GridLevel[DensePrediction[object]]
    values: types._GridValues
    truth: types._GridTruth
    valid: types._GridValid
    present: types._GridPresent
    truth_present: types._GridTruthPresent


class _ChartInputs(Struct, frozen=True):
    """The source chart and predictions that every target scorer reads."""

    sample: types._ChartSample
    row: types._ChartRow[Item | Chart]
    frame: types._ChartFrame
    record: types._ChartSourceRecord[SourceChartPrediction[object]]
    predictions: types._ChartPredictions[ChartPrediction[object]]
    definition: types._ChartDefinition
    settings: types._ChartSettings[MetricsSettings]
    retain: types._ChartRetain


class Evaluator:
    """Score loader predictions and aggregate results at the chart boundary."""

    def __init__(
        self,
        definition: Loading,
        *,
        source: IndexedSource
        | Mapping[str, Sample]
        | Callable[[SourceRef], Sample]
        | None = None,
        mapper: Callable[[Batch, object], Sequence[ChartPrediction[object]]]
        | None = None,
        losses: Mapping[str, Mapping[str, types._LossFunction]] | None = None,
        settings: MetricsSettings | None = None,
        seed: str = "evaluation",
        keep_instances: bool = False,
        combined_metrics: Sequence[str] = (),
    ) -> None:
        """Configure source lookup, prediction mapping, and metric retention.

        Args:
            definition: The definition used to load the evaluation charts.
            source: Original charts indexed by dataset index or mapped by sample
                ID. A callable receives a SourceRef for custom lookup.
            mapper: Optional function of (batch, caller output) that returns one
                chart prediction per row. The default accepts direct records or
                uses map_predictions for a mapping of aligned batch arrays.
            losses: Functions by target and name. A function accepts matched
                native truth and raw prediction, valid=, and reduction="none".
            settings: Metric thresholds. None uses the packaged settings.
            seed: Root seed string for the chart bootstrap.
            keep_instances: Keep chart-local matching and loss details.
            combined_metrics: Metric names whose original contributions should
                be retained for combine_then_score.
        """
        self.definition = definition
        self.source = source
        self.mapper = mapper
        self.losses = {name: dict(rows) for name, rows in (losses or {}).items()}
        self.settings = settings if settings is not None else metrics_settings()
        self.seed = seed
        self.keep_instances = keep_instances
        self._combined = frozenset(combined_metrics)
        self._charts: list[MeasuredChart] = []

    def update(
        self,
        batch: Batch | Item | Sequence[Item],
        predictions: object,
        *,
        instance_losses: Mapping[str, Mapping[str, InstanceLossBatch]] | None = None,
    ) -> None:
        """Score one loader batch or one or more prepared NumPy items.

        Args:
            batch: The loader batch, including its padded canvas. An Item or
                a sequence of items uses each item's unpadded canvas.
            predictions: One chart record per row, aligned batch arrays, or
                caller output accepted by the custom mapper.
            instance_losses: Unreduced training values with explicit original
                batch, truth, and prediction indices for each loss name.

        Raises:
            ValueError: Another loader definition prepared the charts.
        """
        rows: Sequence[Item | Chart]
        prepared: tuple[str | None, ...]
        if isinstance(batch, Item):
            rows, prepared = (batch,), (batch.definition_fingerprint,)
        elif isinstance(batch, Sequence):
            rows = batch
            prepared = tuple(item.definition_fingerprint for item in batch)
        else:
            rows = [batch[i] for i in range(len(batch))]
            prepared = (batch.definition_fingerprint,)
        fingerprint = self.definition.fingerprint()
        if any(actual != fingerprint for actual in prepared):
            raise ValueError("Prepared charts belong to a different loader definition")
        records = self._records(batch, predictions)
        training = _training_terms(instance_losses or {}, len(rows))
        start = len(self._charts)
        charts = [
            self._measure(row, record, terms, start + i)
            for i, (row, record, terms) in enumerate(
                zip(rows, records, training, strict=True)
            )
        ]
        self._charts.extend(charts)

    def report(
        self,
        group_by: Sequence[str] = (),
        batch_reduction: BatchReduction = "mean",
        *,
        label_average: LabelAverage = "macro",
    ) -> EvaluationReport:
        """Return chart rows, grouped scores, and optional retained entities.

        Args:
            group_by: Generator label columns used to select groups.
            batch_reduction: Equal chart mean, combined selected contributions,
                or independent-term reduction. "none" returns chart rows
                with no summaries.
            label_average: Macro, micro, truth-weighted, or None for label columns.

        Returns:
            Chart rows in update order, with each summary's score and denominator.
        """
        return build_report(
            self._charts,
            group_by,
            batch_reduction,
            label_average,
            combined=self._combined,
            seed=self.seed,
            draws=self.settings.bootstrap_draws,
        )

    def _records(
        self, batch: Batch | Item | Sequence[Item], predictions: object
    ) -> Sequence[ChartPrediction[object]]:
        """Resolve caller output to one ordered record for each loader row.

        Returns:
            The chart records in row order.

        Raises:
            TypeError: The output needs a mapper or direct chart records.
        """
        if isinstance(predictions, ChartPrediction):
            return (predictions,)
        if isinstance(predictions, Sequence) and all(
            isinstance(row, ChartPrediction) for row in predictions
        ):
            return predictions
        if isinstance(batch, (Item, Sequence)):
            raise TypeError("Prepared items need direct ChartPrediction records")
        if self.mapper is not None:
            return self.mapper(batch, predictions)
        if isinstance(predictions, Mapping):
            return map_predictions(
                self.definition,
                batch,
                predictions,
                threshold=self.settings.reference_threshold,
            )
        raise TypeError(
            "Predictions need chart records, an aligned mapping, or a mapper"
        )

    def _load(self, reference: SourceRef) -> Sample:
        """Read and check the original chart addressed by the batch.

        Returns:
            The source chart.

        Raises:
            ValueError: There is no source, index, or matching chart.
        """
        source = self.source
        if source is None:
            raise ValueError("Evaluator needs an original chart source")
        if callable(source):
            sample = source(reference)
        elif isinstance(source, Mapping):
            sample = source[reference.sample_id]
        else:
            if reference.index is None:
                raise ValueError(
                    "An indexed evaluation source needs the prepared chart index"
                )
            sample = source[reference.index]
        if sample.metadata.get("sample_id") != reference.sample_id:
            raise ValueError("Batch sample_id does not match the original chart source")
        return sample

    def _measure(
        self,
        row: Item | Chart,
        prediction: ChartPrediction[object],
        training: types._TrainingTerms,
        index: int,
    ) -> MeasuredChart:
        """Score every target of one chart once.

        Returns:
            The chart row, its measurements, and its instance rows.

        Raises:
            ValueError: The prediction belongs to another chart.
        """
        if prediction.source != row.source:
            raise ValueError(
                "Prediction source must match the batch row identity and order"
            )
        sample = self._load(row.source)
        coordinates = row.transform.warp.coordinates(sample.coordinates)
        frame = FrameContext(
            row.transform, coordinates.plot_bounds, coordinates, _canvas(row)
        )
        record = to_source(sample, _detached_prediction(prediction), context=frame)
        chart = _ChartInputs(
            sample,
            row,
            frame,
            record,
            prediction,
            self.definition,
            self.settings,
            self.keep_instances,
        )
        columns = _configured_columns(self.definition, row.source.split)
        scored, pairs, references, present = _dense_targets(chart, self.losses.keys())
        columns |= scored
        mask_links = {
            tuple(sorted(pairing.links()))
            for pairing in pairs.values()
            if pairing.policy == "mask_tolerance_f1"
        }
        scored, geometric = _geometry_targets(
            chart, next(iter(mask_links)) if len(mask_links) == 1 else None
        )
        columns |= scored
        pairs |= geometric
        pairs |= _native_geometry(chart, pairs, self.losses.keys())
        instances: list[InstanceRow] = []
        for found, scored in (
            _evaluation_losses(
                pairs,
                self.losses,
                chart=index,
                source=row.source,
                retain=self.keep_instances,
            ),
            _training_losses(
                pairs,
                training,
                chart=index,
                source=row.source,
                retain=self.keep_instances,
            ),
        ):
            instances.extend(found)
            columns |= scored
        columns |= _unpaired_losses(columns, pairs, self.losses)
        return MeasuredChart(
            ChartRow(
                row.source,
                _labels(sample, row.source, present),
                _observations(sample),
                {},
                references,
            ),
            {
                name: value if name in self._combined else replace(value, parts=())
                for name, value in columns.items()
            },
            instances,
        )


def _canvas(row: Item | Chart) -> tuple[int, int]:
    """Read the canvas of an item or of its padded batch chart.

    Returns:
        Width and height in output pixels.
    """
    if isinstance(row, Item):
        return row.transform.warp.size
    return row.image.shape[-1], row.image.shape[-2]


def _detached[R: Struct | None](record: R) -> R:
    """Share tensor storage without keeping its training graph.

    Returns:
        The record with detached tensor fields.
    """
    if record is None:
        return record
    tensors = {
        name: value.detach()
        for name in record.__struct_fields__
        if is_torch_array(value := getattr(record, name))
    }
    return replace(record, **tensors)


def _detached_prediction(
    prediction: ChartPrediction[object],
) -> ChartPrediction[object]:
    """Detach the tensors that the score calculations read.

    Returns:
        The chart record without training graphs.
    """
    return replace(
        prediction,
        dense={
            name: {stride: _detached(level) for stride, level in value.items()}
            if isinstance(value, dict)
            else _detached(value)
            for name, value in prediction.dense.items()
        },
        curves=_detached(prediction.curves),
        keypoints=_detached(prediction.keypoints),
        boxes=_detached(prediction.boxes),
        plot_box=_detached(prediction.plot_box),
    )


def _like(reference: object, values: object, *, coordinates: bool = False) -> Array:
    """Move truth to the namespace and device of a prediction array.

    Host arrays move to the device. Arrays on another device or backend fail.

    Returns:
        The values, in the floating dtype of the reference for coordinates.
    """
    xp, like = array_of(reference)
    dtype = floating_dtype(xp, like, like) if coordinates else None
    if isinstance(values, Array) and not is_numpy_array(values):
        _, _, moved = aligned_arrays(like, values)
        return moved if dtype is None else xp.astype(moved, dtype)
    return xp.asarray(values, dtype=dtype, device=like.device)


def _flags(like: Array, present: object, slots: int) -> Array:
    """Expand scalar presence to one Boolean flag per original slot.

    Returns:
        The flags.

    Raises:
        ValueError: The flags do not match the slots.
    """
    if not isinstance(present, bool):
        _, _, flags = aligned_arrays(like, present)
        if flags.shape:
            if flags.shape != (slots,):
                raise ValueError("Presence flags must match original slots")
            return flags
        present = bool(flags)
    xp, _ = array_of(like)
    return xp.full((slots,), present, dtype=xp.bool, device=like.device)


def _geometry(array: Array, *, links: Array | None = None) -> JSON:
    """Read retained instance geometry at the report boundary.

    Returns:
        Nested coordinates, with the links of a path.
    """
    if not array.shape:
        return float(array)
    points: list[JSON] = [_geometry(array[i]) for i in range(array.shape[0])]
    if links is None:
        return points
    return {"points": points, "links": [bool(links[i]) for i in range(links.shape[0])]}


def _side(
    slots: Mapping[int, tuple[int | None, int | None]],
    size: int,
    describe: Callable[[int], JSON] | None,
    confidence: object = None,
) -> _Side:
    """Build one side of a pairing for any target.

    Args:
        slots: Kind and series of each eligible slot.
        size: Number of original slots.
        describe: Geometry of a slot, or None to keep no geometry.
        confidence: One confidence score per slot, if supplied.

    Returns:
        The side.
    """
    return _Side(
        slots,
        size,
        {} if describe is None else {i: describe(i) for i in range(size)},
        None if confidence is None else array_of(confidence)[1],
    )


def _element_side(
    values: Array,
    slots: Mapping[int, tuple[int | None, int | None]],
    *,
    retain: bool,
    confidence: object,
) -> _Side:
    """Build a side of points or boxes, with geometry for the eligible slots.

    Returns:
        The side.
    """

    def describe(slot: int) -> JSON:
        """Read one eligible element.

        Returns:
            Its coordinates, or None for an ineligible slot.
        """
        return _geometry(values[slot]) if slot in slots else None

    return _side(slots, values.shape[0], describe if retain else None, confidence)


def _missing(prefix: str, names: Iterable[str]) -> types._ChartColumns[Measurement]:
    """Name the columns of a target before they have evidence.

    Returns:
        One unavailable measurement per column.
    """
    return {f"{prefix}/{name}": Measurement() for name in names}


def _score(columns: types._ChartColumns[Measurement], name: str) -> float | None:
    """Read the macro score of one column.

    Returns:
        The score, or None.
    """
    return columns[name].scores.get("macro", {}).get("")


def _shared[**P, T, S: MetricScalar](
    prefix: str,
    metrics: Mapping[str, ReducedMetric[P, T, S]],
    contributions: Mapping[int, Contribution[T] | None],
) -> types._ChartColumns[Measurement]:
    """Give the same chart evidence to every score that reads it.

    Returns:
        One measurement per metric.
    """
    return {
        f"{prefix}/{name}": measured(Part(metric.reducer, contributions))
        for name, metric in metrics.items()
    }


def _pooled[**P, T, S: MetricScalar](
    name: str,
    metric: ReducedMetric[P, T, S],
    rows: Sequence[Mapping[int, Contribution[T] | None]],
) -> types._ChartColumns[Measurement]:
    """Pool the eligible terms of several pairs into one chart contribution.

    Returns:
        The column, or no column without eligible terms.
    """
    values = [item for row in rows for item in row.values() if item is not None]
    merge = metric.reducer.merge
    if not values or merge is None:
        return {}
    total = Contribution(
        merge([item.value for item in values]), sum(item.weight for item in values)
    )
    return {name: measured(Part(metric.reducer, {1: total}))}


def _dense_names(name: str) -> tuple[str, ...]:
    """List the report columns of a dense target.

    Returns:
        Metric names in report order.
    """
    if name in _DIAGNOSTICS:
        return _DIAGNOSTICS[name]
    if name == _THIN:
        return (*_THIN_SCORES, "cldice", *_PANOPTIC_SCORES)
    names = (*_OVERLAP_SCORES, "boundary_f1")
    if name in MASK_INSTANCE_FIELDS:
        return (*names, *_PANOPTIC_SCORES)
    if name in FLOAT_INK_FIELDS:
        return (*names, "average_precision", "brier")
    return names


def _configured_columns(
    definition: Loading, split: str
) -> types._ChartColumns[Measurement]:
    """Keep a column for every target and stride that the split loads.

    Returns:
        Unavailable measurements in report order.
    """
    columns: types._ChartColumns[Measurement] = {}
    for name in definition.split_fields(split):
        options = definition.options.get(name)
        if isinstance(options, MapOptions):
            for stride in options.levels:
                columns |= _missing(f"{name}@{stride}", _dense_names(name))
        else:
            columns |= _missing(name, _RECORD_COLUMNS.get(name, ()))
    return columns


def _levels(
    value: DensePrediction[object] | dict[int, DensePrediction[object]],
) -> dict[int, DensePrediction[object]]:
    """Read single and multi-stride dense records as one mapping.

    Returns:
        Levels by stride.
    """
    return value if isinstance(value, dict) else {value.stride: value}


def _project(
    chart: _ChartInputs, level: DensePrediction[object], values: object
) -> Array:
    """Sample native values of a level at the source pixel centers.

    Returns:
        The values on the source grid.
    """
    height, width = chart.sample.image.shape[:2]
    native = replace(level, values=values)
    return array_of(dense_to_source(native, chart.frame, (height, width)))[1]


def _source_grid(
    chart: _ChartInputs,
    name: str,
    level: DensePrediction[object],
    truth: FieldMap,
    source_present: HostArray,
) -> _Grid:
    """Align one dense level with its source truth.

    Returns:
        The level on the source grid, with channels last.

    Raises:
        ValueError: A label grid or series mask has the wrong shape.
    """
    xp, raw = array_of(level.values)
    native = raw
    if name in _LABEL_GRIDS:
        if not xp.isdtype(raw.dtype, "integral") or len(raw.shape) != 2:
            raise ValueError("A label grid needs a two-dimensional integer array")
    elif name not in _DIAGNOSTICS:
        native = raw >= level.threshold
    row_axis = check_dense(level.stride, level, chart.frame)
    values = _project(chart, level, native)
    if name in MASK_INSTANCE_FIELDS and len(values.shape) == 2 and name != _THIN:
        raise ValueError(f"{name} needs (S, H, W) series slots")
    target = _like(values, truth.target)
    valid = _like(values, truth.valid)
    if name in _LABEL_GRIDS:
        # Torch cannot list the IDs of a uint16 grid on MPS.
        values, target = xp.astype(values, xp.int64), xp.astype(target, xp.int64)
    if name in FLOAT_INK_FIELDS:
        target = target >= chart.settings.reference_threshold
    # Loader fields use channels last, except for series masks and heatmaps.
    if row_axis == 1 and name not in SERIES_MAPS and len(values.shape) == 3:
        values = xp.stack([values[i] for i in range(values.shape[0])], axis=-1)
    if name == _THIN and len(values.shape) == 2:
        target = xp.any(target, axis=0)
        valid = xp.any(valid, axis=0)
    per_series = name in SERIES_MAPS and len(values.shape) > 2
    return _Grid(
        name,
        f"{name}@{level.stride}",
        level,
        values,
        target,
        valid,
        _flags(values, level.present, values.shape[0] if per_series else 1),
        _like(values, source_present) if per_series else _flags(values, True, 1),
    )


def _dense_targets(
    chart: _ChartInputs, loss_targets: Iterable[str]
) -> tuple[
    types._ChartColumns[Measurement],
    dict[str, _Pairing],
    tuple[ReferenceRow, ...],
    HostArray,
]:
    """Score each supplied level against the same original dense truth.

    Returns:
        Columns, pairings by target and stride, reference rows, and the flags
        of the original series slots.

    Raises:
        ValueError: A dense prediction has an unknown target.
    """
    records = chart.record.dense
    truth, present = source_dense_fields(chart.definition, chart.sample, records)
    columns: types._ChartColumns[Measurement] = {}
    pairs: dict[str, _Pairing] = {}
    references: list[ReferenceRow] = []
    names = chart.definition.split_fields(chart.row.source.split)
    for name in dict.fromkeys((*names, *records)):
        options = chart.definition.options.get(name)
        if not isinstance(options, MapOptions):
            if name in records:
                raise ValueError(f"Unknown dense prediction target {name!r}")
            continue
        scored, paired, rows = _dense_target(
            chart,
            name,
            options,
            truth=truth.get(name),
            present=present,
            loss_targets=loss_targets,
        )
        columns |= scored
        pairs |= paired
        references.extend(rows)
    return columns, pairs, tuple(references), present


def _dense_target(
    chart: _ChartInputs,
    name: str,
    options: MapOptions,
    *,
    truth: FieldMap | None,
    present: HostArray,
    loss_targets: Iterable[str],
) -> tuple[types._ChartColumns[Measurement], dict[str, _Pairing], list[ReferenceRow]]:
    """Score the supplied and loaded levels of one dense target.

    Returns:
        Columns, pairings by stride key, and reference rows of mask targets.
    """
    records = chart.record.dense
    predicted = _levels(records[name]) if name in records else {}
    series = name in MASK_INSTANCE_FIELDS
    strides = (
        dict.fromkeys((*options.levels, *predicted))
        if series
        else dict.fromkeys(predicted)
    )
    columns: types._ChartColumns[Measurement] = {}
    pairs: dict[str, _Pairing] = {}
    references = []
    for stride in strides:
        level = predicted.get(stride)
        columns |= _missing(f"{name}@{stride}", _dense_names(name))
        loaded = (
            _native_target(chart.row, name, stride)
            if stride in options.levels
            else None
        )
        pairing = None
        if truth is not None and level is not None:
            grid = _source_grid(chart, name, level, truth, present)
            native = (
                _native_grid(chart, grid, loaded)
                if {grid.key, name} & set(loss_targets)
                else None
            )
            scored, pairing = _grid_scores(chart, grid, native)
            columns |= scored
            pairs[grid.key] = pairing
        if series:
            scored, row = _reference(
                chart,
                name,
                stride,
                level,
                loaded=loaded,
                pairing=pairing,
                count=len(present),
            )
            columns |= scored
            references.append(row)
    return columns, pairs, references


def _grid_scores(
    chart: _ChartInputs, grid: _Grid, native: _Native | None
) -> tuple[types._ChartColumns[Measurement], _Pairing]:
    """Compose the dense metrics of one level.

    Returns:
        Its columns and the pairing for losses and rows.
    """
    if grid.name in _DIAGNOSTICS:
        return _diagnostic_columns(chart, grid), _aligned_pairing(chart, grid, native)
    if grid.name in MASK_INSTANCE_FIELDS and len(grid.values.shape) == 3:
        return _series_mask_scores(chart, grid, native)
    columns: types._ChartColumns[Measurement] = {}
    if bool(grid.present[0]):
        columns = _mask_columns(
            grid.key,
            grid.name,
            grid.truth,
            grid.values,
            grid.valid,
            settings=chart.settings,
        )
        if grid.name in FLOAT_INK_FIELDS:
            raw = _project(chart, grid.level, grid.level.values)
            columns |= _probability_columns(grid.key, grid.truth, raw, grid.valid)
    overlap = f"{grid.key}/iou"
    iou = _score(columns, overlap) if overlap in columns else None
    return columns, _aligned_pairing(chart, grid, native, iou)


def _mask_columns(
    key: str,
    name: str,
    truth: Array,
    values: Array,
    valid: Array | None,
    *,
    settings: MetricsSettings,
) -> types._ChartColumns[Measurement]:
    """Use the standalone mask evidence with the evaluator thresholds.

    Returns:
        Overlap and boundary scores, or tolerance and skeleton scores.
    """
    tolerance = settings.thin_tolerance
    if name != _THIN:
        overlap = dense.mask_iou_score.contributions(truth, values, valid=valid)
        boundary = dense.boundary_f1_score.contributions(
            truth, values, valid=valid, tolerance=tolerance
        )
        return _shared(key, _OVERLAP_SCORES, overlap) | _shared(
            key, {"boundary_f1": dense.boundary_f1_score}, boundary
        )
    coverage = dense.tolerance_precision_score.contributions(
        truth, values, valid=valid, tolerance=tolerance
    )
    skeleton = dense.cldice_score.contributions(truth, values, valid=valid)
    return _shared(key, _THIN_SCORES, coverage) | _shared(
        key, {"cldice": dense.cldice_score}, skeleton
    )


def _probability_columns(
    key: str, truth: Array, raw: Array, valid: Array
) -> types._ChartColumns[Measurement]:
    """Score confidence when the caller supplies real-valued probabilities.

    Returns:
        Average precision, and the Brier score for values in [0, 1].
    """
    xp, _ = array_of(raw)
    if not xp.isdtype(raw.dtype, "real floating"):
        return {}
    ap, brier = dense.binary_average_precision_score, dense.brier_score_loss
    columns = _shared(
        key, {"average_precision": ap}, ap.contributions(truth, raw, valid=valid)
    )
    if bool(xp.all(((raw >= 0) & (raw <= 1)) | ~valid)):
        columns |= _shared(
            key, {"brier": brier}, brier.contributions(truth, raw, valid=valid)
        )
    return columns


def _diagnostic_columns(
    chart: _ChartInputs, grid: _Grid
) -> types._ChartColumns[Measurement]:
    """Compare aligned fields in source units where the conversion is defined.

    Returns:
        The field error, or no column when the units are undefined.
    """
    name, stride = grid.name, grid.level.stride
    if not bool(grid.present[0]) and name != "landmark_heatmap":
        return {}
    scales = chart.row.transform.warp.scale
    xp, values = array_of(grid.values)
    if name == "affinity":
        if not all(isclose(scale, stride) for scale in scales):
            return {}
        return _probability_columns(grid.key, grid.truth, values, grid.valid)
    column = f"{grid.key}/{_DIAGNOSTICS[name][0]}"
    if name in ("offset", "tangent"):
        factor = stride if name == "offset" else 1
        values = values * xp.asarray(
            [factor / scale for scale in scales],
            dtype=values.dtype,
            device=values.device,
        )
        vector = (
            dense.vector_endpoint_error
            if name == "offset"
            else dense.tangent_angle_error
        )
        errors = vector.contributions(grid.truth, values, valid=grid.valid)
        return {column: measured(Part(vector.reducer, errors))}
    valid = grid.valid
    if name == "distance":
        if not isclose(abs(scales[0]), abs(scales[1])):
            return {}
        values = values * (stride / abs(scales[0]))
    else:
        shape = (grid.present.shape[0], *(1,) * (len(valid.shape) - 1))
        valid = valid & xp.reshape(grid.present, shape)
    metric = dense.mean_absolute_error
    errors = metric.contributions(grid.truth, values, valid=valid)
    return {column: measured(Part(metric.reducer, errors))}


def _matched_planes(
    grid: _Grid, matches: Sequence[Match]
) -> tuple[Array, Array] | None:
    """Build Boolean planes for paired, missed, and extra mask instances.

    Returns:
        Aligned truth and prediction planes, or None without instances.
    """
    xp, truth = array_of(grid.truth)
    _, values = array_of(grid.values)
    partner = {i: j for i, j, _ in matches}
    matched = set(partner.values())
    empty = xp.zeros(values.shape[1:], dtype=xp.bool, device=values.device)
    planes = [
        (truth[i], values[partner[i]] if i in partner else empty)
        for i in range(truth.shape[0])
        if bool(grid.truth_present[i])
    ]
    planes.extend(
        (empty, values[j])
        for j in range(values.shape[0])
        if bool(grid.present[j]) and j not in matched
    )
    if not planes:
        return None
    left, right = zip(*planes, strict=True)
    return xp.stack(left, axis=0), xp.stack(right, axis=0)


def _mask_box(values: Array, slot: int) -> JSON:
    """Bound the foreground of one series mask.

    Returns:
        The `xyxy` box, or None for an empty mask.
    """
    xp, _ = array_of(values)
    rows, columns = xp.nonzero(values[slot])
    if not rows.shape[0]:
        return None
    return [
        int(xp.min(columns, axis=0)),
        int(xp.min(rows, axis=0)),
        int(xp.max(columns, axis=0)) + 1,
        int(xp.max(rows, axis=0)) + 1,
    ]


def _series_mask_scores(
    chart: _ChartInputs, grid: _Grid, native: _Native | None
) -> tuple[types._ChartColumns[Measurement], _Pairing]:
    """Match masks by tolerance F1 and score the same assignment.

    Returns:
        Panoptic and mask columns, and the mask pairing.
    """
    settings = chart.settings
    matches = dense.match_instances(
        grid.truth,
        grid.values,
        valid=None,
        instance_valid=grid.truth_present,
        prediction_valid=grid.present,
        tolerance=settings.panoptic_tolerance,
        min_f=settings.panoptic_min_f,
    )
    columns = _shared(grid.key, _PANOPTIC_SCORES, matches.contributions())
    # Score original slots after geometric assignment, including misses and extras.
    if (planes := _matched_planes(grid, matches.pairs)) is not None:
        columns |= _mask_columns(grid.key, grid.name, *planes, None, settings=settings)
    truth, prediction = (
        _side(
            {i: (None, i) for i in range(values.shape[0]) if bool(eligible[i])},
            values.shape[0],
            partial(_mask_box, values) if chart.retain else None,
        )
        for values, eligible in (
            (grid.truth, grid.truth_present),
            (grid.values, grid.present),
        )
    )
    _, raw = array_of(grid.level.values)
    pairing = _Pairing(
        truth, prediction, matches.pairs, "mask_tolerance_f1", "iou", native, raw
    )
    return columns, pairing


def _no_geometry(_: int) -> None:
    """Keep a retained slot without coordinates."""


def _aligned_pairing(
    chart: _ChartInputs,
    grid: _Grid,
    native: _Native | None,
    iou: float | None = None,
) -> _Pairing:
    """Pair the equal slots of an aligned grid.

    Returns:
        The pairing with the raw native predictions.
    """
    _, raw = array_of(grid.level.values)
    truth: dict[int, tuple[int | None, int | None]]
    predicted: dict[int, tuple[int | None, int | None]]
    if grid.name in SERIES_MAPS and len(raw.shape) > 2:
        size = grid.truth_present.shape[0]
        truth = {i: (None, i) for i in range(size) if bool(grid.truth_present[i])}
        predicted = {i: (None, i) for i in range(raw.shape[0]) if bool(grid.present[i])}
    else:
        raw = raw[None]
        size = 1
        truth = {0: (None, None)}
        predicted = truth if bool(grid.present[0]) else {}
    return _Pairing(
        _side(truth, size, None),
        _side(predicted, raw.shape[0], _no_geometry if chart.retain else None),
        [(i, i, 0.0 if iou is None else iou) for i in truth if i in predicted],
        "aligned_grid",
        "" if iou is None else "iou",
        native,
        raw,
    )


def _native_target(row: Item | Chart, name: str, stride: int) -> _Native | None:
    """Find a loaded dense target without substituting a different stride.

    Returns:
        The target, its support, and the compact series flags, or None.
    """
    if isinstance(row, Item):
        level = row.maps.get(name)
        if isinstance(level, dict):
            level = level.get(stride)
        if not isinstance(level, FieldMap):
            return None
        return _Native(level.target, level.valid, row.series_present)
    loaded: object = row.fields.get(name)
    if isinstance(loaded, dict):
        loaded = loaded.get(stride)
    if not isinstance(loaded, types.FieldTarget) or loaded.stride != stride:
        return None
    flags = row.mask_instance_valid.get(name, {}).get(stride)
    return _Native(loaded.target, loaded.valid, flags)


def _native_grid(
    chart: _ChartInputs, grid: _Grid, loaded: _Native | None
) -> _Native | None:
    """Align the loaded target of a level with its raw predictions.

    Returns:
        The target on the native grid, or None without a compatible one.
    """
    row = chart.row
    _, raw = array_of(grid.level.values)
    if not isinstance(row, Item) and grid.level.canvas == row.transform.warp.size:
        loaded = _native_target(row.unpadded(), grid.name, grid.level.stride)
    if loaded is None:
        return None
    values, valid, slots = loaded.values, loaded.valid, loaded.slots
    if isinstance(row, Item):
        values, valid = _like(raw, values), _like(raw, valid)
        slots = None if slots is None else _like(raw, slots)
    try:
        _, actual, predicted = aligned_arrays(values, raw)
    except TypeError:
        return None
    if grid.name in SERIES_MAPS and len(predicted.shape) > 2:
        if actual.shape[1:] != predicted.shape[1:]:
            return None
        return _Native(actual, valid, slots)
    if actual.shape != predicted.shape:
        return None
    return _Native(actual[None], array_of(valid)[1][None])


def _recover(
    chart: _ChartInputs,
    record: SourceChartPrediction[object],
    target: str,
    level: DensePrediction[object],
    *,
    ceiling: bool,
    count: int,
) -> ReferenceCurves[object] | None:
    """Recover curves only when all required native grids are supplied.

    Returns:
        The recovery, or None without the instance grid.
    """
    _, values = array_of(level.values)
    combined = target == _THIN and len(values.shape) == 2
    if combined:
        instance = record.dense.get("instance")
        if instance is None or level.stride not in _levels(instance):
            return None
    return reference_curves(
        chart.sample,
        record,
        target=target,
        stride=level.stride,
        truth_ceiling=ceiling,
        series_count=count if combined and ceiling else None,
    )


def _ceiling(
    chart: _ChartInputs, name: str, stride: int, loaded: _Native | None, count: int
) -> ReferenceCurves[object] | None:
    """Recover the loaded native truth with the fixed evaluation threshold.

    Returns:
        The recovery, or None without a native target.
    """
    if loaded is None:
        return None
    row = chart.row
    slots = (
        row.series_present
        if isinstance(row, Item)
        else row.fields.get("series_present")
    )
    level: DensePrediction[object] = DensePrediction(
        array_of(loaded.values)[1][:count],
        _canvas(row),
        True if slots is None else array_of(slots)[1][:count],
        stride,
        chart.settings.reference_threshold,
        "spatial_last",
    )
    # Batched native values may live in another namespace than the prediction.
    record = replace(chart.record, dense={name: level})
    return _recover(chart, record, name, level, ceiling=True, count=count)


def _reference(
    chart: _ChartInputs,
    name: str,
    stride: int,
    level: DensePrediction[object] | None,
    *,
    loaded: _Native | None,
    pairing: _Pairing | None,
    count: int,
) -> tuple[types._ChartColumns[Measurement], ReferenceRow]:
    """Compare prediction and native truth recovery with the source curves.

    Returns:
        Path columns of both recoveries and the reference row.
    """
    predicted = (
        None
        if level is None
        else _recover(chart, chart.record, name, level, ceiling=False, count=count)
    )
    ceiling = _ceiling(chart, name, stride, loaded, count)
    mask_pairing = (
        None if pairing is None or pairing.policy == "aligned_grid" else pairing
    )
    columns: types._ChartColumns[Measurement] = {}
    stats = []
    for label, recovery in (("reference", predicted), ("ceiling", ceiling)):
        prefix = f"{name}@{stride}/{label}"
        scored = _missing(prefix, _PATH_METRICS)
        if recovery is not None:
            pairs, distances = _recovered_pairs(
                chart, recovery, mask_pairing, ceiling=label == "ceiling"
            )
            scored |= _path_columns(prefix, pairs, distances, chart)
        columns |= scored
        stats.append(
            {metric: _score(scored, f"{prefix}/{metric}") for metric in _PATH_METRICS}
        )
    unavailable: str | None
    if level is None:
        unavailable = "prediction_grid_unavailable"
    else:
        unavailable = "instance_grid_unavailable" if predicted is None else None
    row = ReferenceRow(
        name,
        stride,
        REFERENCE_VERSION,
        stats[0],
        stats[1],
        () if predicted is None else predicted.failures,
        () if ceiling is None else ceiling.failures,
        unavailable,
        "native_target_unavailable" if ceiling is None else None,
    )
    return columns, row


def _source_curves(sample: Sample, like: object) -> dict[int, Curve]:
    """Get the original paths and links in the prediction namespace.

    Returns:
        Paths by original series slot.
    """
    paths = {}
    for item in sample.paths_for_targets:
        if len(item.path_image):
            linked = np.zeros(max(0, len(item.path_image) - 1), dtype=bool)
            linked[item.edges[:, 0]] = True
            paths[item.id - 1] = curves.as_curve(
                _like(like, item.path_image, coordinates=True), _like(like, linked)
            )
    return paths


def _compare_arrays(left: Array, right: Array) -> int:
    """Order two coordinate or link arrays by their values, then their length.

    Returns:
        A negative, zero, or positive number.
    """
    xp, a, b = aligned_arrays(left, right)
    a, b = xp.reshape(a, (-1,)), xp.reshape(b, (-1,))
    size = min(a.shape[0], b.shape[0])
    (different,) = xp.nonzero(xp.not_equal(a[:size], b[:size]))
    if different.shape[0]:
        first = int(different[0])
        return -1 if bool(a[first] < b[first]) else 1
    return a.shape[0] - b.shape[0]


def _compare_curves(left: Curve, right: Curve) -> int:
    """Order recovered paths by geometry before assigning distance ties.

    Returns:
        A negative, zero, or positive number.
    """
    for a, b in (
        (left.points, right.points),
        (left.links, right.links),
        (left.breaks, right.breaks),
    ):
        if a is None or b is None:
            return (a is not None) - (b is not None)
        if order := _compare_arrays(a, b):
            return order
    return 0


def _recovered_pairs(
    chart: _ChartInputs,
    recovery: ReferenceCurves[object],
    mask_pairing: _Pairing | None,
    *,
    ceiling: bool,
) -> tuple[list[tuple[Curve, Curve]], list[Nearest | None]]:
    """Pair recovered paths with source paths.

    A ceiling keeps the series slots. A prediction uses its mask matches, or
    matches by geometry without them.

    Returns:
        Source and recovered paths, with their nearest distances.
    """
    recovered = curves.present_curves(curves.curve_slots(recovery.curves))
    if not recovered:
        return [], []
    truth = _source_curves(chart.sample, recovery.curves.points)
    if ceiling:
        links: Iterable[tuple[int, int]] = [(i, i) for i in recovered]
    elif mask_pairing is not None:
        links = mask_pairing.links()
    else:
        truth = dict(sorted(truth.items()))
        key = cmp_to_key(_compare_curves)
        ordered = sorted(recovered.items(), key=lambda item: key(item[1]))
        evidence = curves.series_evidence(
            list(truth.values()), [path for _, path in ordered]
        )
        matches = evidence.matches(chart.settings.series_max_distance)
        slots = list(truth)
        return (
            [(truth[slots[i]], ordered[j][1]) for i, j, _ in matches],
            [evidence.measured[i, j] for i, j, _ in matches],
        )
    pairs = [
        (truth[i], recovered[j]) for i, j in links if i in truth and j in recovered
    ]
    return pairs, [curves.nearest(left, right) for left, right in pairs]


def _domains(
    pairs: Sequence[tuple[Curve, Curve]],
) -> list[Mapping[int, Contribution[curves.Domain] | None]]:
    """Get contributions only for paths that define y as a function of x.

    Returns:
        The domain evidence of those pairs.
    """
    rows: list[Mapping[int, Contribution[curves.Domain] | None]] = []
    for left, right in pairs:
        try:
            rows.append(curves.curve_y_mean_absolute_error.contributions(left, right))
        except ValueError:
            continue
    return rows


def _distance_columns(
    key: str,
    unit: str,
    pairs: Sequence[tuple[Curve, Curve]],
    distances: Sequence[Nearest | None],
    settings: MetricsSettings,
) -> types._ChartColumns[Measurement]:
    """Read both directed-distance scores from one set of distances.

    Returns:
        Chamfer and Hausdorff columns, weighted by the truth vertices.
    """
    rows = [
        (left.points.shape[0], value)
        for (left, _), value in zip(pairs, distances, strict=True)
        if value is not None
    ]
    percentile = settings.hausdorff_percentile
    return _pooled(
        f"{key}/chamfer_{unit}",
        curves.chamfer_distance,
        [{1: Contribution(value, count)} for count, value in rows],
    ) | _pooled(
        f"{key}/hausdorff_{unit}",
        curves.hausdorff_distance,
        [
            {1: Contribution(replace(value, percentile=percentile), count)}
            for count, value in rows
        ],
    )


def _in_frame(
    pairs: Sequence[tuple[Curve, Curve]],
    frame: FrameContext,
    options: CoordinateOptions,
) -> list[tuple[Curve, Curve]]:
    """Apply the loader's frame conversion while keeping curve adjacency.

    Returns:
        The pairs that have coordinates in the frame.
    """
    converted = []
    for left, right in pairs:
        try:
            a = points_from_source(left.points, options, frame)
            b = points_from_source(right.points, options, frame)
        except ValueError:
            continue
        converted.append((replace(left, points=a), replace(right, points=b)))
    return converted


def _path_columns(
    key: str,
    pairs: Sequence[tuple[Curve, Curve]],
    distances: Sequence[Nearest | None],
    chart: _ChartInputs,
) -> types._ChartColumns[Measurement]:
    """Score matched paths without mixing pixel, plot, and data units.

    Returns:
        Path quality columns.
    """
    columns = _distance_columns(key, "px", pairs, distances, chart.settings)
    domain = _domains(pairs)
    for name, metric in (
        ("y_mae_px", curves.curve_y_mean_absolute_error),
        ("coverage", curves.curve_domain_coverage_score),
        ("overextension", curves.curve_domain_overextension_score),
    ):
        columns |= _pooled(f"{key}/{name}", metric, domain)
    y_error = curves.curve_y_mean_absolute_error
    if chart.frame.plot_box is not None:
        options = CoordinateOptions("plot_area", "unit", "edges")
        normalized = _in_frame(pairs, chart.frame, options)
        columns |= _distance_columns(
            key,
            "plot_area",
            normalized,
            [curves.nearest(left, right) for left, right in normalized],
            chart.settings,
        )
        columns |= _pooled(f"{key}/y_mae_plot_area", y_error, _domains(normalized))
    data = _in_frame(pairs, chart.frame, CoordinateOptions("data", "unit", "edges"))
    return columns | _pooled(f"{key}/y_mae_data", y_error, _domains(data))


def _geometry_targets(
    chart: _ChartInputs, mask_links: tuple[tuple[int, int], ...] | None
) -> tuple[types._ChartColumns[Measurement], dict[str, _Pairing]]:
    """Compose the geometric target scorers and share the series assignment.

    Returns:
        Columns and pairings by target name.
    """
    columns, points = _curve_target(chart)
    links = mask_links if points is None else points.links()
    pairs = {} if points is None else {"points": points}
    for name, (scored, pairing) in (
        ("keypoints", _keypoint_target(chart, links)),
        ("boxes", _box_target(chart, links)),
        ("plot_box", _plot_target(chart)),
    ):
        columns |= scored
        if pairing is not None:
            pairs[name] = pairing
    return columns, pairs


def _curve_side(
    slots: Sequence[Curve | None], *, retain: bool, confidence: object = None
) -> _Side:
    """Keep the series slots, and paths and links when requested.

    Returns:
        The side.
    """

    def describe(slot: int) -> JSON:
        """Read one series path.

        Returns:
            Its points and links, or None for an unused slot.
        """
        path = slots[slot]
        return None if path is None else _geometry(path.points, links=path.links)

    return _side(
        {i: (None, i) for i, path in enumerate(slots) if path is not None},
        len(slots),
        describe if retain else None,
        confidence,
    )


def _curve_target(
    chart: _ChartInputs,
) -> tuple[types._ChartColumns[Measurement], _Pairing | None]:
    """Score series detection, breaks, and matched curves.

    Returns:
        Point columns and the series pairing.
    """
    record = chart.record.curves
    if record is None:
        return {}, None
    columns = _missing("points", _RECORD_COLUMNS["points"])
    truth = _source_curves(chart.sample, record.points)
    if not truth and not has_paths(chart.sample):
        return columns, None
    left = [truth.get(i) for i in range(max(truth, default=-1) + 1)]
    right = curves.curve_slots(record)
    evidence = curves.series_evidence(left, right)
    distance = chart.settings.series_max_distance
    matches = evidence.matches(distance)
    columns |= _shared("points", _DETECTION_SCORES, evidence.counts(matches))
    ranked = evidence.ranked(record.scores, distance)
    columns |= _shared("points", {"ap": curves.series_average_precision_score}, ranked)
    for name, metric in (
        ("count_accuracy", curves.series_count_accuracy_score),
        ("count_error", curves.series_count_error),
    ):
        columns |= _shared("points", {name: metric}, metric.contributions(left, right))
    pairs = [(evidence.truth[i], evidence.prediction[j]) for i, j, _ in matches]
    distances = [evidence.measured[i, j] for i, j, _ in matches]
    columns |= _path_columns("points", pairs, distances, chart)
    tolerance = chart.settings.break_tolerance
    breaks = [curves.break_counts(a, b, tolerance) for a, b in pairs]
    for name, break_metric in _BREAK_SCORES.items():
        columns |= _pooled(f"points/{name}", break_metric, breaks)
    pairing = _Pairing(
        _curve_side(left, retain=chart.retain),
        _curve_side(right, retain=chart.retain, confidence=record.scores),
        matches,
        "series_chamfer",
        "chamfer_px",
    )
    return columns, pairing


def _parent_count(record: SourceChartPrediction[object]) -> int | None:
    """Return the independent series slot count when curves declare it.

    Returns:
        The count, or None without curves.
    """
    if record.curves is None:
        return None
    return array_of(record.curves.points)[1].shape[0]


def _check_slots(
    slots: Mapping[int, tuple[int | None, int | None]],
    labels: int,
    parents: int | None,
) -> None:
    """Check eligible categories and any declared parent series slots.

    Raises:
        ValueError: A kind, label, or parent series is outside its slots.
    """
    if any(
        kind is None
        or parent is None
        or not 0 <= kind < labels
        or parent < -1
        or (parents is not None and parent >= parents)
        for kind, parent in slots.values()
    ):
        raise ValueError(
            "Prediction kind, label, or parent series is outside its slots"
        )


def _keypoint_target(
    chart: _ChartInputs, links: tuple[tuple[int, int], ...] | None
) -> tuple[types._ChartColumns[Measurement], _Pairing | None]:
    """Score visible points, matched once within the plot diagonal.

    Returns:
        Keypoint columns and pairing.
    """
    record, sample = chart.record.keypoints, chart.sample
    if record is None:
        return {}, None
    columns = _missing("keypoints", _RECORD_COLUMNS["keypoints"])
    plot = sample.coordinates.plot_bounds
    if plot is None or not has_paths(sample):
        return columns, None
    height, width = sample.image.shape[:2]
    source = keypoint_record(sample.paths_for_targets, (width, height))
    like = record.keypoints
    truth: KeypointPrediction[object] = KeypointPrediction(
        _like(like, source.keypoints, coordinates=True),
        valid=_like(like, source.present),
        series=_like(like, source.series),
        kind=_like(like, source.kind),
        visible=_like(like, source.visible),
    )
    diagonal = hypot(plot[2] - plot[0], plot[3] - plot[1])
    matched = keypoints.match_keypoints(
        truth,
        record,
        max_distance=chart.settings.keypoint_diagonal_fraction * diagonal,
        series_pairs=links,
    )
    _check_slots(matched.prediction, len(KEYPOINT_KINDS), _parent_count(chart.record))
    counts = matched.counts()
    columns |= _shared("keypoints", _KEYPOINT_SCORES, counts)
    metric = keypoints.keypoint_mean_distance
    for name, area in (
        ("distance_px", None),
        ("distance_plot_area", _like(like, plot, coordinates=True)),
    ):
        columns |= _shared("keypoints", {name: metric}, matched.distance_errors(area))
    columns |= _shared("keypoints", {"pck": keypoints.pck_score}, counts)
    columns["keypoints/distance_px"] = replace(
        columns["keypoints/distance_px"],
        terms=tuple(value for _, _, value in matched.matches),
    )
    pairing = _Pairing(
        _element_side(
            array_of(truth.keypoints)[1],
            matched.truth,
            retain=chart.retain,
            confidence=None,
        ),
        _element_side(
            array_of(like)[1],
            matched.prediction,
            retain=chart.retain,
            confidence=record.scores,
        ),
        matched.matches,
        "keypoint_kind_series_distance",
        "distance_px",
    )
    return columns, pairing


def _box_side(record: BoxPrediction[object], *, retain: bool) -> tuple[Array, _Side]:
    """Keep the eligible box classes, parent series, and source geometry.

    Returns:
        The boxes and their side.
    """
    values, labels = boxes.box_slots(record)
    parents = None if record.series is None else array_of(record.series)[1]
    slots = {
        i: (label, -1 if parents is None else int(parents[i]))
        for i, label in labels.items()
    }
    return values, _element_side(values, slots, retain=retain, confidence=record.scores)


def _check_oracle(oracle: object, truth: object, parents: int | None) -> None:
    """Check the independent series associations at the truth box slots.

    Raises:
        ValueError: The associations do not name a series slot or -1.
    """
    xp, values = array_of(oracle)
    _, targets, _ = aligned_arrays(truth, values)
    if values.shape != targets.shape[:-1] or not xp.isdtype(values.dtype, "integral"):
        raise ValueError(
            "Legend oracle needs one integer association per original truth box"
        )
    if any(
        int(values[i]) < -1 or (parents is not None and int(values[i]) >= parents)
        for i in range(values.shape[0])
    ):
        raise ValueError("Legend oracle series must be a zero-based slot or -1")


def _box_quality(
    actual: Array, predicted: Array, truth: _Side, matches: Sequence[Match]
) -> tuple[types._ChartColumns[Measurement], dict[tuple[int, int], types._Scores]]:
    """Score the matched box quality by truth class.

    Returns:
        Columns with independent terms, and the scores of each pair.

    Raises:
        TypeError: A box metric does not give one score per box.
    """
    if not matches:
        return {}, {}
    xp, _ = array_of(actual)
    a = xp.stack([actual[i] for i, _, _ in matches], axis=0)
    b = xp.stack([predicted[j] for _, j, _ in matches], axis=0)
    labels = xp.asarray(
        [truth.slots[i][0] for i, _, _ in matches], dtype=xp.int64, device=a.device
    )
    columns: types._ChartColumns[Measurement] = {}
    pairs: dict[tuple[int, int], types._Scores] = {(i, j): {} for i, j, _ in matches}
    for name, metric in (
        ("iou", boxes.box_iou_score),
        ("center_error_px", boxes.box_center_error),
    ):
        values = metric(a, b, batch_axis=0, batch_reduction="none")
        if not isinstance(values, list):
            raise TypeError("Box metrics must give one score per box")
        terms = [report_scalar(value) for value in values]
        for (i, j, _), term in zip(matches, terms, strict=True):
            pairs[i, j][name] = term
        total = measured(
            Part(metric.reducer, metric.contributions(a, b, truth_labels=labels))
        )
        columns[f"boxes/{name}"] = replace(
            total, terms=tuple(term for term in terms if term is not None)
        )
    return columns, pairs


def _box_anchor(record: BoxPrediction[object] | None, oracle: object) -> Array:
    """Get an array in the namespace and device of the box predictions.

    Returns:
        The detector boxes, or no boxes beside the legend oracle.
    """
    if record is not None:
        return array_of(record.boxes)[1]
    xp, values = array_of(oracle)
    return xp.zeros((0, 4), dtype=xp.float32, device=values.device)


def _box_truth(
    chart: _ChartInputs, anatomy: Anatomy, options: BoxOptions, like: Array
) -> BoxPrediction[object]:
    """Put the original boxes beside the predictions.

    Returns:
        The truth record.
    """
    height, width = chart.sample.image.shape[:2]
    source = box_record(
        anatomy, options.classes, (0, 0, width, height), clip=options.clip
    )
    return BoxPrediction(
        _like(like, source.boxes, coordinates=True),
        labels=_like(like, source.labels),
        valid=_like(like, source.present),
        series=_like(like, source.series),
        in_frame=_like(like, source.in_frame),
    )


def _box_rankings(
    settings: MetricsSettings,
    classes: Sequence[str],
    truth: BoxPrediction[object],
    record: BoxPrediction[object],
) -> dict[float, dict[int, Contribution[Ranked] | None]]:
    """Rank each label once for the configured and reported IoU thresholds.

    Returns:
        Ranked matches by threshold and label.
    """
    levels = tuple(dict.fromkeys((*settings.box_iou_thresholds, 0.5, 0.75)))
    ticks = tuple(
        i
        for i, label in enumerate(classes)
        if label in ("x_tick_label", "y_tick_label")
    )
    rankings = boxes.box_rankings(
        truth,
        record,
        iou_thresholds=levels,
        tick_labels=ticks,
        tick_tolerance=settings.tick_tolerance,
    )
    return dict(zip(levels, rankings, strict=True))


def _legend_columns(
    chart: _ChartInputs,
    truth: BoxPrediction[object],
    rankings: Mapping[float, Mapping[int, Contribution[Ranked] | None]],
    *,
    links: tuple[tuple[int, int], ...],
    legend: tuple[int, ...],
) -> types._ChartColumns[Measurement]:
    """Score the series association of the detector and of the oracle.

    Returns:
        The association columns.
    """
    record, oracle = chart.record.boxes, chart.predictions.legend_oracle
    threshold = chart.settings.box_iou_thresholds[0]
    metric = boxes.legend_association_accuracy_score
    counts: dict[int, Contribution[Counts] | None] = {1: None}
    if record is not None and record.series is not None:
        counts = boxes.legend_counts(
            [rankings[threshold].get(i) for i in legend],
            truth.series,
            record.series,
            links,
        )
    columns = _shared("boxes", {"legend_association_accuracy": metric}, counts)
    if oracle is None:
        return columns
    contributions = metric.contributions(
        truth,
        replace(truth, series=oracle),
        series_pairs=links,
        iou_threshold=threshold,
        selected_labels=legend,
    )
    return columns | _shared(
        "boxes", {"oracle_legend_association_accuracy": metric}, contributions
    )


def _box_target(
    chart: _ChartInputs, links: tuple[tuple[int, int], ...] | None
) -> tuple[types._ChartColumns[Measurement], _Pairing | None]:
    """Score detector boxes, and the legend oracle apart from them.

    Returns:
        Box columns and the box pairing.
    """
    record, oracle = chart.record.boxes, chart.predictions.legend_oracle
    options = option_of(chart.definition.options, "boxes", BoxOptions)
    columns = _missing("boxes", _RECORD_COLUMNS["boxes"])
    anatomy = chart.sample.anatomy
    if anatomy is None or (record is None and oracle is None):
        return columns, None
    truth = _box_truth(chart, anatomy, options, _box_anchor(record, oracle))
    detected = record or BoxPrediction(
        array_of(truth.boxes)[1][:0], labels=array_of(truth.labels)[1][:0]
    )
    actual, truth_side = _box_side(truth, retain=chart.retain)
    predicted, side = _box_side(detected, retain=chart.retain)
    _check_slots(side.slots, len(options.classes), _parent_count(chart.record))
    legend = tuple(
        i
        for i, label in enumerate(options.classes)
        if label in ("legend_entry", "legend_sample")
    )
    if legend and oracle is not None:
        _check_oracle(oracle, truth.boxes, _parent_count(chart.record))
    rankings = (
        {}
        if record is None
        else _box_rankings(chart.settings, options.classes, truth, record)
    )
    if legend and links is not None:
        columns |= _legend_columns(chart, truth, rankings, links=links, legend=legend)
    if record is None:
        return columns, None
    scored, pairing = _detection_target(
        chart,
        rankings,
        boxes_found=(actual, predicted),
        sides=(truth_side, side),
        classes=options.classes,
    )
    return columns | scored, pairing


def _detection_target(
    chart: _ChartInputs,
    rankings: Mapping[float, Mapping[int, Contribution[Ranked] | None]],
    *,
    boxes_found: tuple[Array, Array],
    sides: tuple[_Side, _Side],
    classes: Sequence[str],
) -> tuple[types._ChartColumns[Measurement], _Pairing]:
    """Score the ranked detections and the quality of the matched boxes.

    Returns:
        Detection columns and the box pairing.
    """
    truth, prediction = sides
    scored = prediction.confidence is not None or not prediction.slots
    thresholds = chart.settings.box_iou_thresholds
    columns = _ranked_columns(rankings, classes, thresholds, scored=scored)
    # Quality uses the first configured threshold. It also works without scores.
    matches: list[Match] = [
        (item.match, item.slot, 0.0)
        for row in rankings[thresholds[0]].values()
        if row is not None
        for item in row.value.detections
        if item.match is not None
    ]
    quality, pair_scores = _box_quality(*boxes_found, truth, matches)
    pairing = _Pairing(truth, prediction, matches, "ranked_box", scores=pair_scores)
    return columns | quality, pairing


def _ranked_columns(
    rankings: Mapping[float, Mapping[int, Contribution[Ranked] | None]],
    classes: Sequence[str],
    thresholds: Sequence[float],
    *,
    scored: bool,
) -> types._ChartColumns[Measurement]:
    """Score AP and AR from the rankings at each IoU threshold.

    Args:
        rankings: Ranked matches by threshold and label.
        classes: Box class names in label order.
        thresholds: Configured IoU thresholds.
        scored: Whether the predictions have the confidence that AP needs.

    Returns:
        Detection columns.
    """
    rows = {
        level: ranked if scored else dict.fromkeys(ranked)
        for level, ranked in rankings.items()
    }
    ap, ar = boxes.box_average_precision_score, boxes.box_average_recall_score
    columns = _shared("boxes", {"ap50": ap}, rows[0.5]) | _shared(
        "boxes", {"ap75": ap}, rows[0.75]
    )
    for name, metric in (("ap", ap), ("ar", ar)):
        columns[f"boxes/{name}"] = measured(
            *(Part(metric.reducer, rows[level]) for level in thresholds)
        )
    for label in ("legend_entry", "legend_sample"):
        if label in classes:
            index = classes.index(label)
            columns[f"boxes/{label}_ap"] = measured(
                *(
                    Part(ap.reducer, {index: rows[level].get(index)})
                    for level in thresholds
                )
            )
    return columns


def _plot_eligible(record: BoxPrediction[object]) -> bool:
    """Check the shape and support of one plot area prediction.

    Returns:
        Whether the box is eligible.

    Raises:
        ValueError: The prediction is not one box.
    """
    xp, array = array_of(record.boxes)
    if array.shape not in ((4,), (1, 4)):
        raise ValueError("Plot area prediction needs exactly one box")
    valid, in_frame = (
        None if flags is None else xp.reshape(array_of(flags)[1], (1,))
        for flags in (record.valid, record.in_frame)
    )
    _, eligible = boxes.box_slots(
        replace(
            record,
            boxes=xp.reshape(array, (1, 4)),
            labels=xp.asarray([0], dtype=xp.int64, device=array.device),
            valid=valid,
            in_frame=in_frame,
        )
    )
    return bool(eligible)


def _plot_target(
    chart: _ChartInputs,
) -> tuple[types._ChartColumns[Measurement], _Pairing | None]:
    """Score the plot area in original source pixels.

    Returns:
        Plot columns and pairing.
    """
    record, plot = chart.record.plot_box, chart.sample.coordinates.plot_bounds
    if record is None:
        return {}, None
    columns = _missing("plot_box", _RECORD_COLUMNS["plot_box"])
    if plot is None:
        return columns, None
    eligible = _plot_eligible(record)
    xp, array = array_of(record.boxes)
    actual = _like(array, plot, coordinates=True)
    predicted = xp.reshape(array, (4,))
    if eligible:
        overlap, corners = boxes.box_iou_score, boxes.plot_area_corner_error
        columns |= _shared(
            "plot_box", {"iou": overlap}, overlap.contributions(actual, predicted)
        )
        columns |= _shared(
            "plot_box",
            {"corner_error_px": corners},
            corners.contributions(actual, predicted),
        )
    slots: dict[int, tuple[int | None, int | None]] = {0: (None, None)}
    truth, prediction = (
        _element_side(values[None], found, retain=chart.retain, confidence=None)
        for values, found in ((actual, slots), (predicted, slots if eligible else {}))
    )
    matches: list[Match] = [(0, 0, 0.0)] if eligible else []
    return columns, _Pairing(truth, prediction, matches, "aligned_plot_box")


def _frame_key(options: CoordinateOptions) -> tuple[str, str, str]:
    """Identify the coordinate convention apart from the loader field options.

    Returns:
        Frame, range, and pixel convention.
    """
    return options.frame, options.range, options.pixel


def _native_points(
    pairing: _Pairing,
    prediction: CurvePrediction[object] | KeypointPrediction[object],
    loaded: object,
    options: CoordinateOptions,
    frame: FrameContext,
) -> _Pairing:
    """Express loaded point targets in the original prediction frame.

    Returns:
        The pairing with its native target, if the split loads one.
    """
    if isinstance(prediction, CurvePrediction):
        if not isinstance(loaded, types.PointTarget):
            return pairing
        raw, values, valid = prediction.points, loaded.points, loaded.valid
    else:
        if not isinstance(loaded, types.KeypointTarget):
            return pairing
        raw, values, valid = prediction.keypoints, loaded.keypoints, loaded.present
    actual = _like(raw, values, coordinates=True)
    support = _like(raw, valid)
    if _frame_key(options) != _frame_key(prediction.options):
        source = points_to_source(actual, options, frame, valid=support)
        actual = points_from_source(source, prediction.options, frame, valid=support)
    declared = None if prediction.valid is None else array_of(prediction.valid)[1]
    native = _Native(actual, support, predicted_valid=declared)
    return replace(pairing, native=native, raw=array_of(raw)[1])


def _native_boxes(
    pairing: _Pairing,
    prediction: BoxPrediction[object],
    loaded: object,
    options: BoxOptions | PlotBoxOptions,
    frame: FrameContext,
) -> _Pairing:
    """Express loaded box targets in the convention of the raw boxes.

    Returns:
        The pairing with its native target, if the split loads one.
    """
    xp, raw = array_of(prediction.boxes)
    values, in_frame = loaded, None
    if isinstance(options, BoxOptions):
        if not isinstance(loaded, types.BoxTarget):
            return pairing
        values, in_frame = loaded.boxes, loaded.in_frame
    actual = xp.reshape(_like(raw, values, coordinates=True), (-1, 4))
    support = (
        _flags(actual, True, actual.shape[0])
        if in_frame is None
        else _like(actual, in_frame)
    )
    if (
        _frame_key(options) != _frame_key(prediction.options)
        or options.format != prediction.format
    ):
        source = boxes_to_source(
            actual, options, frame, format=options.format, valid=support
        )
        corners = points_from_source(
            xp.reshape(source, (-1, 2, 2)), prediction.options, frame
        )
        low = xp.minimum(corners[:, 0], corners[:, 1])
        high = xp.maximum(corners[:, 0], corners[:, 1])
        actual = xp.concat((low, high), axis=-1)
        if prediction.format != "dxdydwdh":
            actual = convert_boxes(actual, "xyxy", prediction.format)
    reference = None
    if prediction.format == "dxdydwdh" and prediction.reference is not None:
        reference = array_of(prediction.reference)[1]
    return replace(
        pairing,
        native=_Native(actual, support),
        raw=xp.reshape(raw, (-1, 4)),
        delta_reference=reference,
    )


def _native_geometry(
    chart: _ChartInputs, pairs: Mapping[str, _Pairing], loss_targets: Iterable[str]
) -> dict[str, _Pairing]:
    """Bind loaded native geometry to the matches that registered losses read.

    Returns:
        The updated pairings.
    """
    predictions = chart.predictions
    records = {
        "points": predictions.curves,
        "keypoints": predictions.keypoints,
        "boxes": predictions.boxes,
        "plot_box": predictions.plot_box,
    }
    names = [
        name
        for name in set(loss_targets) & records.keys() & pairs.keys()
        if records[name] is not None
    ]
    if not names:
        return {}
    row = chart.row
    values: Mapping[str, object] = (
        chart.definition.encode(row, split=row.source.split, canvas=chart.frame.canvas)
        if isinstance(row, Item)
        else row.fields
    )
    result = {}
    for name in names:
        record, options = records[name], chart.definition.options[name]
        if name not in values or record is None:
            continue
        if isinstance(record, BoxPrediction):
            if isinstance(options, BoxOptions | PlotBoxOptions):
                result[name] = _native_boxes(
                    pairs[name], record, values[name], options, chart.frame
                )
        elif isinstance(options, CoordinateOptions):
            result[name] = _native_points(
                pairs[name], record, values[name], options, chart.frame
            )
    return result


def _loss_scalar(value: object) -> float | None:
    """Read one real scalar or explicit missing value from a loss.

    Returns:
        The finite value, or None.

    Raises:
        TypeError: The value is not a scalar.
        ValueError: An array value is not one real scalar.
    """
    if isinstance(value, np.generic):
        value = np.asarray(value)
    if isinstance(value, Array):
        xp, array = array_of(value)
        if array.shape != () or not xp.isdtype(
            array.dtype, ("integral", "real floating")
        ):
            raise ValueError("Each instance loss must be one real scalar")
    elif value is not None and (
        isinstance(value, bool) or not isinstance(value, float | int)
    ):
        raise TypeError("Each instance loss must be a scalar or None")
    return report_scalar(value)


def _registered_loss(
    pairing: _Pairing, i: int, j: int, function: types._LossFunction
) -> float | None:
    """Score a matched pair on the raw native grid with its training support.

    Returns:
        The loss, or None without a compatible eligible target.
    """
    native, values = pairing.native, pairing.raw
    if native is None or values is None:
        return None
    _, targets = array_of(native.values)
    _, valid = array_of(native.valid)
    if i >= targets.shape[0]:
        return None
    if native.slots is not None:
        _, slots = array_of(native.slots)
        if i >= slots.shape[0] or not bool(slots[i]):
            return None
    actual, predicted = targets[i, ...], values[j, ...]
    if actual.shape != predicted.shape:
        return None
    xp, _, _ = aligned_arrays(actual, predicted)
    support = valid[i, ...]
    if native.predicted_valid is not None:
        support = support & native.predicted_valid[j, ...]
    if (reference := pairing.delta_reference) is not None:
        actual = convert_boxes(
            actual,
            "xyxy",
            "dxdydwdh",
            reference=reference if len(reference.shape) == 1 else reference[j],
        )
    if not bool(xp.any(support)):
        return None
    return _loss_scalar(function(actual, predicted, valid=support, reduction="none"))


def _training_terms(
    losses: Mapping[str, Mapping[str, InstanceLossBatch]], charts: int
) -> list[types._TrainingTerms]:
    """Check and index loss terms by their original batch-local references.

    Returns:
        The terms of each chart by target, loss name, and slot pair.

    Raises:
        TypeError: The values are not a one-dimensional array or sequence.
        ValueError: The values or pairs do not match the batch.
    """
    result: list[types._TrainingTerms] = [{} for _ in range(charts)]
    for target, metrics in losses.items():
        for name, batch in metrics.items():
            values = batch.values
            if isinstance(values, Array):
                if values.shape != (len(batch.pairs),):
                    raise ValueError("Instance loss needs one value per pair")
                values = tuple(array_of(values)[1][i] for i in range(len(batch.pairs)))
            if not isinstance(values, Sequence) or isinstance(values, str | bytes):
                raise TypeError(
                    "Instance loss values must be a one-dimensional array or sequence"
                )
            for chart in result:
                chart.setdefault(target, {})[name] = {}
            for (row, actual, predicted), value in zip(
                batch.pairs, values, strict=True
            ):
                if min(row, actual, predicted) < 0 or row >= charts:
                    raise ValueError(
                        "Instance loss pair is outside the batch or original slots"
                    )
                terms = result[row][target][name]
                if (actual, predicted) in terms:
                    raise ValueError("Duplicate instance loss pair")
                terms[actual, predicted] = _loss_scalar(value)
    return result


def _matching(keys: Iterable[str], target: str) -> list[str]:
    """Find the keys of a target, with or without a stride.

    Returns:
        The matching keys.
    """
    return [key for key in keys if target in (key, key.partition("@")[0])]


def _evaluation_losses(
    pairs: Mapping[str, _Pairing],
    losses: Mapping[str, Mapping[str, types._LossFunction]],
    *,
    chart: int,
    source: SourceRef,
    retain: bool,
) -> tuple[list[InstanceRow], types._ChartColumns[Measurement]]:
    """Score registered losses on the evaluation assignments.

    Returns:
        Instance rows, if retained, and the loss columns.
    """
    rows: list[InstanceRow] = []
    columns: types._ChartColumns[Measurement] = {}
    for target, pairing in pairs.items():
        registry = losses.get(target, losses.get(target.partition("@")[0], {}))
        terms = {
            (i, j): {
                name: _registered_loss(pairing, i, j, function)
                for name, function in registry.items()
            }
            for i, j, _ in (pairing.pairs if registry else ())
        }
        for name in registry:
            columns[f"{target}/eval/{name}"] = measured_terms(
                [value for row in terms.values() if (value := row[name]) is not None]
            )
        if retain:
            rows.extend(
                pairing.row(
                    chart,
                    source,
                    target,
                    status,
                    slots=(i, j),
                    value=value,
                    losses={} if i is None or j is None else terms.get((i, j), {}),
                )
                for status, i, j, value in pairing.results()
            )
    return rows, columns


def _training_losses(
    pairs: Mapping[str, _Pairing],
    training: types._TrainingTerms,
    *,
    chart: int,
    source: SourceRef,
    retain: bool,
) -> tuple[list[InstanceRow], types._ChartColumns[Measurement]]:
    """Keep supplied training values on their own original slot pairs.

    Returns:
        Instance rows, if retained, and the loss columns.

    Raises:
        ValueError: A training loss does not identify its pairing or slots.
    """
    rows: list[InstanceRow] = []
    columns: types._ChartColumns[Measurement] = {}
    for target, metrics in training.items():
        matching = _matching(pairs, target)
        if len(matching) > 1:
            raise ValueError(f"Training losses for {target} must name the stride")
        key = matching[0] if matching else target
        trained = pairs.get(key)
        links: dict[tuple[int, int], types._Scores] = {}
        for name, values in metrics.items():
            eligible = []
            for (i, j), value in values.items():
                if (
                    trained is None
                    or i >= trained.truth.size
                    or j >= trained.prediction.size
                ):
                    raise ValueError(
                        f"Instance loss pair is outside the original slots of {key}"
                    )
                usable = i in trained.truth.slots and j in trained.prediction.slots
                links.setdefault((i, j), {})[name] = value if usable else None
                if usable and value is not None:
                    eligible.append(value)
            columns[f"{key}/train/{name}"] = measured_terms(eligible)
        if retain and trained is not None:
            rows.extend(
                trained.row(
                    chart,
                    source,
                    key,
                    "matched"
                    if i in trained.truth.slots and j in trained.prediction.slots
                    else "unscored",
                    slots=(i, j),
                    losses=values,
                    policy="training",
                )
                for (i, j), values in links.items()
            )
    return rows, columns


def _unpaired_losses(
    names: Iterable[str],
    pairs: Mapping[str, _Pairing],
    losses: Mapping[str, Mapping[str, types._LossFunction]],
) -> types._ChartColumns[Measurement]:
    """Keep a loss column for a target that has no assignment on this chart.

    Returns:
        Unavailable loss columns.
    """
    known = {name.partition("/")[0] for name in names}
    return {
        f"{key}/eval/{name}": measured_terms(())
        for target, registry in losses.items()
        for key in sorted(set(_matching(known, target) or [target]) - pairs.keys())
        for name in registry
    }


def _labels(
    sample: Sample, source: SourceRef, present: HostArray
) -> dict[str, str | int | bool | None]:
    """Read the chart labels from stored generator evidence.

    Returns:
        Labels by name.
    """
    metadata = sample.metadata
    anatomy, relations = sample.anatomy, metadata.get("relationships")
    coverage, visible = sample.maps.get("coverage"), sample.maps.get("visible_coverage")
    markers = [
        stroke.get("marker")
        for path in sample.paths_for_targets
        if isinstance(stroke := path.attributes.get("stroke"), dict)
    ]
    crossings = None
    if isinstance(relations, list):
        crossings = sum(
            int(count)
            for link in relations
            if isinstance(link, dict)
            and link.get("kind") == "crosses"
            and isinstance(count := link.get("count"), int)
        )
    return {
        "split": source.split,
        "subset": _label(metadata.get("subset")),
        "series_count": int(present.sum()),
        "quality": _label(metadata.get("quality")),
        "crossings": crossings,
        "occlusion": bool((coverage > visible).any())
        if coverage is not None and visible is not None
        else None,
        "markers": any(marker not in ("None", "", " ", None) for marker in markers)
        if markers
        else None,
        "legend": anatomy.legend is not None if anatomy is not None else None,
        "presentation": _label(metadata.get("presentation")),
        "scene_case": _label(metadata.get("scene_case")),
    }


def _label(value: object) -> str | int | bool | None:
    """Keep scalar metadata that supports equality grouping.

    Returns:
        The value, or None.
    """
    return value if isinstance(value, (str, int, bool)) else None


def _observations(sample: Sample) -> dict[int, tuple[tuple[float, float], ...]]:
    """Keep each source series' observed data-coordinate pairs.

    Returns:
        Pairs by one-based series ID.
    """
    return {
        series.id: tuple(
            (float(x), float(y)) for x, y in series.observations_data[series.observed]
        )
        for series in sample.paths_for_targets
    }
