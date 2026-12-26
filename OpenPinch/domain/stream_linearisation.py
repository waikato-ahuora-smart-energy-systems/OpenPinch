"""Generate piecewise-linear approximations for non-linear thermodynamic streams."""

from functools import lru_cache
from typing import Any, List

import numpy as np
from scipy.optimize import NonlinearConstraint, minimize

__all__ = [
    "align_temperature_heat_profiles",
    "build_segmented_stream_from_profile",
    "get_piecewise_data_points",
    "get_piecewise_linearisation_for_streams",
    "normalise_temperature_heat_profile",
    "segment_profile_points",
]

# Well above the rounding in a cumulative duty fraction (about 1e-15) and far below
# any duty a real segment carries.
_COINCIDENT_DUTY_FRACTION = 1e-9


################################################################################
# Public API
################################################################################


def get_piecewise_linearisation_for_streams(
    streams: List[Any],
    t_h_data: list,
    dt_diff_max: float = 0.1,
) -> dict[str, list[list[list[float]]]]:
    """Generate piecewise-linear T-H profiles for non-linear streams."""
    if len(streams) != len(t_h_data):
        raise ValueError(
            "Piecewise linearisation failed due to a different number of "
            "streams and temperature-enthalpy datasets."
        )

    return_data: dict[str, list[list[list[float]]]] = {"t_h_points": []}

    # Create and Linearize stream
    for index, s in enumerate(streams):
        is_hot_stream = s.supply_temperature > s.target_temperature
        curve_points = t_h_data[index]
        mask_points = get_piecewise_data_points(
            curve=curve_points, dt_diff_max=dt_diff_max, is_hot_stream=is_hot_stream
        )
        return_data["t_h_points"].append(mask_points.tolist())

    return return_data


def normalise_temperature_heat_profile(
    profile,
    *,
    is_hot_stream: bool,
    minimum_temperature_span: float = 0.01,
) -> np.ndarray:
    """Preserve profile order while enforcing the sensible-stream span convention."""
    points = np.asarray(profile, dtype=float).copy()
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ValueError("A temperature-heat profile requires at least two points.")
    if not np.isfinite(points).all():
        raise ValueError("Temperature-heat profile points must be finite.")
    if minimum_temperature_span <= 0.0:
        raise ValueError("minimum_temperature_span must be positive.")
    heat_steps = np.diff(points[:, 0])
    if np.any(heat_steps == 0.0) or not np.all(
        np.sign(heat_steps) == np.sign(heat_steps[0])
    ):
        raise ValueError("Profile heat coordinates must be strictly monotonic.")

    direction = -1.0 if is_hot_stream else 1.0
    directed = direction * points[:, 1]
    total_span = directed[-1] - directed[0]
    if total_span <= 0.0:
        directed[-1] = directed[0] + minimum_temperature_span * (len(points) - 1)
        total_span = directed[-1] - directed[0]
    step = min(minimum_temperature_span, total_span / (len(points) - 1))
    previous = directed[0]
    for index in range(1, len(points) - 1):
        lower = previous + step
        upper = directed[-1] - step * (len(points) - 1 - index)
        directed[index] = np.clip(directed[index], lower, upper)
        previous = directed[index]
    points[:, 1] = direction * directed
    return points


def align_temperature_heat_profiles(profiles) -> tuple[np.ndarray, ...]:
    """Interpolate period profiles onto their union cumulative-duty-fraction grid.

    Every period gets the same number of points, each on its own profile. A
    breakpoint that is not a period's own slides along that period's straight
    piece as far as needed for each segment to span at least
    ``MIN_SEGMENT_SPAN``, so periods breaking a hair apart do not leave a
    segment a stream refuses. Where a piece is too narrow for the segments cut
    into it, the breakpoint whose removal moves its own periods' profiles
    least is dropped, until every piece holds its segments.
    """
    prepared: list[tuple[np.ndarray, np.ndarray]] = []
    breakpoints: list[np.ndarray] = []
    for profile in profiles:
        points = np.asarray(profile, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
            raise ValueError(
                "Every period profile requires at least two [heat, temperature] points."
            )
        if not np.isfinite(points).all():
            raise ValueError("Temperature-heat profile points must be finite.")
        heat_steps = np.diff(points[:, 0])
        if np.any(heat_steps == 0.0) or not np.all(
            np.sign(heat_steps) == np.sign(heat_steps[0])
        ):
            raise ValueError("Profile heat coordinates must be strictly monotonic.")
        increments = np.abs(heat_steps)
        cumulative = np.concatenate(([0.0], np.cumsum(increments)))
        fractions = cumulative / cumulative[-1]
        prepared.append((points, fractions))
        breakpoints.append(fractions)

    if not prepared:
        raise ValueError("At least one period profile is required.")
    union = np.unique(np.concatenate(breakpoints))
    # Periods often share a breakpoint whose fractions differ only by rounding;
    # kept apart, the pair would map to a zero-duty segment. The last fraction is
    # always 1.0, restored in case a neighbour stood in for it.
    kept = [union[0]]
    for fraction in union[1:]:
        if fraction - kept[-1] > _COINCIDENT_DUTY_FRACTION:
            kept.append(fraction)
    kept[-1] = 1.0
    union = np.asarray(kept)
    owned = [_owned_breakpoints(union, fractions) for _points, fractions in prepared]
    while True:
        temperatures = [
            _corner_interp(union, own, fractions, points[:, 1])
            for (points, fractions), own in zip(prepared, owned)
        ]
        crowded = [
            index
            for own, period_temperatures in zip(owned, temperatures)
            for index in _crowded_breakpoints(own, period_temperatures)
        ]
        if not crowded:
            break
        # A straight piece too narrow for the segments cut into it: drop the
        # breakpoint whose removal moves its own periods' profiles least.
        drop = min(
            crowded,
            key=lambda index: _drop_cost(index, union, owned, temperatures),
        )
        union = np.delete(union, drop)
        owned = [np.delete(own, drop) for own in owned]
    aligned = []
    for (points, fractions), own, period_temperatures in zip(
        prepared, owned, temperatures
    ):
        positions = _spread_free_breakpoints(union, own, period_temperatures)
        # Heat is linear in the duty fraction along the whole profile.
        heat = np.interp(positions, fractions, points[:, 0])
        temperature = np.interp(positions, union[own], period_temperatures[own])
        aligned.append(np.column_stack((heat, temperature)))
    return tuple(aligned)


def _corner_interp(
    union: np.ndarray, owned: np.ndarray, fractions: np.ndarray, values: np.ndarray
) -> np.ndarray:
    """A profile's values at the union, straight between its kept own breakpoints."""
    corners = union[owned]
    return np.interp(union, corners, np.interp(corners, fractions, values))


def _crowded_breakpoints(owned: np.ndarray, temperatures: np.ndarray) -> list[int]:
    """Free breakpoints on a straight piece too narrow for its segments."""
    from .configuration import MIN_SEGMENT_SPAN

    corners = np.flatnonzero(owned)
    crowded: list[int] = []
    for start, end in zip(corners[:-1], corners[1:]):
        span = abs(temperatures[end] - temperatures[start])
        # The same rounding allowance a segment's own span check gives.
        if end - start > 1 and span < (end - start) * MIN_SEGMENT_SPAN * (1 - 1e-9):
            crowded.extend(range(start + 1, end))
    return crowded


def _drop_cost(index: int, union, owned, temperatures) -> float:
    """How far dropping a breakpoint moves the profiles it belongs to, in K."""
    cost = 0.0
    for own, period_temperatures in zip(owned, temperatures):
        if own[index]:
            rest = own.copy()
            rest[index] = False
            chord = np.interp(union[index], union[rest], period_temperatures[rest])
            cost = max(cost, abs(period_temperatures[index] - chord))
    return cost


def _owned_breakpoints(union: np.ndarray, fractions: np.ndarray) -> np.ndarray:
    """Which union breakpoints are one profile's own (or its end points)."""
    owned = np.zeros(len(union), dtype=bool)
    indices = np.searchsorted(union, fractions, side="right") - 1
    owned[np.clip(indices, 0, len(union) - 1)] = True
    owned[[0, -1]] = True
    return owned


def _spread_free_breakpoints(
    union: np.ndarray, owned: np.ndarray, temperatures: np.ndarray
) -> np.ndarray:
    """One profile's positions for the union breakpoints, as duty fractions.

    A breakpoint that is not the profile's own lies on one of its straight
    pieces, so it may slide along that piece without changing the profile;
    each is moved only as far as needed for every segment of the piece to
    span at least ``MIN_SEGMENT_SPAN``.
    """
    from .configuration import MIN_SEGMENT_SPAN

    positions = union.copy()
    corners = np.flatnonzero(owned)
    for start, end in zip(corners[:-1], corners[1:]):
        pieces = end - start
        span = abs(temperatures[end] - temperatures[start])
        if pieces == 1:
            continue
        step = MIN_SEGMENT_SPAN / span
        width = union[end] - union[start]
        previous = 0.0
        for offset, index in enumerate(range(start + 1, end), start=1):
            share = (union[index] - union[start]) / width
            share = min(max(share, previous + step), 1.0 - step * (pieces - offset))
            positions[index] = union[start] + share * width
            previous = share
    return positions


def build_segmented_stream_from_profile(
    *,
    name: str,
    profile,
    heat_scale: float = 1.0,
    heat_unit: str = "kW",
    is_hot_stream: bool,
    minimum_temperature_span: float = 0.01,
    **stream_kwargs,
):
    """Build one parent :class:`Stream` from an ordered linearised profile."""
    from .stream import Stream

    return Stream.from_temperature_heat_profile(
        name=name,
        points=segment_profile_points(
            profile,
            is_hot_stream=is_hot_stream,
            minimum_temperature_span=minimum_temperature_span,
        ),
        heat_scale=heat_scale,
        heat_unit=heat_unit,
        **stream_kwargs,
    )


def segment_profile_points(
    profile,
    *,
    is_hot_stream: bool,
    minimum_temperature_span: float = 0.01,
) -> np.ndarray:
    """The segment end points of a linearised profile, repeated heats dropped."""
    raw_points = np.asarray(profile, dtype=float)
    if raw_points.ndim != 2 or raw_points.shape[1] != 2 or len(raw_points) < 2:
        raise ValueError("A temperature-heat profile requires at least two points.")
    keep = np.concatenate(
        ([True], np.abs(np.diff(raw_points[:, 0])) > np.finfo(float).eps)
    )
    return normalise_temperature_heat_profile(
        raw_points[keep],
        is_hot_stream=is_hot_stream,
        minimum_temperature_span=minimum_temperature_span,
    )


def get_piecewise_data_points(
    curve: list,
    is_hot_stream: bool,
    dt_diff_max: float = 0.1,
) -> np.array:
    """
    Perform piecewise linearisation with the Ramer-Douglas-Peucker algorithm.

    :param curve: Numpy array of plot points for th curve
    :param dt_diff_max: Maximum allowed temperature differential tolerance
    :returns: Numpy array of new curve points
    """
    curve = np.array(curve)
    return _linearised(
        curve.tobytes(), curve.dtype.str, curve.shape, is_hot_stream, dt_diff_max
    ).copy()


################################################################################
# Helper functions
################################################################################


@lru_cache(maxsize=4096)
def _linearised(
    points: bytes,
    dtype: str,
    shape: tuple[int, ...],
    is_hot_stream: bool,
    dt_diff_max: float,
) -> np.ndarray:
    """A curve's breakpoints, remembered: a heat pump search meets each
    condenser curve at several duties."""
    curve = np.frombuffer(points, dtype=dtype).reshape(shape)
    try:
        return _get_piecewise_breakpoints(
            curve=curve, epsilon=dt_diff_max, is_hot_stream=is_hot_stream
        )
    except (FloatingPointError, RuntimeError, ValueError):
        try:
            return _rdp(
                curve=curve,
                epsilon=dt_diff_max,
            )
        except (FloatingPointError, RuntimeError, ValueError) as exc:
            raise ValueError("Piecewise linearisation failed.") from exc


def _rdp(curve: np.array, epsilon: float) -> np.array:
    """
    Linearize and simplify a curve using the Ramer-Douglas-Peucker (_rdp) algorithm.

    :param curve: Array of points (N, 2).
    :param epsilon: Maximum allowed temperature difference from the chord at
        the same heat, in the curve's temperature unit.
    :returns: Simplified array of points.
    """
    n = len(curve)
    indices = np.ones(n, dtype=bool)
    stack = [[0, n - 1]]

    while stack:
        start, end = stack.pop()
        if end - start < 2:
            continue
        line_vector = curve[end] - curve[start]
        line_length = np.linalg.norm(line_vector)

        if line_length == 0:
            continue

        # Get the point furthest from the chord, in temperature: the
        # distance in the heat-temperature plane mixed kW with K, so at small
        # duties the tolerance was no temperature tolerance (review finding
        # 16). A chord with no heat span keeps the perpendicular distance.
        heat, temperature = (curve[start + 1 : end] - curve[start]).T
        if abs(line_vector[0]) > np.finfo(float).eps * max(
            1.0, abs(curve[start][0]), abs(curve[end][0])
        ):
            distance = np.abs(temperature - line_vector[1] * heat / line_vector[0])
        else:
            # Use a determinant form to avoid NumPy 2D cross deprecation.
            distance = (
                np.abs(line_vector[0] * temperature - line_vector[1] * heat)
                / line_length
            )
        furthest = int(np.argmax(distance))
        index = start + 1 + furthest

        # Split if distance > epsilon (dt_diff_max)
        if distance[furthest] > epsilon:
            stack.append([start, index])
            stack.append([index, end])
        else:
            indices[start + 1 : end] = False

    return curve[indices]


def _refine_pw_points_for_heating_or_cooling(
    curve: np.array, pw_points: np.array, eps_lb: float = 0.0, hot_stream: bool = True
) -> np.array:
    """
    Refine a piecewise T-h approximation to preserve hot/cold stream integrity.

    :param curve: Array of points (N, 2).
    :param eps_lb: Maximum allowed hot or cold stream violation.
    :param hot_stream: True if the stream is hot, False if the stream is cold.
    :returns: Simplified array of points, maximum error.
    """
    # np.interp needs increasing heat; refine in that order and hand the
    # points back in the caller's order.
    curve = np.asarray(curve, dtype=float)
    pw_points = np.asarray(pw_points, dtype=float)
    reversed_order = pw_points[-1, 0] < pw_points[0, 0]
    curve = curve[np.argsort(curve[:, 0], kind="stable")]
    pw_points = pw_points[np.argsort(pw_points[:, 0], kind="stable")]

    # Remove the first and last points because they are fixed
    # Convert 2d array to 1d array
    x0 = pw_points[1:-1].flatten()

    heat, temperature = curve[:, 0], curve[:, 1]

    def delta_pw_and_data(x):
        """Return the difference between the data and the piecewise points."""
        inner = x.reshape(-1, 2)
        nodes = np.vstack((pw_points[0], inner, pw_points[-1]))
        return np.interp(heat, nodes[:, 0], nodes[:, 1]) - temperature

    # The curve lies on one side of the piecewise points, within eps_lb.
    worst = np.max if hot_stream else np.min
    bounds = (-np.inf, eps_lb) if hot_stream else (-eps_lb, np.inf)

    def con(x):
        return worst(delta_pw_and_data(x))

    def obj(x):
        """Return the L2 norm between the data and the piecewise points."""
        return np.sum(np.square(delta_pw_and_data(x)))

    differences = _SharedForwardDifferences(delta_pw_and_data)

    def con_jac(x):
        return differences(x, lambda delta: worst(delta, axis=-1))

    def obj_jac(x):
        return differences(x, lambda delta: np.sum(np.square(delta), axis=-1))

    # Perform the optimisation
    res = minimize(
        fun=obj,
        x0=x0,
        jac=obj_jac,
        constraints=NonlinearConstraint(con, *bounds, jac=con_jac),
        method="SLSQP",
        tol=1e-6,
    )
    x = res.x
    refined_pw_points = np.vstack((pw_points[0], x.reshape(-1, 2), pw_points[-1]))
    # The search does not hold the heat coordinates in order: one that moves
    # them past each other (or out of the profile) is no linearisation, and
    # the simplified points stand (review finding 16).
    if not (np.all(np.isfinite(x)) and np.all(np.diff(refined_pw_points[:, 0]) > 0.0)):
        x = x0
        refined_pw_points = pw_points
    if reversed_order:
        refined_pw_points = np.flipud(refined_pw_points)
    return refined_pw_points, np.max(np.abs(delta_pw_and_data(x)))


class _SharedForwardDifferences:
    """Forward-difference gradients of several measures of one vector function.

    The objective and the constraint of the refinement are both read off the
    same differences, so one set of perturbed evaluations serves both. The
    steps are those SciPy's SLSQP takes by default.
    """

    def __init__(self, function):
        self._function = function
        self._x = None

    def __call__(self, x: np.ndarray, measure) -> np.ndarray:
        """Return the gradient of ``measure(function(x))`` at ``x``."""
        if self._x is None or not np.array_equal(x, self._x):
            step = np.sqrt(np.finfo(float).eps)
            steps = np.full(x.size, step)
            lost = (x + steps) - x == 0.0
            steps[lost] = (step * np.where(x >= 0.0, 1.0, -1.0) * np.abs(x))[lost]
            self._steps = (x + steps) - x
            self._base = self._function(x)
            self._perturbed = np.array(
                [self._function(point) for point in x + np.diag(steps)]
            )
            self._x = x.copy()
        return (measure(self._perturbed) - measure(self._base)) / self._steps


def _get_piecewise_breakpoints(
    curve: np.array, epsilon: float, is_hot_stream: bool = True
) -> np.array:
    """
    Get piecewise breakpoints using RDP plus an integrity refinement step.

    :param curve: Array of points (N, 2).
    :param epsilon: Maximum allowed perpendicular distance for simplification.
    :param hot_stream: True if the stream is hot, False if the stream is cold.
    :returns: Simplified array of breakpoints that define the piecewise linearisation.
    """
    for _ in range(10):
        pw_points = _rdp(curve, epsilon=epsilon)

        if len(pw_points) > 10:
            pw_points, max_err = _refine_pw_points_for_heating_or_cooling(
                curve, pw_points, epsilon / 10, is_hot_stream
            )
        else:
            break

        if max_err > epsilon:
            epsilon = epsilon * 0.9
        else:
            break

    return pw_points
