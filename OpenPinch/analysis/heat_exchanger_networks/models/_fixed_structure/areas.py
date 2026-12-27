"""Common, installed and retrofit areas, and the means that size them."""

from __future__ import annotations

from ....heat_transfer import chen_lmtd, log_mean_temperature_difference
from .common import (
    _numeric,
)
from .slices import (
    _design_slice_area,
)


def cube_root_lmtd(theta_1, theta_2):
    """Underwood's cube-root mean ``((theta_1**(1/3) + theta_2**(1/3)) / 2)**3``.

    Closer to the exact LMTD than Chen's for uneven ends: at end approaches
    20 K and 1 K it is 1.0 % over the exact 6.342 K where Chen's is 6.3 %
    under. An installed-area cap with no design point to calibrate it uses
    this (review finding 43).
    """

    return ((theta_1 ** (1 / 3) + theta_2 ** (1 / 3)) / 2) ** 3


def _unit_terms(owner, side: str, index: int):
    """One unit's duty, U and end approaches in every period."""

    duty, coefficient, theta = (
        (owner.q_r, owner.recovery_U, owner.theta_r)
        if side == "recovery"
        else (owner.q_u, owner.utility_U, owner.theta_u)
    )
    periods = range(owner.N_periods)
    return (
        [duty[n][index] for n in periods],
        [coefficient[n][index] for n in periods],
        [theta[n][index] for n in periods],
    )


def _common_area(
    owner, name: str, duties, coefficients, thetas, enhancement: float = 1.0
):
    """One area for a unit, at least what every period needs.

    With one period the area is the Chen-LMTD expression itself. With several
    periods it is a variable bounded below by each period's requirement, so
    periods that need less area run with a bypass. A period whose area is
    sized by slices (``_slice_area``) needs the slices' sum instead. An
    enhanced unit's coefficients are ``enhancement`` times their base value.
    """

    slices = owner.slice_areas
    if enhancement != 1.0:
        coefficients = [enhancement * coefficient for coefficient in coefficients]
        slices = {key: area / enhancement for key, area in slices.items()}

    def needed(n: int):
        sliced = slices.get((name, n))
        if sliced is not None:
            return sliced
        return duties[n] / (coefficients[n] * chen_lmtd(*thetas[n]))

    if owner.N_periods == 1:
        return owner._intermediate(needed(0), name)
    start = max(
        _numeric(duties[n]) / (coefficients[n] * _start_lmtd(thetas[n]))
        for n in range(owner.N_periods)
    )
    area = owner._var(name, start, 0.0, None)
    for n in range(owner.N_periods):
        if (name, n) in slices:
            owner._at_least(area, slices[(name, n)])
        else:
            owner._at_least(area * coefficients[n] * chen_lmtd(*thetas[n]), duties[n])
    return area


def _design_factor(point, coefficient: float) -> float:
    """Installed-area capacity factor at a unit's design point (1 without)."""

    if point is None:
        return 1.0
    duty, theta_1, theta_2, required = point[:4]
    if duty <= 0.0 or min(theta_1, theta_2) <= 0.0:
        return 1.0
    mean = cube_root_lmtd(theta_1, theta_2)
    if required:
        return duty / (float(coefficient) * mean) / float(required)
    return log_mean_temperature_difference(theta_1, theta_2) / mean


def _slice_factor(owner, unit, n: int, point) -> float:
    """A slice cap's factor at a unit's design point: its recorded slice
    area (exact LMTD) over the area the solver's own slices give there
    (``_design_slice_area``), so the installed area carries the design duty
    and no more; 1 without a recorded slice area or a geometry to rebuild."""

    if point is None or len(point) < 10 or not point[3]:
        return 1.0
    sized = _design_slice_area(owner, unit, n, point)
    if sized is None or sized <= 0.0:
        return 1.0
    return float(point[3]) / sized


def _cap_installed(
    owner, capacity, design, duties, coefficients, thetas, slices=None, unit=None
) -> list:
    """The unit's duty in every period fits ``capacity`` (an area).

    Returns each period's cap with its slope in area, as ``(constraint,
    factor, thetas, mean)``: the cap's left side grows by ``factor *
    mean(*thetas)`` per m2. ``mean`` is the cube-root mean
    (``cube_root_lmtd``), which a design point scales to the exact mean
    there: Chen's, scaled so, was 13 % short of the exact mean once a unit
    enlarged at even ends ran at 119 and 2.4 K. A period with a slice area
    (``slices``, from ``_slice_area``) caps that area times its design factor
    instead, ``capacity >= factor * slices[n]`` (``_slice_factor`` of
    ``unit``, a ``(side, index)``), returned with ``thetas`` ``None``.
    """

    caps = []
    for n in range(owner.N_periods):
        sliced = None if slices is None else slices[n]
        if sliced is not None:
            factor = (
                1.0 if unit is None else _slice_factor(owner, unit, n, design.get(n))
            )
            caps.append(
                (owner._at_least(capacity, factor * sliced), factor, None, chen_lmtd)
            )
            continue
        factor = _design_factor(design.get(n), coefficients[n]) * coefficients[n]
        carried = capacity * factor * cube_root_lmtd(*thetas[n])
        constraint = owner._at_least(carried, duties[n])
        caps.append((constraint, factor, thetas[n], cube_root_lmtd))
    return caps


def _common_areas(owner) -> None:
    """One area per exchanger, at least what every period needs."""

    owner.area_r = [
        _common_area(
            owner,
            f"ar{r}",
            *_unit_terms(owner, "recovery", r),
            float(owner.spec.enhanced_recovery.get(r, 1.0)),
        )
        for r in range(len(owner.spec.recovery))
    ]
    owner.area_u = [
        _common_area(
            owner,
            f"au{e}",
            *_unit_terms(owner, "utility", e),
            float(owner.spec.enhanced_utilities.get(e, 1.0)),
        )
        for e in range(len(owner.spec.utilities))
    ]


# The rating cap widens each installed area by this share: a unit rated at
# exactly its design area runs at its cap with no slack, which Ipopt can find
# infeasible. Verification accepts areas 1e-4 short, far wider.
_RATING_SLACK = 1e-6


def _installed_areas(owner) -> None:
    """Each exchanger's installed area caps its duty in every period."""

    owner.rating_terms = {}
    # A rating's ``area_tolerance`` widens every installed area, as a
    # retrofit's does its existing units'.
    widen = (1.0 + _RATING_SLACK) * (
        1.0 + float(getattr(owner.spec, "area_tolerance", 0.0) or 0.0)
    )

    def installed(side, areas, points, count, enhanced):
        fixed = []
        tag = "ar" if side == "recovery" else "au"
        for e in range(count):
            area = float(areas[e])
            # An enhanced unit (tube inserts) carries its factor times the
            # duty its area would, as in the retrofit that chose it.
            caps = _cap_installed(
                owner,
                area * widen * float(enhanced.get(e, 1.0)),
                points.get(e, {}),
                *_unit_terms(owner, side, e),
                slices=[
                    owner.slice_areas.get((f"{tag}{e}", n))
                    for n in range(owner.N_periods)
                ],
                unit=(side, e),
            )
            # Per period, the cap's factor per m2 and end approaches, to
            # compare with verification's exact sizing (``rating_allowances``).
            owner.rating_terms[(side, e)] = [
                (factor, thetas, mean) for _constraint, factor, thetas, mean in caps
            ]
            fixed.append(area)
        return fixed

    spec = owner.spec
    owner.area_r = installed(
        "recovery",
        spec.recovery_areas,
        spec.recovery_design_points,
        len(spec.recovery),
        spec.enhanced_recovery,
    )
    owner.area_u = installed(
        "utility",
        spec.utility_areas,
        spec.utility_design_points,
        len(spec.utilities),
        spec.enhanced_utilities,
    )


def existing_unit_limit(owner, installed: float, added, enhancement: float):
    """The area an existing unit's caps hold in a retrofit: ``installed`` m2
    widened by the rating's slack and ``spec.area_tolerance``, with what the
    retrofit ``added``, times the unit's ``enhancement`` factor."""

    widen = (1.0 + _RATING_SLACK) * (1.0 + float(owner.spec.area_tolerance))
    return (installed * widen + added) * enhancement


def _retrofit_areas(owner) -> None:
    """Existing units keep their installed areas; new units are sized.

    A unit with an installed area (an existing unit) is capped at that area
    widened by ``spec.area_tolerance``; an enlargeable one adds a free added
    area to the cap. A unit without one (a new unit) gets a common design
    area, all of it added. The objective prices every added area. The
    installed area takes the rating's slack too (``_RATING_SLACK``), so a
    designed network retrofits at its exact areas.
    """

    widen = (1.0 + _RATING_SLACK) * (1.0 + float(owner.spec.area_tolerance))
    fraction = owner.spec.max_added_area_fraction
    owner.area_caps = {}
    owner.rating_terms = {}
    if hasattr(owner.m, "import_duals"):
        owner.m.import_duals()

    def unit(side, tag, index, areas, points, enlargeable):
        terms = _unit_terms(owner, side, index)
        if index not in areas:
            area = _common_area(owner, f"{tag}{index}", *terms)
            return area, area
        installed = float(areas[index])
        cap = None if fraction is None else float(fraction) * installed
        added = (
            owner._var(f"d{tag}{index}", 0.0, 0.0, cap) if index in enlargeable else 0.0
        )
        enhancement = float(
            (
                owner.spec.enhanced_recovery
                if side == "recovery"
                else owner.spec.enhanced_utilities
            ).get(index, 1.0)
        )
        limit = existing_unit_limit(owner, installed, added, enhancement)
        caps = _cap_installed(
            owner,
            limit,
            points.get(index, {}),
            *terms,
            slices=[
                owner.slice_areas.get((f"{tag}{index}", n))
                for n in range(owner.N_periods)
            ],
            unit=(side, index),
        )
        # Per period, the cap's factor per m2 (design calibration times U)
        # and end approaches, to compare with verification's sizing.
        owner.rating_terms[(side, index)] = [
            (factor, thetas, mean) for _constraint, factor, thetas, mean in caps
        ]
        # The value of installed area counts its widening and enhancement. A
        # slice cap (``thetas`` ``None``) holds its factor on the slices'
        # side, so its slope in installed area leaves the factor out.
        owner.area_caps[(side, index)] = [
            (
                constraint,
                (1.0 if thetas is None else factor) * widen * enhancement,
                thetas,
                mean,
            )
            for constraint, factor, thetas, mean in caps
        ]
        return installed, added

    spec = owner.spec
    recovery = [
        unit(
            "recovery",
            "ar",
            r,
            spec.recovery_areas,
            spec.recovery_design_points,
            spec.enlargeable_recovery,
        )
        for r in range(len(spec.recovery))
    ]
    utilities = [
        unit(
            "utility",
            "au",
            e,
            spec.utility_areas,
            spec.utility_design_points,
            spec.enlargeable_utilities,
        )
        for e in range(len(spec.utilities))
    ]
    owner.area_r = [area for area, _added in recovery]
    owner.added_area_r = [added for _area, added in recovery]
    owner.area_u = [area for area, _added in utilities]
    owner.added_area_u = [added for _area, added in utilities]


def _start_lmtd(thetas) -> float:
    theta_1, theta_2 = (_numeric(theta) for theta in thetas)
    return max(chen_lmtd(max(theta_1, 1e-6), max(theta_2, 1e-6)), 1e-6)
