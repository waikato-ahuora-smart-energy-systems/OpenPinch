"""Zone data structure capturing nested scopes and their thermal targets."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Optional

from .configuration import Configuration
from .enums import ZoneType
from .stream_collection import StreamCollection
from .stream_value_state import resolve_period_weights
from .targets import BaseTargetModel

if TYPE_CHECKING:
    from .stream import Stream


def written_zones(zones: Sequence[Zone]) -> list[Zone]:
    """``zones`` without those that were made for the streams of a zone, where
    the case writes any of them itself."""
    return [zone for zone in zones if not zone.made_for_streams] or list(zones)


def find_zones(zones: Sequence[Zone], selector: str) -> list[Zone]:
    """The zones of a case that ``selector`` fits: by address, else by address
    under the top zone, else by name.

    So a process that holds a zone of its own name is found by that name, and
    one that the case writes before one made for the streams of a zone. The
    result holds more than one where the case gives a name twice.
    """
    for fits in (
        lambda zone: zone.address == selector,
        lambda zone: zone.address.partition("/")[2] == selector,
        lambda zone: zone.name == selector,
    ):
        found = [zone for zone in zones if fits(zone)]
        if found:
            return written_zones(found)
    return []


def is_made_below_the_top(zone: Zone) -> bool:
    """Whether ``zone`` was made for the streams of a zone below the top one.

    Those streams are in no process of the case. On the top zone they are one,
    as in a case without a zone tree.
    """
    parent = zone.parent_zone
    return zone.made_for_streams and parent is not None and bool(parent.parent_zone)


class Zone:
    """Hierarchical analysis boundary containing streams, utilities, and targets.

    Zones form the backbone of the in-memory OpenPinch model. Each zone can own
    process streams, utility streams, solved targets, generated graphs, and
    nested child zones. Direct and indirect integration routines progressively
    populate this structure as the analysis moves from local process scopes up
    to site-style aggregation.
    """

    def __init__(
        self,
        name: str = "Zone",
        type: str = ZoneType.P.value,
        config: Optional[Configuration] = None,
        parent_zone: "Zone" = None,
    ):
        """Initialise an empty zone with stream, target, and graph containers."""
        # === Metadata ===
        self._name = name
        self._type = type
        self._config = config or Configuration()
        self._parent_zone = parent_zone
        self._dt_cont_multiplier = (
            parent_zone.dt_cont_multiplier
            if hasattr(parent_zone, "dt_cont_multiplier")
            else 1.0
        )
        self._active_state_name = None
        self._lock_dt_cont_multiplier = False
        self._active = True
        # Made for the streams that the case places on the zone above.
        self.made_for_streams = False
        # What the utilities were prepared from; only a case's top zone has it.
        self.utility_inputs: Any = None
        if parent_zone is not None:
            self._period_ids = parent_zone._period_ids
            self._num_periods = (
                len(self._period_ids) if self._period_ids is not None else 1
            )
            self._weights = parent_zone._weights
        else:
            self._period_ids = (
                {
                    period_id: idx
                    for idx, period_id in enumerate(self._config.problem.period_ids)
                }
                if isinstance(self._config.problem.period_ids, list | tuple)
                else {"0": 0}
            )
            self._num_periods = len(self._period_ids)
            self._weights = resolve_period_weights(
                self._period_ids,
                self._config.problem.period_weights,
            )

        self._subzones = {}
        self._targets = {}
        # The error of each target type here that failed when it was last run.
        self._unanswered: dict[str, Exception] = {}
        self._graphs = {}

        # === Streams & Utilities ===
        self._hot_streams: StreamCollection = self._new_stream_collection()
        self._cold_streams: StreamCollection = self._new_stream_collection()
        self._net_hot_streams: StreamCollection = self._new_stream_collection()
        self._net_cold_streams: StreamCollection = self._new_stream_collection()
        self._subzone_net_hot_streams: StreamCollection = self._new_stream_collection()
        self._subzone_net_cold_streams: StreamCollection = self._new_stream_collection()
        self._hot_utilities: StreamCollection = self._new_stream_collection()
        self._cold_utilities: StreamCollection = self._new_stream_collection()
        # Keys of the streams imported from subzones, per side (hot and cold
        # keys are separate namespaces); every other stream in the hot and
        # cold collections was placed on this zone itself.
        self._imported_hot_keys: set[str] = set()
        self._imported_cold_keys: set[str] = set()
        # The name each imported stream had when this zone first imported
        # it; a key collision further up renames the shared stream, so the
        # import key comes from this stable name instead. Pairs, not an id
        # map, so a deep copy keeps each copied stream with its name.
        self._import_names: list[tuple[Stream, str]] = []

    # === Properties ===

    @property
    def name(self):
        """Display name used when addressing the zone in the hierarchy."""
        return self._name

    @name.setter
    def name(self, value):
        """Set the display name used for this zone and its address."""
        self._name = value

    @property
    def type(self):
        """Zone type type from :class:`ZoneType`."""
        return self._type

    @type.setter
    def type(self, value):
        """Set the zone classification used by hierarchical targeting logic."""
        self._type = value

    @property
    def config(self):
        """Configuration object controlling analysis behaviour for this zone."""
        return self._config

    @config.setter
    def config(self, value):
        """Replace the runtime configuration attached to this zone."""
        self._config = value

    @property
    def parent_zone(self):
        """Direct parent zone in the site hierarchy, if any."""
        return self._parent_zone

    @parent_zone.setter
    def parent_zone(self, value):
        """Attach the zone to a different parent in the hierarchy."""
        self._parent_zone = value

    @property
    def active(self) -> bool:
        """Whether the zone participates in the current analysis."""
        return bool(self._active)

    @active.setter
    def active(self, value: bool):
        """Activate or deactivate the zone for subsequent analysis passes."""
        self._active = bool(value)

    @property
    def period_ids(self) -> dict[str, int] | None:
        """Canonical ``period_id -> idx`` lookup for this zone."""
        return self._period_ids

    @property
    def weights(self):
        """Canonical period weights for this zone."""
        return self._weights

    @property
    def num_periods(self):
        """Number of distinct states for this zone."""
        return self._num_periods

    @property
    def address(self) -> str:
        """Slash-delimited path from the root zone to this zone."""
        if self.parent_zone is None:
            return str(self.name)
        return f"{self.parent_zone.address}/{self.name}"

    @property
    def dt_cont_multiplier(self) -> float:
        """Effective multiplier applied to stream and utility ``dt_cont`` values."""
        return self._dt_cont_multiplier

    @dt_cont_multiplier.setter
    def dt_cont_multiplier(self, value: float):
        """Set the active ``dt_cont`` multiplier when the zone is still mutable."""
        for zone in self.subzones.values():
            if not (zone._lock_dt_cont_multiplier):
                zone.dt_cont_multiplier = value
        self._dt_cont_multiplier = float(value)
        # Zones get their multipliers before their streams are built.
        streams = self.all_streams
        if len(streams):
            streams.set_common_stream_attribute(
                "delta_t_contribution_multiplier", value
            )
        self._targets.clear()

    @property
    def hot_streams(self):
        """Process streams that release heat within this zone."""
        return self._hot_streams

    @hot_streams.setter
    def hot_streams(self, data):
        """Replace the zone hot-stream collection."""
        self._hot_streams = self._attach_stream_collection(data)

    @property
    def cold_streams(self):
        """Process streams that require heat within this zone."""
        return self._cold_streams

    @cold_streams.setter
    def cold_streams(self, data):
        """Replace the zone cold-stream collection."""
        self._cold_streams = self._attach_stream_collection(data)

    @property
    def net_hot_streams(self):
        """Net hot streams derived from this zone's Direct Integration GCC."""
        return self._net_hot_streams

    @net_hot_streams.setter
    def net_hot_streams(self, data):
        """Replace this zone's Direct Integration net hot-stream collection."""
        self._net_hot_streams = self._attach_stream_collection(data)

    @property
    def net_cold_streams(self):
        """Net cold streams derived from this zone's Direct Integration GCC."""
        return self._net_cold_streams

    @net_cold_streams.setter
    def net_cold_streams(self, data):
        """Replace this zone's Direct Integration net cold-stream collection."""
        self._net_cold_streams = self._attach_stream_collection(data)

    @property
    def subzone_net_hot_streams(self):
        """Net hot profiles reconstructed from immediate subzone DI targets."""
        return self._subzone_net_hot_streams

    @subzone_net_hot_streams.setter
    def subzone_net_hot_streams(self, data):
        """Replace the immediate-subzone net hot-profile collection."""
        self._subzone_net_hot_streams = self._attach_stream_collection(data)

    @property
    def subzone_net_cold_streams(self):
        """Net cold profiles reconstructed from immediate subzone DI targets."""
        return self._subzone_net_cold_streams

    @subzone_net_cold_streams.setter
    def subzone_net_cold_streams(self, data):
        """Replace the immediate-subzone net cold-profile collection."""
        self._subzone_net_cold_streams = self._attach_stream_collection(data)

    @property
    def hot_utilities(self):
        """Hot utility streams assigned to the zone."""
        return self._hot_utilities

    @hot_utilities.setter
    def hot_utilities(self, data):
        """Replace the zone hot-utility collection."""
        self._hot_utilities = self._attach_stream_collection(data)

    @property
    def cold_utilities(self):
        """Cold utility streams assigned to the zone."""
        return self._cold_utilities

    @cold_utilities.setter
    def cold_utilities(self, data):
        """Replace the zone cold-utility collection."""
        self._cold_utilities = self._attach_stream_collection(data)

    @property
    def graphs(self):
        """Graphs generated for this zone."""
        return self._graphs

    @graphs.setter
    def graphs(self, data):
        """Replace the graph data cached on this zone."""
        self._graphs = data

    @property
    def subzones(self):
        """Immediate child zones keyed by name."""
        return self._subzones

    @property
    def targets(self):
        """Energy targets keyed by target name."""
        return self._targets

    @property
    def process_streams(self):
        """Combined hot and cold process streams for the zone."""
        return self._hot_streams + self._cold_streams

    @property
    def net_process_streams(self):
        """Combined net hot and cold profiles from this zone's own GCC."""
        return self._net_hot_streams + self._net_cold_streams

    @property
    def subzone_net_process_streams(self):
        """Combined net profiles reconstructed from immediate subzones."""
        return self._subzone_net_hot_streams + self._subzone_net_cold_streams

    @property
    def utility_streams(self):
        """Combined hot and cold utility streams for the zone."""
        return self._hot_utilities + self._cold_utilities

    @property
    def all_streams(self):
        """All process and utility streams defined on the zone."""
        return self.process_streams + self.utility_streams

    def _new_stream_collection(self) -> StreamCollection:
        collection = StreamCollection()
        collection.set_period_context(
            self._period_ids, self._weights, self._num_periods
        )
        return collection

    def _attach_stream_collection(
        self, collection: StreamCollection
    ) -> StreamCollection:
        if not isinstance(collection, StreamCollection):
            raise TypeError(
                "Zone stream containers must be StreamCollection instances."
            )

        if self._period_ids is not None:
            collection.set_period_context(
                self._period_ids, self._weights, self._num_periods
            )
        return collection

    def _propagate_period_context(self) -> None:
        for collection in (
            self._hot_streams,
            self._cold_streams,
            self._net_hot_streams,
            self._net_cold_streams,
            self._subzone_net_hot_streams,
            self._subzone_net_cold_streams,
            self._hot_utilities,
            self._cold_utilities,
        ):
            collection.set_period_context(
                self._period_ids, self._weights, self._num_periods
            )
        for subzone in self._subzones.values():
            subzone.set_period_context(
                self._period_ids, self._weights, self._num_periods
            )

    def set_period_context(
        self,
        period_ids: dict[str, int] | list[str] | tuple[str, ...] | None,
        weights,
        num_periods: int | None,
    ) -> None:
        """Set the canonical period lookup owned by this zone and propagate refs."""
        if period_ids is None:
            self._period_ids = None
            self._weights = None
            self._num_periods = None
        else:
            self._period_ids = (
                period_ids
                if isinstance(period_ids, dict)
                else {str(period_id): idx for idx, period_id in enumerate(period_ids)}
            )
            self._weights = resolve_period_weights(self._period_ids, weights)
            self._num_periods = len(self._period_ids)
        self._propagate_period_context()

    # === Methods ===
    def add_graph(self, name: str, result):
        """Store a graph result under ``name`` for later export or display."""
        self._graphs[name] = result

    def add_zone(self, zone_to_add, sub: bool = True):
        """Add a single zone object keyed by its name.

        If the zone name already exists:
        - If the zone is identical (e.g. same stream and utility objects), skip.
        - If it's different, add it with a suffix like '_1', '_2', etc.
        """
        base_name = getattr(zone_to_add, "name", None)

        if not isinstance(base_name, str):
            raise ValueError(
                "Zone must have a string 'name' attribute, got: "
                f"{type(base_name).__name__}"
            )

        if sub:
            self._add_to_correct_zone_collection(zone_to_add, base_name, self._subzones)
        else:
            self._add_to_correct_zone_collection(zone_to_add, base_name, self._targets)

    def _add_to_correct_zone_collection(self, zone_to_add, base_name, loc):
        existing = loc.get(base_name)
        if existing:
            if self._zone_is_equal(existing, zone_to_add):
                return  # identical, skip adding
            else:
                # Add with counter suffix until unique
                counter = 1
                new_name = f"{base_name}_{counter}"
                while new_name in loc:
                    counter += 1
                    new_name = f"{base_name}_{counter}"
                zone_to_add.name = new_name
                loc[new_name] = zone_to_add
        else:
            loc[base_name] = zone_to_add

    def add_target(self, target_to_add: BaseTargetModel, *, invalidate_dependents=True):
        """Add one target to a specific zone."""
        if isinstance(target_to_add, BaseTargetModel):
            replaced = self._targets.get(target_to_add.type)
            same = replaced is not None and target_to_add.is_same_base(replaced)
            if same:
                target_to_add.keep_exergy_of(replaced)
            if invalidate_dependents and not same:
                stale = {target_to_add.type}
                while True:
                    dependents = {
                        key
                        for key, target in self._targets.items()
                        if key not in stale
                        and stale.intersection(target.prerequisite_types())
                    }
                    if not dependents:
                        break
                    stale.update(dependents)
                for key in stale - {target_to_add.type}:
                    self._targets.pop(key, None)
            self._targets[target_to_add.type] = target_to_add
            self._unanswered.pop(target_to_add.type, None)

    def fail_target(self, target_type: str, error: Exception) -> None:
        """Take a target away because its run failed, and keep the error until
        it is solved."""
        self._targets.pop(target_type, None)
        # The latest failure comes last.
        self._unanswered.pop(target_type, None)
        self._unanswered[target_type] = error

    @property
    def unanswered(self) -> dict[str, Exception]:
        """The error of each target type whose last run here failed."""
        return dict(self._unanswered)

    def add_targets(self, targets: list | None = None):
        """Add multiple targets to a specific zone."""
        if targets is None:
            targets = []
        for t in targets:
            self.add_target(t)

    def get_subzone(self, loc: str = None) -> "Zone":
        """Resolve a slash-delimited zone path relative to this zone.

        The path may start with this zone's own name, which can itself contain
        a slash (a project name such as ``"Site A/2026"``).
        """
        if loc is None:
            return self
        found = self._find_zone(loc)
        if found is None:
            warnings.warn(f"Subzone '{loc}' not found.")
        return found

    def _find_zone(self, loc: str) -> "Zone | None":
        own_name = str(self.name)
        found = None
        if self.parent_zone is None and loc.startswith(f"{own_name}/"):
            # A full address, which a child with the top zone's name may also
            # answer to.
            found = self._find_child_zone(loc[len(own_name) + 1 :])
        if found is None:
            found = self._find_child_zone(loc)
        if found is None and loc == own_name:
            return self
        if found is None and loc.startswith(f"{own_name}/"):
            found = self._find_child_zone(loc[len(own_name) + 1 :])
        return found

    def _find_child_zone(self, loc: str) -> "Zone | None":
        sub, separator, rest = loc.partition("/")
        child = self.subzones.get(sub)
        if child is None or not separator:
            return child
        return child._find_zone(rest)

    def calc_utility_cost(self):
        """Calculate and cache the utility cost ($/h, one value per period)
        of the zone's assigned utilities: each one's price on its duty,
        before carbon. A target's ``calc_utility_cost`` adds the carbon."""
        self._utility_cost = sum([u.utility_cost for u in self.utility_streams])
        return self._utility_cost

    def _zone_is_equal(self, zone1: "Zone", zone2: "Zone"):
        """Basic equality check between two zones. Customize as needed."""
        return (
            zone1._hot_streams == zone2._hot_streams
            and zone1._cold_streams == zone2._cold_streams
            and zone1._hot_utilities == zone2._hot_utilities
            and zone1._cold_utilities == zone2._cold_utilities
        )

    def import_hot_and_cold_streams_from_sub_zones(
        self,
        get_net_streams: bool = False,
        is_n_zone_depth: bool = True,
        is_new_stream_collection: bool = True,
    ):
        """Get referenced hot and cold streams across multiple subzones."""
        z: Zone
        s: Stream
        if not get_net_streams:
            if is_new_stream_collection:
                self._hot_streams = self._own_streams(
                    self._hot_streams, self._imported_hot_keys
                )
                self._cold_streams = self._own_streams(
                    self._cold_streams, self._imported_cold_keys
                )
                self._imported_hot_keys = set()
                self._imported_cold_keys = set()
            hs_dst = self._hot_streams
            cs_dst = self._cold_streams
        else:
            if is_new_stream_collection:
                self._subzone_net_hot_streams = self._new_stream_collection()
                self._subzone_net_cold_streams = self._new_stream_collection()
            hs_dst = self._subzone_net_hot_streams
            cs_dst = self._subzone_net_cold_streams

        for z in self.subzones.values():
            if len(z.subzones) > 0 and is_n_zone_depth:
                z.import_hot_and_cold_streams_from_sub_zones(get_net_streams)

            if not get_net_streams:
                for src, dst, imported in (
                    (z.hot_streams, hs_dst, self._imported_hot_keys),
                    (z.cold_streams, cs_dst, self._imported_cold_keys),
                ):
                    names = {id(stream): name for stream, name in self._import_names}
                    for s in list(src):
                        if id(s) not in names:
                            names[id(s)] = s.name
                            self._import_names.append((s, s.name))
                        # One key over hot and cold together: a network names
                        # its streams by key alone.
                        name = names[id(s)]
                        s.name = name
                        key = f"{z.name}.{name}"
                        count = 0
                        while key in hs_dst or key in cs_dst:
                            count += 1
                            s.name = f"{name}_{count}"
                            key = f"{z.name}.{s.name}"
                        imported.add(dst.add(s, key))
                continue

            for s in z.net_hot_streams:
                key = f"{z.name}.{s.name}"
                hs_dst.add(s, key)

            for s in z.net_cold_streams:
                key = f"{z.name}.{s.name}"
                cs_dst.add(s, key)

    def _own_streams(
        self, streams: StreamCollection, imported: set[str]
    ) -> StreamCollection:
        """A new collection of the streams placed on this zone itself."""
        own = self._new_stream_collection()
        for key, stream in list(streams.items()):
            if key not in imported:
                own.add(stream, key, prevent_overwrite=False)
        return own

    def get_target_zone(self, zone_name: Optional[str | list]) -> "Zone":
        """Resolve ``zone_name`` to the concrete zone that should receive a target."""
        if zone_name is None:
            return self
        resolved = str(zone_name).strip()
        if resolved == self.name:
            return self
        return self.get_subzone(resolved)

    def lock_dt_cont_multiplier(self):
        """Lock the dt_cont_multiplier to prevent further changes."""
        self._lock_dt_cont_multiplier = True
        self.all_streams.set_common_stream_attribute(
            "delta_t_contribution_multiplier_locked", True
        )
