# Stream Helpers

## Overview
Private helpers behind `OpenPinch.domain.stream.Stream`: core-state completion and derived thermodynamics, segment profile validation and aggregation, and parent-owned segment transactions. `Stream` imports `profile`, `segments` and `thermodynamics` as modules. The value and period helpers, piecewise linearisation and the `StreamSegment` record are the public `domain/stream_value_state.py`, `domain/stream_linearisation.py` and `domain/stream_segment.py`, which other packages import.

## Interface
- `complete_core_state`, `derive_stream_state` (`thermodynamics.py`): fill missing core values and enforce the minimum span, then compute type, shifted and bounding temperatures, CP, resistance and cost; return `CompletedCoreState` and `DerivedStreamState`.
- `temperature_heat_segment_specs`, `validate_segments`, `aggregate_segments`, `detached_segment` (`profile.py`): profile-to-segment construction data, chain validation, aggregate core values and detached copies; `SegmentSpec` and `SegmentAggregateState` are the result records.
- `normalise_segment_input(s)`, `replace`, `update_transaction`, `update_all_value_attributes`, `set_total_heat_flow_at_idx`, `sync_aggregate`, `validate`, `detached` (`segments.py`): parent-owned segment transactions.

## Invariants
- A stream with equal supply and target temperatures (within `1e-12`) gets its target moved by 0.01 degC: up for positive heat flow, down for negative. [thermodynamics.py:complete_core_state]
- Stream type is Hot if any period has supply above target, otherwise Cold if any period has supply below target, otherwise Neutral; shifted temperatures subtract the effective contribution for hot streams and add it for cold streams. [thermodynamics.py:derive_stream_state]
- A segment profile needs finite positive heat flows (non-negative while targeting duties are allowed, and when an update changes no heat flow, as of a utility a target left unused; with several periods, a segment, or the whole stream, may rest in some at zero, its temperatures kept), finite positive HTCs, non-zero temperature span, one thermal direction across segments and periods, and each segment's supply equal to the previous target. [profile.py:validate_segments]
- Aggregate HTC is duty divided by the sum of duty over HTC (in a period no segment carries heat in, their temperature spans weigh the films, so a stream that is off keeps one); aggregate price is the duty-weighted mean in `$/MW/h`. [profile.py:aggregate_segments]
- A segment must span at least `MIN_SEGMENT_SPAN` (1e-3 K) in every period, or it is refused: the targeting grid rounds temperatures to six decimals, so a narrower segment's duty was miscounted by more than 0.1 %, and below 1e-5 K it vanished (review finding 17). The cascade counts a stream in every interval it covers end to end, however narrow, so another stream's end inside a segment does not drop it. [profile.py:validate_segments] [segments.py:validate]
- `Stream(segments=...)` applies a given `delta_t_contribution` and `heat_transfer_coefficient` (not `None` or their 0 and 1 defaults) to every segment, as it does `price` (review finding 20). [stream.py:Stream.__init__]
- Temperature-heat profiles need at least two finite points with strictly monotonic heat coordinates. [profile.py:temperature_heat_segment_specs] [../stream_linearisation.py:normalise_temperature_heat_profile]
- Segment replacement validates before attaching; if attachment or aggregate sync fails, the previous segment list and ownership are restored (aggregate values already assigned are not rolled back); segments still owned by another stream, as when a shallow copy shares its original's, keep that owner. [segments.py:replace]
- Updates to attached segments run on detached clones and commit through `replace_segments`; `is_active`, `is_process_stream`, `fluid_name` and `fluid_phase` cannot be set on a segment. [segments.py:update_transaction] [../stream_segment.py:StreamSegment]
- A segmented stream's targeting duty must be finite and at least `-tol`; it is applied by scaling child duties by cached fractions. [segments.py:set_total_heat_flow_at_idx]

## Side Effects
- `sync_aggregate` assigns the parent's value attributes and bumps its numeric revision; `replace` mutates the parent and its segments. [segments.py:sync_aggregate] [segments.py:replace]
- `set_total_heat_flow_at_idx` writes the parent's `_segment_targeting_fractions` cache and toggles `_allow_targeting_segment_duties` for the duration of the update. [segments.py:set_total_heat_flow_at_idx]
- `Stream.invert` toggles the same flag, so a utility with no duty on its segments in some or all periods can be inverted. [../stream.py:Stream.invert]

## Verification
- Run: `uv run --no-sync pytest tests/domain/test_stream_segments.py tests/domain/test_stream.py`
