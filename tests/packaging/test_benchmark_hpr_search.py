"""The heat pump search benchmark compares only runs of the same problem."""

from scripts import benchmark_hpr_search


def test_a_vapour_compression_case_runs_once_without_a_seed_or_restarts():
    # Its search has neither, and refuses them.
    settings = benchmark_hpr_search.search_settings

    assert settings("vapour_compression", seed=3, restarts=2) == ({}, {})
    assert settings("carnot", seed=3, restarts=2) == (
        {"HPR_SEARCH_SEED": 3},
        {"maximum_restarts": 2},
    )
    assert list(benchmark_hpr_search.seeds("vapour_compression", 8)) == [0]
    assert list(benchmark_hpr_search.seeds("carnot", 3)) == [0, 1, 2]


def test_a_reference_with_other_options_does_not_set_the_best_design():
    # A reference run at another electricity price solves another problem;
    # taking its objective as the best would report the price as a shortfall
    # (review of #754).
    run = {
        "case": "basic_pinch",
        "duty": "heat_pump",
        "cycle": "carnot",
        "seed": 0,
        "options": {},
        "objective": 0.26,
        "seconds": 10.0,
    }
    reference = {**run, "options": {"COSTING_HPR_ELE_PRICE": 100}, "objective": 0.1}

    summary = benchmark_hpr_search.summarise([run], [reference])

    (row,) = summary.values()
    assert row["best"] == 0.26
    assert row["worst_gap"] == 0.0
