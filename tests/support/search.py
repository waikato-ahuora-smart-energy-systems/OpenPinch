"""Search settings that keep solver tests to a quick, limited solve."""

# Network evolution one add and one remove branch wide: each step keeps only
# its best candidate. Depth 1's two branches each way solve about seven times
# as many candidates, which only a test of the evolution search itself needs.
GREEDY_EVOLUTION = {"HENS_EVM_N_AD_BRANCHES": 1, "HENS_EVM_N_RM_BRANCHES": 1}

__all__ = ["GREEDY_EVOLUTION"]
