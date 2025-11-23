import numpy as np
import pytest

import core_engine


def test_simulation_step_blinker() -> None:
    """Test simulation step using a 3x3 Blinker pattern"""
    # Vertical line
    state = np.array([
        0, 1, 0,
        0, 1, 0,
        0, 1, 0
    ], dtype=np.uint8)

    # 3x3 Web (Moore neighborhood, non-toroidal for simplicity indices manually mapped)
    # 0 1 2
    # 3 4 5
    # 6 7 8
    # Neighbors for 4 (center): 0,1,2,3,5,6,7,8
    # Actually let's use a proper web structure for 3x3
    web = [
        [1, 3, 4],                # 0
        [0, 2, 3, 4, 5],          # 1
        [1, 4, 5],                # 2
        [0, 1, 4, 6, 7],          # 3
        [0, 1, 2, 3, 5, 6, 7, 8], # 4
        [1, 2, 4, 7, 8],          # 5
        [3, 4, 7],                # 6
        [3, 4, 5, 6, 8],          # 7
        [4, 5, 7]                 # 8
    ]

    survive_rules = np.array([2, 3], dtype=np.uint8)
    birth_nums = np.array([3], dtype=np.uint8)

    result = core_engine.py_simulation_step(state, web, survive_rules, birth_nums)

    # Expected: Horizontal line
    expected = np.array([
        0, 0, 0,
        1, 1, 1,
        0, 0, 0
    ], dtype=np.uint8)

    np.testing.assert_array_equal(result, expected)

def test_rng_determinism() -> None:
    """Test that RNG produces consistent results"""
    # Generate two sequences with same seed
    val1 = core_engine.crypto_randint("test_seed", "salt", 0, 100)
    val2 = core_engine.crypto_randint("test_seed", "salt", 0, 100)

    assert val1 == val2

    # Generate with different seed
    val3 = core_engine.crypto_randint("other_seed", "salt", 0, 100)
    # Probability of collision is low but non-zero, but practically different
    # This check assumes no collision for this specific case.
    assert val3 != val1 # Simple check, although strictly speaking chance collision is possible

def test_generate_universe() -> None:
    """Test universe generation via Rust binding"""
    # Note: py_generate_universe returns (state, web, nonlocal_web)
    # State is 1D array from Rust

    state, web, nl_web = core_engine.py_generate_universe(
        "master_key",
        4, # size
        8, # local_k
        0, # nonlocal_k
        0.0, # nonlocal_prob
        0.0, # reciprocity
        False # is_clear
    )

    assert len(state) == 16
    assert len(web) == 16
    assert len(nl_web) == 16
    assert isinstance(state, np.ndarray)
