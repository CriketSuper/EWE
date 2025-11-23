import numpy as np
import pytest

from app.analysis_tools.engine import AnalyticsEngine


@pytest.fixture
def engine() -> AnalyticsEngine:
    """Fixture to create an AnalyticsEngine instance with all metrics enabled."""
    return AnalyticsEngine(
        metrics_to_calculate=["density", "delta", "compression", "shannon_entropy", "fractal_dimension"]
    )


def test_density(engine: AnalyticsEngine) -> None:
    # 4x4 grid, 8 active cells -> density 0.5
    state = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0], dtype=np.uint8)
    metrics = engine.step(state, None, 0)
    assert metrics["density"] == 0.5


def test_delta(engine: AnalyticsEngine) -> None:
    # 4x4 grid
    prev_state = np.zeros(16, dtype=np.uint8)
    curr_state = np.zeros(16, dtype=np.uint8)
    curr_state[0] = 1  # One change

    # First step (no delta)
    engine.step(prev_state, None, 0)

    # Second step
    metrics = engine.step(curr_state, prev_state, 1)
    assert metrics["delta"] == 1 / 16


def test_compression(engine: AnalyticsEngine) -> None:
    # Highly compressible state (all zeros)
    state_zeros = np.zeros(100, dtype=np.uint8)
    metrics_zeros = engine.step(state_zeros, None, 0)

    # Less compressible state (random)
    state_random = np.random.randint(0, 2, 100, dtype=np.uint8)
    metrics_random = engine.step(state_random, None, 1)

    # Compression ratio should be lower (better compression) for zeros
    # Note: The implementation calculates compressed_size / total_cells.
    # So smaller value means better compression.
    assert metrics_zeros["compression"] < metrics_random["compression"]


def test_shannon_entropy(engine: AnalyticsEngine) -> None:
    # Low entropy (all zeros)
    state_zeros = np.zeros(100, dtype=np.uint8)
    metrics_zeros = engine.step(state_zeros, None, 0)
    assert metrics_zeros["shannon_entropy"] == 0.0

    # Max entropy (50/50 split)
    state_max = np.array([0] * 50 + [1] * 50, dtype=np.uint8)
    metrics_max = engine.step(state_max, None, 1)
    assert np.isclose(metrics_max["shannon_entropy"], 1.0)


def test_fractal_dimension_empty(engine: AnalyticsEngine) -> None:
    # Empty grid should have dimension 0
    state = np.zeros(64, dtype=np.uint8)  # 8x8
    metrics = engine.step(state, None, 0)
    assert metrics["fractal_dimension"] == 0.0


def test_fractal_dimension_full(engine: AnalyticsEngine) -> None:
    # Full grid is 2D plane, dimension should be close to 2
    state = np.ones(64, dtype=np.uint8)  # 8x8
    metrics = engine.step(state, None, 0)
    # Note: Box counting on small discrete grids is an approximation.
    # For a full 8x8 grid, it should be exactly 2.0 if implemented correctly for powers of 2.
    assert np.isclose(metrics["fractal_dimension"], 2.0)


def test_empty_state_handling(engine: AnalyticsEngine) -> None:
    # Test with empty array
    state = np.array([], dtype=np.uint8)
    metrics = engine.step(state, None, 0)
    assert metrics == {}


def test_log_accumulation(engine: AnalyticsEngine) -> None:
    state = np.zeros(16, dtype=np.uint8)
    engine.step(state, None, 0)
    engine.step(state, None, 1)
    assert len(engine.log) == 2
    assert engine.log[0]["iteration"] == 0
    assert engine.log[1]["iteration"] == 1


def test_get_averages(engine: AnalyticsEngine) -> None:
    state1 = np.zeros(16, dtype=np.uint8)  # density 0
    state2 = np.ones(16, dtype=np.uint8)  # density 1

    engine.step(state1, None, 0)
    engine.step(state2, None, 1)

    avgs = engine.get_averages()
    assert avgs["density"] == 0.5
