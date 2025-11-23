import numpy as np
import pytest

from app.services.simulation_service import LocalPythonSimulationService
from contracts.data_models import SimulationConfig, StepResult, Universe


@pytest.fixture
def sim_service() -> LocalPythonSimulationService:
    return LocalPythonSimulationService()


@pytest.fixture
def basic_config() -> SimulationConfig:
    return SimulationConfig(
        key="test_sim",
        grid_size=10,
        local_k=8,
        nonlocal_k=0,
        nonlocal_prob=0.0,
        reciprocity_f=1.0,
        rules={"birth": (3,), "survive": (2, 3)},
    )


def test_setup_simulation(sim_service: LocalPythonSimulationService, basic_config: SimulationConfig) -> None:
    universe = sim_service.setup_simulation(basic_config)

    assert isinstance(universe, Universe)
    assert universe.initial_state.shape == (10, 10)
    assert sim_service.grid_size == 10
    assert sim_service.iteration == 0
    assert sim_service.current_buffer is not None


def test_run_step(sim_service: LocalPythonSimulationService, basic_config: SimulationConfig) -> None:
    sim_service.setup_simulation(basic_config)

    # Run one step
    result = sim_service.run_step(basic_config.rules)

    assert isinstance(result, StepResult)
    assert result.iteration == 1
    assert result.next_state.shape == (100,)  # 10x10 flattened
    assert result.prev_state.shape == (100,)

    # Check that buffers swapped (or at least iteration incremented correctly)
    assert sim_service.iteration == 1


def test_flip_cell(sim_service: LocalPythonSimulationService, basic_config: SimulationConfig) -> None:
    sim_service.setup_simulation(basic_config)

    # Get initial value at (5, 5)
    view = sim_service.get_current_state_view()
    initial_val = view[5, 5]

    # Flip it
    sim_service.flip_cell(5, 5)

    # Check new value
    view_after = sim_service.get_current_state_view()
    assert view_after[5, 5] == 1 - initial_val


def test_flip_cell_out_of_bounds(sim_service: LocalPythonSimulationService, basic_config: SimulationConfig) -> None:
    sim_service.setup_simulation(basic_config)

    with pytest.raises(IndexError):
        sim_service.flip_cell(100, 100)


def test_get_current_state_view(sim_service: LocalPythonSimulationService, basic_config: SimulationConfig) -> None:
    sim_service.setup_simulation(basic_config)

    view = sim_service.get_current_state_view()
    assert isinstance(view, np.ndarray)
    assert view.shape == (10, 10)
