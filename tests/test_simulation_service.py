"""
Тесты для SimulationService.
Включает как unit-тесты, так и интеграционные тесты, проверяющие работу сервиса в реальных сценариях.
"""

from pathlib import Path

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


# ==================== ИНТЕГРАЦИОННЫЕ ТЕСТЫ ДЛЯ SIMULATION_SERVICE ====================


def test_simulation_full_cycle(sim_service: LocalPythonSimulationService, basic_config: SimulationConfig) -> None:
    """Тест: Полный цикл симуляции - от инициализации до нескольких шагов."""
    # 1. Инициализация
    universe = sim_service.setup_simulation(basic_config)
    assert isinstance(universe, Universe)
    assert universe.initial_state.shape == (basic_config.grid_size, basic_config.grid_size)

    # 2. Выполняем несколько шагов
    states_history = []
    for i in range(5):
        result = sim_service.run_step(basic_config.rules)
        assert isinstance(result, StepResult)
        assert result.iteration == i + 1
        assert result.next_state.shape == (basic_config.grid_size * basic_config.grid_size,)
        states_history.append(result.next_state.copy())

    # 3. Проверяем, что состояние изменяется
    assert not np.array_equal(states_history[0], states_history[-1])


def test_simulation_with_universe_loading(
    sim_service: LocalPythonSimulationService, basic_config: SimulationConfig, tmp_path: Path
) -> None:
    """Тест: Симуляция с загрузкой вселенной из файла (как в batch_manager)."""
    # 1. Создаем вселенную и сохраняем
    universe = sim_service.setup_simulation(basic_config)
    universe_file = tmp_path / "test_universe.npz"

    web_as_object_array = np.array(universe.web_topology, dtype=object)
    non_local_web_as_object_array = np.array(universe.non_local_web, dtype=object)
    np.savez_compressed(
        universe_file,
        initial_state=universe.initial_state,
        web_topology=web_as_object_array,
        non_local_web=non_local_web_as_object_array,
    )

    # 2. Создаем новый сервис и загружаем вселенную
    new_service = LocalPythonSimulationService()
    from app.services.project_service import LocalProjectService

    loaded_universe = LocalProjectService.load_universe_from_file(str(universe_file), basic_config.grid_size)
    new_service.setup_from_universe(loaded_universe)

    # 3. Проверяем, что симуляция работает
    assert new_service.grid_size == basic_config.grid_size
    result = new_service.run_step(basic_config.rules)
    assert result.iteration == 1
    assert result.next_state.shape == (basic_config.grid_size * basic_config.grid_size,)


def test_simulation_state_consistency(
    sim_service: LocalPythonSimulationService, basic_config: SimulationConfig
) -> None:
    """Тест: Согласованность состояний между 1D и 2D представлениями."""
    sim_service.setup_simulation(basic_config)

    # Получаем состояние в разных форматах
    state_1d = sim_service.get_current_state_1d()
    state_2d = sim_service.get_current_state_view()

    # Проверяем согласованность
    assert state_1d.shape == (basic_config.grid_size * basic_config.grid_size,)
    assert state_2d.shape == (basic_config.grid_size, basic_config.grid_size)
    assert np.array_equal(state_1d, state_2d.flatten())


def test_simulation_multiple_steps_consistency(
    sim_service: LocalPythonSimulationService, basic_config: SimulationConfig
) -> None:
    """Тест: Согласованность между шагами симуляции."""
    sim_service.setup_simulation(basic_config)

    prev_result = None
    for i in range(10):
        result = sim_service.run_step(basic_config.rules)

        # Проверяем, что prev_state соответствует предыдущему next_state
        if prev_result is not None:
            assert np.array_equal(result.prev_state, prev_result.next_state)

        # Проверяем инкремент итерации
        assert result.iteration == i + 1

        prev_result = result


def test_simulation_with_different_rules(
    sim_service: LocalPythonSimulationService, basic_config: SimulationConfig
) -> None:
    """Тест: Симуляция с разными правилами."""
    sim_service.setup_simulation(basic_config)

    # Тестируем разные правила
    rules_variants = [
        {"birth": (3,), "survive": (2, 3)},  # Conway's Game of Life
        {"birth": (3,), "survive": (2, 3, 4)},  # Вариант
        {"birth": (4,), "survive": (2, 3)},  # Другой вариант
    ]

    for rules in rules_variants:
        # Сбрасываем симуляцию для каждого варианта
        sim_service.setup_simulation(basic_config)

        # Выполняем несколько шагов
        for i in range(3):
            result = sim_service.run_step(rules)
            assert result.iteration == i + 1
            assert isinstance(result.next_state, np.ndarray)


def test_simulation_flip_and_step_interaction(
    sim_service: LocalPythonSimulationService, basic_config: SimulationConfig
) -> None:
    """Тест: Взаимодействие между flip_cell и run_step."""
    sim_service.setup_simulation(basic_config)

    # Получаем начальное состояние
    initial_state = sim_service.get_current_state_view().copy()

    # Переключаем несколько клеток
    sim_service.flip_cell(5, 5)
    sim_service.flip_cell(6, 6)

    # Проверяем, что состояние изменилось
    modified_state = sim_service.get_current_state_view()
    assert not np.array_equal(initial_state, modified_state)
    assert modified_state[5, 5] != initial_state[5, 5]
    assert modified_state[6, 6] != initial_state[6, 6]

    # Выполняем шаг симуляции
    result = sim_service.run_step(basic_config.rules)

    # Проверяем, что шаг выполнен с учетом изменений
    assert result.iteration == 1
    assert result.next_state.shape == (basic_config.grid_size * basic_config.grid_size,)


def test_simulation_large_grid(sim_service: LocalPythonSimulationService) -> None:
    """Тест: Симуляция на большой сетке."""
    large_config = SimulationConfig(
        key="large_test",
        grid_size=64,
        local_k=8,
        nonlocal_k=0,
        nonlocal_prob=0.0,
        reciprocity_f=1.0,
        rules={"birth": (3,), "survive": (2, 3)},
    )

    universe = sim_service.setup_simulation(large_config)
    assert universe.initial_state.shape == (64, 64)

    # Выполняем несколько шагов
    for i in range(3):
        result = sim_service.run_step(large_config.rules)
        assert result.iteration == i + 1
        assert result.next_state.shape == (64 * 64,)


def test_simulation_with_analysis_integration(
    sim_service: LocalPythonSimulationService, basic_config: SimulationConfig
) -> None:
    """Тест: Интеграция симуляции с анализом (имитация реального использования)."""
    from app.services.analysis_service import LocalPythonAnalysisService
    from contracts.data_models import AnalysisConfig

    # Инициализируем симуляцию
    sim_service.setup_simulation(basic_config)

    # Инициализируем анализ
    analysis_service = LocalPythonAnalysisService()
    analysis_config = AnalysisConfig()
    analysis_service.reset_for_new_run(analysis_config, basic_config.grid_size)

    # Выполняем несколько шагов с анализом
    prev_state_1d = None
    for _i in range(10):
        # Шаг симуляции
        result = sim_service.run_step(basic_config.rules)
        current_state_1d = result.next_state

        # Расчет метрик
        metrics = analysis_service.calculate_metrics(current_state_1d, prev_state_1d, result.iteration)
        assert "density" in metrics
        assert "delta" in metrics

        # Обновление истории
        analysis_service.update_history(current_state_1d)

        prev_state_1d = current_state_1d

    # Проверяем, что анализ работает корректно
    assert sim_service.iteration == 10
