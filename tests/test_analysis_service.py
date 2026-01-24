"""
Тесты для AnalysisService.
Включает как unit-тесты для AnalyticsEngine, так и интеграционные тесты для LocalPythonAnalysisService.
"""

import numpy as np
import pytest

from app.analysis_tools.engine import AnalyticsEngine
from app.services.analysis_service import LocalPythonAnalysisService
from contracts.data_models import AnalysisConfig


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


# ==================== ИНТЕГРАЦИОННЫЕ ТЕСТЫ ДЛЯ ANALYSIS_SERVICE ====================


@pytest.fixture
def analysis_service() -> LocalPythonAnalysisService:
    """Фикстура для создания экземпляра AnalysisService."""
    return LocalPythonAnalysisService()


@pytest.fixture
def analysis_config() -> AnalysisConfig:
    """Фикстура для создания конфигурации анализа."""
    return AnalysisConfig(
        metrics=AnalysisConfig().metrics,
        mi=AnalysisConfig().mi,
        stability=AnalysisConfig().stability,
    )


@pytest.fixture
def grid_size() -> int:
    """Размер сетки для тестов."""
    return 16


def test_analysis_service_reset(
    analysis_service: LocalPythonAnalysisService, analysis_config: AnalysisConfig, grid_size: int
) -> None:
    """Тест: Сброс состояния анализатора для нового запуска."""
    analysis_service.reset_for_new_run(analysis_config, grid_size)

    assert analysis_service.config == analysis_config
    assert analysis_service.analytics_engine is not None
    assert analysis_service.mi_analyzer is not None
    assert analysis_service.mi_analyzer.grid_size == grid_size
    assert analysis_service.stability_params["increment"] == analysis_config.stability.increment


def test_calculate_metrics_integration(
    analysis_service: LocalPythonAnalysisService, analysis_config: AnalysisConfig, grid_size: int
) -> None:
    """Тест: Расчет метрик в интеграции с симуляцией."""
    analysis_service.reset_for_new_run(analysis_config, grid_size)

    # Симулируем несколько шагов
    prev_state = np.zeros(grid_size * grid_size, dtype=np.uint8)
    for iteration in range(5):
        current_state = np.random.randint(0, 2, grid_size * grid_size, dtype=np.uint8)
        metrics = analysis_service.calculate_metrics(current_state, prev_state, iteration)
        assert "density" in metrics
        assert "delta" in metrics
        assert isinstance(metrics["density"], (int, float))
        prev_state = current_state


def test_update_history_integration(
    analysis_service: LocalPythonAnalysisService, analysis_config: AnalysisConfig, grid_size: int
) -> None:
    """Тест: Обновление истории для MI-анализа."""
    analysis_service.reset_for_new_run(analysis_config, grid_size)

    # Добавляем состояния в историю
    history_depth = analysis_config.mi.history_depth
    for _i in range(history_depth):
        state = np.random.randint(0, 2, grid_size * grid_size, dtype=np.uint8)
        analysis_service.update_history(state)

    # Проверяем, что буфер заполнен
    assert analysis_service.is_mi_ready


def test_update_stability_map_integration(
    analysis_service: LocalPythonAnalysisService, analysis_config: AnalysisConfig, grid_size: int
) -> None:
    """Тест: Обновление карты стабильности."""
    analysis_service.reset_for_new_run(analysis_config, grid_size)

    stability_map = np.zeros((grid_size, grid_size), dtype=np.float64)
    prev_state = np.zeros((grid_size, grid_size), dtype=np.uint8)
    current_state = np.zeros((grid_size, grid_size), dtype=np.uint8)
    current_state[5, 5] = 1  # Одна клетка изменилась

    # Обновляем карту стабильности
    updated_map = analysis_service.update_stability_map(stability_map, current_state, prev_state)

    # Проверяем, что измененная клетка получила инкремент
    assert updated_map[5, 5] == analysis_config.stability.increment
    # Остальные клетки должны получить декремент
    assert updated_map[0, 0] == 0  # Декремент до 0


def test_mi_analysis_for_probes_integration(
    analysis_service: LocalPythonAnalysisService, analysis_config: AnalysisConfig, grid_size: int
) -> None:
    """Тест: MI-анализ для заданных зондов."""
    analysis_service.reset_for_new_run(analysis_config, grid_size)

    # Заполняем историю
    history_depth = analysis_config.mi.history_depth
    for _i in range(history_depth):
        state = np.random.randint(0, 2, grid_size * grid_size, dtype=np.uint8)
        analysis_service.update_history(state)

    # Создаем карту стабильности
    stability_map = np.random.rand(grid_size, grid_size)

    # Выбираем несколько зондов
    probe_indices = [0, 10, 50, 100]

    # Запускаем анализ
    links = analysis_service.run_mi_analysis_for_probes(stability_map, probe_indices)

    # Проверяем результат
    assert isinstance(links, dict)
    # Проверяем кэширование - второй вызов должен использовать кэш
    links_2 = analysis_service.run_mi_analysis_for_probes(stability_map, probe_indices)
    assert links == links_2


def test_mi_analysis_for_page_integration(
    analysis_service: LocalPythonAnalysisService, analysis_config: AnalysisConfig, grid_size: int
) -> None:
    """Тест: MI-анализ для страницы зондов."""
    analysis_service.reset_for_new_run(analysis_config, grid_size)

    # Заполняем историю
    history_depth = analysis_config.mi.history_depth
    for _i in range(history_depth):
        state = np.random.randint(0, 2, grid_size * grid_size, dtype=np.uint8)
        analysis_service.update_history(state)

    # Создаем карту стабильности с разными значениями
    stability_map = np.zeros((grid_size, grid_size), dtype=np.float64)
    # Делаем некоторые клетки более активными
    stability_map[0, 0] = 100
    stability_map[1, 1] = 90
    stability_map[2, 2] = 80

    # Запускаем анализ для первой страницы
    links = analysis_service.run_mi_analysis_for_page(stability_map, page_num=1)

    # Проверяем результат
    assert isinstance(links, dict)


def test_get_structural_links_integration(analysis_service: LocalPythonAnalysisService, grid_size: int) -> None:
    """Тест: Получение структурных связей."""
    # Создаем простую топологию
    web_topology = []
    for i in range(grid_size * grid_size):
        # Каждая клетка связана с соседями (упрощенная модель)
        neighbors = []
        if i > 0:
            neighbors.append(i - 1)
        if i < grid_size * grid_size - 1:
            neighbors.append(i + 1)
        web_topology.append(neighbors)

    probe_indices = [0, 1, 2]

    links = analysis_service.get_structural_links(probe_indices, web_topology)

    # Проверяем результат
    assert isinstance(links, dict)
    assert 0 in links
    assert 1 in links
    assert 2 in links

    # Проверяем кэширование
    links_2 = analysis_service.get_structural_links(probe_indices, web_topology)
    assert links == links_2


def test_clear_caches_integration(
    analysis_service: LocalPythonAnalysisService, analysis_config: AnalysisConfig, grid_size: int
) -> None:
    """Тест: Очистка кэшей."""
    analysis_service.reset_for_new_run(analysis_config, grid_size)

    # Заполняем историю и создаем кэши
    history_depth = analysis_config.mi.history_depth
    for _i in range(history_depth):
        state = np.random.randint(0, 2, grid_size * grid_size, dtype=np.uint8)
        analysis_service.update_history(state)

    stability_map = np.random.rand(grid_size, grid_size)
    probe_indices = [0, 10]
    analysis_service.run_mi_analysis_for_probes(stability_map, probe_indices)

    # Очищаем кэши
    analysis_service.clear_caches()

    # Проверяем, что кэши очищены
    assert len(analysis_service.information_links_cache) == 0
    assert not analysis_service.is_mi_ready


def test_analysis_service_full_workflow(
    analysis_service: LocalPythonAnalysisService, analysis_config: AnalysisConfig, grid_size: int
) -> None:
    """Тест: Полный рабочий процесс анализа."""
    # 1. Инициализация
    analysis_service.reset_for_new_run(analysis_config, grid_size)

    # 2. Симуляция нескольких шагов с расчетом метрик
    prev_state = np.zeros((grid_size, grid_size), dtype=np.uint8)
    stability_map = np.zeros((grid_size, grid_size), dtype=np.float64)

    for iteration in range(50):
        current_state_1d = np.random.randint(0, 2, grid_size * grid_size, dtype=np.uint8)
        current_state_2d = current_state_1d.reshape((grid_size, grid_size))

        # Расчет метрик
        metrics = analysis_service.calculate_metrics(current_state_1d, prev_state.flatten(), iteration)
        assert "density" in metrics

        # Обновление истории
        analysis_service.update_history(current_state_1d)

        # Обновление карты стабильности
        stability_map = analysis_service.update_stability_map(stability_map, current_state_2d, prev_state)

        prev_state = current_state_2d

    # 3. MI-анализ после заполнения истории
    if analysis_service.is_mi_ready:
        links = analysis_service.run_mi_analysis_for_page(stability_map, page_num=1)
        assert isinstance(links, dict)
