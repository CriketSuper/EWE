"""
Интеграционные тесты для BatchManager.
Тестируют взаимодействие BatchManager с ProjectService и SimulationService.
"""

import multiprocessing
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import pytest

from app.config import PathsConfig
from app.services.batch_manager import BatchManager
from app.services.project_service import LocalProjectService
from contracts.data_models import SimulationConfig


@pytest.fixture
def project_dirs(tmp_path: Path) -> dict:
    """Создает временную структуру директорий проекта."""
    base = tmp_path
    dirs = {
        "experiments": base / "experiments",
        "presets": base / "presets",
        "results": base / "results",
        "cache": base / "cache",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


@pytest.fixture
def test_paths(project_dirs: dict) -> PathsConfig:
    """Создает PathsConfig для тестов."""
    return PathsConfig(
        BASE_DIR=project_dirs["experiments"].parent,
        EXPERIMENTS_DIR=project_dirs["experiments"],
        PRESETS_DIR=project_dirs["presets"],
        RESULTS_DIR=project_dirs["results"],
        LOG_DIR=project_dirs["experiments"].parent / "logs",
        CACHE_DIR=project_dirs["cache"],
    )


@pytest.fixture
def project_service(test_paths: PathsConfig) -> LocalProjectService:
    """Создает экземпляр ProjectService для тестов."""
    return LocalProjectService(paths=test_paths)


@pytest.fixture
def batch_manager(project_service: LocalProjectService, project_dirs: dict) -> BatchManager:
    """Создает экземпляр BatchManager для тестов."""
    return BatchManager(project_service=project_service, cache_dir=project_dirs["cache"])


@pytest.fixture
def simple_configs() -> List[SimulationConfig]:
    """Создает список простых конфигураций для тестирования."""
    return [
        SimulationConfig(
            key="test_batch_1",
            grid_size=16,
            local_k=4,
            nonlocal_k=0,
            nonlocal_prob=0.0,
            reciprocity_f=1.0,
            rules={"birth": (3,), "survive": (2, 3)},
        ),
        SimulationConfig(
            key="test_batch_2",
            grid_size=16,
            local_k=4,
            nonlocal_k=0,
            nonlocal_prob=0.0,
            reciprocity_f=1.0,
            rules={"birth": (3,), "survive": (2, 3)},
        ),
    ]


def test_batch_manager_initialization(batch_manager: BatchManager, project_dirs: dict) -> None:
    """Тест: Инициализация BatchManager."""
    assert batch_manager.project_service is not None
    assert batch_manager.cache_dir == project_dirs["cache"]


def test_prepare_universe(batch_manager: BatchManager, simple_configs: List[SimulationConfig]) -> None:
    """Тест: Подготовка вселенной для конфигурации."""
    config = simple_configs[0]
    universe_file = batch_manager._prepare_universe(config)

    # Проверяем, что файл создан
    assert Path(universe_file).exists()

    # Проверяем, что файл можно загрузить
    universe = LocalProjectService.load_universe_from_file(universe_file, config.grid_size)
    assert universe.initial_state.shape == (config.grid_size, config.grid_size)
    assert len(universe.web_topology) == config.grid_size * config.grid_size


def test_prepare_universe_caching(batch_manager: BatchManager, simple_configs: List[SimulationConfig]) -> None:
    """Тест: Кэширование вселенных."""
    config = simple_configs[0]

    # Первый вызов - генерация
    universe_file_1 = batch_manager._prepare_universe(config)
    mtime_1 = Path(universe_file_1).stat().st_mtime

    # Второй вызов - должен использовать кэш
    universe_file_2 = batch_manager._prepare_universe(config)
    mtime_2 = Path(universe_file_2).stat().st_mtime

    assert universe_file_1 == universe_file_2
    assert mtime_1 == mtime_2  # Файл не перезаписывался


def test_run_batch_single_config(batch_manager: BatchManager, simple_configs: List[SimulationConfig]) -> None:
    """Тест: Запуск батча с одной конфигурацией."""
    configs = [simple_configs[0]]

    results = []
    for completed, total, result in batch_manager.run_batch(configs, max_workers=1):
        results.append(result)
        assert completed <= total
        assert result is not None
        assert "key" in result
        assert "final_status" in result
        assert "end_iteration" in result

    assert len(results) == 1
    assert results[0]["key"] == configs[0].key
    assert results[0]["final_status"] in ["Died", "Static", "Oscillator", "Chaotic"]


def test_run_batch_multiple_configs(batch_manager: BatchManager, simple_configs: List[SimulationConfig]) -> None:
    """Тест: Запуск батча с несколькими конфигурациями."""
    results = []
    for completed, total, result in batch_manager.run_batch(simple_configs, max_workers=2):
        results.append(result)
        assert completed <= total
        assert result is not None

    assert len(results) == len(simple_configs)

    # Проверяем, что все ключи уникальны
    keys = [r["key"] for r in results]
    assert len(set(keys)) == len(keys)

    # Проверяем, что все результаты содержат необходимые поля
    for result in results:
        assert "key" in result
        assert "grid_size" in result
        assert "final_status" in result
        assert "end_iteration" in result


def test_run_batch_results_saved(
    batch_manager: BatchManager, simple_configs: List[SimulationConfig], test_paths: PathsConfig
) -> None:
    """Тест: Результаты батча сохраняются в файл."""
    configs = [simple_configs[0]]

    # Запускаем батч и собираем все результаты
    list(batch_manager.run_batch(configs, max_workers=1))

    # Проверяем, что файл результатов создан
    results_file = test_paths.RESULTS_DIR / "batch_results.csv"
    assert results_file.exists()

    # Проверяем содержимое файла
    df = pd.read_csv(results_file)
    assert len(df) == 1
    assert "key" in df.columns
    assert df.iloc[0]["key"] == configs[0].key


def test_run_batch_empty_list(batch_manager: BatchManager) -> None:
    """Тест: Запуск батча с пустым списком конфигураций."""
    results = list(batch_manager.run_batch([], max_workers=1))
    assert len(results) == 0


def test_run_batch_different_workers(batch_manager: BatchManager, simple_configs: List[SimulationConfig]) -> None:
    """Тест: Запуск батча с разным количеством воркеров."""
    # Тестируем с 1 воркером
    results_1 = list(batch_manager.run_batch(simple_configs, max_workers=1))
    assert len(results_1) == len(simple_configs)

    # Тестируем с 2 воркерами (если доступно)
    if multiprocessing.cpu_count() >= 2:
        results_2 = list(batch_manager.run_batch(simple_configs, max_workers=2))
        assert len(results_2) == len(simple_configs)

        # Проверяем, что результаты одинаковые (по ключам)
        # run_batch возвращает кортежи (completed, total, result)
        keys_1 = sorted([r[2]["key"] for r in results_1])
        keys_2 = sorted([r[2]["key"] for r in results_2])
        assert keys_1 == keys_2


def test_run_batch_metrics_included(batch_manager: BatchManager, simple_configs: List[SimulationConfig]) -> None:
    """Тест: Результаты батча содержат метрики."""
    configs = [simple_configs[0]]

    results = []
    for _completed, _total, result in batch_manager.run_batch(configs, max_workers=1):
        results.append(result)

    assert len(results) == 1
    result = results[0]

    # Проверяем наличие метрик
    assert "avg_density" in result
    assert "avg_delta" in result
    assert "avg_compression" in result
    assert "avg_shannon_entropy" in result
    assert "avg_fractal_dimension" in result

    # Проверяем, что метрики - числа
    assert isinstance(result["avg_density"], (int, float))
    assert isinstance(result["avg_delta"], (int, float))


def test_run_batch_universe_loading_error_handling(batch_manager: BatchManager, project_dirs: dict) -> None:
    """Тест: Обработка ошибок при загрузке вселенной."""
    # Создаем конфиг с несуществующим файлом вселенной
    config = SimulationConfig(
        key="test_error",
        grid_size=16,
        local_k=4,
        rules={"birth": (3,), "survive": (2, 3)},
    )

    # Создаем поврежденный файл вселенной
    universe_file = batch_manager.cache_dir / f"{config.key}.npz"
    universe_file.parent.mkdir(parents=True, exist_ok=True)
    # Создаем пустой файл (поврежденный)
    universe_file.write_bytes(b"invalid data")

    # Попытка запустить батч должна обработать ошибку
    results = []
    for _completed, _total, result in batch_manager.run_batch([config], max_workers=1):
        results.append(result)

    # Проверяем, что ошибка обработана
    assert len(results) == 1
    assert "error" in results[0] or results[0]["final_status"] == "Error"
