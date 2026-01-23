"""
Тесты для ProjectService.
Включает как unit-тесты, так и интеграционные тесты, проверяющие работу сервиса в реальных сценариях.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.config import PathsConfig
from app.services.project_service import LocalProjectService
from contracts.data_models import SimulationConfig, Universe

# pytest автоматически найдет и передаст сюда фикстуры из conftest.py


def test_load_config_success(valid_config_file: Path) -> None:
    """
    Тест: Успешная загрузка корректного YAML-файла.
    """
    # Arrange (Подготовка)
    service = LocalProjectService()

    # Act (Действие)
    config = service.load_config(str(valid_config_file))

    # Assert (Проверка)
    assert config is not None
    assert isinstance(config, SimulationConfig)
    assert config.key == "TestKey"
    assert config.grid_size == 32
    # Проверяем, что значения по умолчанию тоже подтянулись
    assert config.local_k == 8


def test_load_config_file_not_found() -> None:
    """
    Тест: Попытка загрузить несуществующий файл.
    """
    # Arrange
    service = LocalProjectService()

    # Act
    config = service.load_config("non_existent_file.yaml")

    # Assert
    # Мы ожидаем, что @logger.catch вернет None
    assert config is None


def test_load_config_invalid_yaml(project_dirs: dict) -> None:
    """
    Тест: Попытка загрузить файл с некорректным синтаксисом YAML.
    """
    # Arrange
    service = LocalProjectService()
    invalid_yaml_path = project_dirs["experiments"] / "invalid.yaml"
    with open(invalid_yaml_path, "w", encoding="utf-8") as f:
        f.write("key: Test\ngrid_size: - 32 # Некорректный синтаксис")

    # Act
    config = service.load_config(str(invalid_yaml_path))

    # Assert
    assert config is None


def test_load_config_invalid_data(project_dirs: dict) -> None:
    # Arrange
    service = LocalProjectService()
    invalid_data_path = project_dirs["experiments"] / "invalid_data.yaml"
    with open(invalid_data_path, "w", encoding="utf-8") as f:
        f.write("key: Test\ngrid_size: 'not_an_int'")  # Некорректный тип

    # Act
    config = service.load_config(str(invalid_data_path))

    # Assert
    assert config is None  # Должен вернуть None и залогировать ошибку


def test_list_project_files(project_dirs: dict, valid_config_file: Path) -> None:
    """
    Тест: Сканирование структуры проекта (исправленная версия).
    """
    # Arrange
    test_paths = PathsConfig(
        BASE_DIR=Path("."),  # Не важно для этого теста
        EXPERIMENTS_DIR=project_dirs["experiments"],
        PRESETS_DIR=project_dirs["presets"],
        RESULTS_DIR=project_dirs["results"],
        LOG_DIR=Path("."),
        CACHE_DIR=Path("."),
    )
    # Создаем сервис, передавая ему наши временные пути
    service = LocalProjectService(paths=test_paths)

    # Act
    structure = service.list_project_files()

    # Assert
    assert "experiments" in structure
    assert "presets" in structure
    assert "results" in structure
    assert "test_config.yaml" in structure["experiments"]
    assert structure["presets"] == {}  # Папка presets пуста


def test_save_results(project_dirs: dict) -> None:
    """
    Тест: Сохранение лога метрик в CSV.
    """
    # Arrange
    service = LocalProjectService()
    log_data = [{"iteration": 0, "density": 0.5}, {"iteration": 1, "density": 0.48}]
    output_path = project_dirs["results"] / "test_log.csv"

    # Act
    service.save_results(str(output_path), log_data)

    # Assert
    assert output_path.exists()
    # Проверим содержимое
    df = pd.read_csv(output_path)
    assert len(df) == 2
    assert "density" in df.columns
    assert df.iloc[1]["density"] == 0.48


def test_save_results_empty_log(project_dirs: dict) -> None:
    # Arrange
    service = LocalProjectService()
    output_path = project_dirs["results"] / "empty_log.csv"

    # Act
    service.save_results(str(output_path), [])

    # Assert
    assert not output_path.exists()  # Файл не должен создаться


def test_save_results_error(project_dirs: dict) -> None:
    # Arrange
    service = LocalProjectService()
    output_path = project_dirs["results"] / "error.csv"
    invalid_log = [{"iteration": "not_int"}]

    # Act
    service.save_results(str(output_path), invalid_log)  # Должен залогировать и не упасть


def test_list_project_files_nested(project_dirs: dict, valid_config_file: Path) -> None:
    """
    Тест: Сканирование с вложенными директориями.
    """
    # Arrange
    test_paths = PathsConfig(
        BASE_DIR=Path("."),  # Не важно
        EXPERIMENTS_DIR=project_dirs["experiments"],
        PRESETS_DIR=project_dirs["presets"],
        RESULTS_DIR=project_dirs["results"],
        LOG_DIR=Path("."),
        CACHE_DIR=Path("."),
    )
    service = LocalProjectService(paths=test_paths)  # Передаём temp paths!

    nested_dir = project_dirs["experiments"] / "subdir"
    nested_dir.mkdir()
    nested_file = nested_dir / "nested.yaml"
    nested_file.touch()

    # Act
    structure = service.list_project_files()

    # Assert
    assert "subdir" in structure["experiments"]
    assert isinstance(structure["experiments"]["subdir"], dict)
    assert "nested.yaml" in structure["experiments"]["subdir"]
    assert structure["experiments"]["subdir"]["nested.yaml"] == {}
    assert "test_config.yaml" in structure["experiments"]
    assert structure["experiments"]["test_config.yaml"] == {}


# ==================== ИНТЕГРАЦИОННЫЕ ТЕСТЫ ДЛЯ PROJECT_SERVICE ====================


def test_load_and_save_universe_integration(project_dirs: dict) -> None:
    """Тест: Загрузка и сохранение вселенной в реальном сценарии."""
    service = LocalProjectService()

    # Создаем тестовую вселенную
    grid_size = 16
    initial_state = np.random.randint(0, 2, (grid_size, grid_size), dtype=np.uint8)
    web_topology = [[i + 1 if i < grid_size * grid_size - 1 else 0] for i in range(grid_size * grid_size)]
    non_local_web = [[] for _ in range(grid_size * grid_size)]

    universe = Universe(
        initial_state=initial_state,
        web_topology=web_topology,
        non_local_web=non_local_web,
    )

    # Сохраняем вселенную вручную (как это делает batch_manager)
    cache_dir = project_dirs["results"].parent / "cache"
    cache_dir.mkdir(exist_ok=True)
    universe_file = cache_dir / "test_universe.npz"

    web_as_object_array = np.array(universe.web_topology, dtype=object)
    non_local_web_as_object_array = np.array(universe.non_local_web, dtype=object)
    np.savez_compressed(
        universe_file,
        initial_state=universe.initial_state,
        web_topology=web_as_object_array,
        non_local_web=non_local_web_as_object_array,
    )

    # Загружаем вселенную через сервис
    loaded_universe = LocalProjectService.load_universe_from_file(str(universe_file), grid_size)

    # Проверяем корректность загрузки
    assert loaded_universe.initial_state.shape == (grid_size, grid_size)
    assert np.array_equal(loaded_universe.initial_state, initial_state)
    assert len(loaded_universe.web_topology) == grid_size * grid_size
    assert len(loaded_universe.non_local_web) == grid_size * grid_size


def test_load_universe_1d_compatibility(project_dirs: dict) -> None:
    """Тест: Совместимость с 1D форматом initial_state (старые кэши)."""
    cache_dir = project_dirs["results"].parent / "cache"
    cache_dir.mkdir(exist_ok=True)
    universe_file = cache_dir / "test_universe_1d.npz"

    grid_size = 16
    initial_state_1d = np.random.randint(0, 2, grid_size * grid_size, dtype=np.uint8)
    web_topology = [[] for _ in range(grid_size * grid_size)]

    np.savez_compressed(
        universe_file,
        initial_state=initial_state_1d,  # Сохраняем как 1D
        web_topology=np.array(web_topology, dtype=object),
    )

    # Загружаем - должен автоматически преобразовать в 2D
    loaded_universe = LocalProjectService.load_universe_from_file(str(universe_file), grid_size)
    assert loaded_universe.initial_state.shape == (grid_size, grid_size)
    assert loaded_universe.initial_state.flatten().tolist() == initial_state_1d.tolist()


def test_load_universe_missing_nonlocal_web(project_dirs: dict) -> None:
    """Тест: Загрузка вселенной без non_local_web (старые кэши)."""
    cache_dir = project_dirs["results"].parent / "cache"
    cache_dir.mkdir(exist_ok=True)
    universe_file = cache_dir / "test_universe_no_nl.npz"

    grid_size = 16
    initial_state = np.random.randint(0, 2, (grid_size, grid_size), dtype=np.uint8)
    web_topology = [[] for _ in range(grid_size * grid_size)]

    np.savez_compressed(
        universe_file,
        initial_state=initial_state,
        web_topology=np.array(web_topology, dtype=object),
        # non_local_web отсутствует
    )

    # Загружаем - должен создать пустой non_local_web
    loaded_universe = LocalProjectService.load_universe_from_file(str(universe_file), grid_size)
    assert len(loaded_universe.non_local_web) == grid_size * grid_size
    assert all(len(web) == 0 for web in loaded_universe.non_local_web)


def test_config_and_results_workflow(project_dirs: dict, valid_config_file: Path) -> None:
    """Тест: Полный рабочий процесс загрузки конфига и сохранения результатов."""
    test_paths = PathsConfig(
        BASE_DIR=Path("."),
        EXPERIMENTS_DIR=project_dirs["experiments"],
        PRESETS_DIR=project_dirs["presets"],
        RESULTS_DIR=project_dirs["results"],
        LOG_DIR=Path("."),
        CACHE_DIR=Path("."),
    )
    service = LocalProjectService(paths=test_paths)

    # 1. Загружаем конфиг
    config = service.load_config(str(valid_config_file))
    assert config is not None
    assert config.key == "TestKey"

    # 2. Генерируем результаты симуляции
    results = []
    for i in range(10):
        result = {
            "iteration": i,
            "density": 0.5 + i * 0.01,
            "delta": 0.1 + i * 0.02,
            "key": config.key,
        }
        results.append(result)

    # 3. Сохраняем результаты
    output_path = project_dirs["results"] / f"{config.key}_results.csv"
    service.save_results(str(output_path), results)

    # 4. Проверяем сохранение
    assert output_path.exists()
    df = pd.read_csv(output_path)
    assert len(df) == 10
    assert "density" in df.columns
    assert "delta" in df.columns
    assert df.iloc[0]["key"] == config.key


def test_list_project_files_with_results(project_dirs: dict, valid_config_file: Path) -> None:
    """Тест: Сканирование структуры проекта с результатами."""
    test_paths = PathsConfig(
        BASE_DIR=Path("."),
        EXPERIMENTS_DIR=project_dirs["experiments"],
        PRESETS_DIR=project_dirs["presets"],
        RESULTS_DIR=project_dirs["results"],
        LOG_DIR=Path("."),
        CACHE_DIR=Path("."),
    )
    service = LocalProjectService(paths=test_paths)

    # Создаем несколько файлов результатов
    (project_dirs["results"] / "result1.csv").touch()
    (project_dirs["results"] / "result2.csv").touch()
    (project_dirs["results"] / "subdir").mkdir()
    (project_dirs["results"] / "subdir" / "nested_result.csv").touch()

    # Сканируем структуру
    structure = service.list_project_files()

    # Проверяем результаты
    assert "result1.csv" in structure["results"]
    assert "result2.csv" in structure["results"]
    assert "subdir" in structure["results"]
    assert "nested_result.csv" in structure["results"]["subdir"]


def test_save_results_batch_format(project_dirs: dict) -> None:
    """Тест: Сохранение результатов в формате батча (как в batch_manager)."""
    service = LocalProjectService()

    # Результаты в формате batch_manager
    batch_results = [
        {
            "key": "test_batch_1",
            "grid_size": 16,
            "local_k": 4,
            "final_status": "Static",
            "end_iteration": 100,
            "avg_density": 0.5,
            "avg_delta": 0.1,
        },
        {
            "key": "test_batch_2",
            "grid_size": 16,
            "local_k": 4,
            "final_status": "Oscillator",
            "end_iteration": 200,
            "avg_density": 0.6,
            "avg_delta": 0.2,
        },
    ]

    output_path = project_dirs["results"] / "batch_results.csv"
    service.save_results(str(output_path), batch_results)

    # Проверяем сохранение
    assert output_path.exists()
    df = pd.read_csv(output_path)
    assert len(df) == 2
    assert "key" in df.columns
    assert "final_status" in df.columns
    assert "avg_density" in df.columns
    assert df.iloc[0]["key"] == "test_batch_1"
    assert df.iloc[1]["key"] == "test_batch_2"


def test_multiple_configs_workflow(project_dirs: dict) -> None:
    """Тест: Работа с несколькими конфигурациями."""
    test_paths = PathsConfig(
        BASE_DIR=Path("."),
        EXPERIMENTS_DIR=project_dirs["experiments"],
        PRESETS_DIR=project_dirs["presets"],
        RESULTS_DIR=project_dirs["results"],
        LOG_DIR=Path("."),
        CACHE_DIR=Path("."),
    )
    service = LocalProjectService(paths=test_paths)

    # Создаем несколько конфигов
    configs_data = [
        {"key": "config1", "grid_size": 16, "rules": {"birth": [3], "survive": [2, 3]}},
        {"key": "config2", "grid_size": 32, "rules": {"birth": [3], "survive": [2, 3]}},
        {"key": "config3", "grid_size": 64, "rules": {"birth": [3], "survive": [2, 3]}},
    ]

    import yaml

    config_files = []
    for config_data in configs_data:
        config_path = project_dirs["experiments"] / f"{config_data['key']}.yaml"
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(config_data, f)
        config_files.append(config_path)

    # Загружаем все конфиги
    loaded_configs = []
    for config_file in config_files:
        config = service.load_config(str(config_file))
        assert config is not None
        loaded_configs.append(config)

    # Проверяем, что все загружены корректно
    assert len(loaded_configs) == 3
    assert loaded_configs[0].key == "config1"
    assert loaded_configs[1].grid_size == 32
    assert loaded_configs[2].grid_size == 64
