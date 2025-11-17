import pytest
from pathlib import Path
import pandas as pd

from app.services.project_service import LocalProjectService
from contracts.data_models import SimulationConfig
from app.config import PathsConfig

# pytest автоматически найдет и передаст сюда фикстуры из conftest.py

def test_load_config_success(valid_config_file: Path):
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
    assert config.key == 'TestKey'
    assert config.grid_size == 32
    # Проверяем, что значения по умолчанию тоже подтянулись
    assert config.local_k == 8 

def test_load_config_file_not_found():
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

def test_load_config_invalid_yaml(project_dirs: dict):
    """
    Тест: Попытка загрузить файл с некорректным синтаксисом YAML.
    """
    # Arrange
    service = LocalProjectService()
    invalid_yaml_path = project_dirs["experiments"] / "invalid.yaml"
    with open(invalid_yaml_path, 'w', encoding='utf-8') as f:
        f.write("key: Test\ngrid_size: - 32 # Некорректный синтаксис")
        
    # Act
    config = service.load_config(str(invalid_yaml_path))
    
    # Assert
    assert config is None

def test_load_config_invalid_data(project_dirs: dict):
    # Arrange
    service = LocalProjectService()
    invalid_data_path = project_dirs["experiments"] / "invalid_data.yaml"
    with open(invalid_data_path, 'w', encoding='utf-8') as f:
        f.write("key: Test\ngrid_size: 'not_an_int'")  # Некорректный тип
        
    # Act    
    config = service.load_config(str(invalid_data_path))
    
    # Assert
    assert config is None  # Должен вернуть None и залогировать ошибку

def test_list_project_files(project_dirs: dict, valid_config_file: Path):
    """
    Тест: Сканирование структуры проекта (исправленная версия).
    """
    # Arrange
    test_paths = PathsConfig(
        BASE_DIR=Path("."), # Не важно для этого теста
        EXPERIMENTS_DIR=project_dirs["experiments"],
        PRESETS_DIR=project_dirs["presets"],
        RESULTS_DIR=project_dirs["results"],
        LOG_DIR=Path("."),
        CACHE_DIR=Path(".")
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
    assert structure["presets"] == {} # Папка presets пуста

def test_save_results(project_dirs: dict):
    """
    Тест: Сохранение лога метрик в CSV.
    """
    # Arrange
    service = LocalProjectService()
    log_data = [
        {"iteration": 0, "density": 0.5},
        {"iteration": 1, "density": 0.48}
    ]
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
    
def test_save_results_empty_log(project_dirs: dict):
    # Arrange
    service = LocalProjectService()
    output_path = project_dirs["results"] / "empty_log.csv"
    
    # Act
    service.save_results(str(output_path), [])
    
    # Assert
    assert not output_path.exists()  # Файл не должен создаться
    
def test_save_results_error(project_dirs: dict):
    # Arrange
    service = LocalProjectService()
    output_path = project_dirs["results"] / "error.csv"
    invalid_log = [{"iteration": "not_int"}]
    
    # Act
    service.save_results(str(output_path), invalid_log)  # Должен залогировать и не упасть
    
def test_list_project_files_nested(project_dirs: dict, valid_config_file: Path):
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
        CACHE_DIR=Path(".")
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