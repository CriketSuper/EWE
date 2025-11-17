import pytest
from pathlib import Path
import yaml

# Эта фикстура будет автоматически создавать временную директорию для каждого теста
# и удалять ее после завершения, обеспечивая чистоту.
@pytest.fixture
def project_dirs(tmp_path: Path) -> dict:
    """Создает временную структуру директорий проекта."""
    base = tmp_path
    dirs = {
        "experiments": base / "experiments",
        "presets": base / "presets",
        "results": base / "results"
    }
    for d in dirs.values():
        d.mkdir()
    return dirs

# Эта фикстура создает один валидный YAML-файл для тестов
@pytest.fixture
def valid_config_file(project_dirs: dict) -> Path:
    config_data = {
        'key': 'TestKey',
        'grid_size': 32,
        'rules': {'birth': [3], 'survive': [2, 3]}
        # Остальные поля будут взяты из значений по умолчанию в SimulationConfig
    }
    config_path = project_dirs["experiments"] / "test_config.yaml"
    
    with open(config_path, 'w') as f:
        yaml.dump(config_data, f)
        
    return config_path