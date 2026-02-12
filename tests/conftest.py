from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _suppress_error_logs() -> None:
    """
    Подавляет ERROR-логи во время тестов.
    Тесты, которые ожидают ошибки, не должны засорять консоль.
    """
    try:
        from loguru import logger
    except Exception:
        return

    logger.remove()
    logger.add(lambda msg: print(msg, end=""), filter=lambda r: r["level"].name != "ERROR")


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
def valid_config_file(project_dirs: dict) -> Path:
    """Создает валидный YAML-файл конфигурации в experiments/."""
    config_path = project_dirs["experiments"] / "test_config.yaml"
    config_path.write_text(
        "key: TestKey\n"
        "grid_size: 32\n"
        "rules:\n"
        "  birth: [3]\n"
        "  survive: [2, 3]\n",
        encoding="utf-8",
    )
    return config_path
