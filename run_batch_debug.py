"""
Временный скрипт для отладки и запуска массовых экспериментов.
Использует BatchManager для параллельного выполнения симуляций.
"""

import multiprocessing
import os
from pathlib import Path

import yaml
from loguru import logger
from tqdm import tqdm

from app.config import settings, setup_logging
from app.services.batch_manager import BatchManager
from app.services.project_service import LocalProjectService
from contracts.data_models import SimulationConfig


def load_configs_from_yaml(yaml_file: str) -> list[SimulationConfig]:
    """
    Загружает конфигурации экспериментов из YAML файла.

    Args:
        yaml_file: Путь к YAML файлу с экспериментами

    Returns:
        Список объектов SimulationConfig
    """
    logger.info(f"Loading experiments from {yaml_file}...")

    with open(yaml_file, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)

    # Извлечение всех экспериментов из групп
    experiments_raw = []
    for group_name, experiments in config_data.get("experiment_groups", {}).items():
        logger.debug(f"Loading group '{group_name}' with {len(experiments)} experiments")
        experiments_raw.extend(experiments)

    # Преобразование в SimulationConfig
    configs = []
    for exp_data in experiments_raw:
        try:
            # Преобразование старого формата в новый
            config_dict = {
                "key": exp_data.get("key", "unknown"),
                "grid_size": exp_data.get("grid_size", 128),
                "local_k": exp_data.get("local_k", 8),
                "nonlocal_k": exp_data.get("nonlocal_k", 0),
                "nonlocal_prob": exp_data.get("nonlocal_prob", 0.0),
                "reciprocity_f": exp_data.get("reciprocity_f", 1.0),
            }

            # Обработка правил birth/survive
            birth_nums = exp_data.get("birth_nums", [3])

            if "survive_nums" in exp_data:
                survive_nums = exp_data["survive_nums"]
            elif "survive_min" in exp_data and "survive_max" in exp_data:
                survive_nums = list(range(exp_data["survive_min"], exp_data["survive_max"] + 1))
            else:
                survive_nums = [2, 3]

            config_dict["rules"] = {"birth": tuple(birth_nums), "survive": tuple(survive_nums)}

            config = SimulationConfig(**config_dict)
            configs.append(config)

        except Exception as e:
            logger.error(f"Failed to parse experiment config: {e}")
            logger.debug(f"Problematic data: {exp_data}")

    logger.success(f"Loaded {len(configs)} valid configurations")
    return configs


def main() -> None:
    """Основная функция для запуска батча экспериментов."""
    # Настройка логирования
    setup_logging()

    # Поддержка Windows
    multiprocessing.freeze_support()

    # Конфиг
    CONFIG_FILE = "experiments/experiments2.yaml"
    CACHE_DIR = settings.paths.CACHE_DIR
    MAX_WORKERS = min(multiprocessing.cpu_count(), 8)  # поменять тут, если надо (огран)

    logger.info("=" * 60)
    logger.info("BATCH EXPERIMENT RUNNER")
    logger.info("=" * 60)
    logger.info(f"Config file: {CONFIG_FILE}")
    logger.info(f"Cache directory: {CACHE_DIR}")
    logger.info(f"Max workers: {MAX_WORKERS}")
    logger.info("=" * 60)

    # Проверка существования файла конфигурации
    if not Path(CONFIG_FILE).exists():
        logger.error(f"Config file not found: {CONFIG_FILE}")
        return

    # Загрузка конфигураций
    configs = load_configs_from_yaml(CONFIG_FILE)

    if not configs:
        logger.error("No valid configurations found")
        return

    # Инициализация сервисов
    project_service = LocalProjectService()
    batch_manager = BatchManager(project_service=project_service, cache_dir=CACHE_DIR)

    # Запуск батча с прогресс-баром
    logger.info(f"Starting batch run for {len(configs)} experiments...")

    results = []
    with tqdm(total=len(configs), desc="Running Experiments", unit="exp") as pbar:
        for _completed, _total, result in batch_manager.run_batch(configs, max_workers=MAX_WORKERS):
            results.append(result)

            # Обновление прогресс-бара
            pbar.update(1)

            # Краткая информация о результате
            status = result.get("final_status", "Unknown")
            key = result.get("key", "Unknown")
            pbar.set_postfix_str(f"Last: {key[:20]} -> {status}")

    # Финальная статистика
    logger.info("=" * 60)
    logger.info("BATCH RUN COMPLETED")
    logger.info("=" * 60)
    logger.info(f"Total experiments: {len(results)}")

    # Подсчет статусов
    status_counts = {}
    for result in results:
        status = result.get("final_status", "Unknown")
        status_counts[status] = status_counts.get(status, 0) + 1

    logger.info("Status distribution:")
    for status, count in sorted(status_counts.items()):
        logger.info(f"  {status}: {count}")

    logger.success("All done! Check results/ directory for output files.")


if __name__ == "__main__":
    main()
