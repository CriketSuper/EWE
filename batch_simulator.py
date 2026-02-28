from pathlib import Path
import multiprocessing

import pandas as pd
import yaml
from loguru import logger
from tqdm import tqdm

from app.config import settings, setup_logging
from app.services.batch_manager import BatchManager
from app.services.project_service import LocalProjectService
from contracts.data_models import SimulationConfig


def _parse_experiment_to_config(exp: dict) -> SimulationConfig | None:
    try:
        birth_nums = exp.get("birth_nums", [3])

        if "survive_nums" in exp:
            survive_nums = exp["survive_nums"]
        elif "survive_min" in exp and "survive_max" in exp:
            survive_nums = list(range(exp["survive_min"], exp["survive_max"] + 1))
        else:
            survive_nums = [2, 3]

        config_dict = {
            "key": exp.get("key", "unknown"),
            "grid_size": exp.get("grid_size", 128),
            "local_k": exp.get("local_k", 8),
            "nonlocal_k": exp.get("nonlocal_k", 0),
            "nonlocal_prob": exp.get("nonlocal_prob", 0.0),
            "reciprocity_f": exp.get("reciprocity_f", 1.0),
            "rules": {"birth": tuple(birth_nums), "survive": tuple(survive_nums)},
        }

        # Добавляем runtime/analysis параметры, если они указаны в YAML
        if "runtime" in exp:
            config_dict["runtime"] = exp["runtime"]
        if "analysis" in exp:
            config_dict["analysis"] = exp["analysis"]

        return SimulationConfig(**config_dict)
    except Exception as e:
        logger.error(f"Failed to parse experiment config: {e}")
        logger.debug(f"Problematic data: {exp}")
        return None

def load_configs_from_yaml(yaml_file: Path) -> list[SimulationConfig]:
    """
    Загружает YAML с группами экспериментов и преобразует в список SimulationConfig.
    """
    logger.info(f"Loading experiments from {yaml_file}...")

    with open(yaml_file, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    experiments_raw = []
    for group_name, experiments in (raw.get("experiment_groups") or {}).items():
        logger.debug(f"Loading group '{group_name}' with {len(experiments)} experiments")
        experiments_raw.extend(experiments)

    configs: list[SimulationConfig] = []
    for exp in experiments_raw:
        config = _parse_experiment_to_config(exp)
        if config is not None:
            configs.append(config)

    logger.success(f"Loaded {len(configs)} valid configurations")
    return configs


def load_configs_with_groups(yaml_file: Path) -> list[tuple[str, dict, SimulationConfig]]:
    """
    Загружает YAML и возвращает список (group_name, raw_experiment_dict, SimulationConfig).
    Используется в GUI для отображения групп и метаданных.
    """
    logger.info(f"Loading experiments (with groups) from {yaml_file}...")

    with open(yaml_file, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    group_map = raw.get("experiment_groups")
    if group_map is None:
        if isinstance(raw, list):
            group_map = {"Default": raw}
        elif isinstance(raw, dict):
            group_map = {"Default": [raw]}
        else:
            group_map = {}

    grouped_configs: list[tuple[str, dict, SimulationConfig]] = []
    for group_name, experiments in group_map.items():
        for exp in experiments or []:
            config = _parse_experiment_to_config(exp)
            if config is not None:
                grouped_configs.append((group_name, exp, config))

    logger.success(f"Loaded {len(grouped_configs)} valid configurations (grouped)")
    return grouped_configs


def save_results_excel(results: list[dict], filepath: Path) -> None:
    """Сохраняет результаты в Excel в добавление к CSV из BatchManager."""
    if not results:
        logger.warning("No results to save to Excel.")
        return

    filepath.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_excel(filepath, index=False, engine="openpyxl")
    logger.success(f"Results saved to '{filepath}'")


def main() -> None:
    setup_logging()
    multiprocessing.freeze_support()

    CONFIG_FILE = Path("experiments/experiments2.yaml")
    RESULTS_FILE = Path("results/full_results.xlsx")
    MAX_WORKERS = min(multiprocessing.cpu_count(), 8)
    CACHE_DIR = settings.paths.CACHE_DIR

    logger.info("=" * 60)
    logger.info("BATCH SIMULATOR (via BatchManager)")
    logger.info("=" * 60)
    logger.info(f"Config file: {CONFIG_FILE}")
    logger.info(f"Cache directory: {CACHE_DIR}")
    logger.info(f"Max workers: {MAX_WORKERS}")

    if not CONFIG_FILE.exists():
        logger.error(f"Config file not found: {CONFIG_FILE}")
        return

    configs = load_configs_from_yaml(CONFIG_FILE)
    if not configs:
        logger.error("No valid configurations found")
        return

    project_service = LocalProjectService()
    batch_manager = BatchManager(project_service=project_service, cache_dir=CACHE_DIR)

    results: list[dict] = []
    with tqdm(total=len(configs), desc="Running Experiments", unit="exp") as pbar:
        for completed, total, result in batch_manager.run_batch(configs, max_workers=MAX_WORKERS):
            results.append(result)
            pbar.update(1)
            status = result.get("final_status", "Unknown")
            key = result.get("key", "Unknown")
            pbar.set_postfix_str(f"{completed}/{total} last: {key[:16]} -> {status}")

    # BatchManager уже сохраняет CSV; дублируем в Excel для совместимости со старым скриптом
    save_results_excel(results, RESULTS_FILE)


if __name__ == "__main__":
    main()
