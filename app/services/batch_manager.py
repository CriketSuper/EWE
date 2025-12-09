import collections
import hashlib
import multiprocessing
import os
from typing import Dict, Generator, List, Tuple

import core_engine_rs as core_engine
import numpy as np
from loguru import logger

from app.analysis_tools.engine import AnalyticsEngine
from app.services.analysis_service import LocalPythonAnalysisService
from app.services.simulation_service import LocalPythonSimulationService
from contracts.data_models import SimulationConfig
from contracts.service_interfaces import IProjectService


def _worker_run_simulation(job_data: Tuple[SimulationConfig, str]) -> Dict:
    """
    Воркер-функция для выполнения одной симуляции в отдельном процессе.
    Полностью изолирована - создает собственные экземпляры сервисов.

    Args:
        job_data: Кортеж (config, universe_file_path)

    Returns:
        Словарь с результатами эксперимента
    """
    config, universe_file = job_data

    # Параметры симуляции
    MAX_ITERATIONS = 100000
    MAX_HISTORY_SIZE = 100000
    METRICS_INTERVAL = 100

    # Создаем изолированные экземпляры сервисов (для будущего использования)
    # simulation_service = LocalPythonSimulationService()
    # analysis_service = LocalPythonAnalysisService()

    # Настройка метрик для отслеживания
    TRACK_METRICS = ["density", "delta", "compression", "shannon_entropy", "fractal_dimension"]
    analytics_engine = AnalyticsEngine(metrics_to_calculate=TRACK_METRICS)

    try:
        # Загрузка вселенной из кэша
        data = np.load(universe_file, allow_pickle=True)
        current_state = data["initial_state"]
        web_topology = data["web_topology"]
    except Exception as e:
        logger.error(f"Failed to load universe file {universe_file}: {e}")
        return {"key": config.key, "error": f"Failed to load universe: {e}", "final_status": "Error"}

    # Инициализация Rust движка
    engine = core_engine.RustSimulationEngine(web_topology.tolist())

    # Переменные для отслеживания состояния
    history = collections.OrderedDict()
    final_status = "Chaotic"
    final_iteration = MAX_ITERATIONS
    cycle_length = 0
    prev_state_1d = None

    # Преобразование правил из SimulationConfig
    birth_nums = tuple(config.rules.get("birth", (3,)))
    survive_nums = tuple(config.rules.get("survive", (2, 3)))

    # Основной цикл симуляции
    for iteration in range(MAX_ITERATIONS):
        # Проверка на "смерть" вселенной
        if np.sum(current_state) == 0:
            final_status = "Died"
            final_iteration = iteration
            break

        state_1d = current_state.flatten()

        # Проверка на цикл через хеширование
        state_hash = hashlib.sha1(state_1d.tobytes()).hexdigest()
        if state_hash in history:
            previous_iteration = history[state_hash]
            cycle_len_found = iteration - previous_iteration

            final_status = "Static" if cycle_len_found == 1 else "Oscillator"

            final_iteration = iteration
            cycle_length = cycle_len_found
            break

        history[state_hash] = iteration

        # Ограничение размера истории
        if len(history) > MAX_HISTORY_SIZE:
            history.popitem(last=False)

        # Периодический сбор метрик
        if iteration % METRICS_INTERVAL == 0:
            analytics_engine.step(state_1d, prev_state_1d, iteration)

        # Шаг симуляции через Rust движок
        prev_state_1d = state_1d
        next_state_1d = engine.step(
            state_1d, np.array(survive_nums, dtype=np.uint8), np.array(birth_nums, dtype=np.uint8)
        )
        current_state = next_state_1d.reshape((config.grid_size, config.grid_size))

    # Финальный сбор метрик
    if final_iteration % METRICS_INTERVAL != 0:
        analytics_engine.step(current_state.flatten(), prev_state_1d, final_iteration)

    # Получение средних значений метрик
    avg_metrics = analytics_engine.get_averages()

    # Формирование результата
    result_dict = {
        "key": config.key,
        "grid_size": config.grid_size,
        "local_k": config.local_k,
        "nonlocal_k": config.nonlocal_k,
        "nonlocal_prob": config.nonlocal_prob,
        "reciprocity_f": config.reciprocity_f,
        "birth_nums": str(birth_nums),
        "survive_nums": str(survive_nums),
        "final_status": final_status,
        "end_iteration": final_iteration,
        "cycle_length": cycle_length,
    }

    # Добавление средних метрик
    for metric_name, avg_value in avg_metrics.items():
        result_dict[f"avg_{metric_name}"] = round(avg_value, 4)

    return result_dict


class BatchManager:
    """
    Менеджер для массового запуска экспериментов с поддержкой многопроцессорности.
    Использует headless архитектуру - воркеры полностью изолированы.
    """

    def __init__(self, project_service: IProjectService, cache_dir: str = "universe_cache") -> None:
        """
        Инициализация BatchManager.

        Args:
            project_service: Сервис для сохранения результатов
            cache_dir: Директория для кэширования вселенных
        """
        self.project_service = project_service
        self.cache_dir = cache_dir
        logger.info(f"BatchManager initialized with cache_dir: {cache_dir}")

    def _prepare_universe(self, config: SimulationConfig) -> str:
        """
        Подготавливает (генерирует или загружает из кэша) вселенную для конфига.

        Args:
            config: Конфигурация симуляции

        Returns:
            Путь к файлу с вселенной
        """
        os.makedirs(self.cache_dir, exist_ok=True)

        universe_file = os.path.join(self.cache_dir, f"{config.key}.npz")

        if not os.path.exists(universe_file):
            logger.info(f"Generating universe for key: {config.key}")

            # Генерация через Rust
            initial_state, web, non_local_web = core_engine.py_generate_universe(
                master_key=config.key,
                size=config.grid_size,
                local_k=config.local_k,
                nonlocal_k=config.nonlocal_k,
                nonlocal_prob=config.nonlocal_prob,
                reciprocity_f=config.reciprocity_f,
                is_clear=False,
            )

            # Сохранение как object array для совместимости
            web_as_object_array = np.array(web, dtype=object)
            np.savez_compressed(universe_file, initial_state=initial_state, web_topology=web_as_object_array)

            logger.success(f"Universe generated and cached: {universe_file}")
        else:
            logger.debug(f"Universe found in cache: {universe_file}")

        return universe_file

    def run_batch(
        self, configs: List[SimulationConfig], max_workers: int = 4
    ) -> Generator[Tuple[int, int, Dict], None, None]:
        """
        Запускает массовую симуляцию для списка конфигураций.

        Args:
            configs: Список конфигураций для запуска
            max_workers: Количество параллельных процессов

        Yields:
            Кортежи (completed_count, total_count, result_dict)
        """
        if not configs:
            logger.warning("No configs provided for batch run")
            return

        total_count = len(configs)
        logger.info(f"Starting batch run: {total_count} experiments with {max_workers} workers")

        # Фаза 1: Подготовка вселенных (однопоточно)
        logger.info("Phase 1: Preparing universes...")
        jobs = []
        for config in configs:
            universe_file = self._prepare_universe(config)
            jobs.append((config, universe_file))

        logger.success(f"All {total_count} universes prepared")

        # Фаза 2: Параллельный запуск симуляций
        logger.info(f"Phase 2: Running simulations on {max_workers} CPU cores...")

        completed_count = 0
        results = []

        with multiprocessing.Pool(processes=max_workers) as pool:
            # imap_unordered для получения результатов по мере готовности
            results_iterator = pool.imap_unordered(_worker_run_simulation, jobs)

            for result in results_iterator:
                completed_count += 1
                results.append(result)

                # Возвращаем прогресс через генератор
                yield (completed_count, total_count, result)

        logger.success(f"Batch run completed: {completed_count}/{total_count} experiments")

        # Сохранение результатов через project_service
        if results:
            results_file = os.path.join("results", "batch_results.csv")
            self.project_service.save_results(results_file, results)
            logger.success(f"Results saved to {results_file}")
