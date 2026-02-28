import collections
import contextlib
import hashlib
import multiprocessing
import os
import threading
import time
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np
from loguru import logger

from app.analysis_tools.engine import AnalyticsEngine
from app.config import settings
from app.services.project_service import LocalProjectService
from app.services.simulation_service import LocalPythonSimulationService
from contracts.data_models import MetricsConfig, SimulationConfig
from contracts.service_interfaces import IBatchManager, IProjectService


def _worker_run_simulation(job_data: Tuple[SimulationConfig, str, object] | Tuple[SimulationConfig, str]) -> Dict:
    """
    Воркер-функция для выполнения одной симуляции в отдельном процессе.
    Полностью изолирована - создает собственные экземпляры сервисов.

    Args:
        job_data: Кортеж (config, universe_file_path)

    Returns:
        Словарь с результатами эксперимента
    """
    stop_event = None
    if len(job_data) == 3:
        config, universe_file, stop_event = job_data
    else:
        config, universe_file = job_data

    # Параметры симуляции из конфига
    MAX_ITERATIONS = config.runtime.max_iterations
    MAX_HISTORY_SIZE = config.runtime.max_history_size
    METRICS_INTERVAL = config.runtime.metrics_interval

    # Создаем изолированные экземпляры сервисов
    simulation_service = LocalPythonSimulationService()

    # Настройка метрик для отслеживания
    metrics_cfg = getattr(getattr(config, "analysis", None), "metrics", None)
    if metrics_cfg is not None and getattr(metrics_cfg, "active_metrics", None):
        track_metrics = list(metrics_cfg.active_metrics)
    else:
        track_metrics = MetricsConfig().active_metrics
    analytics_engine = AnalyticsEngine(metrics_to_calculate=track_metrics)

    try:
        universe = LocalProjectService.load_universe_from_file(universe_file, config.grid_size)
        simulation_service.setup_from_universe(universe)
    except Exception as e:
        logger.error(f"Failed to load universe file {universe_file}: {e}")
        return {"key": config.key, "error": f"Failed to load universe: {e}", "final_status": "Error"}

    # Переменные для отслеживания состояния
    history = collections.OrderedDict()
    final_status = "Chaotic"
    final_iteration = MAX_ITERATIONS
    cycle_length = 0
    prev_state_1d = None
    stopped_by_user = False

    # Преобразование правил из SimulationConfig
    rules = {
        "birth": config.rules.get("birth", (3,)),
        "survive": config.rules.get("survive", (2, 3)),
    }
    birth_nums = tuple(rules["birth"])
    survive_nums = tuple(rules["survive"])

    # Основной цикл симуляции
    for iteration in range(MAX_ITERATIONS):
        if stop_event is not None and stop_event.is_set():
            final_status = "Stopped"
            final_iteration = iteration
            stopped_by_user = True
            break

        current_state_1d = simulation_service.get_current_state_1d()

        # Проверка на "смерть" вселенной
        if np.sum(current_state_1d) == 0:
            final_status = "Died"
            final_iteration = iteration
            break

        # Проверка на цикл через хеширование
        state_hash = hashlib.sha1(current_state_1d.tobytes()).hexdigest()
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
            analytics_engine.step(current_state_1d, prev_state_1d, iteration)

        # Шаг симуляции через сервис
        step_result = simulation_service.run_step(rules)
        prev_state_1d = step_result.prev_state

    # Финальный сбор метрик
    if final_iteration % METRICS_INTERVAL != 0:
        final_state_1d = simulation_service.get_current_state_1d()
        analytics_engine.step(final_state_1d, prev_state_1d, final_iteration)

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
        "stopped_by_user": stopped_by_user,
    }

    # Добавление средних метрик
    for metric_name, avg_value in avg_metrics.items():
        result_dict[f"avg_{metric_name}"] = round(avg_value, 4)

    return result_dict


class BatchManager(IBatchManager):
    """
    Менеджер для массового запуска экспериментов с поддержкой многопроцессорности.
    Использует headless архитектуру - воркеры полностью изолированы.
    """

    def __init__(self, project_service: IProjectService, cache_dir: str | Path | None = None) -> None:
        """
        Инициализация BatchManager.

        Args:
            project_service: Сервис для сохранения результатов
            cache_dir: Директория для кэширования вселенных
        """
        self.project_service = project_service
        self.cache_dir: Path = Path(cache_dir) if cache_dir is not None else settings.paths.CACHE_DIR
        self._stop_requested = threading.Event()
        self._mp_stop_event = None
        self._last_run_stopped = False
        logger.info(f"BatchManager initialized with cache_dir: {self.cache_dir}")

    def request_stop(self) -> None:
        self._stop_requested.set()
        if self._mp_stop_event is not None:
            with contextlib.suppress(Exception):
                self._mp_stop_event.set()

    def _reset_stop_state(self) -> None:
        self._stop_requested.clear()
        self._last_run_stopped = False

    def was_stopped(self) -> bool:
        return bool(self._last_run_stopped)

    def _prepare_universe(self, config: SimulationConfig) -> str:
        """
        Подготавливает (генерирует или загружает из кэша) вселенную для конфига.

        Args:
            config: Конфигурация симуляции

        Returns:
            Путь к файлу с вселенной
        """
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        universe_file = self.cache_dir / f"{config.key}.npz"

        if not universe_file.exists():
            logger.info(f"Generating universe for key: {config.key}")

            # Генерация через сервис симуляции
            simulation_service = LocalPythonSimulationService()
            universe = simulation_service.setup_simulation(config)

            # Сохранение как object array для совместимости
            web_as_object_array = np.array(universe.web_topology, dtype=object)
            non_local_web_as_object_array = np.array(universe.non_local_web, dtype=object)
            np.savez_compressed(
                universe_file,
                initial_state=universe.initial_state,
                web_topology=web_as_object_array,
                non_local_web=non_local_web_as_object_array,
            )

            logger.success(f"Universe generated and cached: {universe_file}")
        else:
            logger.debug(f"Universe found in cache: {universe_file}")

        return str(universe_file)

    def _apply_overrides(
        self,
        config: SimulationConfig,
        runtime_overrides: Optional[Dict[str, int]] = None,
        track_metrics: Optional[List[str]] = None,
    ) -> SimulationConfig:
        config_copy = config.model_copy(deep=True)
        if runtime_overrides:
            if "max_iterations" in runtime_overrides:
                config_copy.runtime.max_iterations = int(runtime_overrides["max_iterations"])
            if "max_history_size" in runtime_overrides:
                config_copy.runtime.max_history_size = int(runtime_overrides["max_history_size"])
            if "metrics_interval" in runtime_overrides:
                config_copy.runtime.metrics_interval = int(runtime_overrides["metrics_interval"])
        if track_metrics is not None:
            config_copy.analysis.metrics.active_metrics = list(track_metrics)
        return config_copy

    def run_batch(
        self,
        configs: List[SimulationConfig],
        max_workers: int = 4,
        runtime_overrides: Optional[Dict[str, int]] = None,
        track_metrics: Optional[List[str]] = None,
    ) -> Generator[Tuple[int, int, Dict], None, None]:
        """
        Запускает массовую симуляцию для списка конфигураций.

        Args:
            configs: Список конфигураций для запуска
            max_workers: Количество параллельных процессов
            runtime_overrides: Переопределения max_iterations/max_history_size/metrics_interval
            track_metrics: Список метрик для AnalyticsEngine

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
            config_for_run = self._apply_overrides(config, runtime_overrides, track_metrics)
            universe_file = self._prepare_universe(config_for_run)
            jobs.append((config_for_run, universe_file))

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
            # Используем путь из project_service, если доступен
            if hasattr(self.project_service, "_paths") and hasattr(self.project_service._paths, "RESULTS_DIR"):
                results_file = str(self.project_service._paths.RESULTS_DIR / "batch_results.csv")
            else:
                results_file = os.path.join("results", "batch_results.csv")
            self.project_service.save_results(results_file, results)
