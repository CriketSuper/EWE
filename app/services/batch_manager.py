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
    stop_event = None
    if len(job_data) == 3:
        config, universe_file, stop_event = job_data
    else:
        config, universe_file = job_data

    max_iterations = config.runtime.max_iterations
    max_history_size = config.runtime.max_history_size
    metrics_interval = config.runtime.metrics_interval

    simulation_service = LocalPythonSimulationService()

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

    history = collections.OrderedDict()
    final_status = "Chaotic"
    final_iteration = max_iterations
    cycle_length = 0
    prev_state_1d = None
    stopped_by_user = False

    rules = {
        "birth": config.rules.get("birth", (3,)),
        "survive": config.rules.get("survive", (2, 3)),
    }
    birth_nums = tuple(rules["birth"])
    survive_nums = tuple(rules["survive"])

    for iteration in range(max_iterations):
        if stop_event is not None and stop_event.is_set():
            final_status = "Stopped"
            final_iteration = iteration
            stopped_by_user = True
            break

        current_state_1d = simulation_service.get_current_state_1d()

        if np.sum(current_state_1d) == 0:
            final_status = "Died"
            final_iteration = iteration
            break

        state_hash = hashlib.sha1(current_state_1d.tobytes()).hexdigest()
        if state_hash in history:
            previous_iteration = history[state_hash]
            cycle_len_found = iteration - previous_iteration

            final_status = "Static" if cycle_len_found == 1 else "Oscillator"
            final_iteration = iteration
            cycle_length = cycle_len_found
            break

        history[state_hash] = iteration

        if len(history) > max_history_size:
            history.popitem(last=False)

        if iteration % metrics_interval == 0:
            analytics_engine.step(current_state_1d, prev_state_1d, iteration)

        step_result = simulation_service.run_step(rules)
        prev_state_1d = step_result.prev_state

    if final_iteration % metrics_interval != 0:
        final_state_1d = simulation_service.get_current_state_1d()
        analytics_engine.step(final_state_1d, prev_state_1d, final_iteration)

    avg_metrics = analytics_engine.get_averages()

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

    for metric_name, avg_value in avg_metrics.items():
        result_dict[f"avg_{metric_name}"] = round(avg_value, 4)

    return result_dict


class BatchManager(IBatchManager):
    def __init__(self, project_service: IProjectService, cache_dir: str | Path | None = None) -> None:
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
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        universe_file = self.cache_dir / f"{config.key}.npz"

        if not universe_file.exists():
            logger.info(f"Generating universe for key: {config.key}")

            simulation_service = LocalPythonSimulationService()
            universe = simulation_service.setup_simulation(config)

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
        if not configs:
            logger.warning("No configs provided for batch run")
            return

        self._reset_stop_state()
        total_count = len(configs)
        logger.info(f"Starting batch run: {total_count} experiments with {max_workers} workers")

        logger.info("Phase 1: Preparing universes...")
        jobs: list[tuple[SimulationConfig, str]] = []
        for config in configs:
            if self._stop_requested.is_set():
                self._last_run_stopped = True
                logger.warning("Batch stop requested during preparation phase")
                break
            config_for_run = self._apply_overrides(config, runtime_overrides, track_metrics)
            universe_file = self._prepare_universe(config_for_run)
            jobs.append((config_for_run, universe_file))

        if not jobs:
            logger.warning("No jobs prepared for batch run")
            return

        logger.info(f"Phase 2: Running simulations on {max_workers} CPU cores...")
        completed_count = 0
        results: list[dict] = []

        manager = multiprocessing.Manager()
        stop_event = manager.Event()
        self._mp_stop_event = stop_event
        try:
            if self._stop_requested.is_set():
                stop_event.set()

            with multiprocessing.Pool(processes=max_workers) as pool:
                jobs_iter = iter(jobs)
                active_jobs: list = []

                def _submit_next_job() -> bool:
                    if self._stop_requested.is_set():
                        return False
                    try:
                        config_for_run, universe_file = next(jobs_iter)
                    except StopIteration:
                        return False
                    async_result = pool.apply_async(
                        _worker_run_simulation, ((config_for_run, universe_file, stop_event),)
                    )
                    active_jobs.append(async_result)
                    return True

                for _ in range(max(1, int(max_workers))):
                    if not _submit_next_job():
                        break

                while active_jobs:
                    progressed = False
                    for idx in range(len(active_jobs) - 1, -1, -1):
                        async_result = active_jobs[idx]
                        if not async_result.ready():
                            continue
                        progressed = True
                        active_jobs.pop(idx)
                        try:
                            result = async_result.get()
                        except Exception as exc:
                            result = {"key": "unknown", "final_status": "Error", "error": str(exc)}

                        completed_count += 1
                        results.append(result)
                        yield (completed_count, total_count, result)

                        if not self._stop_requested.is_set():
                            _submit_next_job()

                    if self._stop_requested.is_set():
                        self._last_run_stopped = True
                        stop_event.set()

                    if not progressed:
                        time.sleep(0.05)
        finally:
            self._mp_stop_event = None
            manager.shutdown()

        if self._last_run_stopped:
            logger.warning(f"Batch run stopped by user: collected {completed_count}/{total_count} results")
        else:
            logger.success(f"Batch run completed: {completed_count}/{total_count} experiments")

        if results:
            if hasattr(self.project_service, "_paths") and hasattr(self.project_service._paths, "RESULTS_DIR"):
                results_file = str(self.project_service._paths.RESULTS_DIR / "batch_results.csv")
            else:
                results_file = os.path.join("results", "batch_results.csv")
            self.project_service.save_results(results_file, results)
