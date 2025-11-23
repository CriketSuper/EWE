import numpy as np
from loguru import logger

from app.analysis_tools.engine import AnalyticsEngine
from app.analysis_tools.mi_analyzer import MutualInformationAnalyzer
from contracts.data_models import AnalysisConfig
from contracts.service_interfaces import IAnalysisService


class LocalPythonAnalysisService(IAnalysisService):
    """
    Python-реализация сервиса аналитики.
    Полностью реализует интерфейс IAnalysisService, управляет инструментами анализа,
    кэшированием и логированием.
    """

    def __init__(self) -> None:
        self.analytics_engine = None
        self.mi_analyzer = None
        self.config = None
        self.stability_params = {}
        self.information_links_cache = {}
        logger.info("LocalPythonAnalysisService initialized.")

    @logger.catch(reraise=False, message="Error resetting AnalysisService")
    def reset_for_new_run(self, config: AnalysisConfig, grid_size: int) -> None:
        """
        Сбрасывает состояние анализатора для нового запуска.
        """
        logger.info("Resetting AnalysisService for a new run...")
        self.config = config

        # Инициализация движков
        # TODO: Список метрик можно вынести в конфиг
        self.analytics_engine = AnalyticsEngine(metrics_to_calculate=["density", "delta"])
        self.mi_analyzer = MutualInformationAnalyzer(grid_size=grid_size, history_depth=config.mi.history_depth)

        self.stability_params = {
            "increment": config.stability.increment,
            "decay": config.stability.decay,
            "threshold": config.stability.threshold,
        }

        # Очистка кэшей
        self.clear_caches()

        logger.success(
            f"AnalysisService reset complete. Grid size: {grid_size}, MI History Depth: {config.mi.history_depth}"
        )

    @logger.catch(default={}, reraise=False, message="Error calculating metrics")
    def calculate_metrics(self, current_state_1d: np.ndarray, prev_state_1d: np.ndarray, iteration: int) -> dict:
        """
        Рассчитывает метрики для текущего шага.
        """
        if self.analytics_engine is None:
            logger.error("AnalyticsEngine is not initialized. Call reset_for_new_run first.")
            return {}

        return self.analytics_engine.step(current_state_1d, prev_state_1d, iteration)

    def update_history(self, state_1d: np.ndarray) -> None:
        """
        Добавляет состояние в буфер истории для MI-анализа.
        """
        if self.mi_analyzer:
            self.mi_analyzer.update_history(state_1d)

    def update_stability_map(
        self, current_map: np.ndarray, current_state: np.ndarray, prev_state: np.ndarray
    ) -> np.ndarray:
        """
        Обновляет карту стабильности.
        """
        if prev_state is None:
            return current_map

        changed_mask = prev_state != current_state
        current_map[changed_mask] += self.stability_params["increment"]
        current_map[~changed_mask] = np.maximum(0, current_map[~changed_mask] - self.stability_params["decay"])
        return current_map

    @property
    def is_mi_ready(self) -> bool:
        """Проверяет, готов ли сервис к MI-анализу."""
        ready = self.mi_analyzer is not None and self.mi_analyzer.is_buffer_full
        if not ready and self.mi_analyzer is not None:
            # Можно добавить debug лог, если нужно отслеживать прогресс
            pass
        return ready

    @logger.catch(default={}, reraise=False, message="Error during MI analysis for probes")
    def run_mi_analysis_for_probes(self, stability_map: np.ndarray, probe_indices: list[int]) -> dict:
        """
        Выполняет анализ, используя внутренний кэш.
        Ключом для кэша будет кортеж из отсортированных индексов.
        """
        if not probe_indices:
            logger.warning("No probe indices provided for MI analysis.")
            return {}

        cache_key = tuple(sorted(probe_indices))

        if cache_key in self.information_links_cache:
            logger.info(f"MI links for probes {cache_key} found in cache.")
            return self.information_links_cache[cache_key]

        if not self.is_mi_ready:
            logger.warning("Cannot run MI analysis: history buffer is not full.")
            return {}

        logger.info(f"Calculating MI links for {len(probe_indices)} probes...")

        # Запуск анализа
        page_links = self.mi_analyzer.run_analysis(
            stability_map=stability_map,
            probe_indices=np.array(probe_indices),
            num_probes=len(probe_indices),  # Явно передаем количество, хотя оно и вычисляется внутри
        )

        # Сохраняем результат в кэш
        self.information_links_cache[cache_key] = page_links
        logger.success("MI analysis complete and cached.")
        return page_links

    def get_web_links(self, web_data: list[list]) -> dict[int, list[dict[str, int]]]:
        """Простая утилита для конвертации web-топологии в формат для draw_links."""
        links = {}
        if not web_data:
            return links

        for i, neighbors in enumerate(web_data):
            if neighbors:
                links[i] = [{"target_idx": neighbor} for neighbor in neighbors]
        return links

    @logger.catch(default={}, reraise=False, message="Error during MI analysis for page")
    def run_mi_analysis_for_page(self, stability_map: np.ndarray, page_num: int) -> dict:
        """
        Выбирает наиболее активные зонды для указанной страницы и выполняет для них MI-анализ.
        """
        if not self.is_mi_ready:
            logger.warning("MI analysis requested, but service is not ready.")
            return {}

        if self.config is None:
            logger.error("Configuration is missing. Call reset_for_new_run first.")
            return {}

        # Выбор зондов на основе карты стабильности
        flat_stability_map = stability_map.flatten()
        sorted_indices = np.argsort(flat_stability_map)[::-1]

        start_index = (page_num - 1) * self.config.mi.num_probes
        end_index = start_index + self.config.mi.num_probes

        # Проверка границ
        if start_index >= len(sorted_indices):
            logger.warning(f"Page {page_num} is out of bounds for probes.")
            return {}

        probe_indices_for_page = sorted_indices[start_index:end_index].tolist()

        logger.info(f"Selected probes for page {page_num}: {probe_indices_for_page}")

        # Делегируем выполнение методу с кэшированием
        return self.run_mi_analysis_for_probes(
            stability_map=stability_map,
            probe_indices=probe_indices_for_page,
        )

    def get_structural_links_for_probes(self, probe_indices: list[int], web_topology: list) -> dict:
        """Строит карту физических связей для заданных зондов."""
        links = {}
        if not web_topology:
            return links

        for probe_idx in probe_indices:
            if 0 <= probe_idx < len(web_topology):
                neighbors = web_topology[probe_idx]
                links[probe_idx] = [{"target_idx": neighbor} for neighbor in neighbors]
            else:
                logger.warning(f"Probe index {probe_idx} is out of bounds for web topology.")

        return links

    def get_structural_links_with_cache(self, probe_indices: list[int], web_topology: list) -> dict:
        """
        Возвращает структурные связи с использованием кэширования.
        Ключ кэша - отсортированный кортеж индексов зондов.
        """

        if not hasattr(self, "structural_links_cache"):
            self.structural_links_cache = {}

        cache_key = tuple(sorted(probe_indices))
        if cache_key in self.structural_links_cache:
            return self.structural_links_cache[cache_key]

        links = self.get_structural_links_for_probes(probe_indices, web_topology)
        self.structural_links_cache[cache_key] = links
        return links

    def clear_caches(self) -> None:
        """Очищает все внутренние кэши."""
        self.information_links_cache.clear()
        if hasattr(self, "structural_links_cache"):
            self.structural_links_cache.clear()

        if self.mi_analyzer:
            self.mi_analyzer.history.clear()
            self.mi_analyzer.is_buffer_full = False
        logger.info("AnalysisService caches cleared.")
