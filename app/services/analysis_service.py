import numpy as np

from app.analysis_tools.engine import AnalyticsEngine
from app.analysis_tools.mi_analyzer import MutualInformationAnalyzer
from contracts.data_models import AnalysisConfig
from contracts.service_interfaces import IAnalysisService


class LocalPythonAnalysisService(IAnalysisService):
    """
    Python-реализация сервиса аналитики.
    """

    def __init__(self) -> None:
        self.analytics_engine = None
        self.mi_analyzer = None
        self.config = None
        self.stability_params = {}
        self.information_links_cache = {}

    def reset_for_new_run(self, config: AnalysisConfig, grid_size: int) -> None:
        self.config = config
        self.analytics_engine = AnalyticsEngine(metrics_to_calculate=["density", "delta"])  # Упростим для примера
        self.mi_analyzer = MutualInformationAnalyzer(grid_size=grid_size, history_depth=config.mi.history_depth)
        self.stability_params = {
            "increment": config.stability.increment,
            "decay": config.stability.decay,
            "threshold": config.stability.threshold,
        }
        self.information_links_cache.clear()
        print("AnalysisService: Reset and ready for a new run.")

    def calculate_metrics(self, current_state_1d: np.ndarray, prev_state_1d: np.ndarray, iteration: int) -> dict:
        return self.analytics_engine.step(current_state_1d, prev_state_1d, iteration)

    def update_history(self, state_1d: np.ndarray) -> None:
        self.mi_analyzer.update_history(state_1d)

    def update_stability_map(
        self, current_map: np.ndarray, current_state: np.ndarray, prev_state: np.ndarray
    ) -> np.ndarray:
        if prev_state is None:
            return current_map

        changed_mask = prev_state != current_state
        current_map[changed_mask] += self.stability_params["increment"]
        current_map[~changed_mask] = np.maximum(0, current_map[~changed_mask] - self.stability_params["decay"])
        return current_map

    @property
    def is_mi_ready(self) -> bool:
        """Реализуем проверку готовности."""
        return self.mi_analyzer is not None and self.mi_analyzer.is_buffer_full

    def run_mi_analysis_for_probes(self, stability_map: np.ndarray, probe_indices: list[int]) -> dict:
        """
        Выполняет анализ, используя внутренний кэш.
        Ключом для кэша будет кортеж из отсортированных индексов.
        """
        cache_key = tuple(sorted(probe_indices))
        if cache_key in self.information_links_cache:
            print(f"AnalysisService: MI links for probes {cache_key} found in cache.")
            return self.information_links_cache[cache_key]

        if not self.is_mi_ready:
            print("[MI Analysis] Cannot run: history buffer is not full.")
            return {}

        print(f"AnalysisService: MI links for probes {cache_key} not in cache. Calculating...")
        # Здесь мы могли бы передавать параметры MI (max_lag, top_n) из конфига
        page_links = self.mi_analyzer.run_analysis(stability_map=stability_map, probe_indices=np.array(probe_indices))

        # Сохраняем результат в кэш
        self.information_links_cache[cache_key] = page_links
        return page_links

    def clear_caches(self) -> None:
        self.information_links_cache.clear()
        if self.mi_analyzer:
            self.mi_analyzer.history.clear()
            self.mi_analyzer.is_buffer_full = False

    def get_web_links(self, web_data: list[list]) -> dict[int, list[dict[str, int]]]:
        """Простая утилита для конвертации web-топологии в формат для draw_links."""
        links = {}
        for i, neighbors in enumerate(web_data):
            if neighbors:
                links[i] = [{"target_idx": neighbor} for neighbor in neighbors]
        return links

    def run_mi_analysis_for_page(self, stability_map: np.ndarray, page_num: int) -> dict:
        """
        Реализация выбора зондов и запуска анализа.
        """
        if not self.is_mi_ready:
            print("AnalysisService: MI analysis requested, but service is not ready.")
            return {}

        # --- ЭТА ЛОГИКА ПЕРЕЕХАЛА ИЗ ОРКЕСТРАТОРА ---
        flat_stability_map = stability_map.flatten()
        sorted_indices = np.argsort(flat_stability_map)[::-1]

        # Мы больше не используем глобальный пейджинг, а работаем с переданным номером страницы
        start_index = (page_num - 1) * self.config.mi.num_probes
        end_index = start_index + self.config.mi.num_probes
        probe_indices_for_page = sorted_indices[start_index:end_index].tolist()

        # Вызываем наш уже существующий "низкоуровневый" метод
        return self.run_mi_analysis_for_probes(
            stability_map=stability_map,  # stability_map здесь не используется, но оставим для совместимости
            probe_indices=probe_indices_for_page,
        )

    def get_structural_links_for_probes(self, probe_indices: list[int], web_topology: list) -> dict:
        """Строит карту физических связей для заданных зондов."""
        links = {}
        if not web_topology:
            return links

        for probe_idx in probe_indices:
            # Проверяем, что индекс в пределах допустимого
            if probe_idx < len(web_topology):
                neighbors = web_topology[probe_idx]
                links[probe_idx] = [{"target_idx": neighbor} for neighbor in neighbors]

        return links
