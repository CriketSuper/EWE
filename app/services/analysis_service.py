import numpy as np

from contracts.service_interfaces import IAnalysisService
from app.analysis_tools.mi_analyzer import MutualInformationAnalyzer
from app.analysis_tools.engine import AnalyticsEngine

class LocalPythonAnalysisService(IAnalysisService):
    """
    Python-реализация сервиса аналитики.
    Инкапсулирует существующие классы анализаторов.
    """
    def __init__(self):
        self.analytics_engine = None
        self.mi_analyzer = None
        self.stability_params = {}
        self.information_links_cache = {}

    def reset_for_new_run(self, history_depth, grid_size, stability_params):
        # Этот метод вызывается Оркестратором перед каждым запуском
        self.analytics_engine = AnalyticsEngine(metrics_to_calculate=['density', 'delta']) # Упростим для примера
        self.mi_analyzer = MutualInformationAnalyzer(grid_size=grid_size, history_depth=history_depth)
        self.stability_params = stability_params
        self.information_links_cache.clear()
        print("AnalysisService: Reset and ready for a new run.")

    def calculate_metrics(self, current_state_1d, prev_state_1d, iteration):
        return self.analytics_engine.step(current_state_1d, prev_state_1d, iteration)

    def update_history(self, state_1d):
        self.mi_analyzer.update_history(state_1d)

    def update_stability_map(self, current_map, current_state, prev_state):
        if prev_state is None: 
            return current_map 
        
        changed_mask = (prev_state != current_state)
        current_map[changed_mask] += self.stability_params['increment']
        current_map[~changed_mask] = np.maximum(0, current_map[~changed_mask] - self.stability_params['decay'])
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
        page_links = self.mi_analyzer.run_analysis(
            stability_map=stability_map,
            probe_indices=np.array(probe_indices)
        )
        
        # Сохраняем результат в кэш
        self.information_links_cache[cache_key] = page_links
        return page_links
    
    def clear_caches(self):
        self.information_links_cache.clear()
        if self.mi_analyzer:
            self.mi_analyzer.history.clear()
            self.mi_analyzer.is_buffer_full = False
    
    def get_web_links(self, web_data):
        """Простая утилита для конвертации web-топологии в формат для draw_links."""
        links = {}
        for i, neighbors in enumerate(web_data):
            if neighbors:
                links[i] = [{'target_idx': neighbor} for neighbor in neighbors]
        return links