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

    def reset_for_new_run(self, history_depth, grid_size, stability_params):
        # Этот метод вызывается Оркестратором перед каждым запуском
        self.analytics_engine = AnalyticsEngine(metrics_to_calculate=['density', 'delta']) # Упростим для примера
        self.mi_analyzer = MutualInformationAnalyzer(grid_size=grid_size, history_depth=history_depth)
        self.stability_params = stability_params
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