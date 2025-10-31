import numpy as np
from numba import jit
import collections

# jit-скомпилированная функция для ускорения "сырых" вычислений
@jit(nopython=True)
def calculate_mi_for_pair(series_a, series_b):
    """
    Быстро вычисляет mutual_info_score для двух временных рядов.
    Numba не умеет работать со scikit-learn напрямую, поэтому мы выносим
    математику в эту вспомогательную функцию.
    """
    # sklearn.metrics.mutual_info_score по сути делает это:
    # 1. Считаем совместную гистограмму (сколько раз встречались пары 00, 01, 10, 11)
    contingency = np.zeros((2, 2), dtype=np.float64)
    for i in range(len(series_a)):
        contingency[series_a[i], series_b[i]] += 1
    
    # 2. Дальше идет стандартная формула энтропии, которую Numba может вычислить
    total = np.sum(contingency)
    if total == 0:
        return 0.0

    p_xy = contingency / total
    p_x = np.sum(p_xy, axis=1)
    p_y = np.sum(p_xy, axis=0)
    
    mi = 0.0
    for i in range(2):
        for j in range(2):
            if p_xy[i, j] > 1e-12 and p_x[i] > 1e-12 and p_y[j] > 1e-12:
                mi += p_xy[i, j] * np.log(p_xy[i, j] / (p_x[i] * p_y[j]))
    
    return mi / np.log(2) # Нормализуем к базе 2, чтобы результат был в битах

class MutualInformationAnalyzer:
    """
    Анализирует временные ряды состояний для поиска нелокальных информационных связей.
    """
    def __init__(self, grid_size: int, history_depth: int = 1024):
        """
        :param grid_size: Размер сетки.
        :param history_depth: Сколько последних итераций хранить в памяти.
        """
        self.grid_size = grid_size
        self.total_cells = grid_size * grid_size
        self.history_depth = history_depth
        
        # Кольцевой буфер для хранения истории. 
        # `collections.deque` очень эффективен для этого.
        self.history = collections.deque(maxlen=history_depth)
        self.is_buffer_full = False

    def update_history(self, state_1d: np.ndarray):
        """Вызывается на каждой итерации для добавления нового состояния в историю."""
        self.history.append(state_1d.copy())
        if not self.is_buffer_full and len(self.history) == self.history_depth:
            self.is_buffer_full = True
            print("[MI Analyzer] History buffer is now full. Ready for analysis.")

    def run_analysis(self, stability_map: np.ndarray, probe_indices: np.ndarray = None, num_probes: int = 20, max_lag: int = 50, top_n: int = 5) -> dict:
        """
        Запускает полный анализ взаимной информации.
        Теперь может принимать `probe_indices` напрямую.
        """
        if not self.is_buffer_full or len(self.history) < max_lag * 2:
            print("[MI Analyzer] Error: Not enough history data.")
            return {}

        history_matrix = np.array(self.history, dtype=np.uint8)
        
        # --- ГЛАВНОЕ ИСПРАВЛЕНИЕ ---
        # Если нам не передали готовые зонды, выбираем их сами
        if probe_indices is None:
            flat_stability_map = stability_map.flatten()
            probe_indices = np.argsort(flat_stability_map)[::-1][:num_probes]
        # --- КОНЕЦ ИСПРАВЛЕНИЯ ---

        results = {}
        # Используем tqdm для наглядности, так как это долгий процесс
        from tqdm import tqdm
        for probe_idx in tqdm(probe_indices, desc="[MI Analysis] Analyzing probes"):
            probe_series = history_matrix[:, probe_idx]
            best_targets = []
            
            for target_idx in range(self.total_cells):
                if probe_idx == target_idx: continue
                target_series = history_matrix[:, target_idx]
                max_mi = -1.0
                best_lag = -1
                for lag in range(1, max_lag + 1):
                    mi = calculate_mi_for_pair(probe_series[:-lag], target_series[lag:])
                    if mi > max_mi:
                        max_mi = mi
                        best_lag = lag
                if max_mi > 0.01: # Порог отсечки шума
                    best_targets.append({'target_idx': target_idx, 'mi': max_mi, 'lag': best_lag})
            
            if best_targets:
                sorted_targets = sorted(best_targets, key=lambda x: x['mi'], reverse=True)
                results[probe_idx] = sorted_targets[:top_n]
                
        return results