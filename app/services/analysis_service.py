import numpy as np
from scipy.stats import entropy
import zlib
import pandas as pd
import collections
from numba import jit
from tqdm import tqdm

from contracts.service_interfaces import IAnalysisService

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
        # Сюда переехала логика обновления карты стабильности из старого while-цикла
        changed_mask = (prev_state != current_state)
        current_map[changed_mask] += self.stability_params['increment']
        current_map[~changed_mask] = np.maximum(0, current_map[~changed_mask] - self.stability_params['decay'])
        return current_map

class AnalyticsEngine:
    """
    Класс для сбора, хранения и анализа метрик симуляции.
    """
    
    def __init__(self, metrics_to_calculate: list[str]):
        """
        Инициализирует движок с заданным списком метрик для отслеживания.
        Пример: ['density', 'delta', 'compression', 'shannon_entropy']
        """
        self.active_metrics = set(metrics_to_calculate)
        self.log = []
        self._total_cells = -1 # Будет инициализирован при первом вызове
        self._grid_shape = None

        print(f"AnalyticsEngine initialized with metrics: {sorted(list(self.active_metrics))}")

    # --- Приватные методы для вычисления каждой метрики ---
    
    def _calculate_density(self, state_1d: np.ndarray) -> float:
        return np.sum(state_1d) / self._total_cells

    def _calculate_delta(self, state_1d: np.ndarray, prev_state_1d: np.ndarray) -> float:
        return np.sum(state_1d != prev_state_1d) / self._total_cells

    def _calculate_compression(self, state_1d: np.ndarray) -> float:
        return len(zlib.compress(state_1d.tobytes())) / self._total_cells
    
    def _calculate_shannon_entropy(self, state_1d: np.ndarray) -> float:
        counts = np.bincount(state_1d, minlength=2)
        probabilities = counts / self._total_cells
        # Используем scipy.stats.entropy для безопасного и быстрого расчета
        return entropy(probabilities, base=2)

    def _calculate_fractal_dimension(self, state_2d: np.ndarray, threshold: float = 0.5) -> float:
        """
        Вычисляет фрактальную размерность 2D изображения методом Box-Counting.
        """
        pixels = (state_2d > threshold).astype(np.uint8)
        
        side = min(pixels.shape)
        if side == 0: return 0.0

        n = 2**np.floor(np.log2(side))
        log_n = int(np.log2(n))
        
        pixels = pixels[:int(n), :int(n)]
        
        sizes = 2**np.arange(log_n, 0, -1)
        counts = []
        
        for size in sizes:
            box_count = 0
            # Ускоренный подсчет с помощью reshape и np.any
            shape = (pixels.shape[0] // size, size, pixels.shape[1] // size, size)
            boxes = pixels.reshape(shape).transpose(0, 2, 1, 3)
            # Считаем коробки, в которых есть хотя бы одна активная клетка
            box_count = np.count_nonzero(np.any(boxes, axis=(2, 3)))
            counts.append(box_count)
            
        if not counts or all(c == 0 for c in counts):
            return 0.0

        # Аппроксимируем наклон графика log(counts) от log(1/sizes)
        # log(1/sizes) = -log(sizes)
        coeffs = np.polyfit(np.log(sizes), np.log(counts), 1)
        
        # Размерность - это -наклон
        return -coeffs[0]

    # --- Публичные методы для управления процессом ---

    def step(self, state_1d: np.ndarray, prev_state_1d: np.ndarray, iteration: int):
        """
        Вычисляет и записывает в лог все активные метрики для текущего шага.
        """
        if self._total_cells == -1:
            self._total_cells = state_1d.size
            
            if self._total_cells == 0: 
                return {}
            
            side_len = int(np.sqrt(self._total_cells))
            self._grid_shape = (side_len, side_len)

        current_metrics = {"iteration": iteration}

        if 'density' in self.active_metrics:
            current_metrics['density'] = self._calculate_density(state_1d)
        
        if 'delta' in self.active_metrics:
            # Дельта вычисляется только со второй итерации
            if prev_state_1d is not None:
                current_metrics['delta'] = self._calculate_delta(state_1d, prev_state_1d)
            else:
                current_metrics['delta'] = 0.0

        if 'compression' in self.active_metrics:
            current_metrics['compression'] = self._calculate_compression(state_1d)

        if 'shannon_entropy' in self.active_metrics:
            current_metrics['shannon_entropy'] = self._calculate_shannon_entropy(state_1d)
        
        if 'fractal_dimension' in self.active_metrics:
            state_2d = state_1d.reshape(self._grid_shape)
            current_metrics['fractal_dimension'] = self._calculate_fractal_dimension(state_2d)
        
        self.log.append(current_metrics)
        return current_metrics

    def get_averages(self) -> dict:
        """
        Вычисляет средние значения для всех собранных метрик в логе.
        """
        if not self.log:
            return {}
            
        # Создаем DataFrame из лога для удобного усреднения
        
        df = pd.DataFrame(self.log)
        
        # Усредняем все колонки, кроме итерации
        averages = df.drop(columns=['iteration']).mean().to_dict()
        return averages

    def save_log_to_csv(self, filepath: str):
        """
        Сохраняет полный лог метрик в CSV файл.
        """
        if not self.log:
            print("Warning: Log is empty. Nothing to save.")
            return
            
        df = pd.DataFrame(self.log)
        df.to_csv(filepath, index=False)
        print(f"Metrics log saved to '{filepath}'")

# TODO: insert this to MI class
# jit-скомпилированная функция для ускорения "сырых" вычислений
@jit(nopython=True)
def calculate_mi_for_pair(series_a, series_b):
    """
    Быстро вычисляет mutual_info_score для двух временных рядов.
    """
    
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
        """
        
        if not self.is_buffer_full or len(self.history) < max_lag * 2:
            print("[MI Analyzer] Error: Not enough history data.")
            return {}

        history_matrix = np.array(self.history, dtype=np.uint8)
        
        # Если нам не передали готовые зонды, выбираем их сами
        if probe_indices is None:
            flat_stability_map = stability_map.flatten()
            probe_indices = np.argsort(flat_stability_map)[::-1][:num_probes]

        results = {}

        for probe_idx in tqdm(probe_indices, desc="[MI Analysis] Analyzing probes"):
            probe_series = history_matrix[:, probe_idx]
            best_targets = []
            
            for target_idx in range(self.total_cells):
                
                if probe_idx == target_idx: 
                    continue
                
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

# --- Пример использования класса (для тестирования) ---
if __name__ == "__main__":
    print("--- Testing AnalyticsEngine ---")
    
    # Инициализируем движок, чтобы он считал все метрики
    engine = AnalyticsEngine(metrics_to_calculate=['density', 'delta', 'compression', 'shannon_entropy', 'fractal_dimension'])

    # Создаем тестовые данные
    grid_size = 64
    total_cells = grid_size * grid_size
    prev_state = np.random.randint(2, size=total_cells, dtype=np.uint8)
    current_state = np.random.randint(2, size=total_cells, dtype=np.uint8)

    # Делаем несколько "шагов"
    engine.step(prev_state, None, iteration=0)
    metrics_t1 = engine.step(current_state, prev_state, iteration=1)

    print("\nMetrics at iteration 1:")
    for key, value in metrics_t1.items():
        print(f"  - {key}: {value:.4f}")

    # Получаем средние значения
    avg_metrics = engine.get_averages()
    print("\nAverage metrics over 2 iterations:")
    for key, value in avg_metrics.items():
        print(f"  - {key}: {value:.4f}")

    # Сохраняем лог
    engine.save_log_to_csv("test_log.csv")