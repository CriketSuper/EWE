import numpy as np
from numba import jit
from numba.typed import List
from scipy.stats import entropy
import zlib
import pandas as pd

# --------------------------------------------------------------------------
#                            Simulation Core
# --------------------------------------------------------------------------

@jit(nopython=True)
def apply_rules_F(
    current_cell_state: int, 
    neighbor_sum: int, 
    SURVIVE_RULES: tuple = (-1,), 
    BIRTH_NUMS: tuple = (-1,)
) -> int:
    """
    Универсальная функция правил, поддерживающая диапазоны и списки.
    """
    if current_cell_state == 1:
        
        if len(SURVIVE_RULES) == 2 and SURVIVE_RULES[0] <= SURVIVE_RULES[1]:
            s_min, s_max = SURVIVE_RULES
            
            if neighbor_sum >= s_min and neighbor_sum <= s_max:
                return 1
            
        else:
            for s in SURVIVE_RULES:
                if neighbor_sum == s:
                    return 1
                
        return 0
    
    else:
        if len(BIRTH_NUMS) > 0:
            
            for b in BIRTH_NUMS:
                if neighbor_sum == b:
                    return 1
                
        return 0

# jit ускоряет функцию
@jit(nopython=True)
def simulation_step(
    current_state_1d: np.ndarray, 
    web: List, 
    SURVIVE_RULES: tuple, 
    BIRTH_NUMS: tuple
) -> np.ndarray:
    """
    Выполняет один шаг симуляции.
    """
    num_cells = len(current_state_1d)
    next_state_1d = np.zeros_like(current_state_1d)
    
    for i in range(num_cells):
        neighbor_indices = web[i]
        neighbor_sum = 0
        
        for neighbor_idx in neighbor_indices:
            neighbor_sum += current_state_1d[neighbor_idx]
        
        next_state_1d[i] = apply_rules_F(
            current_state_1d[i], 
            neighbor_sum, 
            SURVIVE_RULES, 
            BIRTH_NUMS
        )
        
    return next_state_1d

# --------------------------------------------------------------------------
#                      AnalyticsEngine
# --------------------------------------------------------------------------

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