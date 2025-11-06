import numpy as np
import pandas as pd
import time
import statistics
from tqdm import tqdm
import matplotlib.pyplot as plt

# Импортируем все наши модули
from universe_gen import generate_universe
from simulator_core import simulation_step
from deep_analysis import MutualInformationAnalyzer

def calculate_average_mi(links: dict) -> float:
    """Вспомогательная функция для вычисления среднего MI по результатам анализа."""
    if not links:
        return 0.0
    
    all_mi_values = []
    for targets in links.values():
        for target_info in targets:
            all_mi_values.append(target_info['mi'])
            
    return statistics.mean(all_mi_values) if all_mi_values else 0.0


if __name__ == "__main__":
    
    # --- НАСТРОЙКИ ЭКСПЕРИМЕНТА "ИСТОРИЯ ЖИЗНИ" ---
    # Вставьте сюда "золотые" параметры вашего "Процессора"
    KEY = "SCA_Test"
    GRID_SIZE = 64 # Начнем с 64x64, чтобы было быстрее
    LOCAL_K = 4
    CHAOS_K = 2
    CHAOS_PROBABILITY = 0.005
    RECIPROCITY_F = 1.0
    
    BIRTH_NUMS = (0,) 
    SURVIVE_RULES = (3,4)
    
    # --- Настройки Кардиографа ---
    VERY_LONG_MAX_ITERATIONS = 50000 # Общая длина симуляции
    ANALYSIS_INTERVAL = 500        # Как часто делаем "снимок" MI (каждые 500 итераций)
    RESULTS_FILE = "life_history.csv"
    GRAPH_FILE = "life_history.png"

    # --- Настройки MI Анализа (как в visual_simulator) ---
    MI_HISTORY_DEPTH = 1024
    MI_NUM_PROBES = 20
    MI_MAX_LAG = 50
    MI_TOP_N = 5

    # 1. Генерация вселенной
    print("--- Generating Universe ---")
    current_state, web_topology, non_local_web_topology = generate_universe(
        master_key=KEY, size=GRID_SIZE, local_k=LOCAL_K, 
        chaos_k=CHAOS_K, chaos_probability=CHAOS_PROBABILITY,
        reciprocity_f=RECIPROCITY_F, is_clear=False
    )
    
    # Конвертация web_topology для Numba
    from numba.typed import List
    web_typed = List()
    for sublist in web_topology:
        web_typed.append(List(sublist))

    # 2. Инициализация инструментов
    mi_analyzer = MutualInformationAnalyzer(grid_size=GRID_SIZE, history_depth=MI_HISTORY_DEPTH)
    life_history_log = [] # Сюда будем записывать (итерация, avg_mi)
    
    print(f"\n--- Starting Long Run Analysis ({VERY_LONG_MAX_ITERATIONS} iterations) ---")
    
    # 3. Главный цикл с прогресс-баром
    # `tqdm` идеально подходит для отслеживания долгих процессов
    for iteration in tqdm(range(VERY_LONG_MAX_ITERATIONS), desc="Simulating"):
        
        # --- Шаг симуляции (стандартный код) ---
        state_1d = current_state.flatten()
        next_state_1d = simulation_step(state_1d, web_typed, SURVIVE_RULES, BIRTH_NUMS)
        current_state = next_state_1d.reshape((GRID_SIZE, GRID_SIZE))
        
        # --- Обновление истории MI ---
        mi_analyzer.update_history(next_state_1d)

        # --- Периодический Запуск MI-Анализа ---
        if iteration % ANALYSIS_INTERVAL == 0 and mi_analyzer.is_buffer_full:
            # Создаем временную Карту Стабильности (нужна для выбора зондов)
            # В реальном анализе можно обойтись без нее, но так проще
            temp_stability_map = np.zeros_like(current_state, dtype=np.float32)
            # Тут мы могли бы использовать реальную карту, но для простоты обойдемся
            
            # Запускаем анализ
            information_links = mi_analyzer.run_analysis(
                stability_map=temp_stability_map, # Передаем карту
                num_probes=MI_NUM_PROBES,
                max_lag=MI_MAX_LAG,
                top_n=MI_TOP_N
            )
            
            # Считаем среднее MI и записываем в лог
            avg_mi = calculate_average_mi(information_links)
            life_history_log.append({'iteration': iteration, 'avg_mi': avg_mi})
            
            # Выводим промежуточный результат в консоль
            tqdm.write(f"Iter {iteration}: Avg MI = {avg_mi:.4f}")

    print("\n--- Simulation Finished ---")

    # 4. Сохранение и Визуализация Результатов
    if life_history_log:
        df = pd.DataFrame(life_history_log)
        
        # Сохраняем "сырые" данные
        df.to_csv(RESULTS_FILE, index=False)
        print(f"Results saved to {RESULTS_FILE}")

        # Строим и сохраняем график
        plt.figure(figsize=(15, 7))
        plt.plot(df['iteration'], df['avg_mi'], marker='o', linestyle='-', markersize=4)
        plt.title(f'Life History of Universe "{KEY}" (MI Coherence over Time)')
        plt.xlabel("Iteration")
        plt.ylabel("Average Mutual Information (bits)")
        plt.grid(True)
        plt.ylim(bottom=0) # MI не может быть отрицательной
        
        # Добавляем линию тренда для наглядности
        if len(df) > 1:
            z = np.polyfit(df['iteration'], df['avg_mi'], 1)
            p = np.poly1d(z)
            plt.plot(df['iteration'], p(df['iteration']), "r--", label=f"Trendline (slope: {z[0]:.2e})")
            plt.legend()

        plt.savefig(GRAPH_FILE)
        print(f"Graph saved to {GRAPH_FILE}")
        # plt.show() # Раскомментируйте, если хотите увидеть график сразу
    else:
        print("No analysis data was collected.")