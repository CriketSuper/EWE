import numpy as np
import matplotlib.pyplot as plt
from numba.typed import List
import zlib

from universe_gen import generate_universe
from simulator_core import simulation_step

if __name__ == "__main__":
    
    # --- НАСТРОЙКИ СИМУЛЯЦИИ ---
    # Вставьте сюда параметры интересной вселенной из results.csv!
    KEY = "Coral"
    GRID_SIZE = 128
    LOCAL_K = 8
    CHAOS_K = 4
    CHAOS_PROBABILITY = 0.07
    RECIPROCITY_F = 1.0
    
    # Правила F (в формате B/S)
    BIRTH_NUMS = (3,) 
    SURVIVE_MIN = 2
    SURVIVE_MAX = 3

    # Настройки Карты Стабильности
    STABILITY_INCREMENT = 5
    STABILITY_DECAY = 1
    STABILITY_THRESHOLD = 3 

    # 1. Генерируем вселенную
    initial_state_2d, web_topology = generate_universe(
        master_key=KEY, size=GRID_SIZE, local_k=LOCAL_K, 
        chaos_k=CHAOS_K, chaos_probability=CHAOS_PROBABILITY,
        reciprocity_f=RECIPROCITY_F
    )
    
    web_typed = List()
    for sublist in web_topology:
        web_typed.append(List(sublist))

    # 2. Настройка Визуализации
    print("Setting up visualization...")
    fig, (ax_state, ax_stability) = plt.subplots(1, 2, figsize=(20, 10))
    
    current_state = initial_state_2d
    img_state = ax_state.imshow(current_state, cmap='gray_r', vmin=0, vmax=1)
    ax_state.set_title("CGM Simulation - Iteration: 0")
    
    stability_map = np.zeros_like(current_state, dtype=np.float32)
    color_map_display = np.zeros((GRID_SIZE, GRID_SIZE, 3), dtype=np.float32)
    img_stability = ax_stability.imshow(color_map_display)
    ax_stability.set_title("Stability Map (Blue=Static, Red/Yellow=Active)")

    plt.ion()
    plt.show()

    # 3. Главный Цикл Симуляции
    print("Starting simulation loop... Press Ctrl+C in the console to stop.")
    iteration = 0
    total_cells = GRID_SIZE * GRID_SIZE
    
    # Исправляем предупреждение Matplotlib
    hot_cmap = plt.get_cmap('hot')
    
    # --- ГЛАВНОЕ ИСПРАВЛЕНИЕ: Создаем кортеж правил выживания ---
    # Теперь мы будем передавать в `simulation_step` один кортеж, а не два числа.
    survive_rules = (SURVIVE_MIN, SURVIVE_MAX)
    
    while True:
        try:
            state_1d = current_state.flatten()
            
            # --- ИСПРАВЛЕННЫЙ ВЫЗОВ ФУНКЦИИ ---
            # Передаем 4 аргумента вместо 5
            next_state_1d = simulation_step(
                state_1d, 
                web_typed, 
                survive_rules, # <--- Теперь один аргумент
                BIRTH_NUMS
            )
            
            next_state_2d = next_state_1d.reshape((GRID_SIZE, GRID_SIZE))

            # Сбор метрик (без изменений)
            density = np.sum(next_state_2d) / total_cells
            delta = np.sum(current_state != next_state_2d) / total_cells
            compression = len(zlib.compress(next_state_1d.tobytes())) / total_cells
            title_text = f"Iter: {iteration} | Density: {density:.2%} | Delta: {delta:.2%} | Comp: {compression:.3f}"
            ax_state.set_title(title_text)
            
            # Обновление Карты Стабильности (без изменений)
            changed_mask = (current_state != next_state_2d)
            stability_map[changed_mask] += STABILITY_INCREMENT
            stability_map[~changed_mask] = np.maximum(0, stability_map[~changed_mask] - STABILITY_DECAY)

            # Формирование цветного изображения (без изменений)
            color_map_display.fill(0)
            alive_mask = (next_state_2d == 1)
            static_alive_mask = alive_mask & (stability_map <= STABILITY_THRESHOLD)
            active_alive_mask = alive_mask & (stability_map > STABILITY_THRESHOLD)
            color_map_display[static_alive_mask] = [0, 0, 1]
            if np.any(active_alive_mask):
                active_temps = stability_map[active_alive_mask]
                max_temp = np.max(active_temps) if active_temps.size > 0 else 1.0
                if max_temp == 0: max_temp = 1.0
                normalized_temp = active_temps / max_temp
                colors = hot_cmap(normalized_temp)[:, :3]
                color_map_display[active_alive_mask] = colors
            
            # Обновление окон
            img_state.set_data(next_state_2d)
            img_stability.set_data(color_map_display)
            
            current_state = next_state_2d
            
            plt.pause(0.01)
            iteration += 1
            
        except (KeyboardInterrupt, SystemExit):
            print(f"\nSimulation stopped by user at iteration {iteration}.")
            break
        except Exception as e:
            print(f"\nVisualization window closed or error occurred: {e}")
            break