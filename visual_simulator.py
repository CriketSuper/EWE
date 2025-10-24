import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm # <--- НОВОЕ: импортируем colormaps
from numba.typed import List
import zlib

from universe_gen import generate_universe
from simulator_core import simulation_step

if __name__ == "__main__":
    
    # --- НАСТРОЙКИ СИМУЛЯЦИИ ---
    # Interesting
    KEY = "Dense"
    GRID_SIZE = 128
    LOCAL_K = 8
    REWIRE_P = 0.1
    RECIPROCITY_F = 1.0
    
    BIRTH_NUMS = (3,) 
    SURVIVE_MIN = 4
    SURVIVE_MAX = 8
    
    # 
    # KEY = "Exotic"
    # GRID_SIZE = 128
    # LOCAL_K = 8
    # REWIRE_P = 0.01
    # RECIPROCITY_F = 1.0
    
    # BIRTH_NUMS = (1,3,5,7) 
    # SURVIVE_MIN = 1
    # SURVIVE_MAX = 7
    
    # --- Настройки Карты Стабильности ---
    STABILITY_INCREMENT = 3
    STABILITY_DECAY = 1
    STABILITY_THRESHOLD = 3

    # 1. Генерируем вселенную
    initial_state_2d, web_topology = generate_universe(
        master_key=KEY, size=GRID_SIZE, local_k=LOCAL_K, 
        rewire_p=REWIRE_P, reciprocity_f=RECIPROCITY_F
    )
    
    web_typed = List()
    for sublist in web_topology:
        web_typed.append(List(sublist))

    # 2. Настройка Визуализации
    print("Setting up visualization...")
    fig, (ax_state, ax_stability) = plt.subplots(1, 2, figsize=(20, 10))
    
    # Левое окно (без изменений)
    current_state = initial_state_2d
    img_state = ax_state.imshow(current_state, cmap='gray_r', vmin=0, vmax=1)
    ax_state.set_title("CGM Simulation - Iteration: 0")
    
    # Правое окно: Обновленная Карта Стабильности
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
    
    # Получаем цветовую карту 'hot'
    hot_cmap = cm.get_cmap('hot')
    
    while True:
        try:
            state_1d = current_state.flatten()
            next_state_1d = simulation_step(
                state_1d, web_typed, SURVIVE_MIN, SURVIVE_MAX, BIRTH_NUMS
            )
            next_state_2d = next_state_1d.reshape((GRID_SIZE, GRID_SIZE))

            # Сбор метрик (без изменений)
            density = np.sum(next_state_2d) / total_cells
            delta = np.sum(current_state != next_state_2d) / total_cells
            compression = len(zlib.compress(next_state_1d.tobytes())) / total_cells
            title_text = (
                f"Iter: {iteration} | Density: {density:.2%} | "
                f"Delta: {delta:.2%} | Comp: {compression:.3f}"
            )
            ax_state.set_title(title_text)
            
            # Обновление Карты Стабильности (температуры)
            changed_mask = (current_state != next_state_2d)
            stability_map[changed_mask] += STABILITY_INCREMENT
            stability_map[~changed_mask] = np.maximum(0, stability_map[~changed_mask] - STABILITY_DECAY)

            # --- ОБНОВЛЕННЫЙ БЛОК: Формирование цветного изображения ---
            
            # 1. Сначала все черное (мертвая пустота)
            color_map_display.fill(0)
            
            # 2. Находим все "живые" клетки
            alive_mask = (next_state_2d == 1)
            
            # 3. Находим среди них "застывшие камни"
            static_alive_mask = alive_mask & (stability_map <= STABILITY_THRESHOLD)
            
            # 4. И "активные" (осцилляторы/хаос)
            active_alive_mask = alive_mask & (stability_map > STABILITY_THRESHOLD)
            
            # 5. Раскрашиваем
            # "Застывшие" живые клетки - синие
            color_map_display[static_alive_mask] = [0, 0, 1] # RGB для синего
            
            # "Активные" живые клетки раскрашиваем по "горячей" шкале
            if np.any(active_alive_mask):
                active_temps = stability_map[active_alive_mask]
                max_temp = np.max(active_temps)
                if max_temp == 0: max_temp = 1
                
                # Нормализуем температуру только для активных клеток
                normalized_temp = active_temps / max_temp
                
                # Получаем цвета из colormap и убираем альфа-канал
                colors = hot_cmap(normalized_temp)[:, :3]
                
                # Присваиваем цвета
                color_map_display[active_alive_mask] = colors
            
            # --- Обновляем оба окна ---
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