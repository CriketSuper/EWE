import numpy as np
import matplotlib.pyplot as plt
from numba.typed import List
import zlib

from universe_gen import generate_universe
from simulator_core import simulation_step

if __name__ == "__main__":
    
    # --- НАСТРОЙКИ СИМУЛЯЦИИ ---
    KEY = "MemoryShort"
    GRID_SIZE = 128
    LOCAL_K = 8
    CHAOS_K = 2
    CHAOS_PROBABILITY = 0.35
    RECIPROCITY_F = 1
    
    BIRTH_NUMS = (3,4)
    SURVIVE_RULES = (1,4)
 
    # Настройки Карты Стабильности
    STABILITY_INCREMENT = 5
    STABILITY_DECAY = 1
    STABILITY_THRESHOLD = 3 

    # --- ПЕРЕМЕННЫЕ ДЛЯ ИНТЕРАКТИВНОСТИ ---
    is_paused = True
    is_clear = True
    speeds = [0.5, 0.2, 0.1, 0.05, 0.01, 0.001] 
    simulation_speed_index = 4

    # 1. Генерируем вселенную
    initial_state_2d, web_topology = generate_universe( 
        master_key=KEY, size=GRID_SIZE, local_k=LOCAL_K, 
        chaos_k=CHAOS_K, chaos_probability=CHAOS_PROBABILITY,
        reciprocity_f=RECIPROCITY_F, is_clear=is_clear
    )
    
    web_typed = List()  
    for sublist in web_topology:
        web_typed.append(List(sublist))

    current_state = initial_state_2d.copy()

    # --- ОБРАБОТЧИКИ СОБЫТИЙ ---
    def on_key_press(event):
        global is_paused, simulation_speed_index
        if event.key == ' ':
            is_paused = not is_paused
            status = "PAUSED" if is_paused else "RUNNING"
            print(f"Simulation {status}")
        elif event.key == 'right':
            simulation_speed_index = max(0, simulation_speed_index - 1)
            print(f"Speed increased. Pause: {speeds[simulation_speed_index]}s")
        elif event.key == 'left':
            simulation_speed_index = min(len(speeds) - 1, simulation_speed_index + 1)
            print(f"Speed decreased. Pause: {speeds[simulation_speed_index]}s")

    def on_click(event):
        global current_state
        if event.inaxes != ax_state: return
        try:
            x, y = int(round(event.xdata)), int(round(event.ydata))
            if 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE:
                current_state[y, x] = 1 - current_state[y, x]
                print(f"Flipped cell at ({x}, {y})")
                img_state.set_data(current_state)
                fig.canvas.draw_idle()
        except (TypeError, ValueError):
            pass # Игнорируем клики вне поля

    # 2. Настройка Визуализации
    print("Setting up visualization...")
    fig, (ax_state, ax_stability) = plt.subplots(1, 2, figsize=(20, 10))
    
    fig.canvas.mpl_connect('key_press_event', on_key_press)
    fig.canvas.mpl_connect('button_press_event', on_click)
    
    img_state = ax_state.imshow(current_state, cmap='gray_r', vmin=0, vmax=1)
    
    stability_map = np.zeros_like(current_state, dtype=np.float32)
    color_map_display = np.zeros((GRID_SIZE, GRID_SIZE, 3), dtype=np.float32)
    img_stability = ax_stability.imshow(color_map_display)
    
    plt.ion()
    plt.show()

    # 3. Главный Цикл Симуляции
    print("\n--- INTERACTIVE CONTROLS ---")
    print("Spacebar: Pause / Resume")
    print("Right Arrow: Speed Up")
    print("Left Arrow: Slow Down")
    print("Mouse Click on Left Panel: Flip cell state")
    
    iteration = 0
    total_cells = GRID_SIZE * GRID_SIZE
    hot_cmap = plt.get_cmap('hot')
    
    # Создаем переменные для метрик здесь, чтобы они были доступны на паузе
    density, delta, compression = 0, 0, 0

    while True:
        try:
            if not is_paused:
                state_1d = current_state.flatten()
                
                next_state_1d = simulation_step(
                    state_1d, web_typed, SURVIVE_RULES, BIRTH_NUMS
                )
                
                next_state_2d = next_state_1d.reshape((GRID_SIZE, GRID_SIZE))

                density = np.sum(next_state_2d) / total_cells
                delta = np.sum(current_state != next_state_2d) / total_cells
                compression = len(zlib.compress(next_state_1d.tobytes())) / total_cells
                
                changed_mask = (current_state != next_state_2d)
                stability_map[changed_mask] += STABILITY_INCREMENT
                stability_map[~changed_mask] = np.maximum(0, stability_map[~changed_mask] - STABILITY_DECAY)
                
                current_state = next_state_2d
                iteration += 1

            title_text = f"Iter: {iteration} | Density: {density:.2%} | Delta: {delta:.2%} | Comp: {compression:.3f}"
            if is_paused: title_text += " [PAUSED]"
            ax_state.set_title(title_text)
            ax_stability.set_title("Stability Map (Blue=Static, Red/Yellow=Active)")

            color_map_display.fill(0)
            alive_mask = (current_state == 1)
            static_alive_mask = alive_mask & (stability_map <= STABILITY_THRESHOLD)
            active_alive_mask = alive_mask & (stability_map > STABILITY_THRESHOLD)
            color_map_display[static_alive_mask] = [0, 0, 1]
            if np.any(active_alive_mask):
                active_temps = stability_map[active_alive_mask]
                max_temp = np.max(active_temps)
                normalized_temp = active_temps / max_temp if max_temp > 0 else active_temps
                colors = hot_cmap(normalized_temp)[:, :3]
                color_map_display[active_alive_mask] = colors
            
            img_state.set_data(current_state)
            img_stability.set_data(color_map_display)
            
            plt.pause(speeds[simulation_speed_index])
            
        except (KeyboardInterrupt, SystemExit):
            print(f"\nSimulation stopped by user at iteration {iteration}.")
            break
        except Exception:
            print(f"\nVisualization window closed.")
            break