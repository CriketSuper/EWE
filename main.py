import matplotlib.pyplot as plt
import numpy as np

# Импортируем наши новые компоненты
from app.backend.orchestrator import SimulationOrchestrator
from app.services.simulation_service import LocalPythonSimulationService
from app.services.analysis_service import LocalPythonAnalysisService
from contracts.data_models import SimulationConfig

# Глобальная переменная для доступа из обработчика событий
orchestrator = None

def on_key_press(event):
    """Новый, чистый обработчик событий, который просто вызывает методы Оркестратора."""
    if not orchestrator:
        return
        
    if event.key == ' ':
        orchestrator.toggle_pause()

# --- ОСНОВНОЙ КОД ---
if __name__ == "__main__":
    
    # 1. Создаем конфигурацию
    config = SimulationConfig(grid_size=64) # Используем значения по умолчанию

    # 2. Создаем и "внедряем" зависимости (сервисы)
    sim_service = LocalPythonSimulationService()
    analysis_service = LocalPythonAnalysisService()
    orchestrator = SimulationOrchestrator(sim_service, analysis_service)

    # 3. Запускаем симуляцию
    orchestrator.setup_simulation(config)
    orchestrator.toggle_pause() # Сразу снимаем с паузы для старта

    # 4. Настраиваем визуализацию (код из старого файла)
    fig, (ax_state, ax_stability) = plt.subplots(1, 2, figsize=(20, 10))
    fig.canvas.mpl_connect('key_press_event', on_key_press)
    plt.ion()
    plt.show()

    # 5. Главный цикл, управляемый Оркестратором
    while True:
        try:
            # Получаем от оркестратора все данные, нужные для отрисовки
            payload = orchestrator.run_single_step()
            
            if payload:
                ax_state.clear()
                ax_stability.clear()

                title = f"Iter: {payload['iteration']}"
                if payload['metrics']:
                    title += f" | Density: {payload['metrics'].get('density', 0):.2%}"
                if payload['is_paused']:
                    title += " [PAUSED]"

                ax_state.set_title(title)
                ax_state.imshow(payload['state'], cmap='gray_r', vmin=0, vmax=1, interpolation='none')
                
                current_state = payload['state']
                
                stability_map = payload['stability_map']
                
                # Важно! Получаем порог из конфига, который хранится в оркестраторе
                stability_threshold = orchestrator.config.stability_threshold 
                
                # 2. Создаем "холст" для цветного отображения
                color_map_display = np.zeros((config.grid_size, config.grid_size, 3), dtype=np.float32)
                
                # 3. Находим маски для разных типов клеток, как в старом коде
                alive_mask = (current_state == 1)
                
                # Синие клетки = живые И со стабильностью <= порога
                static_alive_mask = alive_mask & (stability_map <= stability_threshold)
                
                # "Горячие" клетки = живые И со стабильностью > порога
                active_alive_mask = alive_mask & (stability_map > stability_threshold)

                # 4. Раскрашиваем холст
                color_map_display[static_alive_mask] = [0, 0, 1]  # Синий цвет

                # Раскрашиваем "горячие" клетки (код из старого файла)
                if np.any(active_alive_mask):
                    hot_cmap = plt.get_cmap('hot')
                    active_temps = stability_map[active_alive_mask]
                    max_temp = np.max(active_temps) if active_temps.size > 0 else 1.0
                    if max_temp == 0: max_temp = 1.0
                    normalized_temp = active_temps / max_temp
                    colors = hot_cmap(normalized_temp)[:, :3]
                    color_map_display[active_alive_mask] = colors
                
                # 5. Отображаем результат
                ax_stability.imshow(color_map_display, interpolation='none')
                # --- КОНЕЦ ИСПРАВЛЕННОЙ ЛОГИКИ ---

                fig.canvas.draw_idle()
            
            plt.pause(0.001) # Пауза для отзывчивости GUI

        except (KeyboardInterrupt, SystemExit):
            print("\nSimulation stopped.")
            break