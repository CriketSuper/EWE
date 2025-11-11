import matplotlib.pyplot as plt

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
    config = SimulationConfig() # Используем значения по умолчанию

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
                # --- Здесь код отрисовки из вашего старого цикла ---
                ax_state.clear()
                ax_stability.clear()

                title = f"Iter: {payload['iteration']}"
                if payload['metrics']:
                    title += f" | Density: {payload['metrics'].get('density', 0):.2%}"
                if payload['is_paused']:
                    title += " [PAUSED]"

                ax_state.set_title(title)
                ax_state.imshow(payload['state'], cmap='gray_r', vmin=0, vmax=1, interpolation='none')
                
                # Упрощенная отрисовка stability_map для примера
                ax_stability.set_title("Stability Map")
                ax_stability.imshow(payload['stability_map'], cmap='hot', interpolation='none')

                fig.canvas.draw_idle()
            
            plt.pause(0.001) # Пауза для отзывчивости GUI

        except (KeyboardInterrupt, SystemExit):
            print("\nSimulation stopped.")
            break