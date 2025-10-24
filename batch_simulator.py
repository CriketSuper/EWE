import numpy as np
from numba import jit
from numba.typed import List
import hashlib
import collections
import yaml
import pandas as pd # <--- НОВОЕ: импортируем Pandas
import os
import time
import zlib
import statistics

from universe_gen import generate_universe
from simulator_core import simulation_step

def run_simulation(config: dict):
    # --- Убрали results_writer, теперь функция возвращает результат ---
    exp_id = config['id']
    key = config['key']
    grid_size = config['grid_size']
    local_k = config['local_k']
    rewire_p = config['rewire_p']
    reciprocity_f = config['reciprocity_f']
    birth_nums = tuple(config['birth_nums'])
    survive_min = config['survive_min']
    survive_max = config['survive_max']
    
    MAX_ITERATIONS = 100000
    MAX_HISTORY_SIZE = 20000
    METRICS_INTERVAL = 100
    
    print(f"\n--- Running Experiment: {exp_id} ---")
    
    current_state, web_topology = generate_universe(
        master_key=key, size=grid_size, local_k=local_k, rewire_p=rewire_p, reciprocity_f=reciprocity_f
    )
    
    web_typed = List()
    for sublist in web_topology:
        web_typed.append(List(sublist))

    history = collections.OrderedDict()
    metrics_log = []
    
    final_status = "Chaotic" # Статус по умолчанию
    final_iteration = MAX_ITERATIONS
    cycle_length = 0

    for iteration in range(MAX_ITERATIONS):
        if np.sum(current_state) == 0:
            print(f"[{exp_id}] Died at {iteration}.")
            final_status = "Died"
            final_iteration = iteration
            break # Прерываем цикл

        state_1d = current_state.flatten()
        state_bytes = state_1d.tobytes()
        state_hash = hashlib.sha1(state_bytes).hexdigest()

        if state_hash in history:
            previous_iteration = history[state_hash]
            cycle_len_found = iteration - previous_iteration
            
            if cycle_len_found == 1:
                print(f"[{exp_id}] Static at {iteration}.")
                final_status = "Static"
            else:
                print(f"[{exp_id}] !!! OSCILLATOR DETECTED !!! (Length: {cycle_len_found})")
                final_status = "Oscillator"

            final_iteration = iteration
            cycle_length = cycle_len_found
            break # Прерываем цикл

        history[state_hash] = iteration
        if len(history) > MAX_HISTORY_SIZE:
            history.popitem(last=False)
            
        next_state_1d = simulation_step(state_1d, web_typed, survive_min, survive_max, birth_nums)

        if iteration % METRICS_INTERVAL == 0:
            total_cells = grid_size * grid_size
            density = np.sum(next_state_1d) / total_cells
            delta = np.sum(state_1d != next_state_1d) / total_cells
            compression = len(zlib.compress(next_state_1d.tobytes())) / total_cells
            metrics_log.append({"density": density, "delta": delta, "compression": compression})

        current_state = next_state_1d.reshape((grid_size, grid_size))
        
        if iteration % 10000 == 0 and iteration > 0:
            print(f"[{exp_id}] ...iter {iteration}")
            
    # --- Собираем итоговые метрики ---
    avg_density = statistics.mean([m['density'] for m in metrics_log]) if metrics_log else 0
    avg_delta = statistics.mean([m['delta'] for m in metrics_log]) if metrics_log else 0
    avg_compression = statistics.mean([m['compression'] for m in metrics_log]) if metrics_log else 0

    # --- Возвращаем словарь с результатами ---
    return {
        "id": exp_id,
        "key": key,
        "grid_size": grid_size,
        "local_k": local_k,
        "rewire_p": rewire_p,
        "reciprocity_f": reciprocity_f,
        "birth_nums": str(birth_nums),
        "survive_rules": f"S{survive_min}-{survive_max}",
        "final_status": final_status,
        "end_iteration": final_iteration,
        "cycle_length": cycle_length,
        "avg_density": avg_density,
        "avg_delta": avg_delta,
        "avg_compression": avg_compression
    }

if __name__ == "__main__":
    
    CONFIG_FILE = 'experiments.yaml'
    # --- ИЗМЕНЕНИЕ 1: Меняем имя файла результатов ---
    RESULTS_FILE = 'full_results.xlsx'
    
    print(f"Loading experiments from {CONFIG_FILE}...")
    with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
        config_data = yaml.safe_load(f)
    experiments = config_data['experiments']
    print(f"Found {len(experiments)} experiments to run.")
    
    all_results = []
    start_time = time.time()
    
    for i, exp_config in enumerate(experiments):
        print(f"\n{'='*50}\nStarting experiment {i+1} of {len(experiments)}")
        # run_simulation теперь возвращает словарь с результатами
        result_data = run_simulation(exp_config)
        all_results.append(result_data)
        
    end_time = time.time()
    print(f"\n{'='*50}\nAll experiments finished in {(end_time - start_time)/60:.2f} minutes.")
    
    # --- ИЗМЕНЕНИЕ 2: Сохраняем все результаты в XLSX с помощью Pandas ---
    print(f"Saving all {len(all_results)} results to '{RESULTS_FILE}'...")
    df = pd.DataFrame(all_results)
    
    # Используем to_excel вместо to_csv
    df.to_excel(RESULTS_FILE, index=False, engine='openpyxl')
    
    print("Save complete.")