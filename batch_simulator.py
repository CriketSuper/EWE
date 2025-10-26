import numpy as np
from numba.typed import List
import hashlib
import collections
import yaml
import pandas as pd
import os
import time
import zlib
import statistics

from universe_gen import generate_universe
from simulator_core import simulation_step

def run_simulation(config: dict):
    exp_id = config['id']
    key = config['key']
    grid_size = config['grid_size']
    local_k = config['local_k']
    chaos_k = config['chaos_k']
    chaos_probability = config['chaos_probability']
    reciprocity_f = config['reciprocity_f']
    
    birth_nums = tuple(config.get('birth_nums', []))

    if 'survive_nums' in config:
        survive_rules = tuple(config['survive_nums'])
        survive_rules_str = f"S{str(config['survive_nums'])}"
    elif 'survive_min' in config and 'survive_max' in config:
        survive_rules = (config['survive_min'], config['survive_max'])
        survive_rules_str = f"S{config['survive_min']}-{config['survive_max']}"
    else:
        survive_rules = ()
        survive_rules_str = "S[]"

    MAX_ITERATIONS = 100000
    MAX_HISTORY_SIZE = 100000
    METRICS_INTERVAL = 100
    
    print(f"\n--- Running Experiment: {exp_id} ---")
    
    current_state, web_topology = generate_universe(
        master_key=key, size=grid_size, local_k=local_k, 
        chaos_k=chaos_k, chaos_probability=chaos_probability, 
        reciprocity_f=reciprocity_f
        )
    
    web_typed = List()
    for sublist in web_topology:
        web_typed.append(List(sublist))

    history = collections.OrderedDict()
    metrics_log = []
    
    final_status = "Chaotic"
    final_iteration = MAX_ITERATIONS
    cycle_length = 0

    for iteration in range(MAX_ITERATIONS):
        if np.sum(current_state) == 0:
            final_status, final_iteration = "Died", iteration
            print(f"[{exp_id}] Died at {iteration}.")
            break

        state_1d = current_state.flatten()
        state_bytes = state_1d.tobytes()
        state_hash = hashlib.sha1(state_bytes).hexdigest()

        if state_hash in history:
            previous_iteration = history[state_hash]
            cycle_len_found = iteration - previous_iteration
            
            if cycle_len_found == 1:
                final_status = "Static"
                print(f"[{exp_id}] Static at {iteration}.")
            else:
                final_status = "Oscillator"
                print(f"[{exp_id}] !!! OSCILLATOR DETECTED !!! (Length: {cycle_len_found})")
            
            final_iteration, cycle_length = iteration, cycle_len_found
            break
        
        history[state_hash] = iteration
        if len(history) > MAX_HISTORY_SIZE:
            history.popitem(last=False)
            
        next_state_1d = simulation_step(state_1d, web_typed, survive_rules, birth_nums)

        if iteration % METRICS_INTERVAL == 0:
            total_cells = grid_size * grid_size
            density = np.sum(next_state_1d) / total_cells
            delta = np.sum(state_1d != next_state_1d) / total_cells
            compression = len(zlib.compress(next_state_1d.tobytes())) / total_cells
            metrics_log.append({"density": density, "delta": delta, "compression": compression})

        current_state = next_state_1d.reshape((grid_size, grid_size))
        
        if iteration % 10000 == 0 and iteration > 0:
            print(f"[{exp_id}] ...iter {iteration}")
            
    avg_density = statistics.mean([m['density'] for m in metrics_log]) if metrics_log else 0
    avg_delta = statistics.mean([m['delta'] for m in metrics_log]) if metrics_log else 0
    avg_compression = statistics.mean([m['compression'] for m in metrics_log]) if metrics_log else 0

    return {
        "id": exp_id, 
        "key": key, 
        "grid_size": grid_size,
        "local_k": local_k, 
        "chaos_k": chaos_k, 
        "chaos_probability": chaos_probability,
        "reciprocity_f": reciprocity_f,
        "birth_nums": str(birth_nums), "survive_rules": survive_rules_str,
        "birth_nums": str(birth_nums), "survive_rules": survive_rules_str,
        "final_status": final_status, "end_iteration": final_iteration,
        "cycle_length": cycle_length, "avg_density": f"{avg_density:.4f}",
        "avg_delta": f"{avg_delta:.4f}", "avg_compression": f"{avg_compression:.4f}"
    }

if __name__ == "__main__":
    CONFIG_FILE = 'experiments.yaml'
    RESULTS_FILE = 'full_results.xlsx'
    
    print(f"Loading experiments from {CONFIG_FILE}...")
    with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
        config_data = yaml.safe_load(f)
    experiments = config_data.get('experiments', [])
    print(f"Found {len(experiments)} experiments to run.")
    
    all_results = []
    start_time = time.time()
    
    for i, exp_config in enumerate(experiments):
        print(f"\n{'='*50}\nStarting experiment {i+1} of {len(experiments)}")
        result_data = run_simulation(exp_config)
        all_results.append(result_data)
        
    end_time = time.time()
    print(f"\n{'='*50}\nAll experiments finished in {(end_time - start_time)/60:.2f} minutes.")
    
    if all_results:
        print(f"Saving all {len(all_results)} results to '{RESULTS_FILE}'...")
        df = pd.DataFrame(all_results)
        df.to_excel(RESULTS_FILE, index=False, engine='openpyxl')
        print("Save complete.")
    else:
        print("No results to save.")