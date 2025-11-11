import numpy as np
from numba import jit
from numba.typed import List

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

@jit(nopython=True)
def simulation_step_in_place(
    out_state_1d: np.ndarray, 
    current_state_1d: np.ndarray, 
    web: List,
    SURVIVE_RULES: tuple, 
    BIRTH_NUMS: tuple
) -> np.ndarray:
    """
    Выполняет один шаг симуляции.
    """
    num_cells = len(current_state_1d)
    
    for i in range(num_cells):
        neighbor_indices = web[i]
        neighbor_sum = 0
        
        for neighbor_idx in neighbor_indices:
            neighbor_sum += current_state_1d[neighbor_idx]
        
        out_state_1d[i] = apply_rules_F(
            current_state_1d[i], 
            neighbor_sum, 
            SURVIVE_RULES, 
            BIRTH_NUMS
        )