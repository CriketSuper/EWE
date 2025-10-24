from numba import jit
from numba.typed import List
import numpy as np

@jit(nopython=True)
def apply_rules_F(current_cell_state: int, neighbor_sum: int, SURVIVE_MIN: int, SURVIVE_MAX: int, BIRTH_NUMS: tuple) -> int:
    if current_cell_state == 1:
        if neighbor_sum >= SURVIVE_MIN and neighbor_sum <= SURVIVE_MAX: return 1
        else: return 0
    else:
        if len(BIRTH_NUMS) > 0:
            for b in BIRTH_NUMS:
                if neighbor_sum == b: return 1
        return 0

@jit(nopython=True)
def simulation_step(current_state_1d: np.ndarray, web: List, SURVIVE_MIN: int, SURVIVE_MAX: int, BIRTH_NUMS: tuple) -> np.ndarray:
    num_cells = len(current_state_1d)
    next_state_1d = np.zeros_like(current_state_1d)
    for i in range(num_cells):
        neighbor_indices = web[i]
        neighbor_sum = 0
        for neighbor_idx in neighbor_indices:
            neighbor_sum += current_state_1d[neighbor_idx]
        next_state_1d[i] = apply_rules_F(current_state_1d[i], neighbor_sum, SURVIVE_MIN, SURVIVE_MAX, BIRTH_NUMS)
    return next_state_1d