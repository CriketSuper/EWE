import numpy as np
from numba.typed import List

from core_engine.src.simulation_step import simulation_step, simulation_step_in_place
from core_engine.src.universe_gen import generate_universe
from contracts.data_models import Universe, StepResult

from contracts.service_interfaces import ISimulationService

class LocalPythonSimulationService(ISimulationService):
    """
    Временная Python-реализация сервиса симуляции.
    Использует существующие функции напрямую.
    """
    
    def __init__(self):
        self.web_typed = None
    
    def generate_universe(self, key, size, local_k, nonlocal_k, nonlocal_prob, reciprocity_f, **kwargs) -> Universe:
        # Вызываем старую функцию
        state_2d, web, non_local_web  = generate_universe(
            master_key=key, size=size, local_k=local_k,
            nonlocal_k=nonlocal_k, nonlocal_prob=nonlocal_prob,
            reciprocity_f=reciprocity_f, is_clear=False
        )
        
        self.web_typed = List()
        for sublist in web:
            self.web_typed.append(List(sublist))

        return Universe(initial_state=state_2d, web_topology=web, non_local_web=non_local_web)

    def run_step(self, out_buffer_1d: np.ndarray, current_state_1d: np.ndarray, rules: dict) -> None:
        # Вызываем старую функцию
        simulation_step_in_place(
            out_state_1d=out_buffer_1d, 
            current_state_1d=current_state_1d,
            web=self.web_typed,
            SURVIVE_RULES=rules['survive'],
            BIRTH_NUMS=rules['birth']
        )