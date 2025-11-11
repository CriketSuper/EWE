import numpy as np
from numba.typed import List

from core_engine.src.simulation_step import simulation_step
from core_engine.src.universe_gen import generate_universe
from contracts.data_models import Universe, StepResult

from contracts.service_interfaces import ISimulationService

class LocalPythonSimulationService(ISimulationService):
    """
    Временная Python-реализация сервиса симуляции.
    Использует существующие функции напрямую.
    """
    def generate_universe(self, key, size, local_k, nonlocal_k, nonlocal_prob, reciprocity_f, **kwargs) -> Universe:
        # Просто вызываем старую функцию
        state_2d, web, _ = generate_universe(
            master_key=key, size=size, local_k=local_k,
            nonlocal_k=nonlocal_k, nonlocal_prob=nonlocal_prob,
            reciprocity_f=reciprocity_f, is_clear=False
        )
        return Universe(initial_state=state_2d, web_topology=web)

    def run_step(self, current_state_1d: np.ndarray, web_topology: list, rules: dict) -> StepResult:
        # Конвертируем web_topology для Numba
        web_typed = List()
        for sublist in web_topology:
            web_typed.append(List(sublist))
            
        # Просто вызываем старую функцию
        next_state_1d = simulation_step(
            current_state_1d,
            web_typed,
            SURVIVE_RULES=rules['survive'],
            BIRTH_NUMS=rules['birth']
        )
        return StepResult(next_state=next_state_1d)