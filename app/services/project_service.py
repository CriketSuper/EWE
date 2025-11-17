import pandas as pd
import yaml
from pathlib import Path
from typing import Optional, List, Dict, Any

from loguru import logger

from app.config import settings, PathsConfig 
from contracts.service_interfaces import IProjectService
from contracts.data_models import SimulationConfig

class LocalProjectService(IProjectService):
    """
    Python-реализация сервиса для работы с файлами проекта.
    Использует @logger.catch для надежной обработки ошибок.
    """

    def __init__(self, paths: PathsConfig = settings.paths):
        self._paths = paths
    
    @logger.catch(default=None, reraise=False, message="An error occurred while loading config in function '{record[function]}'")
    def load_config(self, filepath: str) -> Optional[SimulationConfig]:
        """
        Читает YAML-файл эксперимента и возвращает типизированный объект SimulationConfig.
        В случае любой ошибки @logger.catch запишет подробный лог и вернет None.
        """
        logger.info(f"Loading experiment configuration from: {filepath}")
        
        with open(filepath, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)
        
        config = SimulationConfig(**config_data)
        
        logger.success(f"Successfully loaded config for key: '{config.key}'")
        
        return config

    def list_project_files(self) -> Dict[str, Any]:
        """
        Сканирует ключевые папки проекта и возвращает древовидную структуру.
        """
        logger.debug("Scanning project directories...")
        
        @logger.catch(reraise=False, message="Could not scan directory {path}")
        def _scan_dir(path: Path) -> Dict[str, Any]:
            dir_content = {}
            if not path.is_dir():
                return dir_content
            
            for item in sorted(path.iterdir()):
                if item.is_dir():
                    dir_content[item.name] = _scan_dir(item)
                else:
                    dir_content[item.name] = {}
                    
            return dir_content

        project_structure = {
            'experiments': _scan_dir(self._paths.EXPERIMENTS_DIR),
            'presets': _scan_dir(self._paths.PRESETS_DIR),
            'results': _scan_dir(self._paths.RESULTS_DIR),
        }
        
        logger.info("Project file structure scanned.")
        return project_structure

    @logger.catch(default=None, reraise=False, message="An error occurred while loading config in function '{record[function]}'")
    def save_results(self, filepath: str, metrics_log: List[Dict[str, Any]]) -> None:
        """
        Сохраняет лог метрик в CSV-файл.
        В случае ошибки @logger.catch запишет подробный лог и предотвратит падение программы.
        """
        if not metrics_log:
            logger.warning("Metrics log is empty. Nothing to save.")
            
            return

        file_path_obj = Path(filepath)
        file_path_obj.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving metrics log with {len(metrics_log)} entries to {filepath}...")
        
        df = pd.DataFrame(metrics_log)
        df.to_csv(file_path_obj, index=False)
        
        logger.success(f"Successfully saved metrics to '{filepath}'")