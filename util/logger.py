from loguru import logger
from pathlib import Path
from typing import Dict, Any


class Logger:
    def __init__(self, cf: Dict[str, Any]):
        log_dir = Path(cf['logger']['dir']) / cf['dataset']['type'] / cf['logger']['filename']

        if log_dir.exists():
            raise Exception(f"Log directory '{log_dir}' already exists.")

        log_dir.mkdir(parents=True, exist_ok=False)

        self.info_log = log_dir / "info.log"
        self.info_log.touch()

        logger.add(str(self.info_log))

        logger.level("STATUS", no=25, color="<blue>")


        self.ck_log = log_dir / "checkpoints"
        self.ck_log.mkdir(parents=True, exist_ok=True)

        self._log_configuration(cf)

    def _log_configuration(self, cf: Dict[str, Any], parent_key: str = ''):
        for key, value in cf.items():
            full_key = f"{parent_key}.{key}" if parent_key else key
            if isinstance(value, dict):
                self._log_configuration(value, parent_key=full_key)
            else:
                logger.info(f"| {full_key}: {value}")

