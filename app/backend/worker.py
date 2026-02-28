import time

from PyQt6.QtCore import QObject, pyqtSignal

from app.backend.orchestrator import SimulationOrchestrator


class SimulationWorker(QObject):
    """
    Worker thread for running simulation in background.
    """

    payload_ready = pyqtSignal(dict)  # Signal to send data to GUI

    def __init__(self, orchestrator: SimulationOrchestrator, interval_ms: int = 33) -> None:
        super().__init__()
        self.orchestrator = orchestrator
        self.interval_s = interval_ms / 1000.0
        self.is_running = True

    def run(self) -> None:
        """Main loop of the worker."""
        while self.is_running:
            start_time = time.time()

            if not self.orchestrator.is_paused:
                payload = self.orchestrator.run_single_step()
                if payload:
                    self.payload_ready.emit(dict(payload))

            # Sleep to maintain frame rate
            elapsed = time.time() - start_time
            sleep_time = max(0.0, self.interval_s - elapsed)
            time.sleep(sleep_time)

    def stop(self) -> None:
        """Stop the worker loop."""
        self.is_running = False
