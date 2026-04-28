import concurrent.futures
import logging
from typing import Callable, Any

class ParallelTaskExecutor:
    """Manages a thread pool for background tasks to avoid blocking the main simulation tick."""
    
    _instance = None
    
    def __init__(self, max_workers: int = 4):
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
        self.logger = logging.getLogger("parallel")
        self.futures = []

    @classmethod
    def get_instance(cls, max_workers: int = 4) -> "ParallelTaskExecutor":
        if cls._instance is None:
            cls._instance = cls(max_workers=max_workers)
        return cls._instance

    @classmethod
    def shutdown(cls):
        if cls._instance:
            cls._instance.executor.shutdown(wait=True)
            cls._instance = None

    def submit_task(self, task: Callable[..., Any], *args, **kwargs) -> concurrent.futures.Future:
        """Submit a task to run in the background."""
        future = self.executor.submit(task, *args, **kwargs)
        self.futures.append(future)
        # Clean up done futures to prevent memory leaks
        self.futures = [f for f in self.futures if not f.done()]
        return future

    def wait_all(self):
        """Block until all background tasks are complete."""
        concurrent.futures.wait(self.futures)
        self.futures.clear()
