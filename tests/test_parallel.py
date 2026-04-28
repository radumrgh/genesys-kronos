import pytest
import time
from village_sim.simulation.parallel import ParallelTaskExecutor
from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine

def dummy_task(sleep_time: float, result_list: list):
    time.sleep(sleep_time)
    result_list.append(1)

def test_parallel_executor():
    ParallelTaskExecutor.shutdown()
    executor = ParallelTaskExecutor.get_instance(max_workers=2)
    
    results = []
    
    start = time.time()
    # Submit 3 tasks that sleep for 0.1s each
    executor.submit_task(dummy_task, 0.1, results)
    executor.submit_task(dummy_task, 0.1, results)
    executor.submit_task(dummy_task, 0.1, results)
    
    executor.wait_all()
    duration = time.time() - start
    
    assert len(results) == 3
    # If it was sequential, it would take ~0.3s. With 2 workers, ~0.2s.
    # We just ensure it runs successfully.
    assert duration < 0.4
    
    ParallelTaskExecutor.shutdown()

def test_engine_parallel_initialization():
    ParallelTaskExecutor.shutdown()
    config = SimulationConfig(enable_parallel_tasks=True, database_path="data/test_par.db")
    engine = SimulationEngine(config, reset=True)
    
    assert engine.parallel_executor is not None
    
    config2 = SimulationConfig(enable_parallel_tasks=False, database_path="data/test_par2.db")
    engine2 = SimulationEngine(config2, reset=True)
    
    assert engine2.parallel_executor is None
