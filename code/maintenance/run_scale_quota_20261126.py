"""Run and audit one registered mission on the fixed-domain simulator."""
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[variable] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R/'code'))
from pinn.direct_planning_study import audit
from pinn.joint_scale_sim import simulate

sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()


def run_arm(seed, case, arm, folder):
    path = folder/f'{arm}.npz'
    try:
        metadata, arrays = simulate(seed, case, arm)
        query_seconds = {}
        for query in metadata['queries']:
            second = int(np.floor(query['at']+1e-9))
            query_seconds[second] = query_seconds.get(second, 0.) + query['cpu']*1000
        metrics = metadata['metrics']
        metrics['max_query_cpu_fixed_second_ms'] = max(query_seconds.values())
        metadata['qualified'] = bool(metadata['qualified'] and metrics['max_query_cpu_fixed_second_ms']<=20.)
        np.savez_compressed(path, metadata=json.dumps(metadata), **arrays)
        audit(metadata, arrays, case)
        return dict(complete=True, qualified=metadata['qualified'], metrics=metrics,
                    path=str(path.relative_to(R)), sha256=sha(path))
    except Exception:
        return dict(complete=False, qualified=False, error=traceback.format_exc(),
                    path=str(path.relative_to(R)))
