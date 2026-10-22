"""Read-only shared GPU guard; never changes or stops any process."""
import subprocess
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def gpu_health(index=None):
    index = int(os.environ.get('REGRIND_RENDER_GPU','0')) if index is None else index
    result = subprocess.run(['nvidia-smi', f'--id={index}',
        '--query-gpu=index,memory.free,utilization.gpu,temperature.gpu',
        '--format=csv,noheader,nounits'], cwd=ROOT, capture_output=True,
        text=True, check=True, timeout=10)
    fields = [int(x.strip()) for x in result.stdout.strip().split(',')]
    report = dict(zip(('index','free_mib','utilization_percent','temperature_c'), fields))
    if len(fields) != 4:
        raise RuntimeError('Unexpected GPU telemetry')
    report['safe_to_start'] = (report['free_mib'] >= 16384 and
        report['utilization_percent'] <= 50 and report['temperature_c'] < 78)
    return report


def require_gpu_headroom(index=None):
    report = gpu_health(index)
    if not report['safe_to_start']:
        raise RuntimeError(f'Shared GPU busy; no new rendering: {report}')
    return report
