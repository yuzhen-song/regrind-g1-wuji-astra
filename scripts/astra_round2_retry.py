"""Explicitly authorized retry: require a quiet GPU, then physics/API and video.

No background scheduling, automatic API retries, or changes to other processes.
Returns 75 without starting resources if both GPUs are busy or change load.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from astra_loop import ROOT, load_config
from astra_resources import gpu_health


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--allow-execution',action='store_true')
    parser.add_argument('--gpu',type=int,choices=(0,1),help='Restrict execution to this physical GPU')
    args=parser.parse_args()
    config=load_config(args.config,live=True)
    if not args.allow_execution:
        print('Prepared only. --allow-execution requires prior user authorization.')
        return 0
    reports=[gpu_health(index) for index in ((args.gpu,) if args.gpu is not None else (0,1))]
    print(json.dumps(dict(stage='first_resource_check',gpus=reports)),flush=True)
    available=[g for g in reports if g['safe_to_start']]
    if not available:
        print('GPU_BUSY: no simulation, rendering, or API request started.',flush=True)
        return 75
    chosen=min(available,key=lambda g:(g['utilization_percent'],g['temperature_c']))['index']
    time.sleep(10)
    second=gpu_health(chosen)
    print(json.dumps(dict(stage='second_resource_check',gpu=second)),flush=True)
    if not second['safe_to_start']:
        print('GPU_BUSY: load changed; no resources started.',flush=True)
        return 75
    env=dict(os.environ,REGRIND_RENDER_GPU=str(chosen),CUDA_VISIBLE_DEVICES=str(chosen),
        MUJOCO_EGL_DEVICE_ID=str(chosen),OMNI_KIT_ACCEPT_EULA='YES',
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    output=Path(config['output'])
    process_log=output.parent/(output.name+'.process.log')
    with process_log.open('x') as log:
        result=subprocess.run([str(ROOT/'.venv/bin/python'),'-B',str(ROOT/'scripts/astra_experiment.py'),
            '--config',str(args.config.resolve()),'--run','--allow-simulation','--allow-rendering','--allow-api'],
            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    report=output/'experiment_report.json'
    if not report.is_file():
        print(json.dumps(dict(status='startup_failed',log=str(process_log))),flush=True)
        return result.returncode or 1
    print(report.read_text(),flush=True)
    if not gpu_health(chosen)['safe_to_start']:
        print('GPU_BUSY: attempt saved; video rendering deferred.',flush=True)
        return 75
    with (output/'video_process.log').open('x') as log:
        video=subprocess.run(['bash',str(ROOT/'scripts/local_video_env.sh'),
            '--run-dir',str(output)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600)
    if video.returncode:
        print(json.dumps(dict(status='video_not_completed',log=str(output/'video_process.log'))),flush=True)
        return video.returncode
    print(json.dumps(dict(status='attempt_and_video_complete',report=str(report),
        video=str(output/'video/attempt_with_gpt.mp4'),player=str(output/'video/index.html'))),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
