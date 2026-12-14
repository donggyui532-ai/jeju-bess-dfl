# -*- coding: utf-8 -*-
"""
중단된 시드 추가 실행 이어서 하기: SPO_OUT 에 daily_{kind}_s{seed}.npz 가 없는 (모델, 시드)만 SPO+ 학습.
PTO .pkl 은 seeds_ext.py 에서 이미 만들어져 있어야 한다. 각 작업의 결과 행은 row_{kind}_s{seed}.json 으로 바로 저장.
환경변수: SPLIT(blocked 면 계절 블록), PTO_DIR, SPO_OUT
"""
import os, json, time, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('spo_run', os.path.join(HERE, 'spo_run.py')); sr = importlib.util.module_from_spec(spec); spec.loader.exec_module(sr)

def run(a):
    rows = sr.job(a)
    json.dump(rows, open(os.path.join(sr.OUT, f'row_{a[0]}_s{a[1]}.json'), 'w'), default=float)
    return a

if __name__ == '__main__':
    from multiprocessing import Pool
    todo = [(k, s) for k in ['mlp', 'linear', 'gru'] for s in range(10)
            if not os.path.exists(os.path.join(sr.OUT, f'daily_{k}_s{s}.npz'))]
    print('todo', todo, flush=True); t0 = time.time()
    with Pool(2) as pool:
        for a in pool.imap_unordered(run, todo): print('done', a, round(time.time() - t0), 's', flush=True)
    print('total', round(time.time() - t0), 's')
