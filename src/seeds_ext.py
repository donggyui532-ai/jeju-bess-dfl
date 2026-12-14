# -*- coding: utf-8 -*-
"""
계절 블록 분할에서 시드 3~9 추가 (시드 0~2는 이미 있음 -> 합쳐서 10개)
1) 선택된 설정으로 PTO 학습 (MLP 감쇠 0.03/드롭아웃 0.2/은닉 64, GRU 감쇠 0.01/드롭아웃 0.5/은닉 32·64) -> PTO_DIR 에 .pkl 저장
2) 그 PTO에서 SPO+ 학습 (linear 포함) -> SPO_OUT 에 일별 결과 저장, raw_s3to9.csv
환경변수: SPLIT=blocked, OUT_DIR=PTO_DIR=(PTO 폴더), SPO_OUT=(SPO 폴더)
"""
import os, sys, time, importlib.util
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('spo_run', os.path.join(HERE, 'spo_run.py')); sr = importlib.util.module_from_spec(spec); spec.loader.exec_module(sr)
pg = sr.pg
NEW = list(range(3, 10))

def pto_job(a): return pg.job(a)
def spo_job(a): return sr.job(a)

if __name__ == '__main__':
    from multiprocessing import Pool
    t0 = time.time()
    pj = [(k, sr.CFG[k]['wd'], sr.CFG[k]['drop'], sr.CFG[k]['size'], s) for k in ['mlp', 'gru'] for s in NEW]
    with Pool(2) as pool: prow = pool.map(pto_job, pj)
    pd.DataFrame(prow).to_csv(os.path.join(sr.OUT, 'pto_s3to9.csv'), index=False, encoding='utf-8-sig')
    print('PTO done', round(time.time() - t0), 's', flush=True)
    sj = [(k, s) for k in ['gru', 'mlp', 'linear'] for s in NEW]
    with Pool(2) as pool: rows = [r for pair in pool.map(spo_job, sj) for r in pair]
    pd.DataFrame(rows).to_csv(os.path.join(sr.OUT, 'raw_s3to9.csv'), index=False, encoding='utf-8-sig')
    print('total', round(time.time() - t0), 's', flush=True)
