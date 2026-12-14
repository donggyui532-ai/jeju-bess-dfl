# -*- coding: utf-8 -*-
"""
SPO+ 학습 (12/10 최종 조건) — 확장 격자에서 고른 PTO 모델에서 출발
- 배터리·데이터·평가: pto_grid.py 그대로 (1 MW / 송전단 6 MWh, 효율 0.90/0.92, 입력 190개)
- MLP·GRU: PTO 격자(grid_summary.csv)에서 검증 MSE로 고른 감쇠·드롭아웃·은닉 크기를 그대로 사용
- linear: PTO = Ridge(linear_val.csv에서 고른 alpha). SPO+(Adam)에서는 같은 강도의 감쇠 2*alpha/(학습일수*24)로 환산
- 분할: 환경변수 SPLIT=blocked 이면 계절 블록 검증(pto_grid.VAL_MONTHS), 아니면 시간순 분할
- SPO+: 최대 60에폭, 검증 후회 기준 조기 종료(인내 10), 0에폭 = PTO. 시드 0,1,2
- 환경변수: PTO_DIR(PTO 모델 .pkl 폴더), OUT_DIR(결과 폴더)
"""
import os, time, pickle, json
import numpy as np, pandas as pd, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('pg', os.path.join(HERE, 'pto_grid.py')); pg = importlib.util.module_from_spec(spec); spec.loader.exec_module(pg)
M = pg.M
PTO_DIR = os.environ.get('PTO_DIR', os.path.join(HERE, 'results_pto_grid_ext'))
OUT = os.environ.get('SPO_OUT', os.path.join(HERE, 'results_spo')); os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2]
# PTO 격자에서 검증 MSE(시드 평균)로 고른 설정을 그대로 읽는다
_g = pd.read_csv(os.path.join(PTO_DIR, 'grid_summary.csv'))
CFG = {k: (lambda s: dict(wd=float(s.wd), drop=float(s['drop']), size=s['size']))(_g[_g.model == k].sort_values('val_mse').iloc[0]) for k in ['mlp', 'gru']}
_l = pd.read_csv(os.path.join(PTO_DIR, 'linear_val.csv')); ALPHA = float(_l.sort_values('val_mse').alpha.iloc[0])
print('selected', CFG, 'alpha', ALPHA, flush=True)

def build(kind, D, seed):
    """선택된 PTO 모델을 불러오고, 그 모델의 규제를 전역 설정에 반영"""
    M.SPO_EPOCHS, M.SPO_PATIENCE = 60, 10
    if kind == 'linear':
        m, a = M.ridge_linear(D, alphas=(ALPHA,))
        M.WD, M.DROP = 2*ALPHA/(len(D.tr)*24), 0.0
        return m
    c = CFG[kind]; M.WD, M.DROP = c['wd'], c['drop']
    if kind == 'mlp': M.HID_MLP = pg.SIZES['mlp'][c['size']][0]; m = M.MLP(D.xf.shape[1], np.random.default_rng(0))
    else: M.HID_GRU, M.HID_HEAD = pg.SIZES['gru'][c['size']]; m = M.GRU(D.xst.shape[1], np.random.default_rng(0))
    key = f"{kind}_wd{c['wd']}_dr{c['drop']}_{c['size']}_s{seed}"
    m.p = pickle.load(open(os.path.join(PTO_DIR, key + '.pkl'), 'rb'))['p']
    return m

def daily(pred, D, rows, ox):
    """평가 구간 일별: 실현 이익, 완전 정보 이익, 방전량(MWh)"""
    real, orc, dis = [], [], []
    for k, i in enumerate(rows):
        x = pg.solve(pred[k]); real.append(M.profit(x, D.Y[i])); orc.append(M.profit(ox[i], D.Y[i])); dis.append(np.clip(-x, 0, None).sum())
    return np.array(real), np.array(orc), np.array(dis)

def summarize(name, pred, D, rows, ox, neg, extra):
    real, orc, dis = daily(pred, D, rows, ox); reg = orc - real; nm = neg[rows]; e = pred - D.Y[rows]
    r = dict(model=name, regret=reg.sum()/orc.sum()*100, mse=float((e**2).mean()), mae=float(np.abs(e).mean()),
             regret_neg=reg[nm].sum()/orc[nm].sum()*100, regret_pos=reg[~nm].sum()/orc[~nm].sum()*100,
             cycles=dis.sum()/pg.E_GRID, profit=real.sum(), trade_days=int((dis > 1e-6).sum()))
    r.update(extra); return r, real

def job(args):
    kind, seed = args
    D, neg, Y = pg.make_data()
    ox = {i: pg.solve(Y[i]) for i in np.r_[D.tr, D.va, D.te]}
    m = build(kind, D, seed)
    pto_pred = M.predict(m, D, D.te)
    pto_val = M.regret_ratio(M.predict(m, D, D.va), D, D.va, ox)[0]
    t0 = time.time(); log = {}
    m = M.train_spo(m, D, seed, ox, log)
    spo_pred = M.predict(m, D, D.te)
    spo_val = M.regret_ratio(M.predict(m, D, D.va), D, D.va, ox)[0]
    ex = dict(seed=seed, wd=M.WD, drop=M.DROP)
    r1, d1 = summarize(f'{kind}_PTO', pto_pred, D, D.te, ox, neg, dict(ex, val_regret=pto_val*100))
    r2, d2 = summarize(f'{kind}_SPO+', spo_pred, D, D.te, ox, neg, dict(ex, val_regret=spo_val*100,
                       spo_best_epoch=log['spo_best_epoch'], spo_epochs_run=len(log['spo_val_hist'])-1, sec=round(time.time()-t0, 1)))
    np.savez(os.path.join(OUT, f'daily_{kind}_s{seed}.npz'), pto_pred=pto_pred, spo_pred=spo_pred, pto_profit=d1, spo_profit=d2,
             dates=np.array([str(D.idx[i])[:10] for i in D.te]))
    json.dump({'val_hist': [float(v) for v in log['spo_val_hist']]}, open(os.path.join(OUT, f'hist_{kind}_s{seed}.json'), 'w'))
    print(kind, seed, 'done', r2['sec'], 's, best ep', r2['spo_best_epoch'], flush=True)
    return [r1, r2]

if __name__ == '__main__':
    from multiprocessing import Pool
    t0 = time.time()
    jobs = [(k, s) for k in ['gru', 'mlp', 'linear'] for s in SEEDS]
    with Pool(2) as pool: rows = [r for pair in pool.map(job, jobs) for r in pair]
    raw = pd.DataFrame(rows); raw.to_csv(os.path.join(OUT, 'raw.csv'), index=False, encoding='utf-8-sig')
    cols = ['val_regret', 'regret', 'mse', 'mae', 'regret_neg', 'regret_pos', 'cycles', 'profit', 'trade_days']
    summ = raw.groupby('model', sort=False)[cols].agg(['mean', 'std']).round(2)
    summ.to_csv(os.path.join(OUT, 'summary.csv'), encoding='utf-8-sig')
    pd.set_option('display.width', 250)
    print(raw[['model', 'seed', 'val_regret', 'regret', 'mse', 'regret_neg', 'regret_pos', 'cycles', 'trade_days', 'spo_best_epoch', 'spo_epochs_run']].round(2).to_string())
    print(raw.groupby('model', sort=False)[cols].mean().round(2).to_string())
    print('total', round(time.time()-t0), 's')
