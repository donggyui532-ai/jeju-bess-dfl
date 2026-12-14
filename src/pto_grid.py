# -*- coding: utf-8 -*-
"""
PTO 규제 강도 격자 탐색 (12/10 최종 조건)
- 배터리: 1 MW / 송전단 6 MWh (내부 0~6.52), 효율 0.90/0.92, 시작=종료=0, 충·방전 각 하루 최대 6시간
- 입력(190): 제주 SMP D-7~D-1(168) + 기상 D일 요약 6(완벽 예보) + 수요 D일 요약 3(완벽 예보) + 달력 13
- linear: Ridge alpha 후보 / MLP·GRU: 가중치감쇠 x 드롭아웃 x 은닉크기 = 12조합 x 시드 3
- 선택: 검증 MSE (시드 평균) 최소. 평가 구간은 선택된 설정만 채점
"""
import os, sys, json, pickle, time, importlib.util, itertools
import numpy as np, pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('m', os.path.join(HERE, 'dfl_jeju.py')); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)

# ---------------- 배터리 (최종 조건) ----------------
P_MAX, ETA_C, ETA_D, E_GRID, H_MAX = 1.0, 0.90, 0.92, 6.0, 6
E_INT = E_GRID / ETA_D
def _setup():
    T = 24; nv = 5*T   # c, d, s, u(충전 모드), v(방전 모드)
    A, lb, ub = [], [], []
    for t in range(T):
        r = np.zeros(nv); r[2*T+t] = 1; r[t] = -ETA_C; r[T+t] = 1/ETA_D
        if t > 0: r[2*T+t-1] = -1
        A.append(r); lb.append(0); ub.append(0)                                   # s_t = s_{t-1} + 0.9c - d/0.92, s_0 = 0
        r = np.zeros(nv); r[t] = 1; r[3*T+t] = -P_MAX; A.append(r); lb.append(-np.inf); ub.append(0)
        r = np.zeros(nv); r[T+t] = 1; r[4*T+t] = -P_MAX; A.append(r); lb.append(-np.inf); ub.append(0)
        r = np.zeros(nv); r[3*T+t] = 1; r[4*T+t] = 1; A.append(r); lb.append(-np.inf); ub.append(1)
    r = np.zeros(nv); r[3*T:4*T] = 1; A.append(r); lb.append(-np.inf); ub.append(H_MAX)
    r = np.zeros(nv); r[4*T:5*T] = 1; A.append(r); lb.append(-np.inf); ub.append(H_MAX)
    lo = np.zeros(nv); hi = np.r_[np.full(2*T, P_MAX), np.full(T, E_INT), np.ones(2*T)]
    lo[3*T-1] = hi[3*T-1] = 0.0                                                   # s_24 = 0
    return LinearConstraint(np.array(A), lb, ub), Bounds(lo, hi), np.r_[np.zeros(3*T), np.ones(2*T)]
CONS, BNDS, INTEG = _setup()
def solve(p):
    r = milp(np.r_[p, -p, np.zeros(72)], constraints=CONS, bounds=BNDS, integrality=INTEG)
    return r.x[:24] - r.x[24:48]
M.solve = solve   # dfl_jeju 의 후회 계산이 이 배터리를 쓰도록 교체

# ---------------- 데이터 ----------------
VAL_MONTHS = ['2024-08', '2024-11', '2025-02', '2025-05', '2025-08', '2025-11']   # SPLIT=blocked 일 때의 검증 달
# SPLIT=fold 일 때: FOLD 번호 -> (학습 끝, 검증 끝, 테스트 끝). 검증·테스트의 0원 이하 가격일 비율이 비슷하도록 정함
FOLDS = {'1': ('2025-08-31', '2025-11-30', '2025-12-31'),   # 검증 9.9% / 테스트 6.5%
         '2': ('2025-12-31', '2026-03-31', '2026-05-31'),   # 검증 27.8% / 테스트 23.0%
         '3': ('2026-05-31', '2026-07-31', '2026-09-30')}   # 검증 0% / 테스트 3.3%
def make_data():
    J, L, Wd, Dm, C = M.load(M.find_dir()); Jv = J.values
    seq = np.stack([M.lag(Jv, k) for k in range(7, 0, -1)], axis=1)
    dd = Dm.values
    cal = np.c_[pd.get_dummies(C['요일코드']).astype(float).values,
                C[['is_holiday', 'is_off_day', 'month_sin', 'month_cos', 'doy_sin', 'doy_cos']].values]
    static = np.c_[Wd.values, dd.mean(1), dd.max(1), dd.min(1), cal].astype(float)   # D일 기상 6 + D일 수요 3 + 달력 13
    idx = J.index; ok = idx >= idx[7]
    if os.environ.get('SPLIT', 'time') == 'fold':
        # 확장 창(incremental) 평가: 학습 ~a, 검증 (a, b], 테스트 (b, c]. 앞 분할의 검증·테스트는 다음 분할의 학습에 들어간다
        a, b, c = FOLDS[os.environ['FOLD']]
        tr = ok & (idx <= a); va = (idx > a) & (idx <= b); te = (idx > b) & (idx <= c)
    elif os.environ.get('SPLIT', 'time') == 'blocked':
        # 계절 블록 검증: 2024.6~2025.12에서 3개월마다 한 달을 검증으로, 검증 달 직후 7일은 학습에서 제외(입력 겹침 방지)
        dt = pd.to_datetime(idx); ym = dt.strftime('%Y-%m')
        va = ok & np.isin(ym, VAL_MONTHS)
        purge = np.zeros(len(idx), bool)
        for v in VAL_MONTHS:
            end = pd.Timestamp(v + '-01') + pd.offsets.MonthEnd(0)
            purge |= (dt > end) & (dt <= end + pd.Timedelta(days=7))
        tr = ok & (idx <= M.VAL_END) & ~va & ~purge
        te = (idx > M.VAL_END) & (idx <= M.TEST_END)
    else:
        tr = ok & (idx <= M.TRAIN_END); va = (idx > M.TRAIN_END) & (idx <= M.VAL_END); te = (idx > M.VAL_END) & (idx <= M.TEST_END)
    D = M.Data(seq, static, Jv, idx, tr, va, te)
    neg = J.min(axis=1).values <= 0
    return D, neg, Jv

# 기본 격자(12조합). 환경변수 GRID_WD, GRID_DROP(쉼표 구분)과 OUT_DIR로 확장 격자를 돌릴 수 있다.
_WD = [float(v) for v in os.environ.get('GRID_WD', '1e-4,1e-3,1e-2').split(',')]
_DR = [float(v) for v in os.environ.get('GRID_DROP', '0.2,0.5').split(',')]
GRID = list(itertools.product(_WD, _DR, ['small', 'large']))
SIZES = {'mlp': {'small': (16,), 'large': (64,)}, 'gru': {'small': (8, 16), 'large': (32, 64)}}
SEEDS = [0, 1, 2]
OUT = os.environ.get('OUT_DIR', os.path.join(HERE, 'results_pto_grid')); os.makedirs(OUT, exist_ok=True)

def job(args):
    kind, wd, drop, size, seed = args
    M.WD, M.DROP = wd, drop
    if kind == 'mlp': M.HID_MLP = SIZES['mlp'][size][0]
    else: M.HID_GRU, M.HID_HEAD = SIZES['gru'][size]
    M.PTO_EPOCHS, M.PTO_PATIENCE = 60, 10
    D, neg, Y = make_data(); rng = np.random.default_rng(seed); log = {}
    m = M.MLP(D.xf.shape[1], rng) if kind == 'mlp' else M.GRU(D.xst.shape[1], rng)
    t0 = time.time(); m = M.train_pto(m, D, seed, log)
    val_mse = float(((M.predict(m, D, D.va) - D.Y[D.va])**2).mean())
    key = f"{kind}_wd{wd}_dr{drop}_{size}_s{seed}"
    pickle.dump({'p': m.p, 'cfg': (kind, wd, drop, size, seed)}, open(os.path.join(OUT, key + '.pkl'), 'wb'))
    return dict(model=kind, wd=wd, drop=drop, size=size, seed=seed, val_mse=val_mse,
                best_ep=log.get('pto_best_epoch'), last_ep=log.get('pto_last_epoch'), sec=round(time.time()-t0, 1))

def metrics(name, pred, D, rows, ox, neg):
    real, orc, cyc = [], [], 0.0
    for k, i in enumerate(rows):
        x = solve(pred[k]); real.append(M.profit(x, D.Y[i])); orc.append(M.profit(ox[i], D.Y[i]))
        cyc += np.clip(-x, 0, None).sum() / E_GRID
    real, orc = np.array(real), np.array(orc); reg = orc - real; nm = neg[rows]; e = pred - D.Y[rows]
    return dict(model=name, regret=reg.sum()/orc.sum()*100, mse=float((e**2).mean()), mae=float(np.abs(e).mean()),
                regret_neg=reg[nm].sum()/orc[nm].sum()*100, regret_pos=reg[~nm].sum()/orc[~nm].sum()*100,
                cycles=cyc, profit=real.sum())

if __name__ == '__main__':
    from multiprocessing import Pool
    t0 = time.time()
    jobs = [(k, wd, dr, sz, s) for k in ['gru', 'mlp'] for (wd, dr, sz) in GRID for s in SEEDS]
    with Pool(2) as pool: rows = pool.map(job, jobs)
    g = pd.DataFrame(rows); g.to_csv(os.path.join(OUT, 'grid_val.csv'), index=False, encoding='utf-8-sig')
    print('grid done', round(time.time()-t0), 's', flush=True)
    summ = g.groupby(['model', 'wd', 'drop', 'size']).agg(val_mse=('val_mse', 'mean'), val_sd=('val_mse', 'std'), best_ep=('best_ep', 'mean'), last_ep=('last_ep', 'mean')).reset_index()
    summ.to_csv(os.path.join(OUT, 'grid_summary.csv'), index=False, encoding='utf-8-sig')
    D, neg, Y = make_data()
    ox = {i: solve(Y[i]) for i in np.r_[D.va, D.te]}
    # linear: Ridge alpha 후보를 검증 MSE로 선택
    best = None; lin_rows = []
    for a in [1, 10, 100, 1000, 3000, 10000]:
        m, _ = M.ridge_linear(D, alphas=(a,)); v = float(((M.predict(m, D, D.va) - D.Y[D.va])**2).mean())
        lin_rows.append(dict(alpha=a, val_mse=v))
        if best is None or v < best[0]: best = (v, a, m)
    pd.DataFrame(lin_rows).to_csv(os.path.join(OUT, 'linear_val.csv'), index=False)
    res = []
    r = metrics('linear_PTO', M.predict(best[2], D, D.te), D, D.te, ox, neg); r.update(seed='-', cfg=f"alpha={best[1]}", val_mse=best[0]); res.append(r)
    chosen = {}
    for kind in ['mlp', 'gru']:
        s = summ[summ.model == kind].sort_values('val_mse').iloc[0]; chosen[kind] = s
        for seed in SEEDS:
            key = f"{kind}_wd{s.wd}_dr{s['drop']}_{s['size']}_s{seed}"
            obj = pickle.load(open(os.path.join(OUT, key + '.pkl'), 'rb'))
            M.WD, M.DROP = s.wd, s['drop']
            if kind == 'mlp': M.HID_MLP = SIZES['mlp'][s['size']][0]; m = M.MLP(D.xf.shape[1], np.random.default_rng(0))
            else: M.HID_GRU, M.HID_HEAD = SIZES['gru'][s['size']]; m = M.GRU(D.xst.shape[1], np.random.default_rng(0))
            m.p = obj['p']
            r = metrics(f'{kind}_PTO', M.predict(m, D, D.te), D, D.te, ox, neg)
            r.update(seed=seed, cfg=f"wd={s.wd}, drop={s['drop']}, {s['size']}", val_mse=float(g[(g.model==kind)&(g.wd==s.wd)&(g['drop']==s['drop'])&(g['size']==s['size'])&(g.seed==seed)].val_mse.iloc[0]))
            res.append(r)
    seqY = np.stack([M.lag(Y, k) for k in range(1, 8)], 1)
    for nm, pr in [('naive_7day_mean', seqY[D.te].mean(1)), ('naive_yesterday', M.lag(Y, 1)[D.te])]:
        r = metrics(nm, pr, D, D.te, ox, neg); r.update(seed='-', cfg='-', val_mse=np.nan); res.append(r)
    r = metrics('oracle', np.array([Y[i] for i in D.te]), D, D.te, ox, neg); r.update(seed='-', cfg='perfect', val_mse=np.nan); res.append(r)
    out = pd.DataFrame(res); out.to_csv(os.path.join(OUT, 'test_selected.csv'), index=False, encoding='utf-8-sig')
    pd.set_option('display.width', 250)
    print(summ.sort_values(['model', 'val_mse']).round(2).to_string())
    print(pd.DataFrame(lin_rows).round(2).to_string())
    print(out[['model', 'seed', 'cfg', 'val_mse', 'regret', 'mse', 'mae', 'regret_neg', 'regret_pos', 'cycles', 'profit']].round(2).to_string())
    print('total', round(time.time()-t0), 's')
