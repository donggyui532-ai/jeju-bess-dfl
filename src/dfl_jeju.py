# -*- coding: utf-8 -*-
"""
제주 SMP 예측 -> 배터리 충방전 계획 : PTO(MSE) vs SPO+ 비교
모델: linear / MLP / GRU  (numpy + scipy 만 사용, PyTorch 불필요)

최종 실험에서는 이 파일을 직접 실행하지 않고, pto_grid.py / spo_run.py 가 모듈로 불러 쓴다.
데이터 폴더: 저장소의 data/ (또는 첫 번째 명령행 인자로 지정)
"""
import sys, os, time, json, warnings
import numpy as np, pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
warnings.filterwarnings('ignore')

# =====================================================================
# 0. 설정
# =====================================================================
SEEDS = [0, 1, 2]
TRAIN_END, VAL_END, TEST_END = '2025-06-30', '2025-12-31', '2026-09-30'
BATCH = 32
PTO_EPOCHS, PTO_PATIENCE = 60, 10        # PTO: 검증 MSE 기준 조기 종료
SPO_EPOCHS, SPO_PATIENCE = 60, 10        # SPO+: 검증 후회 기준 조기 종료 (PTO와 동일하게 맞춤)
LR_PTO, LR_SPO, WD = 1e-3, 1e-3, 1e-4    # 학습률, 가중치 감쇠(L2)
LR_SPO_LINEAR = 3e-5                      # linear SPO+ 학습률 (검증 후회로 1e-3/1e-4/3e-5 중 선택)
HID_MLP, HID_GRU, HID_HEAD, DROP = 64, 32, 64, 0.2
LAGS, USE_MAINLAND, OUT_DIR = [7, 6, 5, 4, 3, 2, 1], True, 'results_jeju'
if os.environ.get('SMALL') == '1':        # 추가 실험: 입력·은닉층 축소
    HID_MLP, HID_GRU, HID_HEAD = 16, 8, 16
    LAGS, USE_MAINLAND, OUT_DIR = [7, 2, 1], False, 'results_jeju_small'
OUT_DIR += os.environ.get('SUFFIX', '')
PTO_SELECT = os.environ.get('PTO_SELECT', 'mse')   # 'regret'이면 PTO도 검증 후회로 후보 선택 (대조 실험 b)
SKIP_SPO = os.environ.get('SKIP_SPO') == '1'

# 배터리 (Part 2 문서 스펙)
E_CAP, P_MAX, ETA_C, ETA_D, SOC_MIN, SOC_MAX, SOC0 = 1.0, 0.5, 0.92, 0.90, 0.2, 0.95, 0.5

# =====================================================================
# 1. 데이터 불러오기와 입력(214개) 만들기
# =====================================================================
def find_dir():
    if len(sys.argv) > 1: return sys.argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    for c in [os.path.join(here, '..', 'data'), here]:
        if os.path.exists(os.path.join(c, '제주_캘린더_공휴일_20240601_20260930.csv')): return c
    raise FileNotFoundError('데이터 폴더를 인자로 지정하세요')

def read_csv(path):
    for enc in ['utf-8-sig', 'cp949']:
        try: return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError: pass
    raise

def load(d):
    f = {k: [x for x in os.listdir(d) if k in x][0] for k in ['제주_SMP', '육지_SMP', '기상', '전력수요', '캘린더']}
    def smp(fn):
        x = read_csv(os.path.join(d, fn)); x['기간'] = pd.to_datetime(x['기간'])
        x = x.sort_values('기간').set_index('기간')
        return x[[c for c in x.columns if c.endswith('시')]].astype(float)
    J = smp(f['제주_SMP']); L = smp(f['육지_SMP']).reindex(J.index)
    W = read_csv(os.path.join(d, f['기상'])); W['날짜'] = pd.to_datetime(W['날짜'])
    Wd = W.groupby('날짜').agg(t_mean=('기온(°C)', 'mean'), t_max=('기온(°C)', 'max'), t_min=('기온(°C)', 'min'),
                               wind=('풍속(m/s)', 'mean'), solar=('일사(MJ/m2)', 'sum'),
                               cloud=('전운량(10분위)', 'mean')).reindex(J.index)
    D = read_csv(os.path.join(d, f['전력수요'])); D['날짜'] = pd.to_datetime(D['날짜'])
    D = D.set_index('날짜').reindex(J.index).astype(float)
    C = read_csv(os.path.join(d, f['캘린더'])); C['날짜'] = pd.to_datetime(C['날짜']); C = C.set_index('날짜').reindex(J.index)
    return J, L, Wd, D, C

def lag(M, k):
    out = np.full_like(M, np.nan, dtype=float); out[k:] = M[:-k]; return out

def build(J, L, Wd, D, C):
    Jv = J.values
    seq = np.stack([lag(Jv, k) for k in LAGS], axis=1)     # (n, len(LAGS), 24): 오래된 날 -> 전날 순서
    dd = D.values
    cal = np.c_[pd.get_dummies(C['요일코드']).astype(float).values,
                C[['is_holiday', 'is_off_day', 'month_sin', 'month_cos', 'doy_sin', 'doy_cos']].values]
    static = np.c_[lag(L.values, 1) if USE_MAINLAND else np.zeros((len(Jv), 0)),  # 육지 SMP D-1 (24)
                   lag(Wd.values, 2),                                   # 기상 요약 D-2 (6)
                   lag(np.c_[dd.mean(1), dd.max(1), dd.min(1)], 2),     # 수요 요약 D-2 (3)
                   cal]                                                 # 달력 D (13)
    return seq, static.astype(float), Jv

# =====================================================================
# 2. 배터리 최적화 (MILP): 가격 p(24)를 넣으면 순충전량 x = 충전 - 방전 (24) 반환
#    min p^T x   s.t. SoC 갱신, 출력 한도, SoC 범위, 시작=끝=50%, 충방전 동시 금지
# =====================================================================
T = 24; NV = 4 * T          # 변수: 충전 c(24), 방전 d(24), SoC s(24), 이진 u(24)
def _milp_setup():
    A, lb, ub = [], [], []
    for t in range(T):
        r = np.zeros(NV); r[2*T+t] = 1; r[t] = -ETA_C; r[T+t] = 1/ETA_D
        if t > 0: r[2*T+t-1] = -1
        A.append(r); v = SOC0*E_CAP if t == 0 else 0; lb.append(v); ub.append(v)   # s_t = s_{t-1} + 0.92c - d/0.9
        r = np.zeros(NV); r[t] = 1; r[3*T+t] = -P_MAX; A.append(r); lb.append(-np.inf); ub.append(0)       # c <= P*u
        r = np.zeros(NV); r[T+t] = 1; r[3*T+t] = P_MAX; A.append(r); lb.append(-np.inf); ub.append(P_MAX)  # d <= P*(1-u)
    lo = np.r_[np.zeros(2*T), np.full(T, SOC_MIN*E_CAP), np.zeros(T)]
    hi = np.r_[np.full(2*T, P_MAX), np.full(T, SOC_MAX*E_CAP), np.ones(T)]
    lo[3*T-1] = hi[3*T-1] = SOC0*E_CAP                                 # 마지막 SoC = 50%
    return LinearConstraint(np.array(A), lb, ub), Bounds(lo, hi), np.r_[np.zeros(3*T), np.ones(T)]
CONS, BNDS, INTEG = _milp_setup()

def solve(p):
    r = milp(np.r_[p, -p, np.zeros(2*T)], constraints=CONS, bounds=BNDS, integrality=INTEG)
    return r.x[:T] - r.x[T:2*T]

def profit(x, p): return -(p * x).sum(axis=-1)   # 수익 = 방전 판매 - 충전 구매

# =====================================================================
# 3. 모델 (numpy 수동 구현): forward(params, batch, train) -> (출력, cache) / backward(...) -> grads
# =====================================================================
def he(rng, i, o): return rng.normal(0, np.sqrt(2/i), (i, o))

class Linear:
    def __init__(s, din, rng): s.p = {'W': np.zeros((din, 24)), 'b': np.zeros(24)}
    def forward(s, xs, xf, train, rng): return xf @ s.p['W'] + s.p['b'], xf
    def backward(s, g, cache): return {'W': cache.T @ g, 'b': g.sum(0)}

class MLP:
    def __init__(s, din, rng):
        s.p = {'W1': he(rng, din, HID_MLP), 'b1': np.zeros(HID_MLP), 'W2': he(rng, HID_MLP, 24)*0.5, 'b2': np.zeros(24)}
    def forward(s, xs, xf, train, rng):
        a = xf @ s.p['W1'] + s.p['b1']; h = np.maximum(a, 0)
        m = (rng.random(h.shape) > DROP) / (1-DROP) if train else np.ones_like(h)
        hd = h * m
        return hd @ s.p['W2'] + s.p['b2'], (xf, a, m, hd)
    def backward(s, g, c):
        xf, a, m, hd = c
        dh = (g @ s.p['W2'].T) * m * (a > 0)
        return {'W2': hd.T @ g, 'b2': g.sum(0), 'W1': xf.T @ dh, 'b1': dh.sum(0)}

def sig(x): return 1/(1+np.exp(-x))

class GRU:
    """7일 시퀀스(각 24) -> GRU(은닉 32) -> [마지막 은닉 + 하루치 46개] -> Dense(64, ReLU) -> 24"""
    def __init__(s, dstat, rng):
        H, I = HID_GRU, 24
        s.p = {}
        for g in 'zrn':
            s.p['W'+g] = rng.normal(0, 1/np.sqrt(I), (I, H)); s.p['U'+g] = rng.normal(0, 1/np.sqrt(H), (H, H)); s.p['b'+g] = np.zeros(H)
        s.p['W1'] = he(rng, H+dstat, HID_HEAD); s.p['b1'] = np.zeros(HID_HEAD)
        s.p['W2'] = he(rng, HID_HEAD, 24)*0.5; s.p['b2'] = np.zeros(24)
    def forward(s, xs, xst, train, rng):
        P = s.p; n = xs.shape[0]; h = np.zeros((n, HID_GRU)); cache = []
        for t in range(xs.shape[1]):
            x = xs[:, t]
            z = sig(x @ P['Wz'] + h @ P['Uz'] + P['bz']); r = sig(x @ P['Wr'] + h @ P['Ur'] + P['br'])
            uh = h @ P['Un']; nn_ = np.tanh(x @ P['Wn'] + r*uh + P['bn'])
            hn = (1-z)*nn_ + z*h
            cache.append((x, h, z, r, uh, nn_)); h = hn
        cat = np.c_[h, xst]; a = cat @ P['W1'] + P['b1']; hh = np.maximum(a, 0)
        m = (rng.random(hh.shape) > DROP)/(1-DROP) if train else np.ones_like(hh)
        hd = hh*m
        return hd @ P['W2'] + P['b2'], (cache, cat, a, m, hd)
    def backward(s, g, c):
        P = s.p; cache, cat, a, m, hd = c
        G = {k: np.zeros_like(v) for k, v in P.items()}
        G['W2'] = hd.T @ g; G['b2'] = g.sum(0)
        da = (g @ P['W2'].T)*m*(a > 0); G['W1'] = cat.T @ da; G['b1'] = da.sum(0)
        dh = (da @ P['W1'].T)[:, :HID_GRU]
        for (x, hp, z, r, uh, nn_) in reversed(cache):
            dn = dh*(1-z); dz = dh*(hp-nn_); dhp = dh*z
            dnp = dn*(1-nn_**2)
            G['Wn'] += x.T @ dnp; G['bn'] += dnp.sum(0)
            dr = dnp*uh; G['Un'] += hp.T @ (dnp*r); dhp += (dnp*r) @ P['Un'].T
            dzp = dz*z*(1-z); drp = dr*r*(1-r)
            G['Wz'] += x.T @ dzp; G['Uz'] += hp.T @ dzp; G['bz'] += dzp.sum(0); dhp += dzp @ P['Uz'].T
            G['Wr'] += x.T @ drp; G['Ur'] += hp.T @ drp; G['br'] += drp.sum(0); dhp += drp @ P['Ur'].T
            dh = dhp
        return G

class Adam:
    def __init__(s, params, lr):
        s.lr = lr; s.m = {k: np.zeros_like(v) for k, v in params.items()}; s.v = {k: np.zeros_like(v) for k, v in params.items()}; s.t = 0
    def step(s, params, grads):
        s.t += 1
        for k in params:
            g = grads[k] + WD*params[k]
            s.m[k] = 0.9*s.m[k] + 0.1*g; s.v[k] = 0.999*s.v[k] + 0.001*g*g
            params[k] -= s.lr*(s.m[k]/(1-0.9**s.t))/(np.sqrt(s.v[k]/(1-0.999**s.t))+1e-8)

# =====================================================================
# 4. 학습 루틴
# =====================================================================
class Data:
    """표준화된 입력: xs(시퀀스, GRU용), xst(하루치), xf(펼친 214개, linear/MLP용) / y는 실제 가격"""
    def __init__(s, seq, static, Y, idx, tr, va, te):
        mp, sp = np.nanmean(seq[tr]), np.nanstd(seq[tr])
        ms, ss = np.nanmean(static[tr], 0), np.nanstd(static[tr], 0)+1e-9
        s.xs = (seq-mp)/sp; s.xst = (static-ms)/ss
        flat = seq.reshape(len(seq), -1); mf, sf = np.nanmean(flat[tr], 0), np.nanstd(flat[tr], 0)+1e-9
        s.xf = np.c_[(flat-mf)/sf, s.xst]
        s.ym, s.ys = Y[tr].mean(0), Y[tr].std(0)          # 시간별 가격 평균/표준편차 (출력 스케일)
        s.Y = Y; s.idx = idx; s.tr, s.va, s.te = [np.where(m)[0] for m in (tr, va, te)]

def predict(model, D, rows):
    xin = D.xst[rows] if isinstance(model, GRU) else D.xf[rows]
    o, _ = model.forward(D.xs[rows], xin, False, None)
    return o*D.ys + D.ym

def regret_ratio(pred, D, rows, oracle_x):
    real = np.array([profit(solve(pred[k]), D.Y[i]) for k, i in enumerate(rows)])
    orc = np.array([profit(oracle_x[i], D.Y[i]) for i in rows])
    return (orc-real).sum()/orc.sum(), orc-real, orc

def snapshot(model): return {k: v.copy() for k, v in model.p.items()}

def train_pto(model, D, seed, log=None, oracle_x=None):
    """MSE 학습, 검증 MSE 기준 조기 종료"""
    rng = np.random.default_rng(seed); opt = Adam(model.p, LR_PTO)
    best, best_p, bad, best_ep = np.inf, snapshot(model), 0, 0
    yz = (D.Y - D.ym)/D.ys
    for ep in range(PTO_EPOCHS):
        for b in np.array_split(rng.permutation(D.tr), max(1, len(D.tr)//BATCH)):
            xin = D.xst[b] if isinstance(model, GRU) else D.xf[b]
            o, c = model.forward(D.xs[b], xin, True, rng)
            g = 2*(o - yz[b])/o.size
            opt.step(model.p, model.backward(g, c))
        if PTO_SELECT == 'regret': mse = regret_ratio(predict(model, D, D.va), D, D.va, oracle_x)[0]
        else: mse = ((predict(model, D, D.va) - D.Y[D.va])**2).mean()
        if mse < best - 1e-6: best, best_p, bad, best_ep = mse, snapshot(model), 0, ep+1
        else:
            bad += 1
            if bad >= PTO_PATIENCE: break
    model.p = best_p
    if log is not None: log.update(pto_best_epoch=best_ep, pto_last_epoch=ep+1)
    return model

def train_spo(model, D, seed, oracle_x, log=None):
    """SPO+ 학습 (PTO 모델에서 시작), 검증 후회 기준 조기 종료. epoch 0 = PTO 그대로"""
    rng = np.random.default_rng(seed+100); opt = Adam(model.p, LR_SPO_LINEAR if isinstance(model, Linear) else LR_SPO)
    best, _, _ = regret_ratio(predict(model, D, D.va), D, D.va, oracle_x); best_p, bad, best_ep = snapshot(model), 0, 0
    hist = [best]
    for ep in range(1, SPO_EPOCHS+1):
        for b in np.array_split(rng.permutation(D.tr), max(1, len(D.tr)//BATCH)):
            xin = D.xst[b] if isinstance(model, GRU) else D.xf[b]
            o, c = model.forward(D.xs[b], xin, True, rng)
            phat = o*D.ys + D.ym
            # SPO+ 기울기 (가격 공간): 2( x*(p) - x*(2p̂ - p) )
            gp = np.array([2*(oracle_x[i] - solve(2*phat[k] - D.Y[i])) for k, i in enumerate(b)])
            g = gp*D.ys/len(b)                         # 출력(표준화) 공간으로 변환, 배치 평균
            opt.step(model.p, model.backward(g, c))
        r, _, _ = regret_ratio(predict(model, D, D.va), D, D.va, oracle_x); hist.append(r)
        if r < best - 1e-6: best, best_p, bad, best_ep = r, snapshot(model), 0, ep
        else:
            bad += 1
            if bad >= SPO_PATIENCE: break
    model.p = best_p
    if log is not None: log.update(spo_val_hist=hist, spo_best_epoch=best_ep)
    return model

def ridge_linear(D, alphas=(1, 10, 100, 1000, 3000), oracle_x=None):
    """linear PTO = Ridge (검증 MSE로 alpha 선택), 표준화 출력 공간"""
    X, yz = D.xf[D.tr], ((D.Y - D.ym)/D.ys)[D.tr]
    best = None
    for a in alphas:
        Xa = np.c_[X, np.ones(len(X))]; R = a*np.eye(Xa.shape[1]); R[-1, -1] = 0
        Wb = np.linalg.solve(Xa.T@Xa + R, Xa.T@yz)
        m = Linear(X.shape[1], None); m.p['W'], m.p['b'] = Wb[:-1], Wb[-1]
        if PTO_SELECT == 'regret': mse = regret_ratio(predict(m, D, D.va), D, D.va, oracle_x)[0]
        else: mse = ((predict(m, D, D.va) - D.Y[D.va])**2).mean()
        if best is None or mse < best[0]: best = (mse, a, m)
    return best[2], best[1]

# =====================================================================
# 5. 실행
# =====================================================================
def metrics(name, pred, D, rows, oracle_x, neg):
    rr, reg, orc = regret_ratio(pred, D, rows, oracle_x)
    e = pred - D.Y[rows]; nm = neg[rows]
    return dict(model=name, regret=rr*100, mse=(e**2).mean(), mae=np.abs(e).mean(),
                regret_neg=reg[nm].sum()/orc[nm].sum()*100, regret_pos=reg[~nm].sum()/orc[~nm].sum()*100)

def run_job(args):
    kind, seed = args
    d = find_dir(); J, L, Wd, Dm, C = load(d); seq, static, Y = build(J, L, Wd, Dm, C)
    idx = J.index; ok = idx >= idx[7]
    tr = ok & (idx <= TRAIN_END); va = (idx > TRAIN_END) & (idx <= VAL_END); te = (idx > VAL_END) & (idx <= TEST_END)
    D = Data(seq, static, Y, idx, tr, va, te)
    oracle_x = {i: solve(Y[i]) for i in np.r_[D.tr, D.va, D.te]}
    neg = J.min(axis=1).values <= 0
    rng = np.random.default_rng(seed); t0 = time.time(); log = {}
    if kind == 'linear':
        m, a = ridge_linear(D, oracle_x=oracle_x); log['ridge_alpha'] = a
    elif kind == 'mlp': m = train_pto(MLP(D.xf.shape[1], rng), D, seed, log, oracle_x)
    else: m = train_pto(GRU(D.xst.shape[1], rng), D, seed, log, oracle_x)
    res = [metrics(f'{kind}_PTO', predict(m, D, D.te), D, D.te, oracle_x, neg)]
    if not SKIP_SPO:
      m = train_spo(m, D, seed, oracle_x, log)
      res.append(metrics(f'{kind}_SPO+', predict(m, D, D.te), D, D.te, oracle_x, neg))
    for r in res: r.update(seed=seed, sec=time.time()-t0, **{k: str(v) for k, v in log.items()})
    if seed == SEEDS[0] and kind == 'linear':   # 단순 기준선 (seed와 무관, 한 번만)
        res.append(metrics('naive_7day_mean', np.stack([lag(Y, k) for k in range(1, 8)], 1)[D.te].mean(1), D, D.te, oracle_x, neg))
        res.append(metrics('naive_yesterday', lag(Y, 1)[D.te], D, D.te, oracle_x, neg))
    return res

if __name__ == '__main__':
    from multiprocessing import Pool
    jobs = [(k, s) for k in ['gru', 'mlp', 'linear'] for s in SEEDS]
    os.makedirs(OUT_DIR, exist_ok=True); allres = []
    with Pool(min(len(jobs), os.cpu_count() or 1)) as pool:
        for res in pool.imap_unordered(run_job, jobs):
            allres += res; pd.DataFrame(allres).to_csv(OUT_DIR+'/raw.csv', index=False, encoding='utf-8-sig')
            print(res[0]['model'], 'seed', res[0]['seed'], 'done', flush=True)
    df = pd.DataFrame(allres)
    summ = df.groupby('model')[['regret', 'mse', 'mae', 'regret_neg', 'regret_pos']].agg(['mean', 'min', 'max']).round(2)
    summ.to_csv(OUT_DIR+'/summary.csv', encoding='utf-8-sig'); print(summ)
