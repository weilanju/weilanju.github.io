# -*- coding: utf-8 -*-
"""真正的 deterministic mean-field HAM：
去掉 run_ham 的三个噪声源（F 随机游走、n_c 的 AR(1) 高斯噪声、价格噪声 sigma），
n_c 用平滑确定性演化（AR(1) 无噪声 -> 收敛到 nc0），价格完全确定性。
跑出来是什么就记什么。"""
import numpy as np, json

def stylized(rets):
    r = np.asarray(rets, float)
    r = r - r.mean()
    a = np.abs(r)
    def ac(x, lag):
        x = np.asarray(x, float)
        if lag >= len(x) - 1: return float("nan")
        sd = x.std()
        if not np.isfinite(sd) or sd < 1e-15: return float("nan")
        return float(np.corrcoef(x[:-lag], x[lag:])[0, 1])
    kurt = float(np.mean(r**4) / np.mean(r**2)**2 - 3) if np.mean(r**2) > 0 else float("nan")
    return kurt, ac(a, 1), ac(a, 5), ac(a, 20), ac(r, 1)

def run_ham_det(T=30000, g=4.0, kappa=1.0, nc0=0.5, nc_persist=0.98, meanrev=0.3, F0=0.0, mode="ar1"):
    p = np.zeros(T + 3)
    F = F0
    n_c = nc0
    rets = np.empty(T)
    for t in range(2, T + 2):
        if mode == "ar1":
            n_c = nc_persist * n_c + (1 - nc_persist) * nc0   # 平滑确定性 AR(1)，无噪声
        elif mode == "sin":
            n_c = nc0 + 0.2 * np.sin(2 * np.pi * t / 500.0)    # 平滑确定性周期
        n_c = float(np.clip(n_c, 0.0, 1.0))
        n_f = 1.0 - n_c
        trend = np.tanh(g * (p[t-1] - p[t-2]))
        level_rev = -meanrev * (p[t-1] - F)
        dp = kappa * (n_c * trend + n_f * level_rev)           # 无价格噪声
        p[t] = p[t-1] + dp
        rets[t-2] = dp
    return rets

print("== deterministic mean-field HAM (no noise) ==")
for mode in ("ar1", "sin"):
    for tag, kw in [("base", dict()), ("g6", dict(g=6.0)), ("mr05", dict(meanrev=0.5))]:
        r = run_ham_det(mode=mode, **kw)
        k, a1, a5, a20, r1 = stylized(r)
        sd = float(np.std(r))
        print("  mode=%-3s %-5s  kurt=%+.4f  |r|ac1=%+.4f  rac1=%+.4f  sd=%.6f  nonzero_ret=%d/%d"
              % (mode, tag, k, a1, r1, sd, int(np.sum(np.abs(r) > 1e-15)), len(r)))
        print("      kurt=%s absac1=%s absac5=%s absac20=%s rac1=%s"
              % tuple(round(float(x), 6) if np.isfinite(x) else None for x in (k, a1, a5, a20, r1)))
