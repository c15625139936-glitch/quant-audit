"""统计工具：不做花活，只做三个能直接下判断的检验。

1. MinTRL  —— 这么短的样本，Sharpe 在统计上站得住吗？
2. Deflated Sharpe —— 试过 N 个参数组合后，这个 Sharpe 还显著吗？
3. Block bootstrap —— Sharpe 的置信区间，下界是不是大于 0？

公式出处：Bailey & López de Prado (2012, 2014)；Lo (2002) 自相关修正。
"""

from __future__ import annotations

import math

import numpy as np

EULER_GAMMA = 0.5772156649015329


# ------------------------------------------------------------------ 正态分布
def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Acklam 逆正态近似，误差 < 1.2e-9。避免为这一件事引入 scipy。"""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0,1)")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    lo, hi = 0.02425, 1 - 0.02425
    if p < lo:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > hi:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


# ------------------------------------------------------------------ 基础量
def per_period_sharpe(returns: np.ndarray, rf_per_period: float = 0.0) -> float:
    excess = returns - rf_per_period
    sd = excess.std(ddof=1)
    if sd == 0 or len(excess) < 3:
        return 0.0
    return float(excess.mean() / sd)


def lo_adjusted_sharpe(returns: np.ndarray, periods_per_year: int) -> float:
    """Lo (2002)：净值自相关会让 Sharpe 被高估，按一阶自相关做修正。"""
    sr = per_period_sharpe(returns)
    if len(returns) < 10:
        return sr
    x = returns - returns.mean()
    denom = float((x * x).sum())
    if denom == 0:
        return sr
    rho = float((x[1:] * x[:-1]).sum() / denom)
    rho = max(min(rho, 0.95), -0.95)
    factor = math.sqrt(
        (1 + 2 * sum((1 - k / len(returns)) * rho ** k for k in range(1, len(returns))))
        if abs(rho) > 1e-6 else 1.0
    )
    return float(sr / factor) if factor else sr


def min_track_record_length(returns: np.ndarray, sr_benchmark_annual: float = 0.0,
                            periods_per_year: int = 252, confidence: float = 0.95) -> float:
    """达到统计显著所需的最短样本长度，返回「年」。"""
    sr = per_period_sharpe(returns)
    sr_star = sr_benchmark_annual / math.sqrt(periods_per_year)
    if sr <= sr_star:
        return float("inf")
    g3 = float(((returns - returns.mean()) ** 3).mean() / max(returns.std() ** 3, 1e-12))
    g4 = float(((returns - returns.mean()) ** 4).mean() / max(returns.std() ** 4, 1e-12))
    z = norm_ppf(confidence)
    n = 1 + (1 - g3 * sr + (g4 - 1) / 4 * sr ** 2) * (z / (sr - sr_star)) ** 2
    return float(max(n, 0) / periods_per_year)


def deflated_sharpe(returns: np.ndarray, n_trials: int,
                    periods_per_year: int = 252) -> tuple[float, float]:
    """返回 (DSR, 期望最大 Sharpe 基准 SR0)。

    N 个参数组合里挑最好那个，本身就会产生一个「纯靠运气」的 Sharpe 上限 SR0。
    用「无技能时单期 Sharpe 抽样标准差 ≈ 1/sqrt(观测数)」作保守估计。
    """
    n_trials = max(int(n_trials), 1)
    if len(returns) < 30:
        return float("nan"), float("nan")
    sr = per_period_sharpe(returns)
    n = len(returns)
    # 无技能时，单期 Sharpe 估计量的标准差 ≈ 1/sqrt(n)（见 Lo 2002）
    sd_sr = 1.0 / math.sqrt(max(n, 1))
    if n_trials == 1:
        sr0 = 0.0
    else:
        sr0 = sd_sr * (
            (1 - EULER_GAMMA) * norm_ppf(1 - 1.0 / n_trials)
            + EULER_GAMMA * norm_ppf(1 - 1.0 / (n_trials * math.e))
        )
    g3 = float(((returns - returns.mean()) ** 3).mean() / max(returns.std() ** 3, 1e-12))
    g4 = float(((returns - returns.mean()) ** 4).mean() / max(returns.std() ** 4, 1e-12))
    var_term = 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2
    if var_term <= 0:
        return float("nan"), float(sr0)
    z = (sr - sr0) * math.sqrt(len(returns) - 1) / math.sqrt(var_term)
    return float(norm_cdf(z)), float(sr0)


def bootstrap_sharpe_ci(returns: np.ndarray, periods_per_year: int = 252,
                        n_boot: int = 2000, block: int = 20,
                        alpha: float = 0.05, seed: int = 42) -> tuple[float, float]:
    """循环块 bootstrap：保留收益的短期相关性，给 Sharpe 一个置信区间。"""
    rng = np.random.default_rng(seed)
    n = len(returns)
    if n < block * 2:
        return float("nan"), float("nan")
    n_blocks = int(np.ceil(n / block))
    out = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n, n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel() % n
        sample = returns[idx[:n]]
        out[i] = per_period_sharpe(sample) * math.sqrt(periods_per_year)
    return float(np.quantile(out, alpha / 2)), float(np.quantile(out, 1 - alpha / 2))
