"""传统绩效指标。这里只放「报告里真的会用」的那些，不做指标博物馆。"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def drawdown_series(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return equity / peak - 1.0


def longest_recovery_days(equity: pd.Series) -> int:
    """从最深回撤回到前高所需的天数；没恢复则算到样本末尾。"""
    dd = drawdown_series(equity)
    if dd.min() >= -1e-12:
        return 0
    trough_idx = dd.idxmin()
    peak_before = equity.loc[:trough_idx].idxmax()
    after = equity.loc[trough_idx:]
    recovered = after[after >= equity.loc[peak_before]]
    end = recovered.index[0] if len(recovered) else equity.index[-1]
    return int((pd.Timestamp(end) - pd.Timestamp(peak_before)).days)


def summarize(returns: pd.Series, periods_per_year: int = 252) -> dict:
    r = returns.dropna().to_numpy(dtype=float)
    if len(r) < 3:
        raise ValueError("样本太短：至少需要 3 个收益观测")

    equity = pd.Series(np.cumprod(1 + r), index=returns.dropna().index)
    n = len(r)
    years = n / periods_per_year
    total = float(equity.iloc[-1] - 1)
    cagr = float((1 + total) ** (1 / years) - 1) if years > 0 and total > -1 else float("nan")
    vol = float(r.std(ddof=1) * np.sqrt(periods_per_year))
    ann_mean = float(r.mean() * periods_per_year)
    sharpe = ann_mean / vol if vol else float("nan")

    downside = r[r < 0]
    dvol = float(downside.std(ddof=1) * np.sqrt(periods_per_year)) if len(downside) > 2 else float("nan")
    sortino = ann_mean / dvol if (not math.isnan(dvol)) and dvol != 0 else float("nan")

    dd = drawdown_series(equity)
    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else float("nan")

    x = r - r.mean()
    sd = x.std(ddof=1)
    skew = float((x ** 3).mean() / sd ** 3) if sd else float("nan")
    kurt = float((x ** 4).mean() / sd ** 4) if sd else float("nan")

    monthly = pd.Series(r, index=returns.dropna().index).resample("ME").apply(
        lambda s: float(np.prod(1 + s.to_numpy()) - 1)
    )
    monthly = monthly[monthly.index.notna()]

    return {
        "n_periods": n,
        "years": years,
        "total_return": total,
        "cagr": cagr,
        "vol": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_dd": max_dd,
        "calmar": calmar,
        "recovery_days": longest_recovery_days(equity),
        "skew": skew,
        "kurtosis": kurt,
        "best_period": float(r.max()),
        "worst_period": float(r.min()),
        "positive_rate": float((r > 0).mean()),
        "equity": equity,
        "drawdown": dd,
        "monthly": monthly,
    }
