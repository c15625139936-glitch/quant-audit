"""PBO（回测过拟合概率）与参数邻域稳健性。

PBO 用 CSCV（组合对称交叉验证）：Bailey, Borwein, López de Prado & Zhu (2014),
"The Probability of Backtest Overfitting"。

输入不是一条曲线，而是**一张矩阵**：行是时间，列是你试过的每一组参数。
没有这张矩阵，任何 PBO 都是编的——这是它比 DSR 更硬、也更难糊弄的地方。
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


def _sharpe_cols(mat: np.ndarray, periods_per_year: int = 252) -> np.ndarray:
    """按列算年化 Sharpe。mat: (T, N)。"""
    mu = mat.mean(axis=0)
    sd = mat.std(axis=0, ddof=1)
    sd = np.where(sd <= 1e-15, np.nan, sd)
    return mu / sd * math.sqrt(periods_per_year)


@dataclass
class PBOResult:
    pbo: float                 # 过拟合概率：IS 最优在 OOS 落到后半区的比例
    n_splits: int              # S，切成几块
    n_partitions: int          # 实际枚举的组合数
    n_trials: int              # 列数（参数组合数）
    n_obs: int                 # 行数
    oos_rank_median: float     # IS 最优在 OOS 的中位相对排名（0=最差，1=最好）
    best_is_col: int           # 全样本最优的那一列
    best_is_sharpe: float
    neighbor_mean_sharpe: float
    neighbor_decay: float      # 参数左右挪一格后夏普的衰减比例
    worst_oos_sharpe: float    # 全样本最优那组的 OOS 均值夏普

    @property
    def verdict(self) -> str:
        # 先问「有没有边际」，再问「是不是搜出来的」。顺序反了会得出荒唐结论：
        # 一组纯噪声参数，PBO 也只有 50% 左右，但它的真正问题是根本没有夏普。
        if self.best_is_sharpe < 1.0:
            return "无可验证边际"
        if math.isnan(self.pbo):
            return "无法判断"
        if self.neighbor_decay > 0.5:
            return "参数针尖"          # 左右一挪就塌：典型过拟合形态
        if self.pbo < 0.2 and self.neighbor_decay < 0.34:
            return "稳健"
        if self.pbo < 0.5:
            return "存疑"
        return "过拟合"


def pbo_cscv(returns: pd.DataFrame, n_splits: int = 10,
             periods_per_year: int = 252, max_partitions: int = 2000) -> PBOResult:
    """returns: DataFrame，行=时间，列=每一组参数。"""
    if returns.shape[1] < 2:
        raise ValueError("PBO 至少需要 2 列（2 组参数）；只有一条曲线时用 audit 而不是 pbo")
    S = int(n_splits)
    if S % 2:
        S += 1
    S = max(4, min(S, 20))

    mat = returns.to_numpy(dtype=float)
    T, N = mat.shape
    if T < S * 2:
        raise ValueError(f"样本太少：{T} 行，切成 {S} 块后每块不足 2 个观测")

    # 等长切块（末尾余数丢弃，保证每块长度一致）
    edge = (T // S) * S
    blocks = np.array_split(mat[:edge], S)

    halves = list(itertools.combinations(range(S), S // 2))
    if len(halves) > max_partitions:                      # 大 S 时随机抽样，保持结果稳定
        rng = np.random.default_rng(42)
        pick = rng.choice(len(halves), size=max_partitions, replace=False)
        halves = [halves[i] for i in sorted(pick)]

    logits, ranks, pairs = [], [], []
    for combo in halves:
        is_idx = list(combo)
        oos_idx = [i for i in range(S) if i not in combo]
        is_mat = np.vstack([blocks[i] for i in is_idx])
        oos_mat = np.vstack([blocks[i] for i in oos_idx])

        is_sr = _sharpe_cols(is_mat, periods_per_year)
        oos_sr = _sharpe_cols(oos_mat, periods_per_year)
        if np.all(np.isnan(is_sr)) or np.all(np.isnan(oos_sr)):
            continue

        n_star = int(np.nanargmax(is_sr))
        # 相对排名：OOS 里比它差的比例（0 = 最差，1 = 最好）
        order = np.argsort(np.argsort(np.where(np.isnan(oos_sr), -np.inf, oos_sr)))
        omega = (order[n_star] + 1) / (N + 1)
        omega = min(max(omega, 1e-6), 1 - 1e-6)
        logits.append(math.log(omega / (1 - omega)))
        ranks.append(omega)
        pairs.append((is_sr[n_star], oos_sr[n_star]))

    if not pairs:
        raise ValueError("所有切分都失败，检查矩阵里是否有常数或全 NaN 的列")

    logits_arr = np.array(logits)
    pbo = float((logits_arr <= 0).mean())

    oos_vals = np.array([p[1] for p in pairs])

    full_sr = _sharpe_cols(mat, periods_per_year)
    best_col = int(np.nanargmax(full_sr))
    best_sr = float(full_sr[best_col])
    neigh, decay = _neighborhood(mat, full_sr, best_col, periods_per_year)

    return PBOResult(
        pbo=pbo, n_splits=S, n_partitions=len(pairs), n_trials=N, n_obs=T,
        oos_rank_median=float(np.median(ranks)),
        best_is_col=best_col, best_is_sharpe=best_sr,
        neighbor_mean_sharpe=neigh, neighbor_decay=decay,
        worst_oos_sharpe=float(np.mean(oos_vals)),
    )


def _neighborhood(mat: np.ndarray, full_sr: np.ndarray, best_col: int,
                  periods_per_year: int) -> tuple[float, float]:
    """参数邻域：最优列左右各挪一格（格子宽度由列顺序决定）后，夏普还剩多少。"""
    idx = [i for i in (best_col - 1, best_col + 1) if 0 <= i < mat.shape[1]]
    if not idx:
        return float("nan"), float("nan")
    neigh = float(np.nanmean(full_sr[idx]))
    best = float(full_sr[best_col])
    if best <= 0:
        return neigh, float("nan")
    return neigh, float(max(0.0, 1 - neigh / best))
