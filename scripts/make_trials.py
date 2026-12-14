"""生成两份「参数矩阵」样本，用来看 PBO 能抓出什么。

- trials_overfit.csv：20 组参数共享同一个噪声源，没有任何真实边际。
  其中某一组的夏普会偶然偏高（这就是「二十组里挑最漂亮的那组」的机制）→ PBO 应偏高。
- trials_robust.csv：真实边际 + 参数平台（左右挪一格夏普仍然在），
  对应「参数邻域稳健」的策略 → PBO 应偏低。

注意：两份都是**模拟数据**，用于演示检验方法，不是真实行情。
用法：python3 scripts/make_trials.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "samples"


def build(edge: float, n: int, n_trials: int, seed: int, smooth: float = 0.0) -> pd.DataFrame:
    """edge: 真实年化边际；smooth: 净值平滑（自相关）系数，只用来制造假夏普。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-02", periods=n)
    common = rng.standard_normal(n)                     # 共享噪声：20 组参数看的是同一段历史
    common -= common.mean()
    mu = edge / 252
    sd = 0.12 / np.sqrt(252)
    cols = {}
    for k in range(n_trials):
        # 每组参数：真实边际随参数位置衰减（做成一个「平台」），噪声按参数号轻微扰动
        pos = (k - n_trials // 2) / max(n_trials // 2, 1)
        real = mu * max(0.0, 1 - pos ** 2) if edge > 0 else 0.0
        idio = rng.standard_normal(n)      # 不去均值：让每列的样本均值有真实散布
        r = real + sd * (0.7 * common + 0.7 * idio)
        if smooth:                                       # 平滑净值：制造正自相关
            r = pd.Series(r).ewm(alpha=1 - smooth, adjust=False).mean().to_numpy()
        cols[f"p{k + 1:02d}"] = r
    df = pd.DataFrame(cols, index=idx)
    df.insert(0, "date", idx.strftime("%Y-%m-%d"))
    return df


def build_tuned(n: int, n_trials: int, seed: int) -> pd.DataFrame:
    """「调参调到历史上」：每组参数只在它自己那段行情里漂亮，换一段就废。

    这是最常见的过拟合机制——不是数据造假，是每段行情各配一组参数。
    """
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2017-01-02", periods=n)
    sd = 0.12 / np.sqrt(252)
    seg = n // n_trials
    cols = {}
    for k in range(n_trials):
        r = sd * rng.standard_normal(n)
        r[k * seg:(k + 1) * seg] += 0.0018          # 只在自己那 5% 的样本里加一段"优势"
        cols[f"p{k + 1:02d}"] = r
    df = pd.DataFrame(cols, index=idx)
    df.insert(0, "date", idx.strftime("%Y-%m-%d"))
    return df


def main() -> None:
    OUT.mkdir(exist_ok=True)
    cases = [
        ("trials_overfit.csv", build(edge=0.0, n=756, n_trials=20, seed=11)),
        ("trials_robust.csv", build(edge=0.30, n=2016, n_trials=20, seed=7)),
        ("trials_tuned.csv", build_tuned(n=1008, n_trials=20, seed=5)),
    ]
    for name, df in cases:
        path = OUT / name
        df.to_csv(path, index=False)
        print(f"{name:<22} {df.shape[0]} 行 × {df.shape[1] - 1} 组参数")


if __name__ == "__main__":
    main()
