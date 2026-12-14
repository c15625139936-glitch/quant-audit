"""生成三份「模拟」样本，用来演示三种典型死法。数据是合成的，不是真实行情。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "samples"


def make(n_days: int, ann_ret: float, ann_vol: float, seed: int,
         autocorr: float = 0.0) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2017-01-02", periods=n_days)
    mu, sd = ann_ret / 252, ann_vol / np.sqrt(252)
    eps = rng.standard_normal(n_days)
    eps -= eps.mean()  # 去均值：让漂移项精确等于目标年化，避免随机种子把结论带偏
    r = np.empty(n_days)
    r[0] = mu + sd * eps[0]
    for i in range(1, n_days):
        r[i] = mu + autocorr * (r[i - 1] - mu) + sd * np.sqrt(1 - autocorr ** 2) * eps[i]
    return pd.Series(r, index=idx)


def main() -> None:
    OUT.mkdir(exist_ok=True)

    a = make(2016, 0.11, 0.135, seed=7)                  # 8 年，边际真实但不大
    b = make(378, 0.25, 0.115, seed=11, autocorr=0.45)   # 1.5 年，高 Sharpe 但净值被平滑
    c = make(168, 0.16, 0.16, seed=23)                   # 8 个月，看着不错但样本太短

    for name, s in [("synthetic_good", a), ("synthetic_overfit", b), ("synthetic_short", c)]:
        path = OUT / f"{name}.csv"
        pd.DataFrame({"date": s.index.strftime("%Y-%m-%d"), "return": s.to_numpy()}) \
            .to_csv(path, index=False)
        print(f"{path.name:<24} {len(s):>5} 行  年化 {s.mean() * 252:>7.2%}  "
              f"Sharpe {s.mean() / s.std() * np.sqrt(252):>5.2f}")


if __name__ == "__main__":
    main()
