"""读入：不管用户给的是净值还是收益，都能吃。列名猜错就报错，不猜到底。"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

RETURN_HINTS = ("return", "ret", "pct", "收益", "涨跌", "rate")
LEVEL_HINTS = ("equity", "nav", "close", "value", "price", "净值", "收盘", "资产")
DATE_HINTS = ("date", "time", "datetime", "日期", "时间")


def _pick(columns, hints):
    lower = {c: str(c).strip().lower() for c in columns}
    for hint in hints:
        for col, low in lower.items():
            if low == hint:
                return col
    for hint in hints:
        for col, low in lower.items():
            if hint in low:
                return col
    return None


def load_matrix(path: str | Path, date_col: str | None = None) -> pd.DataFrame:
    """读取「参数矩阵」：首列（或指定列）是日期，其余每一列是一组参数的期间收益。"""
    p = Path(path)
    if p.suffix.lower() != ".csv":
        raise ValueError(f"只支持 .csv，收到 {p.suffix}")
    df = pd.read_csv(p, encoding="utf-8-sig")
    if df.shape[1] < 3:
        raise ValueError("矩阵至少需要 1 列日期 + 2 列参数（只有一条曲线请用 audit）")

    dc = date_col or _pick(df.columns, DATE_HINTS) or df.columns[0]
    try:
        index = pd.to_datetime(df[dc])
    except Exception as exc:
        raise ValueError(f"列 {dc!r} 解析不成日期，请用 --date-col 指定") from exc
    _span = index.max() - index.min() if len(index.dropna()) > 1 else pd.Timedelta(0)
    if index.isna().any() or _span.total_seconds() < 86400:
        raise ValueError(f"列 {dc!r} 不像日期，请用 --date-col 指定")

    num = df.drop(columns=[dc]).apply(pd.to_numeric, errors="coerce")
    num.index = index
    num = num.loc[~num.index.duplicated(keep="last")].sort_index().dropna(how="all")
    if num.shape[1] < 2:
        raise ValueError("至少需要 2 列数值型参数列")
    return num


def load_returns(path: str | Path, date_col: str | None = None,
                 value_col: str | None = None, is_equity: bool | None = None) -> pd.Series:
    p = Path(path)
    raw = p.read_text(encoding="utf-8-sig") if p.suffix.lower() == ".csv" else None
    if raw is None:
        raise ValueError(f"只支持 .csv，收到 {p.suffix}")

    df = pd.read_csv(io.StringIO(raw))
    if df.empty:
        raise ValueError("文件是空的")

    dc = date_col or _pick(df.columns, DATE_HINTS) or df.columns[0]
    try:
        index = pd.to_datetime(df[dc])
    except Exception as exc:
        raise ValueError(f"列 {dc!r} 解析不成日期，请用 --date-col 指定") from exc
    # 跨度不足一天 → 大概率不是日期列（比如把 id 当成了日期）。
    # 用 total_seconds() 而不是比较 Timedelta，避免 pandas 2/3 的 datetime 单位差异（ns/us/s）导致误判。
    _span = index.max() - index.min() if len(index.dropna()) > 1 else pd.Timedelta(0)
    if index.isna().any() or _span.total_seconds() < 86400:
        raise ValueError(f"列 {dc!r} 不像日期（跨度不足一天），请用 --date-col 指定")

    vc = value_col or _pick(df.columns, LEVEL_HINTS) or _pick(df.columns, RETURN_HINTS)
    if vc is None:
        numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if not numeric:
            raise ValueError("找不到数值列，请用 --value-col 指定")
        vc = numeric[-1]

    series = pd.Series(
        pd.to_numeric(df[vc], errors="coerce").to_numpy(), index=index, name=vc
    ).dropna()
    series = series[~series.index.duplicated(keep="last")].sort_index()

    # 判断是净值还是收益：优先看列名（nav/equity/净值…），再看量级
    looks_like_level = is_equity
    if looks_like_level is None:
        name_lower = str(vc).strip().lower()
        named_level = any(h in name_lower for h in LEVEL_HINTS)
        named_return = any(h in name_lower for h in RETURN_HINTS)
        if named_level and not named_return and (series > 0).all():
            looks_like_level = True
        else:
            looks_like_level = bool((series > 0).all() and series.max() > 1.5)

    returns = series.pct_change().dropna() if looks_like_level else series
    returns.name = "returns"
    return returns
