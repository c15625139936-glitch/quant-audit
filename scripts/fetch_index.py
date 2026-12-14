"""拉一条真实指数行情，存成 date,equity 两列，供 qa.cli audit 直接吃。

用法：
    python3 scripts/fetch_index.py --symbol 000300 --start 20050101
    python3 scripts/fetch_index.py --symbol 399006 --start 20180101     # 创业板指
    python3 scripts/fetch_index.py --symbol 000905 --source em          # 中证500，走东方财富

依赖 akshare（pip install akshare）。数据源默认走新浪（index_zh_daily_sina，稳定、不常限流），
失败再退回东方财富（index_zh_hist_em）。akshare 1.20.44 起旧名全部失效，这里只调新名。
"""
from __future__ import annotations

import argparse
import sys


# 指数代码 → 新浪格式（sh/sz 前缀）。规则：39 开头深市，其余沪市。
def to_sina_symbol(symbol: str) -> str:
    s = symbol.strip().lower()
    if s[:2] in ("sh", "sz", "bj"):
        return s
    return ("sz" if s.startswith("39") else "sh") + s


def fetch_sina(symbol: str):
    import akshare as ak

    return ak.index_zh_daily_sina(symbol=to_sina_symbol(symbol))


def fetch_em(symbol: str, start: str, end: str, period: str):
    import akshare as ak

    return ak.index_zh_hist_em(symbol=symbol.strip()[-6:], period=period,
                               start_date=start, end_date=end)


def to_curve(df):
    """挑出日期列与收盘列。中英文列名都认，不写死。"""
    import pandas as pd

    cols = [str(c) for c in df.columns]
    dcol = next((c for c in cols if "日期" in c or c.lower() == "date"), None)
    ccol = next((c for c in cols if "收盘" in c), None) or \
        next((c for c in cols if c.lower() in ("close", "equity")), None)
    if dcol is None or ccol is None:
        raise SystemExit(f"没认出日期/收盘列，实际列名：{cols}")
    out = df[[dcol, ccol]].rename(columns={dcol: "date", ccol: "equity"}).copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out["equity"] = pd.to_numeric(out["equity"], errors="coerce")
    return out.dropna().drop_duplicates("date").sort_values("date").reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="拉真实指数行情 → date,equity CSV")
    p.add_argument("--symbol", default="000300", help="指数代码，默认沪深300")
    p.add_argument("--start", default="20050101")
    p.add_argument("--end", default="20301231")
    p.add_argument("--period", default="daily", choices=["daily", "weekly", "monthly"])
    p.add_argument("--source", default="auto", choices=["auto", "sina", "em"])
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    out = args.out or f"samples/real_{args.symbol.strip()[-6:]}.csv"
    order = {"auto": ["sina", "em"], "sina": ["sina"], "em": ["em"]}[args.source]

    raw, used = None, ""
    for src in order:
        try:
            raw = fetch_sina(args.symbol) if src == "sina" else \
                fetch_em(args.symbol, args.start, args.end, args.period)
            if raw is not None and len(raw) > 0:
                used = src
                break
        except Exception as exc:  # noqa: BLE001
            print(f"[{src}] 取数失败：{type(exc).__name__}: {str(exc)[:120]}", file=sys.stderr)

    if raw is None or used == "":
        print("两个数据源都失败。可以：等 5 分钟再试（东财限流）、"
              "或直接在行情软件里导出 date,equity 两列 CSV。", file=sys.stderr)
        return 1

    curve = to_curve(raw)
    curve = curve[curve["date"] >= _fmt(args.start)]
    curve = curve[curve["date"] <= _fmt(args.end)]
    curve.to_csv(out, index=False)
    print(f"数据源 {used} → {out}  {len(curve)} 行  {curve['date'].iloc[0]} → {curve['date'].iloc[-1]}")
    print(curve.tail(3).to_string(index=False))
    return 0


def _fmt(yyyymmdd: str) -> str:
    s = yyyymmdd.replace("-", "")
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}"


if __name__ == "__main__":
    raise SystemExit(main())
