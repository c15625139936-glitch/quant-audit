"""拉一条真实指数行情，存成 date,equity 两列，供 qa.cli audit 直接吃。

用法：
    python3 scripts/fetch_index.py --symbol 000300 --start 20150101 --out samples/real_hs300.csv
    python3 scripts/fetch_index.py --symbol 399006 --start 20180101   # 创业板指

依赖 akshare（可选装：pip install akshare）。akshare 1.20.44 起 index_zh_a_hist 更名为
index_zh_hist_em，这里两个名字都试，避免版本差异把你卡住。
"""
from __future__ import annotations

import argparse
import sys


def fetch(symbol: str, start: str, end: str, period: str = "daily"):
    import akshare as ak

    fn = getattr(ak, "index_zh_hist_em", None) or getattr(ak, "index_zh_a_hist", None)
    if fn is None:
        raise SystemExit("当前 akshare 版本找不到指数接口，请 pip install -U akshare")
    return fn(symbol=symbol, period=period, start_date=start, end_date=end)


def to_curve(df):
    """从行情表里挑出日期列和收盘列。列名各版本不同，所以按关键字找，不写死。"""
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
    p.add_argument("--start", default="20150101")
    p.add_argument("--end", default="20301231")
    p.add_argument("--period", default="daily", choices=["daily", "weekly", "monthly"])
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    out = args.out or f"samples/real_{args.symbol}.csv"
    try:
        raw = fetch(args.symbol, args.start, args.end, args.period)
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        print(f"取数失败（{type(exc).__name__}: {exc}）", file=sys.stderr)
        print("可以试试：--symbol 000001（上证）/ 399006（创业板）/ 000905（中证500）；"
              "或直接在行情软件里导出 CSV。", file=sys.stderr)
        return 1

    curve = to_curve(raw)
    curve.to_csv(out, index=False)
    print(f"{out}  {len(curve)} 行  {curve['date'].iloc[0]} → {curve['date'].iloc[-1]}")
    print(curve.head(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
