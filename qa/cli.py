"""命令行入口：python -m qa.cli audit samples/x.csv --trials 200"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from qa import audit as audit_mod
from qa import loaders, report

ICON = {"critical": "✗", "warning": "!", "info": "·"}


def _print_summary(res, name: str, periods_per_year: int) -> None:
    m = res.m
    print(f"\n{name}  区间 {m['equity'].index[0]:%Y-%m-%d} → {m['equity'].index[-1]:%Y-%m-%d}"
          f"  样本 {m['years']:.1f} 年 / {m['n_periods']} 个观测")
    print(f"结论：{res.verdict}（{res.score}/100）")
    print(f"CAGR {m['cagr']:.1%}  波动 {m['vol']:.1%}  Sharpe {m['sharpe']:.2f} "
          f"(修正 {res.sharpe_lo:.2f})  最大回撤 {m['max_dd']:.1%}")
    print(f"MinTRL {res.min_trl_years:.1f} 年   Sharpe 95% CI "
          f"[{res.sharpe_ci[0]:.2f}, {res.sharpe_ci[1]:.2f}]   DSR {res.dsr:.0%}")
    if res.findings:
        print("\n诊断项：")
        for f in res.findings:
            print(f"  {ICON[f.severity]} {f.title}")
            print(f"      {f.detail}")
            print(f"      → {f.action}")
    else:
        print("\n未触发任何告警。")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("qa", description="策略净值体检：先看统计上站不站得住。")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("audit", help="体检单个 CSV")
    a.add_argument("csv")
    a.add_argument("--name", default=None, help="策略名称（默认取文件名）")
    a.add_argument("--trials", type=int, default=1, help="你试过多少个参数组合")
    a.add_argument("--ppy", type=int, default=252, help="每年周期数：日频 252，周频 52，月频 12")
    a.add_argument("--date-col", default=None)
    a.add_argument("--value-col", default=None)
    a.add_argument("--equity", action="store_true", help="输入是净值/价格，不是收益率")
    a.add_argument("-o", "--out", default=None, help="输出 HTML 路径")
    a.add_argument("--open", action="store_true", help="生成后用浏览器打开")

    b = sub.add_parser("batch", help="批量体检一个目录")
    b.add_argument("dir")
    b.add_argument("--trials", type=int, default=1)
    b.add_argument("--ppy", type=int, default=252)
    b.add_argument("-o", "--outdir", default="reports")

    args = p.parse_args(argv)

    if args.cmd == "audit":
        path = Path(args.csv)
        if not path.exists():
            print(f"找不到文件：{path}", file=sys.stderr)
            return 2
        returns = loaders.load_returns(
            path, args.date_col, args.value_col, True if args.equity else None
        )
        res = audit_mod.audit(returns, args.ppy, args.trials)
        name = args.name or path.stem
        _print_summary(res, name, args.ppy)

        out = Path(args.out) if args.out else Path(f"reports/{path.stem}.html")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            report.render(res, name, source=f"source: {path.name}",
                          is_synthetic="synthetic" in path.stem.lower()
                          or "sim" in path.stem.lower()),
            encoding="utf-8",
        )
        print(f"\n报告已生成：{out}")
        if args.open:
            import webbrowser
            webbrowser.open(out.resolve().as_uri())
        return 0

    d = Path(args.dir)
    if not d.is_dir():
        print(f"不是目录：{d}", file=sys.stderr)
        return 2
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for csv in sorted(d.glob("*.csv")):
        try:
            returns = loaders.load_returns(csv)
            res = audit_mod.audit(returns, args.ppy, args.trials)
        except Exception as exc:  # noqa: BLE001
            print(f"跳过 {csv.name}：{exc}")
            continue
        (outdir / f"{csv.stem}.html").write_text(
            report.render(res, csv.stem, source=f"source: {csv.name}",
                          is_synthetic="synthetic" in csv.stem.lower()), encoding="utf-8")
        rows.append((csv.stem, res.verdict, res.score, res.m["sharpe"],
                     res.min_trl_years, res.dsr))
    print(f"\n{'策略':<28}{'结论':<8}{'评分':>6}{'Sharpe':>9}{'MinTRL':>9}{'DSR':>8}")
    for n, v, s, sr, mt, dsr in rows:
        mt_s = "inf" if mt == float("inf") else f"{mt:.1f}"
        print(f"{n:<28}{v:<8}{s:>6}{sr:>9.2f}{mt_s:>9}{dsr:>8.0%}")
    print(f"\n报告目录：{outdir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
