"""命令行入口：python -m qa.cli audit samples/x.csv --trials 200"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from qa import audit as audit_mod
from qa import loaders, pbo, report
from qa import memo as memo_mod

ICON = {"critical": "✗", "warning": "!", "info": "·"}


def _data_columns(path: Path) -> int:
    """数一下除了日期列之外有几个数据列。>1 就是参数矩阵。"""
    with path.open(encoding="utf-8-sig") as fh:
        header = fh.readline().strip().split(",")
    return max(len(header) - 1, 0)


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

    p_pbo = sub.add_parser("pbo", help="PBO 过拟合概率（需要「参数矩阵」而不是单条曲线）")
    p_pbo.add_argument("csv", help="首列日期，其余每列是一组参数的期间收益")
    p_pbo.add_argument("--splits", type=int, default=10, help="CSCV 切成几块（偶数，默认 10）")
    p_pbo.add_argument("--ppy", type=int, default=252)
    p_pbo.add_argument("--max-partitions", type=int, default=2000)

    p_memo = sub.add_parser("memo", help="出一页《策略尽调意见书》（给决策者看的版本）")
    p_memo.add_argument("csv")
    p_memo.add_argument("--name", default=None)
    p_memo.add_argument("--client", default="（委托方）")
    p_memo.add_argument("--issuer", default="独立分析")
    p_memo.add_argument("--contact", default="")
    p_memo.add_argument("--data-note", default="")
    p_memo.add_argument("--trials", type=int, default=1)
    p_memo.add_argument("--ppy", type=int, default=252)
    p_memo.add_argument("--matrix", default=None, help="可选：参数矩阵 CSV，用来算 PBO")
    p_memo.add_argument("--splits", type=int, default=10)
    p_memo.add_argument("-o", "--out", default=None)

    b = sub.add_parser("batch", help="批量体检一个目录")
    b.add_argument("dir")
    b.add_argument("--trials", type=int, default=1)
    b.add_argument("--ppy", type=int, default=252)
    b.add_argument("-o", "--outdir", default="reports")
    b.add_argument("--splits", type=int, default=10, help="矩阵文件的 CSCV 分块数")

    args = p.parse_args(argv)

    if args.cmd == "memo":
        path = Path(args.csv)
        if not path.exists():
            print(f"找不到文件：{path}", file=sys.stderr)
            return 2
        returns = loaders.load_returns(path)
        res = audit_mod.audit(returns, args.ppy, args.trials)
        pbo_res = None
        if args.matrix:
            mp = Path(args.matrix)
            if not mp.exists():
                print(f"找不到矩阵：{mp}", file=sys.stderr)
                return 2
            pbo_res = pbo.pbo_cscv(loaders.load_matrix(mp), args.splits, args.ppy)
        name = args.name or path.stem
        out = Path(args.out) if args.out else Path(f"reports/memo_{path.stem}.html")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            memo_mod.render(res, pbo_res,
                            memo_mod.Memo(args.client, args.issuer, args.contact, args.data_note),
                            name),
            encoding="utf-8",
        )
        print(f"意见书已生成：{out}   结论 {res.verdict}（{res.score}/100）")
        return 0

    if args.cmd == "pbo":
        path = Path(args.csv)
        if not path.exists():
            print(f"找不到文件：{path}", file=sys.stderr)
            return 2
        mat = loaders.load_matrix(path)
        res = pbo.pbo_cscv(mat, args.splits, args.ppy, args.max_partitions)
        print(f"\n参数矩阵 {mat.shape[1]} 组 × {mat.shape[0]} 个观测  "
              f"CSCV 切 {res.n_splits} 块，枚举 {res.n_partitions} 个组合")
        print(f"PBO = {res.pbo:.0%}   判定：{res.verdict}")
        print(f"样本内最优那组（第 {res.best_is_col + 1} 列，全样本 Sharpe {res.best_is_sharpe:.2f}）")
        print(f"  它在样本外的中位相对排名 {res.oos_rank_median:.2f}（0.5 = 和随机挑一样）")
        print(f"  该组样本外平均 Sharpe {res.worst_oos_sharpe:.2f}")
        print(f"参数邻域：左右各挪一格后平均 Sharpe {res.neighbor_mean_sharpe:.2f}，"
              f"衰减 {res.neighbor_decay:.0%}")
        print("  参考线：衰减 > 34% 视为「针尖参数」，与 PBO 一起决定要不要枪毙。")
        return 0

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
    rows, mat_rows = [], []
    for csv in sorted(d.glob("*.csv")):
        # 参数矩阵（首列日期 + 多列净值）不能当单条曲线体检：那会把「20 组参数」压成一条
        # 噪声曲线，得出「Sharpe 0.06、28 分」这种看似严谨实则无意义的结论。走 PBO。
        try:
            if _data_columns(csv) > 1:
                pr = pbo.pbo_cscv(loaders.load_matrix(csv), args.splits, args.ppy)
                mat_rows.append((csv.stem, pr.n_trials, pr.n_obs, pr.pbo,
                                 pr.neighbor_decay, pr.verdict))
                continue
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

    if mat_rows:
        print(f"\n{'参数矩阵':<28}{'组数':>4}{'观测':>7}{'PBO':>7}{'邻域衰减':>9}  判定")
        for n, k, obs, pb, dec, vd in mat_rows:
            print(f"{n:<28}{k:>4}{obs:>7}{pb:>7.0%}{dec:>9.0%}  {vd}")
        print("（矩阵按 CSCV 评估，出的是 PBO 不是评分；单条曲线才出评分）")

    print(f"\n报告目录：{outdir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
