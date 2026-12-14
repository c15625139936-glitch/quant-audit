"""生成自包含的 HTML 体检报告：不依赖外网、不加载任何脚本，双击就能开。"""
from __future__ import annotations

import html
from datetime import datetime

import numpy as np
import pandas as pd

from qa.audit import AuditResult

VERDICT_STYLE = {
    "通过": ("#0F7B4F", "#E8F5EE"),
    "存疑": ("#8A5A00", "#FFF4E0"),
    "不通过": ("#B3261E", "#FDEAEA"),
}
SEV = {"critical": "#B3261E", "warning": "#D99100", "info": "#8A8F98"}


def _sparkline(values: np.ndarray, w: int = 720, h: int = 200, pad: int = 8,
               fill: bool = True, color: str = "#1F6FEB") -> str:
    if len(values) < 2:
        return ""
    v = np.asarray(values, dtype=float)
    lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    span = hi - lo or 1.0
    xs = np.linspace(pad, w - pad, len(v))
    ys = h - pad - (v - lo) / span * (h - 2 * pad)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    area = ""
    if fill:
        area = (f'<polygon points="{pad},{h - pad} {pts} {w - pad},{h - pad}" '
                f'fill="{color}" fill-opacity="0.10" stroke="none"/>')
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" height="auto" '
            f'preserveAspectRatio="none" style="display:block">'
            f'{area}<polyline points="{pts}" fill="none" stroke="{color}" '
            f'stroke-width="1.6" stroke-linejoin="round"/></svg>')


def _metric_cell(label: str, value: str, hint: str = "", tone: str = "") -> str:
    color = {"good": "#0F7B4F", "bad": "#B3261E", "warn": "#8A5A00"}.get(tone, "#1A1B1C")
    return (
        '<div style="min-width:0;padding:12px 14px;background:#fff;'
        'border:1px solid #E6E4DE;border-radius:12px">'
        f'<div style="font-size:12px;color:#6B7280">{html.escape(label)}</div>'
        f'<div style="font-size:20px;font-weight:600;color:{color};margin-top:3px;'
        'font-variant-numeric:tabular-nums">'
        f'{html.escape(value)}</div>'
        + (f'<div style="font-size:11px;color:#8A8F98;margin-top:2px">{html.escape(hint)}</div>'
           if hint else "")
        + "</div>"
    )


def _monthly_table(monthly: pd.Series) -> str:
    if monthly.empty:
        return ""
    df = pd.DataFrame({"y": monthly.index.year, "m": monthly.index.month, "v": monthly.values})
    years = sorted(df["y"].unique())
    head = "".join(f'<th style="padding:4px 6px;font-weight:500;color:#6B7280">{m}月</th>'
                   for m in range(1, 13))
    rows = []
    for y in years:
        cells = []
        for m in range(1, 13):
            sub = df[(df.y == y) & (df.m == m)]
            if sub.empty:
                cells.append('<td style="padding:4px 6px;color:#C9CDD4">·</td>')
                continue
            v = float(sub.v.iloc[0])
            bg = "#E8F5EE" if v >= 0 else "#FDEAEA"
            fg = "#0F7B4F" if v >= 0 else "#B3261E"
            cells.append(
                f'<td style="padding:4px 6px;background:{bg};color:{fg};'
                f'font-variant-numeric:tabular-nums">{v * 100:+.1f}</td>'
            )
        rows.append(f'<tr><td style="padding:4px 6px;color:#6B7280">{y}</td>'
                    + "".join(cells) + "</tr>")
    return (
        '<div style="overflow-x:auto"><table style="border-collapse:collapse;width:100%;'
        'font-size:12px;text-align:right">'
        f'<thead><tr><th style="padding:4px 6px"></th>{head}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )


def render(res: AuditResult, name: str = "策略", source: str = "",
           is_synthetic: bool = False) -> str:
    m = res.m
    fg, bg = VERDICT_STYLE.get(res.verdict, ("#1A1B1C", "#F4F3EE"))
    eq = m["equity"].to_numpy()
    dd = m["drawdown"].to_numpy() * 100

    findings_html = "".join(
        f'<div style="padding:12px 14px;border-left:3px solid {SEV[f.severity]};'
        'background:#fff;border-radius:0 10px 10px 0;margin-bottom:10px;'
        'border-top:1px solid #E6E4DE;border-right:1px solid #E6E4DE;border-bottom:1px solid #E6E4DE">'
        f'<div style="font-size:13.5px;font-weight:600">{html.escape(f.title)}</div>'
        f'<div style="font-size:12.5px;color:#4B5058;line-height:1.65;margin-top:4px">{html.escape(f.detail)}</div>'
        f'<div style="font-size:12px;color:#1F6FEB;line-height:1.6;margin-top:5px">→ {html.escape(f.action)}</div>'
        "</div>"
        for f in res.findings
    )

    metrics_html = "".join([
        _metric_cell("年化收益 CAGR", f"{m['cagr']:.1%}",
                     tone="good" if m["cagr"] > 0 else "bad"),
        _metric_cell("年化波动", f"{m['vol']:.1%}"),
        _metric_cell("Sharpe", f"{m['sharpe']:.2f}", f"自相关修正后 {res.sharpe_lo:.2f}"),
        _metric_cell("Sortino", f"{m['sortino']:.2f}" if m["sortino"] == m["sortino"] else "—"),
        _metric_cell("最大回撤", f"{m['max_dd']:.1%}", tone="bad"),
        _metric_cell("Calmar", f"{m['calmar']:.2f}" if m["calmar"] == m["calmar"] else "—"),
        _metric_cell("回撤恢复",
                     f"{m['recovery_days']} 天"
                     + ("" if m.get("max_dd_recovered", True) else "（未恢复）")),
        _metric_cell("胜率", f"{m['positive_rate']:.0%}"),
        _metric_cell("偏度 / 峰度", f"{m['skew']:.2f} / {m['kurtosis']:.1f}"),
        _metric_cell("样本长度", f"{m['years']:.1f} 年", f"{m['n_periods']} 个观测"),
    ])

    stat_html = "".join([
        _metric_cell("统计显著所需样本", "无法达到" if res.min_trl_years == float("inf")
                     else f"{res.min_trl_years:.1f} 年",
                     f"当前 {m['years']:.1f} 年",
                     "good" if res.min_trl_years <= m["years"] else "bad"),
        _metric_cell("Sharpe 95% 区间",
                     f"[{res.sharpe_ci[0]:.2f}, {res.sharpe_ci[1]:.2f}]"
                     if res.sharpe_ci[0] == res.sharpe_ci[0] else "—",
                     "块 bootstrap，2000 次", "good" if res.sharpe_ci[0] > 0 else "bad"),
        _metric_cell("Deflated Sharpe", f"{res.dsr:.0%}" if res.dsr == res.dsr else "—",
                     f"按 {res.n_trials} 次尝试", "good" if res.dsr >= 0.95 else "bad"),
        _metric_cell("运气上限 SR0", f"{res.sr0_annual:.2f}",
                     "纯靠运气的期望最高 Sharpe"),
    ])

    synthetic_banner = (
        '<div style="padding:10px 14px;background:#FFF4E0;border:1px solid #F0D9A8;'
        'border-radius:10px;font-size:12px;color:#8A5A00;margin-bottom:14px">'
        '⚠️ 本报告使用模拟生成的样本数据，仅用于演示工具能力，不代表任何真实策略业绩。</div>'
        if is_synthetic else ""
    )

    start = m["equity"].index[0].strftime("%Y-%m-%d")
    end = m["equity"].index[-1].strftime("%Y-%m-%d")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    tpl = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__NAME__ · 策略体检报告</title></head>
<body style="margin:0;background:#F4F3EE;color:#1A1B1C;
font-family:-apple-system,'PingFang SC','Segoe UI',Roboto,sans-serif">
<div style="max-width:860px;margin:0 auto;padding:28px 18px 48px">

  <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap">
    <div style="min-width:0">
      <div style="font-size:12px;letter-spacing:.6px;color:#6B7280">STRATEGY AUDIT</div>
      <h1 style="font-size:24px;margin:6px 0 4px">__NAME__</h1>
      <div style="font-size:12.5px;color:#6B7280">__START__ → __END__ ｜ __NP__ 个观测 ｜ __SRC__</div>
    </div>
    <div style="padding:12px 18px;background:__BG__;border-radius:14px;text-align:center;min-width:120px">
      <div style="font-size:11px;color:#6B7280">结论</div>
      <div style="font-size:20px;font-weight:700;color:__FG__;margin-top:2px">__VERDICT__</div>
      <div style="font-size:11px;color:#6B7280;margin-top:2px">评分 __SCORE__ / 100</div>
    </div>
  </div>

  <div style="margin-top:18px">__BANNER__</div>

  <h2 style="font-size:15px;margin:22px 0 10px;font-weight:600">先说结论</h2>
  <div style="font-size:13.5px;line-height:1.75;color:#3A3F46">__LEAD__</div>

  <h2 style="font-size:15px;margin:24px 0 10px;font-weight:600">诊断项</h2>
  <div>__FINDINGS__</div>

  <h2 style="font-size:15px;margin:24px 0 10px;font-weight:600">净值与回撤</h2>
  <div style="background:#fff;border:1px solid #E6E4DE;border-radius:14px;padding:14px">
    <div style="font-size:11.5px;color:#6B7280;margin-bottom:6px">净值曲线（起点 = 1.00）</div>
    __EQ__
    <div style="font-size:11.5px;color:#6B7280;margin:12px 0 6px">回撤（%）</div>
    __DD__
  </div>

  <h2 style="font-size:15px;margin:24px 0 10px;font-weight:600">绩效指标</h2>
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(148px,1fr));gap:10px">__METRICS__</div>

  <h2 style="font-size:15px;margin:24px 0 10px;font-weight:600">统计可信度</h2>
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(148px,1fr));gap:10px">__STATS__</div>

  <h2 style="font-size:15px;margin:24px 0 10px;font-weight:600">月度收益（%）</h2>
  <div style="background:#fff;border:1px solid #E6E4DE;border-radius:14px;padding:12px">
    __MONTHLY__
  </div>

  <div style="margin-top:26px;padding-top:14px;border-top:1px solid #E0DED8;
  font-size:11.5px;color:#8A8F98;line-height:1.7">
    方法：MinTRL 与 Deflated Sharpe 依据 Bailey &amp; López de Prado；
    自相关修正依据 Lo (2002)；置信区间为循环块 bootstrap（块长 20，2000 次重采样）。<br>
    本报告是统计诊断，不构成投资建议。历史表现不预示未来结果。<br>
    生成时间 __NOW__
  </div>
</div></body></html>"""

    criticals = [f for f in res.findings if f.severity == "critical"]
    if criticals:
        lead = (f"这份净值<b>还不能作为策略有效的证据</b>。最关键的一条：{html.escape(criticals[0].title)}。"
                f"在补足证据之前，任何加仓、对外披露业绩或卖给别人使用的动作都应该暂停。")
    elif res.findings:
        lead = (f"策略<b>具备基本可信度，但有几处需要处理</b>。"
                f"最需要注意的是：{html.escape(res.findings[0].title)}。处理完再谈规模与杠杆。")
    else:
        lead = ("各项统计检验均未触发告警。<b>下一个风险不是统计，而是样本外衰减</b>："
                "请用 walk-forward 与真实小资金实盘做进一步验证。")

    out = tpl
    for key, val in {
        "__NAME__": html.escape(name), "__START__": start, "__END__": end,
        "__NP__": str(m["n_periods"]), "__SRC__": html.escape(source),
        "__BG__": bg, "__FG__": fg, "__VERDICT__": res.verdict, "__SCORE__": str(res.score),
        "__BANNER__": synthetic_banner, "__LEAD__": lead, "__FINDINGS__": findings_html,
        "__EQ__": _sparkline(eq, color="#1F6FEB"),
        "__DD__": _sparkline(dd, h=120, color="#B3261E"),
        "__METRICS__": metrics_html, "__STATS__": stat_html,
        "__MONTHLY__": _monthly_table(m["monthly"]), "__NOW__": now,
    }.items():
        out = out.replace(key, val)
    return out
