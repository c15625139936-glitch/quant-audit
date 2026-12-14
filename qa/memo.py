"""出具「意见书」：一页 A4，客户能直接转给老板或 LP。

和 report.py 的区别：
- report.py 是体检单（给研究者自己看，信息全）
- memo.py 是结论书（给决策者看，只有判决 + 三条必改 + 五个数字）

一份报告能不能收钱，往往就差这一页：买家不为「图表好看」付钱，为「有人替我把话说清楚」付钱。
"""
from __future__ import annotations

import html
from dataclasses import dataclass
from datetime import date

from qa.audit import AuditResult
from qa.pbo import PBOResult


@dataclass
class Memo:
    client: str = "（委托方）"
    issuer: str = "独立分析"
    contact: str = ""
    data_note: str = ""


def _fmt_verdict(res: AuditResult) -> tuple[str, str, str]:
    """返回 (结论, 一句话判决, 底色)。"""
    if res.verdict == "不通过":
        crit = [f for f in res.findings if f.severity == "critical"]
        head = crit[0].title if crit else "存在关键缺陷"
        return ("不通过", f"该策略净值尚不足以支持任何加仓、对外披露或募集动作。首要障碍：{head}。",
                "#FDEAEA")
    if res.verdict == "存疑":
        head = res.findings[0].title if res.findings else "存在待解释项"
        return ("存疑", f"该策略具备基本可信度，但在消除「{head}」之前不建议扩大规模。", "#FFF4E0")
    return ("通过", "各项统计检验未触发告警。下一阶段风险不在统计，而在样本外衰减——建议以小资金实盘做 walk-forward 验证。",
            "#E8F5EE")


def _actions(res: AuditResult, pbo_res: PBOResult | None, limit: int = 3) -> list[tuple[str, str]]:
    """把 finding 翻译成「祈使句 + 依据」。客户要的是动作，不是诊断名。"""
    out: list[tuple[str, str]] = []
    for f in res.findings:
        if f.severity == "critical":
            out.append((f.action, f"{f.title}｜{f.detail}"))
    if pbo_res is not None:
        if pbo_res.verdict == "参数针尖":
            out.append((
                f"重做参数邻域：把最优参数左右各挪一格重跑，若 Sharpe 仍掉 "
                f"{pbo_res.neighbor_decay:.0%}，该组参数应整体弃用，而不是「微调」。",
                f"PBO {pbo_res.pbo:.0%}｜邻域衰减 {pbo_res.neighbor_decay:.0%}（> 50% 判针尖）",
            ))
        elif pbo_res.verdict == "过拟合":
            out.append((
                "停止在该样本上继续选参数：先做样本外切分（walk-forward），再谈参数优化。",
                f"PBO {pbo_res.pbo:.0%}（≥ 50% 意味着样本内最优在样本外落到后半区）",
            ))
    for f in res.findings:
        if f.severity != "critical" and len(out) < limit:
            out.append((f.action, f"{f.title}｜{f.detail}"))
    if not out:
        out.append(("以 ≤ 10% 计划仓位做实盘验证 3 个月，逐笔比对回测与实盘的成交差异。",
                    "统计层面无告警，风险转入执行层"))
    return out[:limit]


def render(res: AuditResult, pbo_res: PBOResult | None = None, memo: Memo | None = None,
           name: str = "策略") -> str:
    memo = memo or Memo()
    m = res.m
    verdict, headline, tint = _fmt_verdict(res)
    acts = _actions(res, pbo_res)

    ci = (f"[{res.sharpe_ci[0]:.2f}, {res.sharpe_ci[1]:.2f}]"
          if res.sharpe_ci[0] == res.sharpe_ci[0] else "样本不足，无法估计")
    trl = "无法达到（Sharpe 未跑赢无风险基准）" if res.min_trl_years == float("inf") \
        else f"{res.min_trl_years:.1f} 年（当前样本 {m['years']:.1f} 年）"
    dsr = f"{res.dsr:.0%}" if res.dsr == res.dsr else "—"
    pbo_line = (f"{pbo_res.pbo:.0%}，邻域衰减 {pbo_res.neighbor_decay:.0%}（{pbo_res.verdict}）"
                if pbo_res is not None else "未提供参数矩阵，无法评估")

    rows = [
        ("年化收益 / 波动", f"{m['cagr']:.1%} / {m['vol']:.1%}"),
        ("Sharpe（自相关修正后）", f"{m['sharpe']:.2f}（{res.sharpe_lo:.2f}）"),
        ("Sharpe 95% 置信区间", ci),
        ("最短可接受样本（MinTRL）", trl),
        (f"Deflated Sharpe（按 {res.n_trials} 次试验）", dsr),
        ("PBO / 参数邻域", pbo_line),
        ("最大回撤 / 恢复期", f"{m['max_dd']:.1%} / {m['recovery_days']} 天"),
        ("样本区间", f"{m['equity'].index[0]:%Y-%m-%d} → {m['equity'].index[-1]:%Y-%m-%d}"
                     f"（{m['n_periods']} 个观测）"),
    ]
    table = "".join(
        f'<tr><td style="padding:7px 10px;border-bottom:1px solid #E6E4DE;color:#5B6270;'
        f'font-size:12px;width:46%">{html.escape(k)}</td>'
        f'<td style="padding:7px 10px;border-bottom:1px solid #E6E4DE;font-size:12.5px;'
        f'font-weight:600;text-align:right">{html.escape(v)}</td></tr>'
        for k, v in rows
    )
    acts_html = "".join(
        f'<li style="margin:0 0 10px"><div style="font-size:13px;font-weight:600;line-height:1.55">'
        f'{i}. {html.escape(a)}</div>'
        f'<div style="font-size:11.5px;color:#6B7280;line-height:1.6;margin-top:2px">{html.escape(b)}</div></li>'
        for i, (a, b) in enumerate(acts, start=1)
    )

    tpl = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>策略尽调意见书 · __NAME__</title>
<style>
  @page { size: A4; margin: 15mm; }
  body { margin:0; background:#F4F3EE; color:#12141A;
    font-family:-apple-system,"PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;
    line-height:1.6; -webkit-font-smoothing:antialiased; }
  .page { max-width:720px; margin:0 auto; background:#fff; padding:30px 34px 26px; }
  @media print { body { background:#fff } .page { padding:0; max-width:none } }
</style></head><body><div class="page">

  <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px">
    <div>
      <div style="font-size:11px;letter-spacing:1.2px;color:#8A8F98">STRATEGY DUE DILIGENCE MEMO</div>
      <div style="font-size:20px;font-weight:700;margin-top:5px">策略尽调意见书</div>
      <div style="font-size:12px;color:#5B6270;margin-top:4px">标的：__NAME__　委托方：__CLIENT__</div>
    </div>
    <div style="text-align:right;font-size:11.5px;color:#5B6270;line-height:1.7">
      出具日期 __DATE__<br>出具方 __ISSUER__<br>依据：日频净值 __NP__ 个观测
    </div>
  </div>

  <div style="margin-top:20px;padding:15px 17px;background:__TINT__;border-radius:10px">
    <div style="font-size:12px;color:#5B6270">结论</div>
    <div style="font-size:22px;font-weight:800;margin:2px 0 6px">__VERDICT__　
      <span style="font-size:12px;font-weight:600;color:#5B6270">评分 __SCORE__ / 100</span></div>
    <div style="font-size:13px;line-height:1.7">__HEADLINE__</div>
  </div>

  <div style="margin-top:22px">
    <div style="font-size:13px;font-weight:700;margin-bottom:9px">必改项（按优先级）</div>
    <ol style="margin:0;padding-left:18px">__ACTS__</ol>
  </div>

  <div style="margin-top:22px">
    <div style="font-size:13px;font-weight:700;margin-bottom:9px">关键数字</div>
    <table style="width:100%;border-collapse:collapse;border-top:1px solid #E6E4DE">__TABLE__</table>
  </div>

  <div style="margin-top:20px;padding-top:12px;border-top:1px solid #E6E4DE;
    font-size:10.5px;color:#8A8F98;line-height:1.75">
    方法：MinTRL 与 Deflated Sharpe 依 Bailey &amp; López de Prado (2012, 2014)；自相关修正依 Lo (2002)；
    置信区间为循环块 bootstrap；PBO 为 CSCV（Bailey, Borwein, López de Prado &amp; Zhu, 2014）。
    __DATANOTE__
    本意见书仅基于所提供数据的统计特征作出判断，不核实数据来源真实性，不构成投资建议；历史表现不预示未来结果。
    __CONTACT__
  </div>
</div></body></html>"""

    for k, v in {
        "__NAME__": html.escape(name), "__CLIENT__": html.escape(memo.client),
        "__DATE__": date.today().isoformat(), "__ISSUER__": html.escape(memo.issuer),
        "__NP__": str(m["n_periods"]), "__TINT__": tint, "__VERDICT__": verdict,
        "__SCORE__": str(res.score), "__HEADLINE__": html.escape(headline),
        "__ACTS__": acts_html, "__TABLE__": table,
        "__DATANOTE__": html.escape(memo.data_note) + (" " if memo.data_note else ""),
        "__CONTACT__": html.escape(memo.contact),
    }.items():
        tpl = tpl.replace(k, v)
    return tpl
