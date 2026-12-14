"""体检主流程：把指标和统计检验拼成一份能下判断的结论。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from qa import metrics, stats

SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}


@dataclass
class Finding:
    code: str
    title: str
    severity: str          # critical / warning / info
    detail: str
    action: str


@dataclass
class AuditResult:
    m: dict
    periods_per_year: int
    n_trials: int
    min_trl_years: float
    dsr: float
    sr0_annual: float
    sharpe_ci: tuple[float, float]
    sharpe_lo: float
    findings: list[Finding] = field(default_factory=list)
    score: int = 100

    @property
    def verdict(self) -> str:
        if any(f.severity == "critical" for f in self.findings):
            return "不通过"
        if any(f.severity == "warning" for f in self.findings):
            return "存疑"
        return "通过"


def audit(returns: pd.Series, periods_per_year: int = 252, n_trials: int = 1,
          confidence: float = 0.95) -> AuditResult:
    r = returns.dropna()
    m = metrics.summarize(r, periods_per_year)
    arr = r.to_numpy(dtype=float)

    min_trl = stats.min_track_record_length(arr, 0.0, periods_per_year, confidence)
    dsr, sr0 = stats.deflated_sharpe(arr, n_trials, periods_per_year)
    ci_lo, ci_hi = stats.bootstrap_sharpe_ci(arr, periods_per_year)
    sr_lo = stats.lo_adjusted_sharpe(arr, periods_per_year) * np.sqrt(periods_per_year)

    res = AuditResult(
        m=m, periods_per_year=periods_per_year, n_trials=n_trials,
        min_trl_years=min_trl, dsr=dsr, sr0_annual=sr0 * np.sqrt(periods_per_year),
        sharpe_ci=(ci_lo, ci_hi), sharpe_lo=float(sr_lo),
    )

    # 1. 样本长度够不够
    if min_trl == float("inf"):
        res.findings.append(Finding(
            "not_significant", "Sharpe 未跑赢无风险基准", "critical",
            f"样本内年化 Sharpe {m['sharpe']:.2f}，扣除无风险收益后不足以支撑任何结论。",
            "先确认策略是否真有超额收益，再谈参数优化。",
        ))
    elif min_trl > m["years"]:
        res.findings.append(Finding(
            "short_sample", "样本长度不足以证明这个 Sharpe", "critical",
            f"当前样本 {m['years']:.1f} 年，但在 95% 置信度下需要 {min_trl:.1f} 年"
            f"才能确认 Sharpe > 0。差额 {min_trl - m['years']:.1f} 年。",
            "不要据此加仓或对外披露业绩；延长样本，或用更高频、跨市场的样本补足。",
        ))

    # 2. 置信区间下界
    if math.isnan(ci_lo):
        res.findings.append(Finding(
            "ci_unavailable", "样本太短，无法估计置信区间", "warning",
            "bootstrap 需要至少 40 个观测。", "补足样本。",
        ))
    elif ci_lo <= 0:
        res.findings.append(Finding(
            "ci_crosses_zero", "Sharpe 的 95% 区间跨过 0", "critical",
            f"Sharpe 点估计 {m['sharpe']:.2f}，95% 区间 [{ci_lo:.2f}, {ci_hi:.2f}]。"
            "区间包含 0 意味着「没本事」和「有本事」都能解释这份净值。",
            "把它当作未验证假设，而不是已验证策略。",
        ))

    elif ci_lo < 0.05:
        # 下限 0.0007 这种「勉强大于 0」的区间，打印出来是 0.00，跟跨 0 在决策上没有区别。
        # 门槛取 0.05：年化意义上这是个可以当 0 看的优势，低于它就不该谈「已验证」。
        # 真实例子：中证500 全样本 SR 0.45、区间 [0.0007, 0.92]，若只按 <=0 判定会给出 100 分「通过」，
        # 而这份净值的优势在统计上只勉强站住——这种假阳性同行一眼就看穿。
        res.findings.append(Finding(
            "ci_near_zero", "优势贴着噪声线", "warning",
            f"Sharpe 点估计 {m['sharpe']:.2f}，95% 区间 [{ci_lo:.3f}, {ci_hi:.2f}]，"
            "下限几乎等于 0。也就是说「有一定本事」和「纯运气」在 95% 置信度下还没分干净。",
            "按未验证处理：可以继续研究，但不足以支撑加仓、对外披露或募集。",
        ))

    # 3. 多重测试折损（只在真的试过 >1 个组合时才谈，否则与 MinTRL/CI 重复）
    if n_trials >= 2 and not math.isnan(dsr) and dsr < 0.95:
        sev = "critical" if dsr < 0.5 else "warning"
        res.findings.append(Finding(
            "multiple_testing", "试过太多组合后，这个 Sharpe 不再显著", sev,
            f"按 {n_trials} 次尝试计算，纯运气的期望最高 Sharpe 约 {sr0 * np.sqrt(periods_per_year):.2f}，"
            f"Deflated Sharpe 只有 {dsr:.0%}（需 ≥95%）。",
            "记录真实试验次数并重算；或做样本外验证（walk-forward）后再判断。",
        ))

    # 4. 自相关导致的 Sharpe 虚高
    if m["sharpe"] and not math.isnan(sr_lo) and m["sharpe"] > 0:
        shrink = 1 - sr_lo / m["sharpe"]
        if shrink > 0.3:
            res.findings.append(Finding(
                "autocorr_inflation", "净值自相关，Sharpe 被明显高估", "warning",
                f"一阶自相关修正后 Sharpe 从 {m['sharpe']:.2f} 降到 {sr_lo:.2f}（缩水 {shrink:.0%}）。"
                "常见原因：低频估值、平滑报价、或用了移动平均类信号。",
                "改用日频真实成交价重算；报告中同时披露修正后 Sharpe。",
            ))

    # 5. 回撤恢复
    if m["recovery_days"] > 0 and m["years"] > 0:
        rec_ratio = m["recovery_days"] / (m["years"] * 365)
        if rec_ratio > 0.5:
            res.findings.append(Finding(
                "slow_recovery", "回撤恢复期占样本一半以上", "warning",
                (f"最深回撤 {m['max_dd']:.1%}，恢复用了 {m['recovery_days']} 天，"
                 f"相当于样本长度的 {rec_ratio:.0%}。"
                 if m.get("max_dd_recovered", True) else
                 f"最深回撤 {m['max_dd']:.1%} 至今未恢复，已过去 {m['recovery_days']} 天，"
                 f"相当于样本长度的 {rec_ratio:.0%}——这是下限，不是终点。"
                 f"要回本需要涨 {1 / (1 + m['max_dd']):.2f} 倍。"),
                "评估资金占用成本与投资人赎回风险，别只看 CAGR。",
            ))

    # 6. 极端尾部
    if m["kurtosis"] == m["kurtosis"] and m["kurtosis"] > 8:
        res.findings.append(Finding(
            "fat_tail", "收益分布尾部很厚", "warning",
            f"峰度 {m['kurtosis']:.1f}，最差单期 {m['worst_period']:.2%}。",
            "补做情景压力测试；用 CVaR 而非标准差描述下行风险。",
        ))

    # 7. 过于漂亮
    if m["sharpe"] > 2.5 and m["positive_rate"] > 0.62:
        res.findings.append(Finding(
            "too_good", "指标漂亮得反常", "warning",
            f"Sharpe {m['sharpe']:.2f}、正收益占比 {m['positive_rate']:.0%}，"
            "这个组合在真实日频数据上极罕见。",
            "优先排查前视偏差、幸存者偏差、复权错误、成交价用了当日收盘。",
        ))

    res.findings.sort(key=lambda f: SEVERITY_ORDER[f.severity])
    penalty = sum({"critical": 30, "warning": 12, "info": 3}[f.severity] for f in res.findings)
    res.score = int(max(0, min(100, 100 - penalty)))
    return res
