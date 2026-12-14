# 回测体检（quant-audit）

一个能真跑起来、能收钱的最小产品：**输入一条净值曲线，输出一份「这个策略在统计上站不站得住」的报告**。

它同时是你练完那五件事（客户发现 → 定位 → 分发 → 定价留存 → 看四个数）的载体。
代码不用你写，你要做的是**跑起来、用它去访谈、把落地页发出去、收第一笔钱**。

---

## 0. 五分钟跑起来

**环境**：Python ≥ 3.10，只需要 numpy + pandas（已在 pandas 2.2 与 3.1、numpy 2.5 上验证）。

```bash
git clone https://github.com/c15625139936-glitch/quant-audit.git
cd quant-audit

python3 -m venv .venv            # 强烈建议：Homebrew 的 python 不允许直接 pip install
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python3 scripts/make_samples.py      # 生成 3 份模拟样本
python3 -m qa.cli batch samples      # 批量体检，报告输出到 reports/
open reports/synthetic_overfit.html  # Windows 用 start，Linux 用 xdg-open
```

| 症状 | 原因 | 解法 |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'numpy'` | 没装依赖，或没激活 venv | 上面三步走一遍 |
| `error: externally-managed-environment` | Homebrew Python 禁止全局装包 | 用 venv（上面已含）；别加 `--break-system-packages` |
| 装 pandas 时开始编译并报错 | 当前解释器太新/太旧，没有预编译 wheel | `pip install "pandas<4"` 或换用 `uv venv --python 3.13` |
| `列 'date' 不像日期，请用 --date-col 指定` | 日期列名不在识别表里，或真的是 id 列 | `--date-col 交易日 --value-col 累计净值` |


你会看到三行结论，这就是产品的全部价值主张：

| 样本 | 结论 | 为什么 |
| --- | --- | --- |
| `synthetic_good` | 通过 100 分 | 8 年、Sharpe 0.83、样本够（MinTRL 3.9 年 < 8 年）、区间下界 > 0 |
| `synthetic_overfit` | 存疑 88 分 | Sharpe 2.29，但净值自相关 0.45 → 修正后只有 1.43，虚高 37% |
| `synthetic_short` | 不通过 40 分 | Sharpe 0.95 看着不错，但证明它需要 3.0 年，你只有 0.7 年 |

单条曲线 + 手动指定试验次数：

```bash
python3 -m qa.cli audit samples/synthetic_overfit.csv --trials 2000 --name "我的策略"
```

同一份净值，只把 `--trials` 从 1 改成 2000，结论从「存疑」翻成「不通过」（58 分）：
因为试了 2000 个参数组合后，纯靠运气也能挑出 Sharpe 2.8，「2.29」不再算本事。
**这就是你卖给客户的第一个洞察。**

> ⚠️ 三份样本都是**程序合成的模拟数据**，不是真实行情。报告页顶部有醒目提示。换成你自己的真实净值时，把 CSV 里的列换成 `date,equity` 或 `日期,净值` 即可。

支持的输入格式：`.csv`，两列（日期 + 净值/收益率）。中英文列名都能认，行序乱了会自己排，重复日期取最后一条。
识别不了就显式指定：`--date-col 交易日 --value-col 累计净值`。

---

## 1. 为什么是这个产品（定位，别背下来，要能 5 秒说出口）

**给谁**：要拿净值曲线去募资、上实盘、卖给客户的人——量化爱好者、小型私募、家办、策略买方。
**替代什么**：替代「再跑一次回测」和「找人帮你看看」。他们已经有回测了，缺的是有人告诉他**这结果是不是假的**。
**为什么是你**：判断策略真假需要领域知识（大概率过拟合、平滑估值、幸存者偏差），这正是你的存量能力。

一句话版：**别人卖「帮你想策略」，你卖「帮你判断策略是不是真的」。后者更稀缺，也更容易收费——因为决策风险是具体的钱。**

---

## 2. 14 天操作手册

每天只做一件事，做完打勾。**验收标准不通过就不要进下一天**——这是砍掉项目的机制，不是自律。

### 第 1 天 · 跑通并读懂三种死法
- 做：跑上面三条命令，把三份 HTML 报告从头读到尾，特别是「诊断项」里每一句话。
- 验收：能不看文档，用自己的话向一个外行解释「为什么 Sharpe 2.29 反而比 0.83 更不可信」。
- 交付物：无（这是你自己的理解）。

### 第 2 天 · 让工具吃下真实数据

先找到你的曲线，三条路选一条（`你的曲线.csv` 是占位符，必须换成真实路径）：

```bash
# ① 你以前导出过 CSV：先找出来
ls -lt ~/Downloads/*.csv ~/Desktop/*.csv 2>/dev/null | head; mdfind -onlyin ~ "kMDItemFSName == '*.csv'" | head

# ② 有回测代码但没导出净值：加这两行，把收益序列变成净值 CSV
#    df 里只要有 date 列和 return（或 equity）列即可
python3 -c "import pandas as pd; df=pd.read_csv('backtest.csv'); df['equity']=(1+df['return']).cumprod(); df[['date','equity']].to_csv('my_curve.csv',index=False)"

# ③ 什么都没有：拉一条真实指数当练手（akshare，国内可通；价格指数不含分红，Sharpe 会略偏低）
pip install akshare
python3 scripts/fetch_index.py --symbol 000300 --start 20150101     # 沪深300；399006 创业板，000905 中证500
python3 -m qa.cli audit samples/real_000300.csv --name "沪深300"
```

> 仓库里已经带了一份真实数据 `samples/real_000300.csv`（沪深300 收盘价，2005-01-04 → 2026-12-11，新浪源），可以直接跑，不用等接口。
> `scripts/fetch_index.py` 默认走新浪（`index_zh_daily_sina`，稳定），失败才退东方财富（`index_zh_hist_em`，常报 `Push2RateLimitError` 即 IP 限流，等 5 分钟再试、别连打）。akshare 1.20.44 起旧函数名全部失效，脚本只调新名并自动补 `sh/sz` 前缀。

然后体检：

```bash
python3 -m qa.cli audit my_curve.csv --trials 50 --name "旧策略"
```

- 验收：报告能生成，且你能指出它给的哪一条诊断你不同意、为什么（不同意是好事，说明你在用判断而不是信工具）。
- 交付物：`reports/` 里多一份真实数据的报告。
- **不要为了跑通而伪造一条好看的曲线**——这一天唯一的产出是「你敢把自己的东西交给自己审」。

### 第 3–4 天 · 客户发现（3 场访谈）
- 做：按 `ops/interview-script.md` 约人，**先做 3 场**，每场 20 分钟。只问过去，不介绍产品。
- 三条现成的消息在 `ops/outreach/`：`01-转介绍` → `02-社群熟人` → `03-冷私信`，每份都带「对方四种回答怎么接」。发之前先读 `ops/outreach/README.md` 的顺序和一条硬规矩。
- 验收：3 份填完的记录，每份至少 3 句对方原话。
- 交付物：`ops/interview-script.md` 里的记录模板 ×3。

### 第 5 天 · 访谈改定位
- 做：把 3 场访谈的原话抄进落地页首屏，替换掉我写的文案里任何一个他们不会用的词。
- 验收：**5 秒测试**——把 `landing/index.html` 首屏截图发给 3 个不懂量化的人，问「这是给谁用的、解决什么」，3 人里至少 2 人说对。
- 交付物：改过的 `landing/index.html` 首屏。

### 第 6 天 · 补完 10 场访谈
- 做：再做 7 场。
- 验收：写出一页纸结论（脚本最后一节有模板），5 个问题全部有答案，每个判断能指到具体哪一场。
- 交付物：`ops/findings.md`（自己新建，一页纸）。

### 第 7 天 · 定位对照（读《Obviously Awesome》只读第 2、4、6 章）
- 做：用 5 个成分写死你的定位：竞品是谁、你的独有属性、这个属性带来的价值、谁最在意这个价值、现在市场上属于哪一类。
- 验收：一句话定位能塞进落地页副标题，字数 < 40。
- 交付物：`landing/index.html` 的 `<h1>` 与 `.lead`。

### 第 8 天 · 定价 A/B 上线
- 做：`landing/index.html` 里已经有两套定价（`?price=a` / `?price=b`）。选一个默认，另一个做对照。
- 验算你的目标：想月入 ¥10,000，¥499/月 需要 20 个订阅者；¥199/次 需要 50 单/月。**哪个更可能拿到？按你访谈里的人决定。**
- 验收：落地页能打开，两版都能切换，`mailto:` 换成你自己的邮箱或表单。
- 交付物：可访问的落地页链接（把 `landing/index.html` 发出去，或按需发布成网页）。

### 第 9 天 · 收到第一个「非熟人」的反馈
- 做：把落地页发到 3 个量化社群/论坛（按群规，别硬广，用「我做了个体检工具，免费给你跑一份」的姿态）。
- 验收：至少 3 个陌生人打开、至少 1 个人真的发了 CSV 给你。
- 交付物：`ops/metrics.csv` 第一行填上真实数字。

### 第 10–11 天 · 分发：程序化 SEO 长尾页

**这一步的初版已经替你写好了**：`python3 scripts/make_content.py` 会读真实报告里的数字，生成 `content/` 下 10 页长尾内容（`index.md` 是索引）。你只需要改标题里不符合你客户说话习惯的词，再发出去。

- 做：用同一条命令批量生成「可索引内容页」的最小版——每页回答一个具体搜索问题：
  - 「夏普比率 2 算高吗」「回测 3 年够不够」「最大回撤 30% 正常吗」「怎么判断策略过拟合」
  - 每页结构固定：**一句结论开头 → 3 段解释 → 一个用本工具跑出来的真实数字 → 一个 CTA**。
  - 这种「结论先行 + 可摘录」的写法就是「容易被 AI 引用」的写法：小标题是问句、首段给答案、数字带口径。
- 验收：写出 10 页，每页 < 600 字，且每页都引用一份真实跑出来的报告数字。
- 交付物：`content/*.md`（10 个文件，已生成），后续接 Next.js/静态站都行。
- 每页必须满足：H1 是问句、首段 60 字内给出可整段摘走的答案、至少引用一个真实跑出来的数字。这三条就是「容易被 AI 引用」的全部要求。

### 第 12 天 · 让一个人替你说话
- 做：把第 9 天那个真发 CSV 给你的人，免费给他一份完整体检 + 一页改进建议，请他允许你匿名引用他的结论。
- 验收：拿到 1 句可公开的引用，写进落地页。
- 交付物：落地页新增一个「真实反馈」区块。

### 第 13 天 · 仪表盘只留四个数
- 做：打开 `ops/metrics.csv`，每周只填四列：`visits / signups / paid / mrr`。
- 验收：能把四个数画成一条线（Excel 或 `python3 -c` 都行），并说出本周唯一要改的那一个数。
- 交付物：一张四行趋势图。

### 第 14 天 · 砍还是留（最重要的一天）
按这三条判断，**必须给结论**：

| 观察 | 结论 | 动作 |
| --- | --- | --- |
| 有陌生人访问、但 0 人留邮箱（转化 < 2%） | 定位错了，不是产品错 | 改首屏文案，再跑 7 天；不要改代码 |
| 有人留邮箱、有人要报告，但 0 人付费 | 价值不够具体（报告好看但没改变决策） | 把报告改成「一句话判决 + 3 条必改」，再试 |
| 有人付费 | 继续，进入第 2 个 6 周循环 | 把交付做成模板，扩到批量 5 条曲线 |

6 周内没有任何一个陌生人付钱 → **按独立开发的概率模型，这是常态，换下一个切口，保留这个代码库当资产**。这不是失败，这是把一次下注做完了。

---

## 3. 你练的那五件事，各自落在哪

| 学习项 | 本项目里的载体 | 验收物 |
| --- | --- | --- |
| 客户发现 | `ops/interview-script.md` | 10 份记录 + 一页结论 |
| 定位 | `landing/index.html` 首屏 | 5 秒测试 2/3 通过 |
| 分发（程序化 SEO + 被 AI 引用） | 第 10–11 天产出的 `content/*.md` | 10 页长尾内容 |
| 定价与留存 | `landing/index.html` 的 A/B 两版定价 | 两版跑同一批流量，看付费转化 |
| 运营仪表盘 | `ops/metrics.csv` | 每周只填 4 个数的趋势 |

---

## 4. 报告里每个数字的口径（客户会问，你必须答得出）

- **Sharpe**：日频超额收益均值 / 标准差 × √252。JSON/CSV 里的 `returns` 默认视为已扣无风险利率。
- **MinTRL（最短可接受样本）**：Bailey & López de Prado (2012)，基准 Sharpe = 0、置信度 95%。返回「需要多少年」；Sharpe 未显著大于 0 时返回 `inf`，报告写「无法达到」。
- **Deflated Sharpe**：Bailey & López de Prado (2014)。用「无技能时单期 Sharpe 抽样标准差 ≈ 1/√观测数」估运气上限 SR0，再算你的 Sharpe 超过 SR0 的概率。**≥95% 才算过**；试验次数越多，SR0 越高。
- **Sharpe 95% 区间**：循环块 bootstrap（块长 20，2000 次重采样，seed=42），保留自相关结构。区间下界 ≤ 0 直接判不通过。
- **自相关修正 Sharpe**：Lo (2002) 一阶自相关修正，ρ 截断在 ±0.95。缩水 > 30% 触发告警（常见于低频估值、平滑报价、均线类信号）。
- **评分**：满分 100，critical −30，warning −12。有 critical → 不通过；只有 warning → 存疑。

---

## 5. 已知局限（写进销售话术里，坦诚比完美更能卖）

- 只吃 CSV，不连数据库/API/券商。想支持 `.xlsx` 在 `qa/loaders.py` 里加一个分支即可。
- 只做**统计可信度**，不判断策略的经济逻辑（为什么这个 alpha 存在）。这是刻意的：逻辑没法自动化，也不该假装能。
- 合成样本只能演示「三种死法」，真实数据才有商业价值。
- 不处理多资产组合归因、不做 walk-forward 切分（下一版再做，`--walk-forward` 预留）。

---

## 6. 目录结构

```
quant-audit/
├── qa/
│   ├── stats.py      # MinTRL / Deflated Sharpe / 块 bootstrap / Lo 修正（只依赖 numpy）
│   ├── metrics.py    # CAGR / 波动 / Sharpe / Sortino / 回撤 / 恢复期 / 月度
│   ├── loaders.py    # CSV 读入、列名猜测、净值 vs 收益判断
│   ├── audit.py      # 7 条诊断 + 评分 + 结论
│   ├── report.py     # 自包含 HTML（内联 CSS + 内联 SVG，无外链）
│   └── cli.py        # audit / batch 两个命令
├── scripts/make_samples.py   # 生成 3 份模拟样本
├── samples/                  # 模拟数据（明确标注 synthetic）
├── reports/                  # 跑出来的 HTML 报告
├── tests/test_audit.py       # 15 个测试：公式、脏数据、结论翻转
├── landing/index.html        # 落地页 + 定价 A/B（?price=a / ?price=b）
└── ops/
    ├── interview-script.md   # 10 场访谈脚本 + 记录模板
    └── metrics.csv           # 访问→注册→付费→留存 四行看板
```

跑测试：`python3 -m unittest discover -s tests`（15 个用例，约 0.4 秒）。
