#!/usr/bin/env sh
# 一条命令跑完整套：自检 → 单条体检 → 批量 → 参数矩阵 PBO → 意见书
# 用法：sh scripts/run_all.sh
# macOS 自带 bash 3.2 也能跑（只用 POSIX sh 语法）
set -eu
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3}"
line() { printf '\n\033[1m%s\033[0m\n' "──────── $1 ────────"; }

line "0/5 自检：23 个测试"
$PY -m unittest discover -s tests 2>&1 | tail -3

line "1/5 单条净值体检（三条模拟曲线）"
$PY -m qa.cli audit samples/synthetic_good.csv    --name "模拟·稳健" -o reports/synthetic_good.html
$PY -m qa.cli audit samples/synthetic_overfit.csv --name "模拟·过拟合" -o reports/synthetic_overfit.html
$PY -m qa.cli audit samples/synthetic_overfit.csv --trials 2000 --name "模拟·过拟合(2000次试验)" -o reports/overfit_2000trials.html
$PY -m qa.cli audit samples/synthetic_short.csv   --name "模拟·样本过短" -o reports/synthetic_short.html

line "2/5 批量：一个目录一次过"
$PY -m qa.cli batch samples/

line "3/5 参数矩阵 PBO（三种病）"
$PY -m qa.cli pbo samples/trials_overfit.csv
$PY -m qa.cli pbo samples/trials_tuned.csv
$PY -m qa.cli pbo samples/trials_robust.csv

line "4/5 分块敏感性：换 S 判定会不会翻"
for s in 10 14 20; do
  printf 'S=%-3s overfit ' "$s"; $PY -m qa.cli pbo samples/trials_overfit.csv --splits "$s" | grep -o 'PBO = [0-9]*%.*' | head -1
  printf 'S=%-3s tuned   ' "$s"; $PY -m qa.cli pbo samples/trials_tuned.csv   --splits "$s" | grep -o 'PBO = [0-9]*%.*' | head -1
  printf 'S=%-3s robust  ' "$s"; $PY -m qa.cli pbo samples/trials_robust.csv  --splits "$s" | grep -o 'PBO = [0-9]*%.*' | head -1
done

line "5/5 意见书：一页 A4（给决策者）"
$PY -m qa.cli memo samples/synthetic_good.csv --client "示例委托方" --issuer "回测体检" \
    --name "模拟·稳健" -o reports/memo_good.html
$PY -m qa.cli memo samples/synthetic_overfit.csv --trials 2000 --matrix samples/trials_tuned.csv \
    --client "示例委托方" --issuer "回测体检" --name "模拟·过拟合" -o reports/memo_overfit.html

line "完成。验收清单"
ls -1 reports/*.html | sed 's/^/  /'
printf '\n  浏览器打开任意 html 即可，无需联网、无需安装依赖。\n'
