#!/usr/bin/env sh
# 真实数据那一步：三条真实指数，离线跑（CSV 已在仓库里，不需要联网）
# 用法：sh scripts/run_real.sh
# 要重新拉数据：/path/to/venv/bin/python scripts/fetch_index.py --symbol 399006
set -eu
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
line() { printf '\n\033[1m%s\033[0m\n' "──────── $1 ────────"; }

line "真实指数：沪深300 / 中证500 / 创业板指"
$PY -m qa.cli audit samples/real_000300.csv --name "沪深300" -o reports/real_000300.html
$PY -m qa.cli audit samples/real_000905.csv --name "中证500" -o reports/real_000905.html
$PY -m qa.cli audit samples/real_399006.csv --name "创业板指" -o reports/real_399006.html

line "对外口径：一条真实指数的意见书"
$PY -m qa.cli memo samples/real_000300.csv --name "沪深300（价格指数，不含分红）" \
    --client "示例委托方" --issuer "回测体检" -o reports/memo_real_000300.html

line "对照"
$PY -m qa.cli batch samples/ | sed -n '/策略/,/^$/p'
