#!/bin/bash
# 批量用 Sella(内坐标)把 iEIP 的 TS 猜测精修成真正的一阶鞍点。
#
# 用法:  ./batch_sella.sh <combo 列表文件> [并发数, 默认 2] [每作业线程数, 默认 4]
#   combo 列表文件: 每行一个体系目录名(相对 TS_BASE), 如 LME_COOH_H
#
# 环境变量:
#   TS_BASE    体系目录的父目录 (默认: 当前目录)
#   MLP_ENV    Python 环境 (默认: <repo>/envs/mlp_eip_pack)
#   UMA_MODEL  UMA 模型路径 (默认: <repo>/MLP/UMA/uma-s-1p1.pt)
#
# 已有 ts_<combo>_sella_int.xyz 的会跳过(可重复运行续跑)。
# 每个 combo 的输出: <TS_BASE>/<combo>/ts_<combo>_sella_int.xyz  +  sella_logs/<combo>.log
set -u

LIST="${1:?用法: ./batch_sella.sh <combo列表文件> [并发数] [线程数]}"
NJOBS="${2:-2}"
NTHREADS="${3:-4}"

HERE=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$HERE/.." && pwd)
SCRIPT_DIR=$HERE
BASE=${TS_BASE:-$(pwd)}
PY=${MLP_ENV:-$REPO_ROOT/envs/mlp_eip_pack}/bin/python3

if [ ! -x "$PY" ]; then
    echo "ERROR: Python 环境不存在: $PY" >&2
    echo "       解压 conda-pack 环境, 或 export MLP_ENV=/path/to/env" >&2
    exit 1
fi

cd "$BASE" || exit 1
mkdir -p sella_logs

run_one() {
    local c="$1"
    local out="sella_logs/${c}.log"
    if [ -f "TS/${c}/ts_${c}_sella_int.xyz" ] || [ -f "${c}/ts_${c}_sella_int.xyz" ]; then
        echo "[skip] $c (已有结果)"
        return
    fi
    echo "[run ] $c -> $out"
    OMP_NUM_THREADS="$NTHREADS" MKL_NUM_THREADS="$NTHREADS" \
    OPENBLAS_NUM_THREADS="$NTHREADS" SELLA_DIAG_EVERY=10 \
        "$PY" -u "$SCRIPT_DIR/sella_refine.py" "$c" 0.02 200 --internal > "$out" 2>&1
    if grep -q "^RESULT" "$out"; then
        echo "[ok  ] $c  $(grep '^RESULT' "$out" | cut -f8-10 | tr '\t' ' ')"
    else
        echo "[FAIL] $c  (见 $out)"
    fi
}
export -f run_one
export BASE PY NTHREADS SCRIPT_DIR

grep -v '^\s*$' "$LIST" | xargs -P "$NJOBS" -I{} bash -c 'run_one "$@"' _ {}

echo
echo "=== 汇总 ==="
grep -h "^RESULT" sella_logs/*.log 2>/dev/null | sort -t$'\t' -k2 | \
  awk -F'\t' 'BEGIN{printf "%-18s %6s %8s %6s %5s %5s\n","combo","ΔE/meV","fmax","<-.01","<-.1","<-1"} {printf "%-18s %6.1f %8.5f %6d %5d %5d\n",$2,1000*($5-$4),$6,$8,$9,$10}'
