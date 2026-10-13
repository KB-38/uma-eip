#!/bin/bash
#=============================================================================
# sub_orca_uma.sh — 把「ORCA 驱动 UMA」的作业投到 SLURM（路线 C）
#
# 作业里会自动: 起 UMA 常驻服务 → 等它就绪 → 跑 ORCA → 收工时杀掉服务，
# 所以单机作业自包含，不需要你事先手动起 server。
#
# 用法:
#   sub_orca_uma.sh <opt|ts|nebts|freq> <参数原样转给 run_<job>.sh> [-- sbatch 参数]
#
# 例:
#   sub_orca_uma.sh opt   mol.xyz --name mol_opt --solvent toluene
#   sub_orca_uma.sh nebts reactant.xyz product.xyz --name ts1 --images 8
#   sub_orca_uma.sh ts    ts_guess.xyz --name ts1_refine
#   sub_orca_uma.sh freq  ts1.xyz --name ts1_freq
#   sub_orca_uma.sh opt   mol.xyz --name m1 -- --qos=high
#
# 环境变量:
#   SLURM_PARTITION / SLURM_CPUS / SLURM_MEM / SLURM_TIME
#   ORCA_BIN / MLP_ENV / UMA_MODEL   (与 run_*.sh 共用)
#   默认按 "服务占 CPUS-1 核, ORCA 只做驱动占 1 核" 分配
#=============================================================================
set -e

usage() {
    sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

JOB=""
ARGS=(); SBATCH_OPTS=(); seen_sep=0
while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage 0 ;;
        --) seen_sep=1; shift ;;
        *)
            if [ $seen_sep -eq 1 ]; then
                SBATCH_OPTS+=("$1")
            elif [ -z "$JOB" ]; then
                JOB="$1"
            else
                ARGS+=("$1")
            fi
            shift ;;
    esac
done

case "$JOB" in
    opt|ts|nebts|freq) ;;
    "") echo "ERROR: 需要指定作业类型" >&2; usage 1 ;;
    *)  echo "ERROR: 作业类型只能是 opt|ts|nebts|freq (收到 '$JOB')" >&2; usage 1 ;;
esac

WF_ROOT=$(cd "$(dirname "$0")/.." && pwd)
REPO=$(cd "$WF_ROOT/.." && pwd)
RUN_SH="$WF_ROOT/scripts/run_$JOB.sh"
[ -x "$RUN_SH" ] || { echo "ERROR: 找不到 $RUN_SH" >&2; exit 1; }

PARTITION=${SLURM_PARTITION:-compute}
CPUS=${SLURM_CPUS:-8}
MEM=${SLURM_MEM:-16G}
TIME=${SLURM_TIME:-48:00:00}
SRV_CORES=$(( CPUS > 1 ? CPUS - 1 : 1 ))     # 服务吃大头, ORCA 只做驱动
JOB_NAME="orca_uma_${JOB}_$(date +%m%d_%H%M%S)"

SCRIPT=$(mktemp /tmp/sub_orca_uma_XXXXXX.sh)
trap "rm -f $SCRIPT" EXIT

cat > "$SCRIPT" << 'SLURMSCRIPT'
#!/bin/bash
#SBATCH --job-name=JOBNAME_PLACEHOLDER
#SBATCH --partition=PARTITION_PLACEHOLDER
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=CPUS_PLACEHOLDER
#SBATCH --mem=MEM_PLACEHOLDER
#SBATCH --time=TIME_PLACEHOLDER
#SBATCH --output=JOBNAME_PLACEHOLDER_%j.out
#SBATCH --error=JOBNAME_PLACEHOLDER_%j.err
#SBATCH --chdir=WFROOT_PLACEHOLDER

set -u
WF_ROOT=WFROOT_PLACEHOLDER
export OMP_NUM_THREADS=1                    # 并行靠服务进程, 别让 ORCA 抢

# ---- 1. 起 UMA 常驻服务 (模型只加载一次) ----
echo "[$(date)] 启动 UMA 服务 (SRV_CORES_PLACEHOLDER 核) ..."
bash "$WF_ROOT/scripts/start_server.sh" -n SRV_CORES_PLACEHOLDER &
SRV_PID=$!
trap 'echo "[$(date)] 关闭 UMA 服务"; kill $SRV_PID 2>/dev/null || true' EXIT

# ---- 2. 等它就绪 (最多 10 分钟, 首次要加载 1.1G 模型) ----
PY=PY_PLACEHOLDER
for i in $(seq 1 120); do
    if $PY - <<'PYEOF' 2>/dev/null
import socket, sys
s = socket.socket(); s.settimeout(2)
h, p = "HOSTPORT_PLACEHOLDER".split(":")
sys.exit(0 if s.connect_ex((h, int(p))) == 0 else 1)
PYEOF
    then
        echo "[$(date)] 服务已就绪"; break
    fi
    sleep 5
    if [ "$i" = "120" ]; then
        echo "ERROR: 等了 10 分钟服务还没起来, 退出 (看上面 start_server 的输出)" >&2
        exit 1
    fi
done

# ---- 3. 跑 ORCA (走服务: ORCA 只做驱动, 1 核) ----
export OET_USE_SERVER=yes
export ORCA_NPROCS=1
echo "[$(date)] 运行 run_JOB_PLACEHOLDER.sh ARGS_PLACEHOLDER"
bash "$WF_ROOT/scripts/run_JOB_PLACEHOLDER.sh" ARGS_PLACEHOLDER
RC=$?

echo "[$(date)] 作业结束 (退出码 $RC)"
exit $RC
SLURMSCRIPT

PY=${MLP_ENV:-$REPO/envs/mlp_eip_pack}/bin/python3
[ -x "$PY" ] || PY=$(command -v python3)
HOSTPORT=$("$PY" -c "
import sys; sys.path.insert(0, '$WF_ROOT/src')
from uma_workflow.config import load_config
c = load_config(); print('%s:%s' % (c.server.host, c.server.port))" 2>/dev/null || echo "127.0.0.1:8888")

sed -i "s|JOBNAME_PLACEHOLDER|$JOB_NAME|g" "$SCRIPT"
sed -i "s|PARTITION_PLACEHOLDER|$PARTITION|g" "$SCRIPT"
sed -i "s|CPUS_PLACEHOLDER|$CPUS|g" "$SCRIPT"
sed -i "s|MEM_PLACEHOLDER|$MEM|g" "$SCRIPT"
sed -i "s|TIME_PLACEHOLDER|$TIME|g" "$SCRIPT"
sed -i "s|WFROOT_PLACEHOLDER|$WF_ROOT|g" "$SCRIPT"
sed -i "s|SRV_CORES_PLACEHOLDER|$SRV_CORES|g" "$SCRIPT"
sed -i "s|PY_PLACEHOLDER|$PY|g" "$SCRIPT"
sed -i "s|HOSTPORT_PLACEHOLDER|$HOSTPORT|g" "$SCRIPT"
sed -i "s|JOB_PLACEHOLDER|$JOB|g" "$SCRIPT"
python3 - "$SCRIPT" "${ARGS[@]:-}" << 'PYEOF'
import sys, shlex
p, args = sys.argv[1], sys.argv[2:]
s = open(p).read().replace('ARGS_PLACEHOLDER', ' '.join(shlex.quote(a) for a in args))
open(p, 'w').write(s)
PYEOF

echo "Submitting ORCA+UMA job: $JOB_NAME  (类型: $JOB)"
echo "  Partition : $PARTITION"
echo "  CPUs/Mem  : $CPUS / $MEM   (UMA 服务 $SRV_CORES 核 + ORCA 1 核, time $TIME)"
echo "  代码      : $WF_ROOT"
echo "  UMA 服务  : $HOSTPORT (作业内自启)"
echo "  ORCA      : ${ORCA_BIN:-/opt/orca/current/orca}"
echo "  参数      : ${ARGS[*]:-（无）}"
[ -n "${SBATCH_OPTS[*]:-}" ] && echo "  传给sbatch: ${SBATCH_OPTS[*]}"

sbatch ${SBATCH_OPTS[@]+"${SBATCH_OPTS[@]}"} "$SCRIPT"
