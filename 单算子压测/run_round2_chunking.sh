#!/usr/bin/env bash
# ==============================================================================
# Ascend 950DT 8 卡 FSDP vs MegaMoE 细粒度切分 / 小 Buffer 对比压测脚本 (Round 2)
# ------------------------------------------------------------------------------
# 默认对比基线 Q0 与设计方案第 4 章两条实现路径：
#   - E 组：通信域小 buffer（64 / 32 / 16 / 8 / 4 MB）
#   - F 组：上层纯 chunk 拆分（8 / 16 / 32 chunks，pace=0.0 不插入额外计算等待）
#   - X1  ：组合 E_fsdp_buf16 + F_chunk8_pace0.0
#
# 用法示例：
#   1. 默认 8 卡全量对比（fsdp8_ep8 × M1/M2 × AG/RS）：
#        bash 单算子压测/run_round2_chunking.sh
#   2. 抓取 Level1 Profiler：
#        bash 单算子压测/run_round2_chunking.sh --profiles Q0_baseline,E_fsdp_buf16,F_chunk16_pace0.0 --shapes M2_BS512_H7168_N4096_F1024 --enable-profiler --profiler-ranks 0 --profiler-level Level1
#   3. 跳过空闲卡检查（仅在确认共享卡为轻量任务时显式开启）：
#        SKIP_IDLE_CHECK=1 VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash 单算子压测/run_round2_chunking.sh
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXEC_DIR="$(pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${OUTPUT_DIR:-${EXEC_DIR}/results/round2_megamoe_chunking_${TIMESTAMP}}"
NPROC="${NPROC:-8}"
VISIBLE_DEVICES="${VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
SKIP_IDLE_CHECK="${SKIP_IDLE_CHECK:-0}"
MASTER_PORT="${MASTER_PORT:-29528}"

mkdir -p "${RUN_DIR}"

echo "======================================================================"
echo "[Round-2] Ascend 950DT 8-NPU FSDP vs MegaMoE Chunking & Small-Buffer"
echo "  Script Dir : ${SCRIPT_DIR}"
echo "  Exec Dir   : ${EXEC_DIR}"
echo "  Output Dir : ${RUN_DIR}"
echo "  NPU Count  : ${NPROC}"
echo "======================================================================"

if [[ "${SKIP_IDLE_CHECK}" == "1" ]]; then
    if [[ "${VISIBLE_DEVICES,,}" == "auto" ]]; then
        SELECTED_DEVICES="0,1,2,3,4,5,6,7"
    else
        SELECTED_DEVICES="${VISIBLE_DEVICES}"
    fi
    export ASCEND_RT_VISIBLE_DEVICES="${SELECTED_DEVICES}"
    echo "[Warn] SKIP_IDLE_CHECK=1, using ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES}"
elif command -v npu-smi >/dev/null 2>&1; then
    SELECTED_DEVICES="$(python3 - "${VISIBLE_DEVICES}" "${NPROC}" << 'PYEOF'
import re, subprocess, sys

req = sys.argv[1].strip()
nproc = int(sys.argv[2])
out = subprocess.check_output(["npu-smi", "info"], text=True, stderr=subprocess.STDOUT)
idle_ids = [int(m.group(1)) for m in re.finditer(r"No running processes found in NPU\s+(\d+)", out)]
idle_set = set(idle_ids)

if req.lower() == "auto":
    if len(idle_set) < nproc:
        print(f"INSUFFICIENT:{','.join(map(str, sorted(idle_set)))}", file=sys.stderr)
        sys.exit(2)
    chosen = sorted(idle_set)[:nproc]
    print(",".join(map(str, chosen)))
else:
    chosen = [int(x.strip()) for x in req.split(",") if x.strip()]
    busy = [i for i in chosen if i not in idle_set]
    if busy:
        print(f"BUSY:{','.join(map(str, busy))}", file=sys.stderr)
        sys.exit(2)
    print(",".join(map(str, chosen)))
PYEOF
    )" || {
        echo "[ERROR] Target NPU check failed for VISIBLE_DEVICES=${VISIBLE_DEVICES} (NPROC=${NPROC})."
        npu-smi info || true
        exit 2
    }
    export ASCEND_RT_VISIBLE_DEVICES="${SELECTED_DEVICES}"
    echo "[Info] Selected idle NPUs: ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES}"
fi

# 异步 HCCL / NPU 环境变量，保证真双流并发
export TORCH_HCCL_BLOCKING_WAIT=0
export TORCH_HCCL_ASYNC_ERROR_HANDLING=1
export HCCL_BLOCKING_WAIT=0
export HCCL_ASYNC_ERROR_HANDLING=1
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-600}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-600}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"

# 采集机器拓扑与环境信息
{
    echo "=== date ==="
    date
    echo "=== uname ==="
    uname -a
    echo "=== npu-smi info ==="
    if command -v npu-smi >/dev/null 2>&1; then
        npu-smi info || true
        echo "=== npu-smi info -t topo ==="
        npu-smi info -t topo || true
    else
        echo "npu-smi not found"
    fi
    echo "=== HCCL/ASCEND env ==="
    env | grep -iE 'HCCL|ASCEND|NPU|TASK_QUEUE' | sort || true
} > "${RUN_DIR}/npu_topo.txt" 2>&1

# 若用户未显式传入对应参数，则注入 Round 2 默认对比矩阵
has_flag() {
    local target="$1"
    shift
    for arg in "$@"; do
        if [[ "${arg}" == "${target}" || "${arg}" == "${target}="* ]]; then
            return 0
        fi
    done
    return 1
}

EXTRA_ARGS=()
has_flag "--profiles" "$@" || EXTRA_ARGS+=(--profiles "Q0_baseline,E_fsdp_buf64,E_fsdp_buf32,E_fsdp_buf16,E_fsdp_buf8,E_fsdp_buf4,F_chunk8_pace0.0,F_chunk16_pace0.0,F_chunk32_pace0.0,X1_buf16_chunk8")
has_flag "--topologies" "$@" || EXTRA_ARGS+=(--topologies "fsdp8_ep8")
has_flag "--op-pairs" "$@" || EXTRA_ARGS+=(--op-pairs "fsdp_ag_vs_megamoe,fsdp_rs_vs_megamoe")
has_flag "--shapes" "$@" || EXTRA_ARGS+=(--shapes "M1_BS256_H4096_N2048_F1024,M2_BS512_H7168_N4096_F1024")

if command -v torchrun >/dev/null 2>&1; then
    LAUNCHER=(torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}")
else
    LAUNCHER=(python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}")
fi

echo "[Info] Launching: ${LAUNCHER[*]} ${SCRIPT_DIR}/bench_fsdp_megamoe_contention.py --output-dir ${RUN_DIR} ${EXTRA_ARGS[*]} $*"
"${LAUNCHER[@]}" "${SCRIPT_DIR}/bench_fsdp_megamoe_contention.py" \
    --output-dir "${RUN_DIR}" \
    "${EXTRA_ARGS[@]}" \
    "$@" 2>&1 | tee "${RUN_DIR}/run.log"

echo "======================================================================"
echo "[Done] Round 2 切分与小 Buffer 对比压测完成！结果目录：${RUN_DIR}"
echo "  1. 汇总报告 : ${RUN_DIR}/summary.md"
echo "  2. 汇总表格 : ${RUN_DIR}/summary.csv"
echo "  3. 原始指标 : ${RUN_DIR}/raw_metrics/"
echo "  4. 拓扑快照 : ${RUN_DIR}/npu_topo.txt"
echo "  5. 完整日志 : ${RUN_DIR}/run.log"
echo "======================================================================"
