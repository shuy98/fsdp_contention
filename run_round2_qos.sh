#!/usr/bin/env bash
# ==============================================================================
# Ascend 950 (8-NPU FullMesh) 分通信流 QoS 有效性验证一键启动脚本 (Round 2)
# ------------------------------------------------------------------------------
# 默认运行 5 组 QoS 配置（Q0无QoS基线 / Q1正向SL+TC / Q2反向SL+TC对照 /
# Q3流优先级 / Q4组合QoS+小Buffer）× 2算子对（ag_vs_a2a, ag_vs_ag）× 2档位（S2, S3）
#
# 用法示例：
#   1. 一键全量运行（推荐）：
#        bash run_round2_qos.sh
#   2. 自定义 SL/TC 值（例如适配你机器实际交换机/PFC 优先级）：
#        bash run_round2_qos.sh --high-sl 5 --low-sl 1 --high-tc 160 --low-tc 32
#   3. 快速冒烟（不抓 Profiler，只跑 10 轮）：
#        bash run_round2_qos.sh --no-profiler --iters 10
#   4. 顺手附带测反向 ReduceScatter QoS 效果：
#        bash run_round2_qos.sh --op-pairs ag_vs_a2a,ag_vs_ag,rs_vs_rs
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXEC_DIR="$(pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${OUTPUT_DIR:-${EXEC_DIR}/results/round2_qos_${TIMESTAMP}}"
NPROC="${NPROC:-8}"
MASTER_PORT="${MASTER_PORT:-29528}"

mkdir -p "${RUN_DIR}"

echo "======================================================================"
echo "[Round-2 QoS] Ascend 950 (8-NPU) Differentiated QoS Contention Test"
echo "  Script Dir : ${SCRIPT_DIR}"
echo "  Exec Dir   : ${EXEC_DIR}"
echo "  Output Dir : ${RUN_DIR}"
echo "  NPU Count  : ${NPROC}"
echo "======================================================================"

# 1. 使用新版 TORCH_HCCL_* 变量（兼容消除 Round 1 的 deprecated 警告）
export TORCH_HCCL_BLOCKING_WAIT=0
export TORCH_HCCL_ASYNC_ERROR_HANDLING=1
export HCCL_BLOCKING_WAIT=0
export HCCL_ASYNC_ERROR_HANDLING=1
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-600}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-600}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"

# 2. 采集 NPU 拓扑及网络/UB QoS 配置快照（best-effort）
{
    echo "=== date ==="
    date
    echo "=== npu-smi info -t topo ==="
    if command -v npu-smi >/dev/null 2>&1; then
        npu-smi info -t topo || true
    fi
    echo "=== hccn_tool / QoS check (if available) ==="
    if command -v hccn_tool >/dev/null 2>&1; then
        hccn_tool -i 0 -pfc -g 2>&1 || true
        hccn_tool -i 0 -dscp_to_tc -g 2>&1 || true
    else
        echo "hccn_tool not found"
    fi
    echo "=== HCCL/ASCEND env ==="
    env | grep -iE 'HCCL|ASCEND|NPU|TASK_QUEUE|QOS' | sort || true
} > "${RUN_DIR}/npu_qos_env.txt" 2>&1

# 3. 启动器
if command -v torchrun >/dev/null 2>&1; then
    LAUNCHER=(torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}")
else
    LAUNCHER=(python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}")
fi

# 4. 执行 Round 2 QoS 对比实验
echo "[Info] Launching: ${LAUNCHER[*]} ${SCRIPT_DIR}/bench_fsdp_cp_qos.py --output-dir ${RUN_DIR} $*"
"${LAUNCHER[@]}" "${SCRIPT_DIR}/bench_fsdp_cp_qos.py" \
    --output-dir "${RUN_DIR}" \
    "$@" 2>&1 | tee "${RUN_DIR}/run.log"

# 5. 打包轻量化反馈包
BUNDLE_PATH="${RUN_DIR}/feedback_qos_bundle.tar.gz"
echo "[Info] Packaging feedback bundle -> ${BUNDLE_PATH}"
(
    cd "${RUN_DIR}"
    FILES_TO_PACK=()
    for f in summary.csv summary.md qos_probe.json env_info.json npu_qos_env.txt run.log profiler_verify.csv raw_metrics; do
        if [[ -e "${f}" ]]; then
            FILES_TO_PACK+=("${f}")
        fi
    done
    if [[ -d "profiler" ]]; then
        while IFS= read -r pfile; do
            FILES_TO_PACK+=("${pfile}")
        done < <(find profiler -type f \( -name "step_mapping.json" -o -name "kernel_details.csv" -o -name "communication.json" \) | sort)
    fi
    if [[ ${#FILES_TO_PACK[@]} -gt 0 ]]; then
        tar -czf "${BUNDLE_PATH}" "${FILES_TO_PACK[@]}" || true
    fi
)

echo "======================================================================"
echo "[Done] Round 2 QoS 实验完成！结果目录：${RUN_DIR}"
echo "  1. 核心对比报告 (先看) : ${RUN_DIR}/summary.md"
echo "  2. 汇总表格            : ${RUN_DIR}/summary.csv"
echo "  3. 接口能力探测结果    : ${RUN_DIR}/qos_probe.json"
echo "  4. 拓扑与网卡QoS快照   : ${RUN_DIR}/npu_qos_env.txt"
echo "  5. Profiler 硬件校验表 : ${RUN_DIR}/profiler_verify.csv"
echo "  6. 轻量化反馈包        : ${BUNDLE_PATH}"
echo "======================================================================"
