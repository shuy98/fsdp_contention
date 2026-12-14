#!/usr/bin/env bash
# ==============================================================================
# Ascend 950 (8-NPU) eFSDP vs CP 通信并发冲突一键验证脚本 (Round 1 · 无 QoS)
# ------------------------------------------------------------------------------
# 用法示例：
#   1. 一键运行 Round 1 全量默认配置（T1 8x8 + T2 4x2，AG vs A2A / AG vs AG，S1/S2/S3，含 Profiling）：
#        bash run_round1.sh
#   2. 自定义输出目录或只跑部分参数（任意额外参数会直接透传给 Python 脚本）：
#        OUTPUT_DIR=./my_exp bash run_round1.sh --shapes S2_20T_1024M_256M,S3_20T_2048M_512M
#   3. 仅快速跑指标、暂不抓 Profiler（用于先冒烟）：
#        bash run_round1.sh --no-profiler --iters 10
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXEC_DIR="$(pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${OUTPUT_DIR:-${EXEC_DIR}/results/round1_${TIMESTAMP}}"
NPROC="${NPROC:-8}"
MASTER_PORT="${MASTER_PORT:-29518}"

mkdir -p "${RUN_DIR}"

echo "======================================================================"
echo "[Round-1] Ascend 950 (8-NPU) eFSDP vs CP Contention Benchmark"
echo "  Script Dir : ${SCRIPT_DIR}"
echo "  Exec Dir   : ${EXEC_DIR}"
echo "  Output Dir : ${RUN_DIR}"
echo "  NPU Count  : ${NPROC}"
echo "======================================================================"

# 1. 关键 HCCL / NPU 环境变量（强制关闭 HCCL_BLOCKING_WAIT 以保证真双流异步并发）
export HCCL_BLOCKING_WAIT=0
export HCCL_ASYNC_ERROR_HANDLING=1
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-600}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-600}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"

# 2. 采集当前机器 NPU 型号、驱动与拓扑信息（便于后续结果分析校验）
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
    env | grep -iE 'HCCL|ASCEND|NPU|TASK_QUEUE|COMBINED|MULTI_STREAM' | sort || true
} > "${RUN_DIR}/npu_topo.txt" 2>&1

# 3. 选择启动器（优先 torchrun，回退 python3 -m torch.distributed.run）
if command -v torchrun >/dev/null 2>&1; then
    LAUNCHER=(torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}")
else
    LAUNCHER=(python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}")
fi

# 4. 执行全量 Round 1 实验并记录完整日志
echo "[Info] Launching: ${LAUNCHER[*]} ${SCRIPT_DIR}/bench_fsdp_cp_contention.py --output-dir ${RUN_DIR} $*"
"${LAUNCHER[@]}" "${SCRIPT_DIR}/bench_fsdp_cp_contention.py" \
    --output-dir "${RUN_DIR}" \
    "$@" 2>&1 | tee "${RUN_DIR}/run.log"

# 5. 打包轻量化反馈包（保留汇总表、原始JSON、环境拓扑与Profiler解析CSV，方便直接发回分析）
BUNDLE_PATH="${RUN_DIR}/feedback_bundle.tar.gz"
echo "[Info] Packaging lightweight feedback bundle -> ${BUNDLE_PATH}"
(
    cd "${RUN_DIR}"
    FILES_TO_PACK=()
    for f in summary.csv summary.md env_info.json npu_topo.txt run.log profiler_verify.csv raw_metrics; do
        if [[ -e "${f}" ]]; then
            FILES_TO_PACK+=("${f}")
        fi
    done
    # 附带每个 case 的 step_mapping.json 及 Profiler 生成的 CSV/communication.json（不含体积庞大的原始二进制数据）
    if [[ -d "profiler" ]]; then
        while IFS= read -r pfile; do
            FILES_TO_PACK+=("${pfile}")
        done < <(find profiler -type f \( -name "step_mapping.json" -o -name "kernel_details.csv" -o -name "op_statistic.csv" -o -name "communication.json" -o -name "communication_matrix.json" \) | sort)
    fi
    if [[ ${#FILES_TO_PACK[@]} -gt 0 ]]; then
        tar -czf "${BUNDLE_PATH}" "${FILES_TO_PACK[@]}" || true
    fi
)

echo "======================================================================"
echo "[Done] 实验全部完成！结果目录：${RUN_DIR}"
echo "  1. 核心汇总报告 (推荐先看) : ${RUN_DIR}/summary.md"
echo "  2. 核心汇总表格            : ${RUN_DIR}/summary.csv"
echo "  3. Profiler 硬件重叠校验表 : ${RUN_DIR}/profiler_verify.csv"
echo "  4. 原始逐轮逐卡 JSON       : ${RUN_DIR}/raw_metrics/"
echo "  5. Ascend Profiler 完整数据: ${RUN_DIR}/profiler/  (可用 MindStudio Insight / Perfetto 打开 trace_view.json)"
echo "  6. 轻量化反馈打包文件      : ${BUNDLE_PATH}"
echo "======================================================================"
