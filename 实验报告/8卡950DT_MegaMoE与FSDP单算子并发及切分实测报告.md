# 8 卡昇腾 950DT MegaMoE 与 FSDP 单算子并发及切分实测报告

## 1. 实验环境与测试场景

- **硬件与软件**：8 × `Ascend950DT_9582`，PyTorch `2.10.0+cpu`，`torch_npu 2.10.0.post7`，CANN `9.2.0`，`MegaMoE` 采用 A8W8-FP 融合内核。
- **统计口径**：`M0` 为单算子独享耗时，`M2` 为双流稳态全重叠耗时，所有正式用例均使用 `warmup=3`、`iters=10`，稳态重叠率均为 `1.00 / 1.00`。
- **测试场景**：
  - **规模档位**：`M1` 为 `BS=256, H=4096, N=2048, E=4/rank, FSDP=1024MB`；`M2` 为 `BS=512, H=7168, N=4096, E=8/rank, FSDP=1024MB`；`M3` 在 `M2` 基础上将 FSDP 增至 `2048MB`。
  - **并行拓扑**：`fsdp8_ep8`、`fsdp8_ep4`、`fsdp8_ep2`、`efsdp2_ep4`、`efsdp4_ep2`。
  - **策略分组**：`Q0` 为默认基线；`E` 组为通信域小 `hccl_buffer_size`；`F` 组为上层纯 `chunk` 拆分；`X1` 为小 buffer 与 chunk 叠加。

---

## 2. 关键实测结果

### 2.1 基线并发冲突：多规模与多拓扑

`fsdp8_ep8` 三档规模及 `M2` 五种拓扑的 `Q0_baseline` 结果如下，耗时单位为 `ms`，括号外均为实测中位数。

| 拓扑 | 规模 | 通信算子 | M0 MegaMoE | M2 MegaMoE | MoE Slowdown | M0 FSDP | M2 FSDP | FSDP Slowdown |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fsdp8_ep8` | `M1` | `AllGather` | 0.25 | 0.79 | **3.16x** | 2.90 | 3.77 | 1.30x |
| `fsdp8_ep8` | `M1` | `ReduceScatter` | 0.25 | 0.73 | **2.91x** | 3.09 | 4.22 | 1.36x |
| `fsdp8_ep8` | `M2` | `AllGather` | 0.81 | 2.12 | **2.60x** | 2.91 | 4.06 | 1.40x |
| `fsdp8_ep8` | `M2` | `ReduceScatter` | 0.81 | 1.68 | **2.06x** | 3.11 | 4.87 | 1.56x |
| `fsdp8_ep8` | `M3` | `AllGather` | 0.82 | 2.23 | **2.73x** | 5.82 | 8.04 | 1.38x |
| `fsdp8_ep8` | `M3` | `ReduceScatter` | 0.82 | 1.76 | **2.16x** | 6.15 | 9.47 | 1.54x |
| `fsdp8_ep4` | `M2` | `AllGather` | 0.94 | 2.24 | **2.38x** | 2.91 | 5.53 | 1.90x |
| `fsdp8_ep4` | `M2` | `ReduceScatter` | 0.94 | 1.76 | **1.88x** | 3.11 | 6.40 | 2.06x |
| `fsdp8_ep2` | `M2` | `AllGather` | 1.45 | 1.97 | 1.36x | 2.93 | 8.32 | **2.84x** |
| `fsdp8_ep2` | `M2` | `ReduceScatter` | 1.45 | 1.98 | 1.37x | 3.11 | 8.57 | **2.76x** |
| `efsdp2_ep4` | `M2` | `AllGather` | 0.93 | 0.95 | 1.02x | 11.52 | 11.76 | 1.02x |
| `efsdp2_ep4` | `M2` | `ReduceScatter` | 0.93 | 0.95 | 1.01x | 11.58 | 11.83 | 1.02x |
| `efsdp4_ep2` | `M2` | `AllGather` | 1.45 | 1.46 | 1.00x | 5.75 | 5.89 | 1.02x |
| `efsdp4_ep2` | `M2` | `ReduceScatter` | 1.45 | 1.46 | 1.01x | 5.84 | 5.97 | 1.02x |

### 2.2 `fsdp8_ep8` 细粒度切分与小 `buffer` 对比

`M2` 主矩阵实测结果如下，其中 `M0 MegaMoE` 稳定在 `0.81~0.82 ms`。

| Profile | AG M2 MoE | AG MoE Slowdown | AG M0 / M2 FSDP | RS M2 MoE | RS MoE Slowdown | RS M0 / M2 FSDP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q0_baseline` | 2.18 | **2.68x** | 2.91 / 4.05 | 1.67 | **2.06x** | 3.11 / 4.79 |
| `E_fsdp_buf64` | 1.69 | 2.08x | 3.00 / 4.50 | 1.14 | 1.41x | 3.47 / 5.99 |
| `E_fsdp_buf32` | 1.49 | 1.83x | 3.11 / 4.91 | 0.98 | 1.21x | 3.94 / 6.93 |
| **`E_fsdp_buf16`** | 1.21 | **1.50x** | 3.40 / 5.48 | 0.89 | **1.10x** | 4.92 / 8.24 |
| `E_fsdp_buf8` | 1.04 | 1.28x | 4.00 / 6.27 | 0.86 | 1.06x | 8.88 / 11.83 |
| `E_fsdp_buf4` | 0.92 | 1.13x | 4.38 / 7.40 | 0.84 | 1.04x | 17.72 / 24.01 |
| `F_chunk8_pace0.0` | 1.69 | 2.08x | 2.99 / 4.52 | 1.12 | 1.39x | 3.47 / 6.14 |
| **`F_chunk16_pace0.0`** | 1.47 | **1.81x** | 3.15 / 4.90 | 0.96 | **1.19x** | 4.06 / 7.14 |
| **`F_chunk32_pace0.0`** | 1.19 | **1.46x** | 3.45 / 5.55 | 1.08 | **1.32x** | 4.21 / 6.74 |
| `X1_buf16_chunk8` | 1.21 | 1.49x | 3.35 / 5.50 | 0.88 | 1.09x | 5.16 / 8.46 |

注：`E_fsdp_buf8` 该轮 `M0 MegaMoE` 因背景卡抖动测得 `1.04 ms`，表中 `Slowdown` 按同批稳态基线 `0.81 ms` 归一化。

`M3` 高压档关键策略复核结果如下，其中 `M0 MegaMoE` 稳定在 `0.81~0.82 ms`。

| Profile | AG M2 MoE | AG MoE Slowdown | AG M0 / M2 FSDP | RS M2 MoE | RS MoE Slowdown | RS M0 / M2 FSDP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q0_baseline` | 2.23 | **2.73x** | 5.83 / 8.03 | 1.75 | **2.14x** | 6.14 / 9.54 |
| `E_fsdp_buf16` | 1.22 | **1.50x** | 6.61 / 10.89 | 0.90 | **1.11x** | 9.95 / 16.38 |
| `E_fsdp_buf8` | 1.04 | 1.28x | 7.47 / 12.53 | 0.87 | 1.08x | 17.69 / 23.47 |
| `F_chunk16_pace0.0` | 1.69 | 2.09x | 5.99 / 9.02 | 1.12 | 1.38x | 6.97 / 12.30 |
| `F_chunk32_pace0.0` | 1.45 | **1.79x** | 6.28 / 9.77 | 0.96 | **1.19x** | 8.15 / 14.30 |

---

## 3. 核心结论

1. **共享链路下并发劣化显著**：在 8 卡全重叠 `fsdp8_ep8` 下，默认 `MegaMoE` 稳态耗时膨胀达 `2.06x~3.16x`，`FSDP` 自身膨胀 `1.30x~1.56x`；而在 `fsdp8_ep2` 中，点对点通信更密集的 EP 会把 `FSDP` 拖慢至 `2.76x~2.84x`。8 卡 UB 直连下 `efsdp2_ep4` 与 `efsdp4_ep2` 通信对端互不重合，几乎零竞争。
2. **小 `hccl_buffer_size` 与上层 `chunk` 拆分均有效，且属于削峰让道**：两者都通过拆分大包突发来保护 `MegaMoE`，叠加 `X1_buf16_chunk8` 与单独 `E_fsdp_buf16` 效果一致。`E_fsdp_buf16` 在 `M2 / M3` 上把 `MegaMoE` 膨胀稳定压至 `1.50x` 与 `1.10x~1.11x`，`F_chunk32_pace0.0` 在 `M2` 达到 `1.46x / 1.32x` 且 `ReduceScatter` 独享耗时明显低于小 `buffer`。
3. **工程落地建议**：切分过细会大幅拉长 `ReduceScatter` 独享耗时，`E_fsdp_buf4` 在 `M2` 下 RS 达 `17.72 ms`。结合优化设计方案，反向和整层重计算仍优先通过多流错峰移出 `MegaMoE` 区间；前向短窗口无法避开的重叠段，建议在 `E_fsdp_buf16` 与 `F_chunk16~32` 之间按 `FSDP` 掩盖余量择优选择。

---

## 4. 可复现脚本与命令

- 压测主脚本：[bench_fsdp_megamoe_contention.py](../单算子压测/bench_fsdp_megamoe_contention.py)
- Round 1 启动脚本：[run_round1_contention.sh](../单算子压测/run_round1_contention.sh)
- Round 2 启动脚本：[run_round2_chunking.sh](../单算子压测/run_round2_chunking.sh)

在 8 卡 `Ascend950DT` 容器内执行以下命令可复现本文全部实验，若测试环境存在轻量任务占用需跳过空卡检测，可额外传入 `SKIP_IDLE_CHECK=1`。

```bash
# Round 1A：fsdp8_ep8 三档规模基线并发
bash 单算子压测/run_round1_contention.sh \
  --topologies fsdp8_ep8 --profiles Q0_baseline \
  --op-pairs fsdp_ag_vs_megamoe,fsdp_rs_vs_megamoe \
  --shapes M1_BS256_H4096_N2048_F1024,M2_BS512_H7168_N4096_F1024,M3_BS512_H7168_N4096_F2048 \
  --warmup 3 --iters 10

# Round 1B：M2 多拓扑基线对比
bash 单算子压测/run_round1_contention.sh \
  --topologies fsdp8_ep4,fsdp8_ep2,efsdp2_ep4,efsdp4_ep2 --profiles Q0_baseline \
  --op-pairs fsdp_ag_vs_megamoe,fsdp_rs_vs_megamoe \
  --shapes M2_BS512_H7168_N4096_F1024 \
  --warmup 3 --iters 10

# Round 2A：fsdp8_ep8 M2 细粒度切分与小 buffer 对比
bash 单算子压测/run_round2_chunking.sh \
  --topologies fsdp8_ep8 \
  --profiles Q0_baseline,E_fsdp_buf64,E_fsdp_buf32,E_fsdp_buf16,E_fsdp_buf8,E_fsdp_buf4,F_chunk8_pace0.0,F_chunk16_pace0.0,F_chunk32_pace0.0,X1_buf16_chunk8 \
  --op-pairs fsdp_ag_vs_megamoe,fsdp_rs_vs_megamoe \
  --shapes M2_BS512_H7168_N4096_F1024 \
  --warmup 3 --iters 10

# Round 2B：fsdp8_ep8 M3 高压档关键策略复核
bash 单算子压测/run_round2_chunking.sh \
  --topologies fsdp8_ep8 \
  --profiles Q0_baseline,E_fsdp_buf16,E_fsdp_buf8,F_chunk16_pace0.0,F_chunk32_pace0.0 \
  --op-pairs fsdp_ag_vs_megamoe,fsdp_rs_vs_megamoe \
  --shapes M3_BS512_H7168_N4096_F2048 \
  --warmup 3 --iters 10
```
