# 8 卡昇腾 950DT Qwen3 MoE 原生 FSDP2（Ulysses CP）通信冲突基线实测报告

## 1. 测试环境与公共配置

- **硬件 / 软件**：8× Ascend 950DT_9582（96 GB HBM / 机内 FullMesh UB）、PyTorch 2.10.0 + `torch_npu` 2.10.0.post7、CANN 9.2.0、最新主干 `FSDPTurbo`（`official/main` rebase 后，容器 `ys_debug_fsdp`）。
- **框架分工与关键特性**：
  - 按设计文档分工调整，`Qwen3MoeForCausalLM` 专职作为 **Phase 1 `Ulysses CP` 基线**（`KV-AllGather CP + 稀疏注意力` 由 Phase 1.5 `DeepSeek-V4.1-Flash` 承接，本报告及对应实验代码已移除历史 `Qwen3Moe` KV-AG 实验与记录）。
  - 启用原生 `distributed.split_com_groups: true`（Profiler 确认已拆分为独立 HCCL 通信域：`Dense FSDP=8`、`Ulysses CP=8`、`eFSDP=4`、`EP=2` 及 `CP Loss` 归约域）。
  - 启用最新主干 `ep_plan.dispatcher: "all2all"` + `use_fused_ops: true`（`fixed_router: true`），以及 `comm_bench_sdpa` 的 `_fsdp_turbo_flash_causal = True` 原生硬件因果掩码路径（无需 pre-hook，直接跳过稠密 Mask 膨胀），全程无任何错峰避让代码。
- **模型骨架**：6 层 20T 外推 `Qwen3MoeForCausalLM`（`H=10240`, `80 Q / 16 KV` GQA, `head_dim=128`, `d_ff=4096`, `top_k=2`, `S2: 8 experts / 1.01 GB/layer`, `S3: 16 experts / 2.01 GB/layer`, `B=2`, `S_global=32768`, `recompute=false`, `optimizer=disabled`）。
- **采集口径**：每组运行 6 Steps（Ascend Profiler `wait=2, warmup=2, active=2`，取 Step 4 Rank 0 `communication.json` 稳态数据；Step 5 结果一致，且计算无冲突基准时仅统计零跨组重叠的纯净算子实例）。

---

## 2. 三组 Ulysses CP 基线实验总览

| 实验 | 对应场景 | 测试目的 | 稳态平均 / Step 4 耗时 | 峰值 HBM (`Alloc/Resv`) | 跨流重叠对数 (`>0.05 ms`) | 验收结论 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp 1**<br>`exp1_serial_ulysses_s2` | `serial`（关闭前/反向 AG 预取）<br>Ulysses (`CP=8`)，`S2` (1GB MoE) | 标定各集合通信算子的无冲突单跑基准耗时 | `990.5 / 980.3 ms` | `22.92 / 28.18 GiB` | 19 对 | ✅ 显存合规，成功标定无冲突基准（含反向纯净 Dense/eFSDP AG & EP） |
| **Exp 2** ⭐<br>`exp2_native_ulysses_s2` | `native_1step` 全链路预取<br>**Ulysses (`CP=8`)**，`S2` (1GB MoE) | 观测 Ulysses A2A 下前反向与 `FSDP / eFSDP` 的并发冲突 | **`951.7 / 938.0 ms`** | `22.93 / 28.18 GiB` | **25 对** | ✅ 反向 6 层 100% 命中 `eFSDP RS vs Ulysses dOut A2A` 与 `Dense vs EP` |
| **Exp 3** ⭐<br>`exp3_native_ulysses_s3` | `native_1step` 全链路预取<br>**Ulysses (`CP=8`)**，**`S3` (2GB MoE)** | 验证 `2GB` MoE 显存安全余量，观测长 `eFSDP AG/RS` 对 Ulysses 与 EP 的高压冲突 | `999.0 / 988.4 ms` | `27.70 / 34.55 GiB` | **36 对** | ✅ 远低于 75 GiB 红线；反向 `Ulysses dOut A2A` 膨胀至 **`2.49×~2.85×`**，前向 `eFSDP AG` 10 次撞 EP 并 3 次拖尾撞 Ulysses |

---

## 3. 各实验核心冲突实测明细（Step 4, Rank 0）

### Exp 1：串行无预取单跑基准（`P0_Serial_Ref`）

在 `exp1_serial_ulysses_s2` 中筛选零跨组重叠（`overlap = 0`）的纯净通信实例（另由 `exp3_native_ulysses_s3` 反向零重叠实例补充 `S3 1440 MB` `eFSDP AG` 基准），标定后续对比使用的单算子基准：

| 通信算子 | 通信原语 / 通信域 | 单卡 UB 传输量 | 无冲突 `Transit`（范围 / 中位数） | 无冲突 `Elapse`（范围 / 中位数） |
| :--- | :---: | :---: | :---: | :---: |
| `Ulysses A2A (Q/Out/dOut/dQ)` | `alltoall` (`CP=8`) | `140.0 MB` | `0.44~0.45 ms` (`0.45 ms`) | `0.53 ms` (`0.53 ms`) |
| `Ulysses A2A (K/V/dK/dV)` | `alltoall` (`CP=8`) | `28.0 MB` | `0.10~0.17 ms` (`0.13 ms`) | `0.11~0.18 ms` (`0.14 ms`) |
| `Dense FSDP AG` | `allGather` (`FSDP=8`) | `420.2 MB` | `1.30~1.31 ms` (`1.31 ms`) | `1.47~1.50 ms` (`1.48 ms`) |
| `eFSDP AG` (`S2` / `S3`) | `allGather` (`eFSDP=4`) | `720.0 / 1440.0 MB` | `5.05~5.09 / 10.11 ms` (`5.07 / 10.11 ms`) | `5.51~5.53 / 11.24 ms` (`5.52 / 11.24 ms`) |
| `EP AlltoAllV` | `alltoallv` (`EP=2`) | `160.0 MB` | `3.37~3.41 ms` (`3.39 ms`) | `3.50~3.55 ms` (`3.53 ms`) |
| `eFSDP RS` (`S2`) | `reduceScatter` (`eFSDP=4`) | `720.0 MB` | — | `11.88~11.94 ms` (`11.91 ms`, 含末段轻度重叠) |

> 注：在 `serial` 模式下，由于 `Layer L` 入口与 `Layer L-1` 末尾计算流之间无 Host 同步点，前向仍会偶发 Host 异步抢跑重叠（反向除 `eFSDP RS` 与 `Ulysses dOut A2A` 6 层固定重叠外均完全串行）。整体上因前/反向权重预取关闭导致计算与通信无法掩盖，单步稳态耗时（`990.5 ms`）反而高于 `Exp 2`（`951.7 ms`）。

---

### Exp 2：Ulysses (`CP=8`) + `S2 (1GB MoE)` 并发冲突（主力 S2 基线）

| 冲突阶段与算子对 | 命中频次 | 单次重叠时长 | 并发实测耗时 (`Transit / Elapse`) | 对比 `Exp 1` 无冲突基准劣化倍率 |
| :--- | :---: | :---: | :---: | :--- |
| **反向**：`eFSDP RS (720MB)` vs `Ulysses dOut A2A (140MB)` | **6 层 100%** | `0.90 ~ 1.16 ms` | Ulysses dOut: `0.77~1.11 / 0.90~1.16 ms` (med `0.98 ms`)<br>eFSDP RS: `— / 12.02~12.29 ms` (med `12.16 ms`) | Ulysses dOut `elapse` **`1.70×~2.19×`**（med **`1.85×`**）<br>eFSDP RS **`+0.1~0.4 ms`** |
| **反向**：`Dense (RS + AG)` vs `EP Combine Bwd (160MB)` | **6 层 100%** | `Dense RS`: `3.63~4.51 ms`<br>`Dense AG`: `1.94~2.91 ms` | EP Combine Bwd: `6.21~6.53 / 6.36~6.66 ms` (med `6.52 ms`)<br>Dense AG (`420.2MB`): `2.30~2.44 / 2.44~2.60 ms` (med `2.56 ms`) | EP A2A `elapse` **`1.80×~1.89×`**（med **`1.85×`**）<br>Dense AG `elapse` **`1.65×~1.76×`**（med **`1.73×`**） |
| **前向**：`eFSDP AG (720MB)` vs `EP (160MB)` | 5 次 | `0.80 ~ 1.25 ms` | eFSDP AG: `5.69~6.64 / 6.57~7.77 ms` (med `7.00 ms`)<br>EP A2A: `3.42~3.46 / 3.60~3.82 ms` | eFSDP AG `elapse` **`1.19×~1.41×`**（med **`1.27×`**） |
| **前向**：`Dense AG (420.2MB)` vs `Ulysses Q A2A (140MB)` | 1 次 | `0.77 ms` | Ulysses Q: `0.91 / 0.95 ms`<br>Dense AG: `2.10 / 2.23 ms` | Ulysses Q `elapse` **`1.79×`**<br>Dense AG `elapse` **`1.51×`** |

---

### Exp 3：Ulysses (`CP=8`) + `S3 (2GB MoE)` 高压长拖尾并发冲突

| 冲突阶段与算子对 | 命中频次 | 单次重叠时长 | 并发实测耗时 (`Transit / Elapse`) | 对比无冲突基准劣化倍率 |
| :--- | :---: | :---: | :---: | :--- |
| **反向**：`eFSDP RS (1440MB)` vs `Ulysses dOut A2A (140MB)` | **6 层 100%** | `1.32 ~ 1.51 ms` | Ulysses dOut: `1.29~1.44 / 1.32~1.51 ms` (med `1.39 ms`)<br>eFSDP RS: `— / 23.02~23.19 ms` (med `23.13 ms`) | Ulysses dOut `elapse` **`2.49×~2.85×`**（med **`2.62×`**） |
| **反向**：`Dense (RS + AG)` (+ `eFSDP AG` 边缘) vs `EP Combine Bwd (160MB)` | **6 层 100%**<br>(`eFSDP AG`: 5 次) | `Dense RS`: `2.54~3.35 ms`<br>`Dense AG`: `2.67~3.50 ms`<br>`eFSDP AG`: `0.33~0.73 ms` | EP Combine Bwd: `5.95~6.31 / 6.11~6.55 ms` (med `6.24 ms`)<br>Dense AG (`420.3MB`): `2.48~2.58 / 2.67~2.72 ms` (med `2.70 ms`)<br>eFSDP AG (`1440MB`): `10.27~10.35 / 11.34~11.45 ms` | EP A2A `elapse` **`1.73×~1.86×`**（med **`1.77×`**）<br>Dense AG `elapse` **`1.80×~1.84×`**（med **`1.82×`**） |
| **前向**：`eFSDP AG (1440MB)` vs `EP Dispatch & Combine (160MB)` | **10 次**（5 层双撞） | 单次 `0.75 ~ 3.59 ms`<br>单层累计 `1.73 ~ 4.64 ms` | eFSDP AG: `10.47~12.98 / 12.02~16.31 ms` (med `13.24 ms`)<br>EP A2A: `3.38~3.52 / 3.51~3.99 ms` | eFSDP AG `elapse` **`1.07×~1.45×`**（med **`1.18×`**） |
| **前向拖尾**：`eFSDP AG (1440MB)` vs `Ulysses Q/K/V A2A` | **3 次** (`140MB` ×1, `28MB` ×2) | `Q`: `1.08 ms`<br>`K/V`: `0.40 ~ 0.47 ms` | Ulysses Q (`140MB`): `1.00 / 1.08 ms`<br>Ulysses K/V (`28MB`): `0.35~0.47 / 0.40~0.47 ms`<br>eFSDP AG: `10.94 / 12.23 ms` | Ulysses Q **`2.04×`**<br>Ulysses K/V **`2.86×~3.36×`** |

---

## 4. 总结与产物路径

- **框架演进验证**：在 rebase 到 `official/main` 后，通过 `split_com_groups: true` 与 `_fsdp_turbo_flash_causal = True` 原生契约，成功以更精简的示例侧代码跑通全部 3 组 `Qwen3Moe` Ulysses CP 基线：`S2` 峰值显存从历史 `23.67 GiB` 降至 `22.93 GiB`，稳态单步从 `963.6 ms` 降至 `951.7 ms`；`S3 (2GB MoE)` 峰值显存仅 `27.70 / 34.55 GiB`，安全余量充足。
- **基线验收结论**：`Exp 2` 与 `Exp 3` 在前反向均稳定复现了核心通信冲突——**`eFSDP RS vs Ulysses dOut A2A`（`S2: 1.70×~2.19×`、`S3: 2.49×~2.85×`）**、**`Dense FSDP vs EP Combine Bwd`（`1.73×~1.89×`）**、**`eFSDP AG vs EP`（`S2` 5 次 / `S3` 10 次）**，以及 **`S3` 长 `eFSDP AG` 拖尾撞入 `Ulysses Q/K/V A2A`（`2.04×~3.36×`）**，完全满足 Phase 2 错峰调度在 Ulysses CP 场景下的同口径对比基线要求。
- **脚本与配置**：`/home/y00609984/code/FSDPTurbo/examples/comm_contention_8p/`（仅保留 Ulysses CP 配置与脚本：`config_8p_ulysses_s2.yaml`、`config_8p_ulysses_s3.yaml`、`attention_utils.py`、`train_contention_bench.py`、`run_contention_8p.sh` 等）。
- **日志与 Trace**：`/home/y00609984/code/FSDPTurbo/output/comm_contention_8p/{logs,profiles}/`（包含 `exp1_serial_ulysses_s2`、`exp2_native_ulysses_s2`、`exp3_native_ulysses_s3`）。
- **一键复现命令**（容器 `ys_debug_fsdp` 内）：
  ```bash
  cd /home/y00609984/code/FSDPTurbo && bash examples/comm_contention_8p/run_contention_8p.sh
  ```
