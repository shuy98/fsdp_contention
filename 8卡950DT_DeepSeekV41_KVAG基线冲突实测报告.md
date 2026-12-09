# 8 卡昇腾 950DT DeepSeek-V4.1-Flash（原生 KV-AllGather CP）通信冲突基线实测报告

## 1. 测试环境与公共配置

- **硬件 / 软件**：8× Ascend 950DT_9582（96 GB HBM / 机内 FullMesh UB）、PyTorch 2.10.0 + `torch_npu` 2.10.0.post7、CANN 9.2.0、最新主干 `FSDPTurbo`（容器 `ys_debug_fsdp`）。
- **核心结论先行**：**8 卡 `DeepSeek-V4.1-Flash` 在原生 BSND `KV-AllGather CP=8` + `SparseFlashMla` 下确实产生显著的跨流通信竞争**（前向 `Dense FSDP AG vs KV-AG` 与 `eFSDP AG vs EP`、反向 `Dense/eFSDP AG vs EP Combine Bwd`），且**呈现与 `Qwen3Moe` Ulysses CP 显著不同的冲突结构**（详见第 4 节对比）。
- **框架分工与关键特性**：
  - 按 [8卡950DT_FSDP2模拟训练与冲突构造设计方案.md](8卡950DT_FSDP2模拟训练与冲突构造设计方案.md) Phase 1.5 分工，`DeepSeek-V4.1-Flash` 专职承接 **`KV-AllGather CP=8` + 稀疏注意力 `SparseFlashMla`** 基线冲突实测，完全零修改 `fsdp_turbo/` 核心代码，全部脚本/配置收口在 `/home/y00609984/code/FSDPTurbo/examples/comm_contention_8p/`。
  - 启用原生 `distributed.split_com_groups: true`：Profiler 实测确认已拆分为 **4 个完全独立的 HCCL 通信域**（`Dense FSDP=8`、`KV-AG CP=8`、`eFSDP=4`、`EP=2`），无 `WORLD` 通信域同域串行问题。
  - 启用 `ep_plan.dispatcher: "all2all"` + `use_fused_ops: true`（`fixed_router: true`）、`memory.chunk_loss: true`（`chunk_loss_size: 512`）、`fsdp_plan.output_dtype: null`、`cast_forward_inputs: false`，全程无任何通信错峰/避让代码。
- **容器 CANN 算子适配记录（仅限示例配置，零侵入主干）**：
  - 保留硬件核心稀疏算子 **`ops.sparse_flash_mla: ascendc`**、**`ops.compressor: ascendc`**、**`ops.quant_lightning_indexer_v2: ascendc`** 及 `rope / hf32_linear: ascendc`。
  - 依主干 BSND CP 校验规则将 `ops.inplace_rope / partial_rope / einsum` 设为 `eager`；因容器内 `cann_ops_transformer.mhc_pre_sinkhorn` 接口为 9 参（与当前主干 10 参不兼容），按设计文档第 3.3.3 节将 `ops.mhc_pre_sinkhorn_premix` 与 `ops.mhc_post` 回退为 `eager`；因容器 `cann_ops_transformer` 暂缺 `quant_sparse_lightning_indexer` 且 `quant_lightning_indexer_metadata` 不含 `candidate_topk_blocks` 参数，在模型配置中设 `candidate_source_layer: -1`（关闭候选块预筛，从而全量 Indexer 仍走 `AscendC` 量化算子，且 6 层每层 `kv_allgather` 次数 `L0:1×, L1:3×, L2:1×, L3:3×, L4:1×, L5:1×` 保持 100% 不变）。
- **模型骨架**：6 层异构 `DeepSeek-V4.1-Flash`（剥离 Engram 与 ViT：`engram_layer_ids=[]`, `vision_n_layers=0`, `vocab_size=32768`, `dim=5120`, `n_heads=64`, `head_dim=512`, `window_size=128`, `index_topk=512`, `compress_ratios=[0, 2, 2, 1, 1, 1]`, `kv_source_layers=[1, 3]`, `index_source_layers=[1, 3, 5]`, `moe_inter_dim=2304`, `n_shared_experts=1`, `top_k=6`, `S2: 32 experts / 1.13 GB/layer`, `S3: 64 experts / 2.26 GB/layer`, `B=2`, `S_global=32768 / 65536`, `optimizer=disabled`）。
- **采集口径**：每组运行 6 Steps（Ascend Profiler `wait=2, warmup=2, active=2`，取 Step 4 Rank 0 `ASCEND_PROFILER_OUTPUT/{communication.json, kernel_details.csv}` 稳态数据，并用 Step 5 交叉验证）。

---

## 2. 四组 KV-AllGather CP 基线实验总览

| 实验 | 对应场景 | 测试目的 | 稳态平均 / Step 4 耗时 | 峰值 HBM (`Alloc/Resv`) | 跨流重叠对数 (`>0.05 ms`) | 验收结论 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp D1**<br>`exp_d1_serial_dsv41_kvag_s2` | `serial`（关闭前/反向 AG 预取）<br>原生 `KV-AG=8`，`S2` (1.13GB), `32K` | 标定 V4.1 下 `KV-AG`、`EP(top_k=6)`、`Dense/eFSDP` 与 `SparseFlashMla` 无冲突基准 | `1117.7 / 1097.5 ms` | `64.87 / 71.23 GiB` | 12 对（Step 4）<br>18 对（Step 5） | ✅ 零 OOM，成功标定反向全零重叠单算子基准与前向纯净基准 |
| **Exp D2** ⭐<br>`exp_d2_native_dsv41_kvag_s2` | `native_1step` 全链路预取<br>原生 `KV-AG=8`，`S2` (1.13GB), `32K` | 观测 Source (3× AG) / Reuse (1× AG) 层前向 `Dense AG vs KV-AG`、前后向 `eFSDP/Dense AG vs EP` 冲突 | **`1083.6 / 1078.3 ms`** | `65.92 / 71.23 GiB` | **27 对**（Step 4） | ✅ 前向 5 个稳态层 100% 命中 `Dense AG vs KV-AG`（**`3.9×~8.6×` / `1.9×~8.6×`**）与 `eFSDP AG vs EP Dispatch`；反向 6 层 100% 命中 `Dense/eFSDP AG vs EP Combine Bwd` |
| **Exp D3** ⭐<br>`exp_d3_native_dsv41_kvag_s3` | `native_1step` 全链路预取<br>原生 `KV-AG=8`，**`S3` (2.26GB)**, `32K` | 压测 2.26 GB 长 `eFSDP AG` 在短稀疏计算窗下穿破窗口双撞 `EP` 与 `KV-AG` | `1154.6 / 1140.7 ms` | `68.58 / 77.32 GiB` | **31 对**（Step 4）<br>33 对（Step 5） | ✅ 零 OOM（96 GB 下余量 ~18.7 GiB）；**前向 5 个稳态层 `eFSDP AG (1620MB)` 100% 双撞 `EP Dispatch` 与 `EP Combine`（10/10 命中）**，并在 L0 撞入 `KV-AG` |
| **Exp D4**<br>`exp_d4_native_dsv41_kvag_s2_64k_recomp` | `native_1step` + **`recompute=true`**<br>原生 `KV-AG=8`，`S2`, **`64K`** | 验证 64K 长文 + Block 重算下的显存压降与反向重算冲突形态 | **`2697.6 / 2686.6 ms`** | **`42.82 / 50.32 GiB`** | **24 对**（Step 4 & 5） | ✅ 64K 显存压降至 `42.82 / 50.32 GiB`（<55 GiB 红线）；前向 `eFSDP AG vs EP (480MB)` 5/5 重叠 `5.75~6.50 ms`，反向重算放大 `Dense/eFSDP AG vs EP`（11 次以上碰撞） |

> 注：未开重算时 `Exp D1/D2/D3`（`32K, B=2, mHC hc_mult=4`）激活占比较高，Alloc 达 `64.87~68.58 GiB`（超过原设计文档估算的 55 GiB 预估线，但仍在 96 GB HBM 安全范围内全程零 OOM）；开启 Block 重算后即便序列翻倍至 `64K`（`Exp D4`），峰值 Alloc 仍可压降至 **`42.82 GiB`**。

---

## 3. 各实验核心冲突实测明细（Step 4, Rank 0）

### Exp D1：串行无预取单跑基准（`P0_Serial_Ref`）与稀疏计算窗标定

在 `exp_d1_serial_dsv41_kvag_s2`（结合 `exp_d2/d3/d4` 零重叠实例）中筛选零跨组重叠（`overlap = 0`）的纯净通信实例与 `kernel_details.csv` 算子耗时，标定基准如下：

| 通信 / 计算算子 | 原语 / 通信域 | 单卡 UB 传输量 | 无冲突 `Transit`（范围 / 中位数） | 无冲突 `Elapse`（范围 / 中位数） |
| :--- | :---: | :---: | :---: | :---: |
| `KV-AG CP raw_kv / cmp1 (32K)` | `allGather` (`CP=8`) | `56.0 MB` | `0.19~0.51 ms`（`0.36 ms`, `exp_d1 s5 + d2/d3 L0`） | `0.21~0.80 ms`（`0.49 ms`） |
| `KV-AG CP index_k (32K, r=2 / r=1)` | `allGather` (`CP=8`) | `7.0 / 14.0 MB` | `0.03 / 0.05 ms` | `0.04 / 0.06 ms` |
| `KV-AG CP raw_kv / cmp1 (64K)` | `allGather` (`CP=8`) | `112.0 MB` | `0.35~2.38 ms`（`0.54 ms`, `exp_d4`） | `0.37~16.69 ms`（`0.57 ms`, 含偶发 Wait） |
| `KV-AG CP index_k (64K, r=2 / r=1)` | `allGather` (`CP=8`) | `14.0 / 28.0 MB` | `0.05~0.06 / 0.10 ms` | `0.06 / 0.11 ms` |
| `Dense FSDP AG` (`S2 / S3`) | `allGather` (`FSDP=8`) | `272.3~290.5 MB` | `0.86~0.94 ms`（`0.89 ms`, BWD `n=7`） | `0.95~1.03 ms`（`0.97 ms`） |
| `eFSDP AG` (`S2`, `32K`) | `allGather` (`eFSDP=4`) | `810.0 MB` | `6.13~7.06 ms`（`6.59 ms`） | `6.81~8.08 ms`（`7.44 ms`） |
| `EP AlltoAllV` (`32K / 64K`) | `alltoallv` (`EP=2`) | `240.0 / 480.0 MB` | `5.07~5.11 / 10.08~10.18 ms`（`5.09 / 10.17 ms`） | `5.27~5.31 / 10.57~10.87 ms`（`5.30 / 10.61 ms`） |
| `eFSDP RS` (`S2 / S3`, 含空余 Wait) | `reduceScatter` (`eFSDP=4`) | — | — | `17.83~20.35 ms` / `31.96~34.45 ms` |
| **`SparseFlashMla` 前向计算窗 (`32K`)** | `AI Core` (`6` 层) | — | — | **L0: `0.47 ms`** · **L1~L5: `3.23~3.31 ms`** |
| `QuantLightningIndexerV2` (`L1/L3/L5`) | `AI Core` (`3` 层) | — | — | `0.28~0.50 ms`（Metadata `0.20 ms`） |
| `Compressor` (`L1`, `32K`) | `AI Core` (`1` 层) | — | — | Fwd `0.23 ms` / Bwd `1.21 ms` |

> 注：在 `serial` 模式下，反向全部 6 层完全零跨组重叠（`overlap = 0`）；前向因 Host 异步发流仍存在少量 `eFSDP AG vs KV-AG` 与 `Dense AG vs EP` 抢跑重叠（Step 4 共 12 对），导致预取关闭后计算通信掩盖变差，稳态单步耗时（`1117.7 ms`）慢于 `Exp D2`（`1083.6 ms`）。同时实测证明：**`SparseFlashMla` 稀疏注意力计算窗仅 `0.47~3.31 ms`（L0 滑窗层不足 0.5 ms），远短于 `eFSDP AG`（`S2: ~7.4 ms`, `S3: ~14.9 ms`）**。

---

### Exp D2：`native_1step` + `KV-AG (CP=8)` + `S2 (1.13GB MoE, 32K)`（主力 S2 基线）

| 冲突阶段与算子对 | 命中频次 | 单次重叠时长 | 并发实测耗时 (`Transit / Elapse`) | 对比 `Exp D1` 无冲突基准劣化倍率 |
| :--- | :---: | :---: | :---: | :--- |
| **前向**：`Dense FSDP AG (272~286MB)` vs `KV-AG CP (56/28/14/7MB)` | **5/5 稳态层 100%**<br>(`56MB` ×6, `28MB` ×1, `14MB` ×1, `7MB` ×1) | `56MB`: `0.35~4.23 ms`<br>`28MB`: `2.20 ms`<br>`14/7MB`: `0.38/0.17 ms` | Dense AG: `3.45~4.90 / 4.68~10.26 ms` (med `4.17 / 7.27 ms`)<br>CP `56MB`: `0.33~1.57 / 0.35~4.23 ms` (med `0.70 / 0.99 ms`)<br>CP `14MB`: `0.23 / 0.38 ms`；CP `7MB`: `0.14 / 0.17 ms` | Dense AG `elapse` **`3.9×~8.6×`**（med **`6.0×~7.5×`**）<br>CP `56MB` `transit/elapse` med **`1.94× / 2.02×`**（max **`4.36× / 8.6×`**）<br>CP `14MB` **`3.8×~6.3×`**；CP `7MB` **`4.25×~4.67×`** |
| **前向**：`eFSDP AG (810MB)` vs `EP Dispatch (240MB)` | **5/5 稳态层 100%** | `0.69 ~ 1.18 ms` (med `0.98 ms`) | eFSDP AG: `6.33~7.30 / 6.94~8.41 ms` (med `6.56 / 7.29 ms`)<br>EP Dispatch: `5.10~5.17 / 5.46~6.12 ms` (med `5.12 / 5.60 ms`) | EP `elapse` **`1.03×~1.15×`**（部分掩盖，主要压力见 `S3`） |
| **反向**：`Dense FSDP AG (272~290MB)` vs `EP Combine Bwd (240MB)` | **6/6 层 100%** | `1.82 ~ 2.38 ms` (med `2.06 ms`) | Dense AG: `1.74~2.21 / 1.82~2.38 ms` (med `1.85 / 2.06 ms`)<br>EP Combine Bwd: `5.95~6.24 / 6.17~6.51 ms` (med `6.16 / 6.44 ms`) | Dense AG `elapse` **`1.88×~2.45×`**（med **`2.12×`**）<br>EP A2A `elapse` **`1.16×~1.23×`**（med **`1.22×`**） |
| **反向**：`eFSDP AG (810MB)` vs `EP Combine Bwd (240MB)` | **5/6 层** | `3.93 ~ 4.38 ms` (med `4.37 ms`) | eFSDP AG: `5.79~6.80 / 6.31~7.37 ms` (med `5.89 / 6.34 ms`) | 与 Dense AG 接力贯穿整个 EP Combine Bwd（`6.17~6.51 ms`） |
| **反向 (首层)**：`eFSDP AG (810MB)` vs `Dense RS` | 1 次 (`L5`) | `11.11 ms` (100% 重叠) | eFSDP AG: `13.08 / 14.12 ms`；Dense RS: `1.37 / 11.11 ms` | eFSDP AG 膨胀至 **`1.90×`**（`14.12 ms`） |

> 注：由于 `native_1step` 反向预取链由 `experts._pre_backward` 触发 `[layer[L-1], layer[L-1].experts]`，位于 `KV-AG` 反向 `reduceScatter` 之前约 30 ms，因此 **`Exp D2/D3` 中反向 `KV-AG RS` 与 `eFSDP RS` 错开未相撞**（与 `Qwen3Moe` 反向 `eFSDP RS vs Ulysses dOut A2A` 100% 相撞形成鲜明对比），冲突重心前移至**前向 `Dense AG vs KV-AG`（100% 命中）与前后向 `FSDP/eFSDP AG vs EP`**。

---

### Exp D3：`native_1step` + `KV-AG (CP=8)` + `S3 (2.26GB MoE, 32K)`（高压长拖尾基线）

| 冲突阶段与算子对 | 命中频次 | 单次重叠时长 | 并发实测耗时 (`Transit / Elapse`) | 对比无冲突基准劣化与现象 |
| :--- | :---: | :---: | :---: | :--- |
| **前向长拖尾双撞**：`eFSDP AG (1620MB)` vs `EP Dispatch & Combine (240MB)` | **10 次**（**5 稳态层 100% 双撞**） | Dispatch: `1.06~1.35 ms`<br>Combine: `2.59~3.97 ms`<br>单层累计 **`3.94~5.12 ms`** | eFSDP AG: `12.64~14.11 / 14.09~15.21 ms` (med `13.51 / 14.59 ms`)<br>EP A2A: `5.10~5.26 / 5.30~5.69 ms` (med `5.14 / 5.42 ms`) | 2.26 GB `eFSDP AG` 穿破中间计算窗，在单层内先撞 `EP Dispatch` 再撞 `EP Combine` |
| **前向 (`L0`)**：`eFSDP AG (1620MB)` vs `KV-AG CP (56MB)` | 1 次（Step 4 & Step 5 均命中） | Step 4: `0.51 ms`<br>Step 5: `6.48 ms` | Step 4: eFSDP `15.83 ms`, CP `0.20 / 0.51 ms`<br>Step 5: eFSDP `15.50 ms`, CP **`1.97 / 6.48 ms`** | 穿破 `L0` 短预处理窗口正面撞入 `raw_kv AG`，Step 5 造成 CP **`5.5× Transit / 13.2× Elapse`** 极端抖动 |
| **前向**：`Dense FSDP AG (272~286MB)` vs `KV-AG CP (56/28/14MB)` | **5/5 稳态层** | `56MB`: `0.72~2.99 ms`<br>`28MB`: `2.12 ms`<br>`14MB`: `0.09 ms` | Dense AG: `2.75~4.18 / 4.89~9.09 ms` (med `3.42 / 8.81 ms`)<br>CP `56MB`: `0.61~1.21 / 0.72~4.23 ms` (med `0.65 / 0.88 ms`) | Dense AG `elapse` **`4.0×~9.4×`**；CP `56MB` med `transit` **`1.81×`**（Step 5 max `1.63 / 4.23 ms`） |
| **反向**：`Dense AG (272~290MB)` + `eFSDP AG (1620MB)` vs `EP Combine Bwd (240MB)` | Dense: **6/6 层**<br>eFSDP: **5/6 层** | Dense: `1.80~3.21 ms`<br>eFSDP: `4.32~4.38 ms` | EP Combine Bwd: `5.97~6.59 / 6.19~7.54 ms` (med `6.47 / 6.72 ms`)<br>Dense AG: `1.75~2.99 / 1.80~3.21 ms` (med `2.11 / 2.33 ms`)<br>eFSDP AG: `12.26~12.67 / 13.47~13.89 ms` | EP Combine Bwd `elapse` **`1.17×~1.42×`**（med **`1.27×`**）；Dense AG `elapse` **`1.86×~3.31×`**（med **`2.40×`**） |
| **反向 (首层)**：`eFSDP AG (1620MB)` vs `Dense RS` | 1 次 (`L5`) | `11.50 ms` | eFSDP AG: `18.91 / 20.74 ms`；Dense RS: `1.24 / 11.50 ms` | `eFSDP AG` 拉长至 **`20.74 ms`** |

---

### Exp D4：`native_1step` + `KV-AG (CP=8)` + `S2` + `64K` + `recompute=true`

- **显存与吞吐**：`64K` 序列长度配合 `recompute_plan: {apply_modules: ["model.layers.{*}"], flatten_inputs: true, early_stop: false}` 稳定运行，峰值显存 **`42.82 / 50.32 GiB`**（相比 32K 非重算大幅下降 `23.1 GiB`），稳态单步耗时 **`2697.6 ms`**（Step 4 `2686.6 ms`）。
- **重算下的并发冲突特征**：
  - **前向 `eFSDP AG (810MB)` vs `EP Dispatch (480MB)`**：**5/5 稳态层 100% 命中**，由于 `64K` 下 `EP` 体量翻倍至 `480 MB`（`10.60 ms`），`eFSDP AG` 与 `EP Dispatch` 单次重叠长达 **`5.75~6.50 ms`（占 `eFSDP AG` 全长 `75.9%~100%`）**；而前向 `Dense AG` 因 `64K` `wq_a/wkv` GEMM 窗口变长（~4.2 ms），在 Step 4 避开了 `KV-AG`（仅 Step 5 出现 1 次 `Dense AG vs 112MB KV-AG` 与 1 次 `eFSDP AG vs 112MB KV-AG` 边缘撞车）。
  - **反向重算 `EP Combine/Dispatch (480MB)` vs `Dense AG` & `eFSDP AG`**：Block 重算使反向 `EP alltoallv (480MB)` 翻倍至 24 次、`Dense AG` 翻倍至 13 次、`KV-AG allGather` 重放 10 次。反向出现 **`Dense AG vs EP alltoallv`**（6 次，`ov = 2.01~10.64 ms`，`Dense AG` 最大拉长至 `17.75 ms`）、**`Dense AG vs EP allGather(0MB)`**（6 次，`ov = 0.16~2.33 ms`）及 **`eFSDP AG vs EP alltoallv`**（5 次，`ov = 0.38~3.51 ms`），将 `EP` 从 `10.61 ms` 推升至 `10.59~12.23 ms`（med `11.78 ms`）。

---

## 4. 总结：与 `Qwen3Moe`（Ulysses CP）对比及产物路径

### 4.1 综合结论（是否产生竞争 & 双模型互补特征）

| 对比维度 | `Qwen3Moe`（Phase 1 · `Ulysses CP=8`） | `DeepSeek-V4.1-Flash`（Phase 1.5 · 原生 `KV-AG CP=8`） |
| :--- | :--- | :--- |
| **是否产生基线通信竞争？** | ✅ **是**（反向 `1.70×~2.85×`，前向 S3 `2.04×~3.36×`） | ✅ **是**（前向 `Dense AG vs KV-AG` 高达 **`3.9×~8.6×` / `1.9×~8.6×`**，前向 `S3` `eFSDP AG` **10/10** 双撞 `EP`，反向 `Dense AG vs EP` **`1.9×~3.3×`**） |
| **最核心 CP 碰撞热点** | **反向 6 层 100% 命中 `eFSDP RS vs Ulysses dOut A2A`**（`1.70×~2.85×`） | **前向 5 稳态层 100% 命中 `Dense FSDP AG vs KV-AG`（含 Source 层 3× 连续 AG 串行受阻）** + `L0/S3` `eFSDP AG vs KV-AG` |
| **Attention 计算窗 vs `eFSDP AG`** | 稠密 GQA SDPA (`11~18 ms`) 可部分掩盖 S2，S3 拖尾 3 次撞 Ulysses | 真实稀疏 `SparseFlashMla` 仅 **`0.47~3.31 ms`**，无法掩盖 `eFSDP AG (7.4~15.2 ms)`，**S3 下 `eFSDP AG` 100% 双撞 `EP Dispatch + Combine`** |
| **反向 `EP Combine Bwd` 冲突** | 6 层 100% 撞 `Dense (RS+AG)`（EP 膨胀 `1.73×~1.89×`） | 6 层 100% 撞 `Dense AG + eFSDP AG`（EP 膨胀 `1.16×~1.42×`，Dense AG 膨胀 `1.88×~3.31×`） |

> **对 Phase 2 错峰调度的直接指导意义**：`DeepSeek-V4.1-Flash` 实测证明，仅关注 EP 或仅管反向 `RS` 无法解决 `KV-AG CP` 的主痛点——Phase 2 错峰门控必须同时覆盖 **① 前向 `Dense FSDP AG` 避让 `KV-AG (Source 3× / Reuse 1×)` 窗口** 与 **② 稀疏短计算窗下 `eFSDP AG` 避让 `EP Dispatch / Combine`**，以及 **`recompute=true` 下的重算期通信协同**。

### 4.2 产物路径与一键复现

- **脚本与配置**（零改动 `fsdp_turbo/` 核心）：
  - `/home/y00609984/code/FSDPTurbo/examples/comm_contention_8p/model_config_dsv41_s2.json`
  - `/home/y00609984/code/FSDPTurbo/examples/comm_contention_8p/model_config_dsv41_s3.json`
  - `/home/y00609984/code/FSDPTurbo/examples/comm_contention_8p/config_8p_dsv41_kvag_s2.yaml`
  - `/home/y00609984/code/FSDPTurbo/examples/comm_contention_8p/config_8p_dsv41_kvag_s3.yaml`
  - `/home/y00609984/code/FSDPTurbo/examples/comm_contention_8p/train_dsv41_contention_bench.py`
  - `/home/y00609984/code/FSDPTurbo/examples/comm_contention_8p/run_dsv41_contention_8p.sh`
- **日志与 Profiling Trace**：
  - 日志：`/home/y00609984/code/FSDPTurbo/output/comm_contention_8p/logs/exp_d{1,2,3,4}_*.log`
  - Trace：`/home/y00609984/code/FSDPTurbo/output/comm_contention_8p/profiles/exp_d{1,2,3,4}_*/`（每组含 8 卡完整 `ASCEND_PROFILER_OUTPUT/`）
- **实测报告**：
  - `/home/y00609984/code/fsdp_cp_contention/8卡950DT_DeepSeekV41_KVAG基线冲突实测报告.md`
- **一键复现命令**（容器 `ys_debug_fsdp` 内）：
  ```bash
  cd /home/y00609984/code/FSDPTurbo && bash examples/comm_contention_8p/run_dsv41_contention_8p.sh
  ```
