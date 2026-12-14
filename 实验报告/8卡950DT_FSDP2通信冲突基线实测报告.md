# 8 卡昇腾 950DT 原生 FSDP2 通信冲突基线实测报告（Ulysses CP & KV-AllGather CP）

## 1. 测试环境、模型配置与指标说明

- **硬件 / 软件**：8× Ascend 950DT（96 GB HBM / 机内 FullMesh UB）、PyTorch 2.10.0 + CANN 9.2.0、`FSDPTurbo`。
- **公共并行拓扑**：按[设计方案](../8卡950DT_FSDP2模拟训练与冲突构造设计方案.md)采用全维强冲突拓扑（`Dense FSDP=8`、`CP=8`、`eFSDP=4`、`EP=2`），开启独立通信域拆分与均衡路由，全程关闭所有错峰避让机制以忠实复现原生并发冲突。
- **双模型互补配置**：
  - **`Qwen3-MoE`（Phase 1 · 专职 `Ulysses CP`）**：6 层 20T 缩放（`H=10240`，`80 Q / 16 KV` GQA，`head_dim=128`，`d_ff=4096`，`top_k=2`，`S2`: 8 专家 / 每卡 `1.01 GB`，`S3`: 16 专家 / 每卡 `2.01 GB`，`B=2, S=32K`，关闭重算与优化器），走原生硬件因果注意力路径。
  - **`DeepSeek-V4.1-Flash`（Phase 1.5 · 专职 `KV-AllGather CP + 稀疏注意力`）**：6 层异构模型（剥离 Engram 与视觉塔：`dim=5120`，`64 头 / head_dim=512`，滑窗 `128`，稀疏 `index_topk=512`，压缩比 `[0, 2, 2, 1, 1, 1]`，6 层前向 `KV-AG` 次数 `L0:1×, L1:3×, L2:1×, L3:3×, L4:1×, L5:1×`，`1` 个共享专家，`top_k=6`，`S2: 32 专家 / 1.13 GB`，`S3: 64 专家 / 2.26 GB`，`B=2, S=32K / 64K`，关闭优化器）。
- **采集口径与指标说明**：每组运行 6 Steps，取第 4~5 步 Rank 0 稳态数据；无冲突基准仅统计零跨组重叠的纯净算子实例。文中 **`Transit`** 为扣除同步等待后的纯物理链路传输耗时，**`Elapse`** 为算子端到端总耗时（包含传输与流内/卡间同步等待）。

---

## 2. `Qwen3-MoE`（`Ulysses CP=8`）基线冲突实测（Phase 1 · `Exp 1~3`）

### 2.1 三组实验总览

| 实验 | 对应场景 | 测试目的 | 稳态平均 / Step 4 耗时 | 峰值 HBM (`Alloc/Resv`) | 跨流重叠对数 (`>0.05 ms`) | 验收结论 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp 1** | `Serial`（关前/反向预取）<br>Ulysses (`CP=8`)，`S2` (1GB) | 标定各集合通信算子的无冲突单跑基准耗时 | `990.5 / 980.3 ms` | `22.92 / 28.18 GiB` | 19 对 | ✅ 显存合规，成功标定无冲突基准（含反向纯净 Dense/eFSDP AG & EP） |
| **Exp 2** ⭐ | `Native 1-Step` 全链路预取<br>**Ulysses (`CP=8`)**，`S2` (1GB) | 观测 Ulysses A2A 下前反向与 `FSDP / eFSDP` 的并发冲突 | **`951.7 / 938.0 ms`** | `22.93 / 28.18 GiB` | **25 对** | ✅ 反向 6 层 100% 命中 `eFSDP RS vs Ulysses dOut A2A` 与 `Dense vs EP` |
| **Exp 3** ⭐ | `Native 1-Step` 全链路预取<br>**Ulysses (`CP=8`)**，**`S3` (2GB)** | 验证 `2GB` MoE 显存余量，观测长 `eFSDP AG/RS` 对 Ulysses 与 EP 的高压冲突 | `999.0 / 988.4 ms` | `27.70 / 34.55 GiB` | **36 对** | ✅ 远低于 96 GiB 红线；反向 `Ulysses dOut A2A` 膨胀至 **`2.49×~2.85×`**，前向 `eFSDP AG` 10 次撞 EP 并 3 次拖尾撞 Ulysses |

### 2.2 `Exp 1`：串行无预取单跑基准（Step 4, Rank 0）

筛选零跨组重叠的纯净通信实例（另由 `Exp 3` 反向零重叠实例补充 `S3 1440 MB` `eFSDP AG` 基准），标定无冲突单算子基准如下：

| 通信算子 | 通信原语 / 通信域 | 单卡 UB 传输量 | 无冲突 `Transit`（范围 / 中位数） | 无冲突 `Elapse`（范围 / 中位数） |
| :--- | :---: | :---: | :---: | :---: |
| `Ulysses A2A (Q/Out/dOut/dQ)` | `alltoall` (`CP=8`) | `140.0 MB` | `0.44~0.45 ms` (`0.45 ms`) | `0.53 ms` (`0.53 ms`) |
| `Ulysses A2A (K/V/dK/dV)` | `alltoall` (`CP=8`) | `28.0 MB` | `0.10~0.17 ms` (`0.13 ms`) | `0.11~0.18 ms` (`0.14 ms`) |
| `Dense FSDP AG` | `allGather` (`FSDP=8`) | `420.2 MB` | `1.30~1.31 ms` (`1.31 ms`) | `1.47~1.50 ms` (`1.48 ms`) |
| `eFSDP AG` (`S2` / `S3`) | `allGather` (`eFSDP=4`) | `720.0 / 1440.0 MB` | `5.05~5.09 / 10.11 ms` (`5.07 / 10.11 ms`) | `5.51~5.53 / 11.24 ms` (`5.52 / 11.24 ms`) |
| `EP AlltoAllV` | `alltoallv` (`EP=2`) | `160.0 MB` | `3.37~3.41 ms` (`3.39 ms`) | `3.50~3.55 ms` (`3.53 ms`) |
| `eFSDP RS` (`S2`) | `reduceScatter` (`eFSDP=4`) | `720.0 MB` | — | `11.88~11.94 ms` (`11.91 ms`, 含末段轻度重叠) |

> 注：在 `Serial` 模式下，关闭前反向预取导致计算与通信无法掩盖，单步稳态耗时（`990.5 ms`）反而高于 `Exp 2`（`951.7 ms`）。

### 2.3 `Exp 2`：`Ulysses (CP=8)` + `S2 (1GB MoE)` 并发冲突（主力 S2 基线）

| 冲突阶段与算子对 | 命中频次 | 单次重叠时长 | 并发实测耗时 (`Transit / Elapse`) | 对比 `Exp 1` 无冲突基准劣化倍率 |
| :--- | :---: | :---: | :---: | :--- |
| **反向**：`eFSDP RS (720MB)` vs `Ulysses dOut A2A (140MB)` | **6 层 100%** | `0.90 ~ 1.16 ms` | Ulysses dOut: `0.77~1.11 / 0.90~1.16 ms` (med `0.98 ms`)<br>eFSDP RS: `— / 12.02~12.29 ms` (med `12.16 ms`) | Ulysses dOut `elapse` **`1.70×~2.19×`**（med **`1.85×`**）<br>eFSDP RS **`+0.1~0.4 ms`** |
| **反向**：`Dense (RS + AG)` vs `EP Combine Bwd (160MB)` | **6 层 100%** | `Dense RS`: `3.63~4.51 ms`<br>`Dense AG`: `1.94~2.91 ms` | EP Combine Bwd: `6.21~6.53 / 6.36~6.66 ms` (med `6.52 ms`)<br>Dense AG (`420.2MB`): `2.30~2.44 / 2.44~2.60 ms` (med `2.56 ms`) | EP A2A `elapse` **`1.80×~1.89×`**（med **`1.85×`**）<br>Dense AG `elapse` **`1.65×~1.76×`**（med **`1.73×`**） |
| **前向**：`eFSDP AG (720MB)` vs `EP (160MB)` | 5 次 | `0.80 ~ 1.25 ms` | eFSDP AG: `5.69~6.64 / 6.57~7.77 ms` (med `7.00 ms`)<br>EP A2A: `3.42~3.46 / 3.60~3.82 ms` | eFSDP AG `elapse` **`1.19×~1.41×`**（med **`1.27×`**） |
| **前向**：`Dense AG (420.2MB)` vs `Ulysses Q A2A (140MB)` | 1 次 | `0.77 ms` | Ulysses Q: `0.91 / 0.95 ms`<br>Dense AG: `2.10 / 2.23 ms` | Ulysses Q `elapse` **`1.79×`**<br>Dense AG `elapse` **`1.51×`** |

### 2.4 `Exp 3`：`Ulysses (CP=8)` + `S3 (2GB MoE)` 高压长拖尾并发冲突

| 冲突阶段与算子对 | 命中频次 | 单次重叠时长 | 并发实测耗时 (`Transit / Elapse`) | 对比无冲突基准劣化倍率 |
| :--- | :---: | :---: | :---: | :--- |
| **反向**：`eFSDP RS (1440MB)` vs `Ulysses dOut A2A (140MB)` | **6 层 100%** | `1.32 ~ 1.51 ms` | Ulysses dOut: `1.29~1.44 / 1.32~1.51 ms` (med `1.39 ms`)<br>eFSDP RS: `— / 23.02~23.19 ms` (med `23.13 ms`) | Ulysses dOut `elapse` **`2.49×~2.85×`**（med **`2.62×`**） |
| **反向**：`Dense (RS + AG)` (+ `eFSDP AG` 边缘) vs `EP Combine Bwd (160MB)` | **6 层 100%**<br>(`eFSDP AG`: 5 次) | `Dense RS`: `2.54~3.35 ms`<br>`Dense AG`: `2.67~3.50 ms`<br>`eFSDP AG`: `0.33~0.73 ms` | EP Combine Bwd: `5.95~6.31 / 6.11~6.55 ms` (med `6.24 ms`)<br>Dense AG (`420.3MB`): `2.48~2.58 / 2.67~2.72 ms` (med `2.70 ms`)<br>eFSDP AG (`1440MB`): `10.27~10.35 / 11.34~11.45 ms` | EP A2A `elapse` **`1.73×~1.86×`**（med **`1.77×`**）<br>Dense AG `elapse` **`1.80×~1.84×`**（med **`1.82×`**） |
| **前向**：`eFSDP AG (1440MB)` vs `EP Dispatch & Combine (160MB)` | **10 次**（5 层双撞） | 单次 `0.75 ~ 3.59 ms`<br>单层累计 `1.73 ~ 4.64 ms` | eFSDP AG: `10.47~12.98 / 12.02~16.31 ms` (med `13.24 ms`)<br>EP A2A: `3.38~3.52 / 3.51~3.99 ms` | eFSDP AG `elapse` **`1.07×~1.45×`**（med **`1.18×`**） |
| **前向拖尾**：`eFSDP AG (1440MB)` vs `Ulysses Q/K/V A2A` | **3 次** (`140MB` ×1, `28MB` ×2) | `Q`: `1.08 ms`<br>`K/V`: `0.40 ~ 0.47 ms` | Ulysses Q (`140MB`): `1.00 / 1.08 ms`<br>Ulysses K/V (`28MB`): `0.35~0.47 / 0.40~0.47 ms`<br>eFSDP AG: `10.94 / 12.23 ms` | Ulysses Q **`2.04×`**<br>Ulysses K/V **`2.86×~3.36×`** |

---

## 3. `DeepSeek-V4.1-Flash`（`KV-AllGather CP=8`）基线冲突实测（Phase 1.5 · `Exp D1~D4`）

### 3.1 四组实验总览

| 实验 | 对应场景 | 测试目的 | 稳态平均 / Step 4 耗时 | 峰值 HBM (`Alloc/Resv`) | 跨流重叠对数 (`>0.05 ms`) | 验收结论 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp D1** | `Serial`（关前/反向预取）<br>原生 `KV-AG=8`，`S2` (1.13GB), `32K` | 标定 `KV-AG`、`EP(top_k=6)`、`Dense/eFSDP` 与 `SparseFlashMla` 无冲突基准 | `1117.7 / 1097.5 ms` | `64.87 / 71.23 GiB` | 12 对（Step 4）<br>18 对（Step 5） | ✅ 零 OOM，成功标定反向全零重叠单算子基准与前向纯净基准 |
| **Exp D2** ⭐ | `Native 1-Step` 全链路预取<br>原生 `KV-AG=8`，`S2` (1.13GB), `32K` | 观测 Source (`3×`) / Reuse (`1×`) 层前向 `Dense AG vs KV-AG`、前后向 `AG vs EP` 冲突 | **`1083.6 / 1078.3 ms`** | `65.92 / 71.23 GiB` | **27 对**（Step 4） | ✅ 前向 5 个稳态层 100% 命中 `Dense AG vs KV-AG`（**`3.9×~8.6×` / `1.9×~8.6×`**）与 `eFSDP AG vs EP Dispatch`；反向 6 层 100% 命中 `AG vs EP Combine Bwd` |
| **Exp D3** ⭐ | `Native 1-Step` 全链路预取<br>原生 `KV-AG=8`，**`S3` (2.26GB)**, `32K` | 压测 2.26 GB 长 `eFSDP AG` 在短稀疏计算窗下穿破窗口双撞 `EP` 与 `KV-AG` | `1154.6 / 1140.7 ms` | `68.58 / 77.32 GiB` | **31 对**（Step 4）<br>33 对（Step 5） | ✅ 零 OOM（96 GB 下余量 ~18.7 GiB）；**前向 5 个稳态层 `eFSDP AG` 100% 双撞 `EP Dispatch` 与 `EP Combine`（10/10 命中）**，并在 L0 撞入 `KV-AG` |
| **Exp D4** | `Native 1-Step` + **开启重算**<br>原生 `KV-AG=8`，`S2`, **`64K`** | 验证 64K 长文 + Block 重算下的显存压降与反向重算冲突形态 | **`2697.6 / 2686.6 ms`** | **`42.82 / 50.32 GiB`** | **24 对**（Step 4 & 5） | ✅ 64K 显存压降至 `42.82 / 50.32 GiB`；前向 `eFSDP AG vs EP (480MB)` 5/5 重叠 `5.75~6.50 ms`，反向重算放大 `Dense/eFSDP AG vs EP`（11 次以上碰撞） |

> 注：未开重算时 `Exp D1/D2/D3`（`32K`）Alloc 达 `64.87~68.58 GiB`（在 96 GB HBM 安全范围内零 OOM）；开启 Block 重算后即便序列翻倍至 `64K`（`Exp D4`），峰值 Alloc 仍可压降至 **`42.82 GiB`**。

### 3.2 `Exp D1`：串行无预取单跑基准与稀疏计算窗标定（Step 4, Rank 0）

| 通信 / 计算算子 | 原语 / 通信域 | 单卡 UB 传输量 | 无冲突 `Transit`（范围 / 中位数） | 无冲突 `Elapse`（范围 / 中位数） |
| :--- | :---: | :---: | :---: | :---: |
| `KV-AG CP raw_kv / cmp1 (32K)` | `allGather` (`CP=8`) | `56.0 MB` | `0.19~0.51 ms` (`0.36 ms`) | `0.21~0.80 ms` (`0.49 ms`) |
| `KV-AG CP index_k (32K, r=2 / r=1)` | `allGather` (`CP=8`) | `7.0 / 14.0 MB` | `0.03 / 0.05 ms` | `0.04 / 0.06 ms` |
| `KV-AG CP raw_kv / cmp1 (64K)` | `allGather` (`CP=8`) | `112.0 MB` | `0.35~2.38 ms` (`0.54 ms`) | `0.37~16.69 ms` (`0.57 ms`, 含偶发 Wait) |
| `KV-AG CP index_k (64K, r=2 / r=1)` | `allGather` (`CP=8`) | `14.0 / 28.0 MB` | `0.05~0.06 / 0.10 ms` | `0.06 / 0.11 ms` |
| `Dense FSDP AG` (`S2 / S3`) | `allGather` (`FSDP=8`) | `272.3~290.5 MB` | `0.86~0.94 ms` (`0.89 ms`) | `0.95~1.03 ms` (`0.97 ms`) |
| `eFSDP AG` (`S2`, `32K`) | `allGather` (`eFSDP=4`) | `810.0 MB` | `6.13~7.06 ms` (`6.59 ms`) | `6.81~8.08 ms` (`7.44 ms`) |
| `EP AlltoAllV` (`32K / 64K`) | `alltoallv` (`EP=2`) | `240.0 / 480.0 MB` | `5.07~5.11 / 10.08~10.18 ms` (`5.09 / 10.17 ms`) | `5.27~5.31 / 10.57~10.87 ms` (`5.30 / 10.61 ms`) |
| `eFSDP RS` (`S2 / S3`, 含空余 Wait) | `reduceScatter` (`eFSDP=4`) | — | — | `17.83~20.35 ms` / `31.96~34.45 ms` |
| **`SparseFlashMla` 前向计算窗 (`32K`)** | `AI Core` (`6` 层) | — | — | **L0: `0.47 ms`** · **L1~L5: `3.23~3.31 ms`** |
| `QuantLightningIndexerV2` (`L1/L3/L5`) | `AI Core` (`3` 层) | — | — | `0.28~0.50 ms`（Metadata `0.20 ms`） |
| `Compressor` (`L1`, `32K`) | `AI Core` (`1` 层) | — | — | Fwd `0.23 ms` / Bwd `1.21 ms` |

> 注：实测证明 **`SparseFlashMla` 稀疏注意力前向计算窗仅 `0.47~3.31 ms`（L0 滑窗层不足 0.5 ms），远短于 `eFSDP AG`（`S2: ~7.4 ms`, `S3: ~14.9 ms`）**。

### 3.3 `Exp D2`：`Native 1-Step` + `KV-AG (CP=8)` + `S2 (1.13GB MoE, 32K)`（主力 S2 基线）

| 冲突阶段与算子对 | 命中频次 | 单次重叠时长 | 并发实测耗时 (`Transit / Elapse`) | 对比 `Exp D1` 无冲突基准劣化倍率 |
| :--- | :---: | :---: | :---: | :--- |
| **前向**：`Dense FSDP AG (272~286MB)` vs `KV-AG CP (56/28/14/7MB)` | **5/5 稳态层 100%** | `56MB`: `0.35~4.23 ms`<br>`28MB`: `2.20 ms`<br>`14/7MB`: `0.38/0.17 ms` | Dense AG: `3.45~4.90 / 4.68~10.26 ms` (med `4.17 / 7.27 ms`)<br>CP `56MB`: `0.33~1.57 / 0.35~4.23 ms` (med `0.70 / 0.99 ms`)<br>CP `14MB`: `0.23 / 0.38 ms`；CP `7MB`: `0.14 / 0.17 ms` | Dense AG `elapse` **`3.9×~8.6×`**（med **`6.0×~7.5×`**）<br>CP `56MB` `transit/elapse` med **`1.94× / 2.02×`**（max **`4.36× / 8.6×`**）<br>CP `14MB` **`3.8×~6.3×`**；CP `7MB` **`4.25×~4.67×`** |
| **前向**：`eFSDP AG (810MB)` vs `EP Dispatch (240MB)` | **5/5 稳态层 100%** | `0.69 ~ 1.18 ms` (med `0.98 ms`) | eFSDP AG: `6.33~7.30 / 6.94~8.41 ms` (med `6.56 / 7.29 ms`)<br>EP Dispatch: `5.10~5.17 / 5.46~6.12 ms` (med `5.12 / 5.60 ms`) | EP `elapse` **`1.03×~1.15×`**（主要压力见 `S3`） |
| **反向**：`Dense FSDP AG (272~290MB)` vs `EP Combine Bwd (240MB)` | **6/6 层 100%** | `1.82 ~ 2.38 ms` (med `2.06 ms`) | Dense AG: `1.74~2.21 / 1.82~2.38 ms` (med `1.85 / 2.06 ms`)<br>EP Combine Bwd: `5.95~6.24 / 6.17~6.51 ms` (med `6.16 / 6.44 ms`) | Dense AG `elapse` **`1.88×~2.45×`**（med **`2.12×`**）<br>EP A2A `elapse` **`1.16×~1.23×`**（med **`1.22×`**） |
| **反向**：`eFSDP AG (810MB)` vs `EP Combine Bwd (240MB)` | **5/6 层** | `3.93 ~ 4.38 ms` (med `4.37 ms`) | eFSDP AG: `5.79~6.80 / 6.31~7.37 ms` (med `5.89 / 6.34 ms`) | 与 Dense AG 接力贯穿整个 EP Combine Bwd（`6.17~6.51 ms`） |
| **反向 (首层)**：`eFSDP AG (810MB)` vs `Dense RS` | 1 次 (`L5`) | `11.11 ms` (100% 重叠) | eFSDP AG: `13.08 / 14.12 ms`；Dense RS: `1.37 / 11.11 ms` | eFSDP AG 膨胀至 **`1.90×`**（`14.12 ms`） |

> 注：由于反向 `KV-AG RS` 与 `eFSDP RS` 在时间轴上自然错开未相撞，因此 `Exp D2/D3` 的冲突重心落在**前向 `Dense AG vs KV-AG`（100% 命中）与前后向 `FSDP/eFSDP AG vs EP`**。

### 3.4 `Exp D3`：`Native 1-Step` + `KV-AG (CP=8)` + `S3 (2.26GB MoE, 32K)`（高压长拖尾基线）

| 冲突阶段与算子对 | 命中频次 | 单次重叠时长 | 并发实测耗时 (`Transit / Elapse`) | 对比无冲突基准劣化与现象 |
| :--- | :---: | :---: | :---: | :--- |
| **前向长拖尾双撞**：`eFSDP AG (1620MB)` vs `EP Dispatch & Combine (240MB)` | **10 次**（**5 稳态层 100% 双撞**） | Dispatch: `1.06~1.35 ms`<br>Combine: `2.59~3.97 ms`<br>单层累计 **`3.94~5.12 ms`** | eFSDP AG: `12.64~14.11 / 14.09~15.21 ms` (med `13.51 / 14.59 ms`)<br>EP A2A: `5.10~5.26 / 5.30~5.69 ms` (med `5.14 / 5.42 ms`) | 2.26 GB `eFSDP AG` 穿破中间计算窗，在单层内先撞 `EP Dispatch` 再撞 `EP Combine` |
| **前向 (`L0`)**：`eFSDP AG (1620MB)` vs `KV-AG CP (56MB)` | 1 次（Step 4 & Step 5 均命中） | Step 4: `0.51 ms`<br>Step 5: `6.48 ms` | Step 4: eFSDP `15.83 ms`, CP `0.20 / 0.51 ms`<br>Step 5: eFSDP `15.50 ms`, CP **`1.97 / 6.48 ms`** | 穿破 `L0` 短预处理窗口正面撞入 `raw_kv AG`，Step 5 造成 CP **`5.5× Transit / 13.2× Elapse`** 极端抖动 |
| **前向**：`Dense FSDP AG (272~286MB)` vs `KV-AG CP (56/28/14MB)` | **5/5 稳态层** | `56MB`: `0.72~2.99 ms`<br>`28MB`: `2.12 ms`<br>`14MB`: `0.09 ms` | Dense AG: `2.75~4.18 / 4.89~9.09 ms` (med `3.42 / 8.81 ms`)<br>CP `56MB`: `0.61~1.21 / 0.72~4.23 ms` (med `0.65 / 0.88 ms`) | Dense AG `elapse` **`4.0×~9.4×`**；CP `56MB` med `transit` **`1.81×`**（Step 5 max `1.63 / 4.23 ms`） |
| **反向**：`Dense AG (272~290MB)` + `eFSDP AG (1620MB)` vs `EP Combine Bwd (240MB)` | Dense: **6/6 层**<br>eFSDP: **5/6 层** | Dense: `1.80~3.21 ms`<br>eFSDP: `4.32~4.38 ms` | EP Combine Bwd: `5.97~6.59 / 6.19~7.54 ms` (med `6.47 / 6.72 ms`)<br>Dense AG: `1.75~2.99 / 1.80~3.21 ms` (med `2.11 / 2.33 ms`)<br>eFSDP AG: `12.26~12.67 / 13.47~13.89 ms` | EP Combine Bwd `elapse` **`1.17×~1.42×`**（med **`1.27×`**）；Dense AG `elapse` **`1.86×~3.31×`**（med **`2.40×`**） |
| **反向 (首层)**：`eFSDP AG (1620MB)` vs `Dense RS` | 1 次 (`L5`) | `11.50 ms` | eFSDP AG: `18.91 / 20.74 ms`；Dense RS: `1.24 / 11.50 ms` | `eFSDP AG` 拉长至 **`20.74 ms`** |

### 3.5 `Exp D4`：`Native 1-Step` + `KV-AG (CP=8)` + `S2` + `64K` + 开启重算

- **显存与吞吐**：`64K` 序列配合激活重算稳定运行，峰值显存 **`42.82 / 50.32 GiB`**（相比 32K 非重算大幅下降 `23.1 GiB`），稳态单步耗时 **`2697.6 ms`**（Step 4 `2686.6 ms`）。
- **重算并发冲突特征**：
  - **前向 `eFSDP AG (810MB)` vs `EP Dispatch (480MB)`**：**5/5 稳态层 100% 命中**，由于 `64K` 下 `EP` 体量翻倍至 `480 MB`（`10.60 ms`），`eFSDP AG` 与 `EP Dispatch` 单次重叠长达 **`5.75~6.50 ms`（占 `eFSDP AG` 全长 `75.9%~100%`）**；
  - **反向重算 `EP` vs `Dense AG` & `eFSDP AG`**：重算使反向 `EP` 次数翻倍至 24 次、`Dense AG` 翻倍至 13 次、`KV-AG` 重放 10 次，引发 **`Dense AG vs EP`**（6 次，重叠 `2.01~10.64 ms`，`Dense AG` 最大拉长至 `17.75 ms`）及 **`eFSDP AG vs EP`**（5 次，重叠 `0.38~3.51 ms`），将 `EP` 从 `10.61 ms` 推升至 `10.59~12.23 ms`（med `11.78 ms`）。

---

## 4. 双模型基线冲突特征对比与核心结论

| 对比维度 | `Qwen3-MoE`（Phase 1 · `Ulysses CP=8`） | `DeepSeek-V4.1-Flash`（Phase 1.5 · 原生 `KV-AG CP=8`） |
| :--- | :--- | :--- |
| **是否产生基线通信竞争？** | ✅ **是**（反向 `1.70×~2.85×`，前向 S3 `2.04×~3.36×`） | ✅ **是**（前向 `Dense AG vs KV-AG` 高达 **`3.9×~8.6×` / `1.9×~8.6×`**，前向 `S3` `eFSDP AG` **10/10** 双撞 `EP`，反向 `Dense AG vs EP` **`1.9×~3.3×`**） |
| **最核心 CP 碰撞热点** | **反向 6 层 100% 命中 `eFSDP RS vs Ulysses dOut A2A`**（`1.70×~2.85×`） | **前向 5 稳态层 100% 命中 `Dense FSDP AG vs KV-AG`（含 Source 层 3× 连续 AG 串行受阻）** + `L0/S3` `eFSDP AG vs KV-AG` |
| **Attention 计算窗 vs `eFSDP AG`** | 稠密 GQA SDPA (`11~18 ms`) 可部分掩盖 S2，S3 拖尾 3 次撞 Ulysses | 真实稀疏 `SparseFlashMla` 仅 **`0.47~3.31 ms`**，无法掩盖 `eFSDP AG (7.4~15.2 ms)`，**S3 下 `eFSDP AG` 100% 双撞 `EP Dispatch + Combine`** |
| **反向 `EP Combine Bwd` 冲突** | 6 层 100% 撞 `Dense (RS+AG)`（EP 膨胀 `1.73×~1.89×`） | 6 层 100% 撞 `Dense AG + eFSDP AG`（EP 膨胀 `1.16×~1.42×`，Dense AG 膨胀 `1.88×~3.31×`） |

> **核心验收结论**：双模型互补基线均在 96 GB HBM 安全线内稳定复现了高倍率的跨流通信冲突——`Ulysses CP` 冲突重心在**反向 `eFSDP RS vs dOut A2A`** 与 **`Dense vs EP Combine Bwd`**；`DeepSeek-V4.1 KV-AG CP` 冲突重心则前移至**前向 `Dense AG vs KV-AG`（Source 3× / Reuse 1×）**、**短稀疏窗下 `eFSDP AG` 穿窗双撞 `EP`** 以及**重算期 `Bwd AG` 倒灌撞 `Recomp EP`**，为第二部分错峰调度提供了完整的同口径验证基准。

---

## 5. 复现脚本与执行指令

实验脚本与配置均收口在 `FSDPTurbo/examples/comm_contention_8p/`（输出默认写入 `FSDPTurbo/output/comm_contention_8p/{logs,profiles}/`）：

- **`Qwen3-MoE`（`Exp 1~3`）**：`run_contention_8p.sh`、`train_contention_bench.py`、`attention_utils.py`、`config_8p_ulysses_s{2,3}.yaml`、`model_config_20t_s{2,3}.json`
- **`DeepSeek-V4.1-Flash`（`Exp D1~D4`）**：`run_dsv41_contention_8p.sh`、`train_dsv41_contention_bench.py`、`config_8p_dsv41_kvag_s{2,3}.yaml`、`model_config_dsv41_s{2,3}.json`

在容器 `ys_debug_fsdp` 内的 `FSDPTurbo` 根目录执行：

```bash
cd /home/y00609984/code/FSDPTurbo

# 1. 复现 Qwen3-MoE Ulysses CP 基线（Exp 1~3 全量 / 指定子集）
bash examples/comm_contention_8p/run_contention_8p.sh
bash examples/comm_contention_8p/run_contention_8p.sh exp1 exp2

# 2. 复现 DeepSeek-V4.1-Flash KV-AG 稀疏基线（Exp D1~D4 全量 / 指定子集）
bash examples/comm_contention_8p/run_dsv41_contention_8p.sh
bash examples/comm_contention_8p/run_dsv41_contention_8p.sh exp_d1 exp_d2
```
