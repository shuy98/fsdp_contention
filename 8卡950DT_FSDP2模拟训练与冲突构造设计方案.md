# 8 卡昇腾 950DT 基于 FSDPTurbo 的原生 FSDP2 模拟训练与通信竞争构造设计方案

> **状态**：v3.1（**Phase 1 `Qwen3Moe` Ulysses CP 与 Phase 1.5 `DeepSeek-V4.1-Flash` 稀疏 KV-AG 基线冲突实测均已完成**，见 [8卡950DT_FSDP2通信冲突基线实测报告.md](实验报告/8卡950DT_FSDP2通信冲突基线实测报告.md)；**Phase 2 已完成首阶段（前向 AG 错峰底座）开发及实机验收**，见 [8卡950DT_M1前向AG错峰实测报告.md](实验报告/8卡950DT_M1前向AG错峰实测报告.md)，其余阶段按第 10 章里程碑推进）。

---

## 背景与问题挑战

### 背景介绍

- **多维并行叠加下的通信瓶颈**：万亿至 20T 级超大稀疏 MoE 模型（如 `DeepSeek-V4.1` 稀疏注意力架构、`Qwen3-MoE`）在昇腾 950DT 长序列（32K–64K+）训练中，需要同时开启 `Dense FSDP2 + eFSDP + EP + CP (KV-AllGather / Ulysses)` 多维混合并行。
- **共享 UB 物理链路并发劣化**：FSDP2 依赖独立异步通信流（`AG` / `RS`）与前反向计算重叠掩盖，但计算关键路径上的 `CP` 与 `EP` 同样共享机内高速 UB 链路；前期 Round 1 单算子压测已证实，共享物理链路并发会导致通信耗时膨胀 **`2.0×~2.4×`**，原生激进的异步预取/规约反而成为拖慢关键路径的性能瓶颈。
- **两阶段攻关思路**：为避免直接在百卡/千卡超节点集群高成本试错，本方案拆分为**第一部分（8 卡 950DT 高保真冲突构造与基线取证）**与**第二部分（面向 `FSDPTurbo` 的低侵入硬件 Event 门控错峰调度系统设计）**，在同框架同口径下实现冲突复现、错峰调度与量化验收闭环。

### 核心问题与工程挑战

1. **小规模 8 卡高保真复现超节点冲突的拓扑与算子失真挑战**：8 卡无 UB Switch 直连环境下，默认并行轴序极易落入 `eFSDP` 与 `CP` 物理链路零重叠的正交陷阱，且 1D Mesh 覆盖全卡时会复用全局通信域导致假串行；同时传统稠密 Attention 计算窗偏长，难以还原稀疏注意力短计算窗（`0.47~3.31 ms`）下长 `eFSDP AG` 拖尾二次撞入 `EP` 的生产级高压场景。
2. **前反向多维多流交织冲突与框架现有避让盲区**：原生 FSDP2 1 步预取下，前向 `Dense/eFSDP AG vs KV-AG/Ulysses/EP`、反向 `Bwd AG vs EP Combine Bwd`、反向 `eFSDP/Dense RS vs Ulysses dOut A2A / EP` 及跨通信域 `Dense RS vs eFSDP AG` 多点并发互抢（关键算子膨胀 **`1.7×~8.6×`**）；而 `FSDPTurbo` 主干仅有的 EP 局部避让开关尚不覆盖 **CP 感知、反向 `RS` 门控、稀疏短窗拆分与 Recompute 协同**。
3. **异步流「Future Event 失效悖论」与显存/零阻塞双重约束**：底层异步流要求记录事件在 Host 侧严格早于等待事件入队，若在层入口提前等待会被驱动视作无效操作导致抢跑，而 Host 侧阻塞同步又会破坏异步下发流水；同时反向延迟 `RS` 必须保证当场立即释放未切分 BF16 权重，严控 96 GB HBM 峰值不超红线。
4. **异构层、重算、通算融合算子与双平面集群的通用适配挑战**：需在不侵入模型代码的前提下，统一处理异构 CP 通信次数（Source `3×` / Reuse `1×` / Ulysses `3×`）、`Recompute=true` 阶段隔离与防 `Bwd AG` 异步倒灌、`MegaMoE / MC2 / Domino` 通算融合后中间 EP 锚点与纯 GMM 计算窗消失，以及未来 384+ 卡超节点中「共享 UB」与「跨超节点隔离 RoCE」双平面的自动分类放行。

---

# 第一部分：8 卡 950DT 模拟训练与通信冲突构造方案

## 1. 框架选型评估：为什么直接基于 `FSDPTurbo` 构造模拟实验？

### 1.1 `FSDPTurbo` vs 从零手写原生 PyTorch 脚本

**直接基于 `FSDPTurbo` 构造本轮 8 卡模拟实验**，核心评估如下：

| 评估维度 | 直接基于 `FSDPTurbo` | 从零手写独立 PyTorch 脚本 |
| :--- | :--- | :--- |
| **多维并行开箱即用** | 内置 FSDP2、eFSDP、EP（含均衡路由）与 Ulysses / KV-AllGather CP 等完整并行能力，通过配置即可切换 | 需重复实现大量自定义分布式通信、分片与梯度修正胶水代码 |
| **与错峰方案同口径衔接** | 基线构造与后续错峰调度同处一套生产框架，可直接做 **100% 同口径对比**，零迁移成本 | 独立脚本测完仍需迁回框架重抓基线 |
| **工程落地与风险可控** | 框架已提供通信压测范式与独立通信域拆分等基础能力，少量默认配置坑点（如正交拓扑、显式 Mask 开销）可在实验配置层规避，无需侵入框架核心 | 需从零排查各类底层框架与设备适配问题 |

### 1.2 双模型骨架选型分工：`DeepSeek-V4.1-Flash`（KV-AG + 稀疏）× `Qwen3-MoE`（Ulysses）

采用「双模型互补分工」而非单一模型硬套所有场景，以完整覆盖生产级冲突形态：

| 模型选项 | 核心职责与优势 | 局限 / 注意事项 | 结论 |
| :--- | :--- | :--- | :--- |
| **`DeepSeek-V4.1-Flash`** | **真实还原生产稀疏长文 KV-AG 场景**：原生支持 `KV-AllGather CP` 与昇腾 950DT 稀疏注意力融合算子，避免稠密模拟“Attention 计算窗偏长”的失真，真实还原稀疏短计算窗、异构层（Source `3×` / Reuse `1×`）与长 `eFSDP AG` 拖尾撞 `EP` 等痛点 | 原生不支持 Ulysses CP；模拟实验中剥离 Engram 表与视觉塔，聚焦纯文本长序列通信竞争 | ✅ **KV-AllGather CP + 稀疏注意力主力**（Phase 1.5） |
| **`Qwen3-MoE`** | **Ulysses CP 最纯净基线**：标准 `GQA + Sparse MoE` 结构纯净，走原生硬件因果注意力路径无额外算子噪声，专职覆盖 `Ulysses CP`（前反向双段 `All-to-All`）冲突取证与错峰验证 | 其 KV-AG 模式为稠密注意力、计算窗偏宽，故由 `DeepSeek-V4.1-Flash` 专职承接 KV-AG | ✅ **Ulysses CP 主力**（Phase 1 已完成） |

---

## 2. 8 卡非正交并行拓扑设计

### 2.1 通信域划分与冲突拓扑选型（避开正交通信链路）

`FSDPTurbo` 通过 3 组独立网格划分 Dense、专家与上下文通信域，在 8 卡（`TP=1`）下的排布规律如下：

1. **Dense 网格**：按 `FSDP` 切分全卡通信；
2. **专家网格**：`EP` 在最内层（相邻卡优先成组）、`eFSDP` 在外层（跨 `EP` 步长成组）；
3. **上下文网格**：`CP`（`KV-AllGather` 或 `Ulysses`）在最内层（连续卡成组）。

> **独立通信域拆分**：默认 1D Mesh 覆盖全卡时会复用全局通信域，导致 `Dense FSDP=8` 与 `CP=8` 同域串行。实验中需开启 `split_com_groups: true`，确保 `Dense FSDP`、`CP`、`eFSDP`、`EP` 拆分为 **4 个完全独立的 HCCL 通信域**，从而在硬件上真正并发抢占链路。

据此推演 8 卡直连环境下（以 Rank 0 为例，共 7 条直连 UB 链路对应卡 1~7）各并行配置的链路重叠情况：

| 拓扑方案 | 并行配置（8 卡，`TP=1`） | Rank 0 通信对端 | 物理 UB 链路冲突情况 | 结论 |
| :--- | :--- | :--- | :--- | :--- |
| **反例：正交无冲突** | `FSDP=8, EP=4, eFSDP=2, CP=2` | `EP`: 卡 1,2,3<br>`eFSDP`: 卡 4<br>`CP`: 卡 1 | **`eFSDP`（卡 4）与 `CP`（卡 1）完全不重合，物理零碰撞**；`Dense FSDP` 与 `CP`（1 条链路）、`EP`（3 条链路）重叠 | ❌ **无法复现 `eFSDP` 与 `CP` 冲突** |
| **主力场景：全维强冲突** ⭐ | **`FSDP=8, EP=2, eFSDP=4, CP=8`** | **`EP`: 卡 1**<br>**`eFSDP`: 卡 2,4,6**<br>**`CP`: 卡 1~7 全卡** | **`eFSDP` 全部 3 条链路（卡 2,4,6）100% 落入 `CP` 全卡范围**；同时 **`Dense FSDP` 覆盖全卡，与 `CP`（全部 7 条链路）和 `EP`（卡 1）100% 重叠** | ✅ **无需改框架，全维度强冲突** |
| **可选对照：局部冲突** | `FSDP=8, EP=2, eFSDP=4, CP=4` | `EP`: 卡 1<br>`eFSDP`: 卡 2,4,6<br>`CP`: 卡 1,2,3 | `eFSDP` 与 `CP` **仅在卡 2 一条链路重叠**（由单条慢链路拖慢同步通信）；`Dense FSDP` 与 `CP`（3 条）、`EP`（1 条）重叠 | ⚠️ 可撞车但对称性弱于全维强冲突 |
| **可选对照：高 EP 强冲突** | `FSDP=8, EP=4, eFSDP=2, CP=8` | `EP`: 卡 1,2,3<br>`eFSDP`: 卡 4<br>`CP`: 卡 1~7 全卡 | `eFSDP` 唯一链路（卡 4）与 `CP` 重叠；`Dense FSDP` 与 `CP`（7 条）及 `EP`（3 条）重叠 | ⚠️ `Dense vs EP` 更强，但 `eFSDP=2` 静态显存翻倍且单流带宽偏低 |

### 2.2 主力拓扑的物理链路与边界说明

```mermaid
flowchart LR
    subgraph EF0["eFSDP 组 0（偶数卡 · 3 链路）"]
        R0["Rank 0（前半专家 · S0）"]
        R2["Rank 2（前半专家 · S1）"]
        R4["Rank 4（前半专家 · S2）"]
        R6["Rank 6（前半专家 · S3）"]
    end
    subgraph EF1["eFSDP 组 1（奇数卡 · 3 链路）"]
        R1["Rank 1（后半专家 · S0）"]
        R3["Rank 3（后半专家 · S1）"]
        R5["Rank 5（后半专家 · S2）"]
        R7["Rank 7（后半专家 · S3）"]
    end
    subgraph GLOBAL["全局通信域（全卡 0~7）"]
        G1["Dense FSDP = 8（共享 7 条 UB 链路）"]
        G2["CP = 8（共享 7 条 UB 链路）"]
        G3["与左侧 eFSDP / EP 物理链路 100% 重叠"]
    end
    R0 <-->|"EP 0"| R1
    R2 <-->|"EP 1"| R3
    R4 <-->|"EP 2"| R5
    R6 <-->|"EP 3"| R7
    R1 ~~~ G1
    R3 ~~~ G2
    R5 ~~~ G3
```

**为什么「全维强冲突」配置是 8 卡模拟的最优解？**
1. **零改动覆盖核心碰撞面**：无需调整框架网格划分规则，仅通过配置即可同时构造 `Dense FSDP vs CP`（7 条链路满撞）、`eFSDP vs CP`（3 条链路 100% 满撞，木桶效应拖慢集合通信）与 `Dense FSDP vs EP`（物理链路 100% 重叠）三类核心物理链路竞争。
2. **显存与单流带宽对齐生产**：相比 `eFSDP=2`，`eFSDP=4` 使单卡专家静态权重与优化器显存减半，且 4 卡环带宽（`139 GB/s`）使 `1 GB` 专家 `AllGather` 裸耗时约 `5.4 ms`，贴近 20T 超节点单流实测水准。
3. **8 卡直连 FullMesh 的拓扑边界**：数学上满足 `EP × eFSDP = 8` 时，同一张卡的 `EP` 对端与 `eFSDP` 对端必然互斥（如 Rank 0 的卡 1 与卡 2,4,6 互不重合）。真实超节点中带 UB Switch 时，`EP` 与 `eFSDP` 会共享上行端口而碰撞；8 卡直连环境下由 `Dense FSDP=8 vs EP` 复现 FSDP 与 EP 的物理链路碰撞，并同步覆盖 `eFSDP RS vs EP` 对片内规约核与 HBM 带宽的竞争检验。

---

## 3. 20T 缩放双模型结构与参数设计

### 3.1 `Qwen3-MoE`（`Ulysses CP` 模拟配置）

专职覆盖 **`Ulysses CP`（`CP=8`）** 前反向双段 `All-to-All` 冲突场景，按 20T 单层宽度等比例缩放构造 6 层网络（`L1~L4` 构成 4 层连续稳态前反向流水），分为 `S2（单卡专家 1 GB 主力档）` 与 `S3（单卡专家 2 GB 高压拖尾档）` 两档：

| 结构维度 | `S2`（主力档） | `S3`（高压拖尾档） | 20T 外推对应与整除关系 |
| :--- | :---: | :---: | :--- |
| 网络层数 | `6` | `6` | `L1~L4` 为稳态流水区 |
| 隐藏层维度 ($H$) | `10240` | `10240` | **1:1 对齐 20T 宽度**，整除 `eFSDP=4` |
| 注意力头数（Q / KV） | `80` / `16` | `80` / `16` | 5:1 GQA（`head_dim=128`），整除 `CP=8`（每卡 `10 Q / 2 KV` 头） |
| 单专家中间维度 ($d_{ff}$) | `4096` | `4096` | **1:1 对齐 20T 单专家尺寸（`251.66 MB` BF16）**，整除 `eFSDP=4` |
| 路由专家数 / 每卡本地专家 | `8` / `4` | `16` / `8` | `EP=2` 下每卡本地专家权重 **`1.01 GB` (S2)** / **`2.01 GB` (S3)** |
| 激活专家数（Top-K） | `2`（可选 `4`） | `2`（可选 `4`） | 跨卡 EP 净流量稳定 **`168 MB`**（`~4.0 ms`） |
| 词表大小 | `32768` | `32768` | 缩小词表以控制 Embed/LM Head 显存占用，聚焦 6 层冲突 |
| 输入规模（Batch × 序列长度） | `2` × `32768` | `2` × `32768` | `CP=8` 下每卡 `4096` 序列长度，共 `8192` Tokens |

**核心通信与计算形态**：
- **Ulysses 通信形态**：单层前向包含 `Q/K/V`（约 `235 MB`）与 `Out`（约 `168 MB`）两段 `All-to-All`，反向对称产生两段梯度 `All-to-All`；注意力直走原生硬件因果掩码路径，避免显式大 Mask 带来的显存膨胀与耗时失真。
- **MoE 均衡负载**：采用固定均衡路由，确保 8 卡间 EP 通信量与计算窗稳定可复现。

### 3.2 `DeepSeek-V4.1-Flash`（`KV-AllGather CP + 稀疏注意力` 模拟配置）

专职承接 **`KV-AllGather CP + 稀疏注意力`** 场景，采用昇腾 950DT 原生稀疏融合算子（`SparseFlashMla` + 量化 Indexer + Compressor），消除稠密模拟“Attention 计算窗偏长”的失真，真实还原短稀疏计算窗下 `eFSDP AG` 拖尾撞入 `EP` 的生产痛点。

#### 3.2.1 6 层异构模型参数设计

在完整覆盖 DeepSeek-V4.1 全部真实层型的前提下，剥离 Engram 外挂表与视觉塔以聚焦纯文本长序列通信竞争：

| 结构维度 | `S2`（主力档） | `S3`（高压拖尾档） | 架构对齐与约束说明 |
| :--- | :---: | :---: | :--- |
| 网络层数 | `6` | `6` | 完整覆盖滑窗、压缩/非压缩 Source 与 Reuse 四类层型 |
| 隐藏层维度 ($H$) | `5120` | `5120` | 整除 `FSDP=8` 与 `eFSDP=4` |
| 注意力头数 / 头维度 | `64` / `512` | `64` / `512` | 对齐 950DT 稀疏 MLA 算子规格 |
| 滑窗大小 / 稀疏 Top-K | `128` / `512` | `128` / `512` | 每 Token 仅计算固定稀疏块，复杂度呈 $O(S)$ 线性 |
| 压缩比配置（逐层） | `[0, 2, 2, 1, 1, 1]` | `[0, 2, 2, 1, 1, 1]` | 覆盖纯滑窗（`0`）、2× 压缩稀疏（`2`）与非压缩稀疏（`1`） |
| 专家维度与共享专家 | `2304` / `1` 共享专家 | `2304` / `1` 共享专家 | 单专家权重约 `70.8 MB`；共享专家走 `Dense FSDP=8` |
| 路由专家数 / 每卡本地专家 | `32` / `16` | `64` / `32` | `EP=2` 下每卡本地专家权重 **`1.13 GB` (S2)** / **`2.26 GB` (S3)** |
| 激活专家数（Top-K） | `6` | `6` | 均衡路由下 `EP=2` 跨卡净流量 **`251.7 MB`**（`~6.0 ms`） |
| 词表与额外模块 | `32768`（纯文本） | `32768`（纯文本） | 剥离 Engram 表与视觉塔，聚焦核心层通信冲突 |
| 输入规模（Batch × 序列长度） | `2` × `32768`（加测 `65536`） | `2` × `32768` | `64K` 场景配合激活重算测试长文重算协同 |

#### 3.2.2 6 层异构前向 `KV-AllGather` 通信与计算特征

在 `KV-AllGather CP=8` 下，6 层进入稀疏注意力之前触发的 `KV-AllGather` 次数、通信体量（按 `B=2, S=32K / 64K`）及计算窗口特征如下：

| 层号 | 层角色 | 压缩比 | 前向 `KV-AG` 序列 | `KV-AG` 次数 / 体积 (`32K` / `64K`) | 注意力计算特点 |
| :---: | :--- | :---: | :--- | :---: | :--- |
| **L0** | 纯滑窗层（Sliding-only） | `0` | 滑窗 `raw_kv` | **1 次**（`64` / `128 MiB`） | 仅滑窗计算（极短计算窗） |
| **L1** | 2× 压缩 Full Source 层 | `2` | `raw_kv` → `index_k` → `compress_kv` | **3 次**（`104` / `208 MiB`） | Compressor + Indexer + 稀疏 MLA |
| **L2** | 2× 压缩 Full Reuse 层 | `2` | 滑窗 `raw_kv`（复用 L1 压缩 KV 与索引） | **1 次**（`64` / `128 MiB`） | 无 Indexer，仅稀疏 MLA（极短计算窗） |
| **L3** | 1× 非压缩 Candidate Source 层 | `1` | `raw_kv` → `index_k` → `compress_kv` | **3 次**（`144` / `288 MiB`） | Indexer（生成候选块）+ 稀疏 MLA |
| **L4** | 1× 非压缩 Full Reuse 层 | `1` | 滑窗 `raw_kv`（复用 L3 压缩 KV 与索引） | **1 次**（`64` / `128 MiB`） | 无 Indexer，仅稀疏 MLA（极短计算窗） |
| **L5** | KV Reuse + 候选消费层 | `1` | 滑窗 `raw_kv`（复用 L3 压缩 KV 与候选块） | **1 次**（`64` / `128 MiB`） | 稀疏 Indexer + 稀疏 MLA |

> **关键机制特征**：在 `DeepSeek-V4.1` BSND CP 下，**Reuse 层并非 0 次 `KV-AG`**——每层仍需为本地滑窗执行 **1 次 `KV-AG`**，而 Source 层则会串行触发 **3 次 `KV-AG`**（`raw_kv → index_k → compress_kv`）。同时，由于稀疏注意力仅计算 `128 + 512` 个稀疏位置，**L0 / L2 / L4 等无 Indexer 的层前向计算窗口极短**，在 `S2` / `S3` 档位下极易把 `eFSDP AG` 拖尾直接撞入本层 `EP Dispatch`，从而真实复现生产级稀疏长文二次冲突。

---

## 4. 基线实验设计与验收标准

### 4.1 基线对照组设计

为在零错峰条件下精确标定单算子基准并复现多维并发冲突，基线实验设置以下三类预取对照形态（均保持框架既有 EP/CP 错峰开关关闭）：

- **`Serial` 无预取对照**：显式关闭前向与反向权重预取，用于标定单算子无竞争基准耗时；
- **`Native 1-Step` 原生全链路预取（主力冲突基线）**：按原生 FSDP2 标准 1 步流水将 Dense FSDP 与 eFSDP 纳入完整前/反向预取链，真实触发前向 `AG vs CP/EP`、反向 `Bwd AG vs EP Combine Bwd` 及 `RS vs CP/EP` 并发碰撞；
- **`Custom Hook` 形态对照（可选）**：采用框架 `custom` 嵌套钩子与同层全量预取形态，用于对比不同预取粒度下的碰撞与重算行为。

### 4.2 分阶段实验矩阵

- **Phase 1：`Qwen3-MoE`（专职 `Ulysses CP` 基线 · 已完成）**

| 实验编号 | 模型与预取模式 | 并行拓扑 | CP 模式 | 规模档位 | 观测目标与完成结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp 1** | `Qwen3-MoE` · `Serial`（关预取） | 全维强冲突 | `ulysses` (`CP=8`) | `S2` (1GB) | ✅ 已完成：标定无冲突单算子基准 |
| **Exp 2** ⭐ | `Qwen3-MoE` · `Native 1-Step` | 全维强冲突 | `ulysses` (`CP=8`) | `S2` (1GB) | ✅ 已完成：反向 6 层 100% 命中 `eFSDP RS vs Ulysses dOut A2A`（`1.70×~2.19×`）与 `Dense vs EP Combine Bwd`（`1.80×~1.89×`） |
| **Exp 3** ⭐ | `Qwen3-MoE` · `Native 1-Step` | 全维强冲突 | `ulysses` (`CP=8`) | `S3` (2GB) | ✅ 已完成：反向 `Ulysses dOut A2A` 膨胀 `2.49×~2.85×`，前向 `eFSDP AG` 拖尾撞 `EP` 与 `Ulysses A2A`（`2.04×~3.36×`） |

- **Phase 1.5：`DeepSeek-V4.1-Flash`（专职 `KV-AllGather CP + 稀疏注意力` 基线 · 已完成）**

| 实验编号 | 模型与预取模式 | 并行拓扑 | CP 与稀疏模式 | 规模 / 序列 / 重算 | 观测目标与完成结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp D1** | `DS-V4.1` · `Serial`（关预取） | 全维强冲突 | `KV-AG=8` + 稀疏 MLA | `S2` (1.13GB) / `32K` / 无重算 | ✅ 已完成：标定稀疏注意力、Source/Reuse `KV-AG`、`EP` 与 `Dense/eFSDP` 无冲突基准 |
| **Exp D2** ⭐ | `DS-V4.1` · `Native 1-Step` | 全维强冲突 | `KV-AG=8` + 稀疏 MLA | `S2` (1.13GB) / `32K` / 无重算 | ✅ 已完成：前向稳态层 100% 命中 `Dense AG vs KV-AG`（`3.9×~8.6×`）与 `eFSDP AG vs EP`；反向命中 `AG vs EP Combine Bwd` |
| **Exp D3** ⭐ | `DS-V4.1` · `Native 1-Step` | 全维强冲突 | `KV-AG=8` + 稀疏 MLA | **`S3` (2.26GB)** / `32K` / 无重算 | ✅ 已完成：`eFSDP AG` 穿破短稀疏窗 100% 双撞 `EP Dispatch/Combine` 并撞入 `KV-AG` |
| **Exp D4** | `DS-V4.1` · `Native 1-Step` | 全维强冲突 | `KV-AG=8` + 稀疏 MLA | `S2` (1.13GB) / **`64K`** / **开启重算** | ✅ 已完成：验证 64K 显存压降，复现重算期 `Bwd AG` 倒灌撞 `Recomp EP` 放大效应 |

### 4.3 验收标准

1. **显存合规**：`S2` / `S3` 各档位及 `64K` 重算场景峰值 HBM 安全控制在 96 GB 红线以内，全程零 OOM；
2. **真并发校验**：Ascend Profiler Trace 中 FSDP2 通信流（`AG` / `RS`）与主计算流上的 `CP` / `EP` 集合通信在时间轴上真实并发重叠（Overlap > 50%）；
3. **冲突显著可量化**：对比 `Serial` 与 `Native 1-Step`，稳态层核心 `CP` / `EP` 算子碰撞膨胀达到 **`1.6×~2.0×+`** 且稳定可复现，为第二部分错峰调度系统提供同口径验收基准。

---

# 第二部分：适配 `FSDPTurbo` 框架的通信错峰调度系统设计

> **设计目标**：在第一部分 8 卡基线实验完成冲突取证后，将「平面感知 + 硬件 Event 门控错峰调度」以**低侵入、高内聚、零模型耦合**的方式集成进 `FSDPTurbo` 分布式调度层，覆盖前向权重预取（`AG`）与反向双流分离（`Bwd AG` / `Bwd RS`）全流程。

---

## 5. 总体系统架构设计

### 5.1 设计原则与模块边界

错峰调度子系统统一收口于分布式调度层（`comm_stagger` 模块），遵循四项架构边界原则：

- **高内聚低耦合**：仅与配置层及分布式并行子模块交互，不依赖显存优化、量化或训练循环等其他业务模块；
- **零模型耦合**：绝不侵入或依赖具体模型定义，异构层通信差异全部通过通用配置或接口元信息表达；
- **设备无关抽象**：跨流事件记录与等待全部采用统一的通用加速器流/事件抽象，无特定硬件后端硬编码；
- **关闭即零开销**：错峰开关关闭时仅通过单次布尔判断直接透传原路径，对现有训练与基线实验 **0 副作用**。

### 5.2 系统分层架构图

```mermaid
flowchart TB
    subgraph CFG["1. 配置与校验层"]
        C1["全局分布式配置与参数校验"]
        C2["错峰开关、策略与层参数配置"]
        C1 --> C2
    end

    subgraph ORCH["2. 顶层装配层"]
        O1["框架初始化装配入口"]
        O2["通信平面分类器 (识别共享 UB 与隔离平面)"]
        O3["逐层错峰计划构建器 (生成前后向锚点与优先级表)"]
        O1 --> O2
        O1 --> O3
    end

    subgraph CORE["3. 错峰调度核心 (comm_stagger)"]
        S1["错峰调度协调器 (事件总线与任务队列)"]
        S2["执行阶段栈 (跟踪前向 / 重算 / 反向状态)"]
        S3["延迟预取队列 (按锚点暂存 AG 任务)"]
        S4["延迟规约队列 (按锚点暂存 RS 任务)"]
        S1 --- S2
        S1 --- S3
        S1 --- S4
    end

    subgraph EMIT["4. 信号发射侧 (CP / EP 集合通信出口)"]
        E1["Ulysses CP 通信出口 (前反向 A2A 与重算计数)"]
        E2["KV-AllGather 通信出口 (末次 KV-AG 与重算触发)"]
        E3["EP 通信出口 (Combine / Dispatch / 融合 MoE 触发)"]
    end

    subgraph CONS["5. 门控消费侧 (FSDP 状态与参数组)"]
        G1["FSDP 状态拦截器 (拦截激进预取与步末兜底排空)"]
        G2["FSDP 参数组门控 (注入 AG 等待事件与立即释放权重并暂存 RS)"]
    end

    subgraph HW["6. 设备硬件执行层 (零 Host 阻塞)"]
        H1["主计算流 (计算 + CP/EP + 记录事件)"]
        H2["AllGather 流 (等待门控事件后下发 AG)"]
        H3["ReduceScatter 流 (等待梯度与锚点事件后下发 RS)"]
        H1 -. "Hardware Event Signal" .-> H2
        H1 -. "Hardware Event Signal" .-> H3
    end

    C2 --> O1
    O2 --> S1
    O3 --> S1
    EMIT -- "记录事件并通知协调器" --> S1
    S1 -- "按优先级回调释放 AG / RS" --> CONS
    G1 --> G2
    EMIT --> H1
    G2 --> H2
    G2 --> H3
```

### 5.3 基于主干能力增量演进与双后端兼容

`FSDPTurbo` 主干已具备层—专家单元映射、隐式反向预取禁闭、前向 EP 结束事件记录及反向重算阶段识别等基础能力。错峰系统直接复用主干既有基础设施做增量演进，同时兼容 `native` 与 `custom` 双 FSDP 后端：

1. **能力增量对比（对比主干现有两个局部 EP 开关）**：

| 维度 | 主干现有局部能力 | `comm_stagger` 增量扩展 |
| :--- | :--- | :--- |
| **前向 `AG` 错峰** | 仅支持等待上一层 `EP Combine` | 保留对上一层 `EP Combine` 的等待，新增 **CP 出口门控**与**可选拆分 `eFSDP AG` 至 `MoE` 计算窗**（防稀疏短窗拖尾撞 `EP`） |
| **反向 `AG` 错峰** | 仅支持固定推迟到 `EP Dispatch Bwd` 后（限 `native`） | 扩展为策略可配（`auto` / `ep_combine` / `moe_input`）：含 CP 场景优先放到 **`EP Combine Bwd` 后**吃 `MoE GEMM` 窗；无 CP 或融合 MoE 场景支持推迟至 `MoE` 反向之后 |
| **反向 `RS` 错峰** | ❌ **空白** | **核心增量**：对 `Dense RS` 与 `eFSDP RS` 实施**双 Event 门控**（数据就绪 + 锚点避让），消除反向 `RS` 与 `Ulysses dOut A2A` / `EP` 的碰撞 |
| **Recompute 与平面感知** | ❌ **空白** | **核心增量**：自动识别重算阶段并顺移 `RS` 锚点；自动区分共享 UB 与跨超节点隔离平面，隔离平面自动放行抢跑 |

2. **`native` 与 `custom` 双后端支持策略**：
   - **前向 / 反向 `AG` 门控（后端无关）**：统一在目标参数组发起异步 `unshard` 时向 `all_gather_stream` 注入硬件等待事件，天然同时支持 `native` 与 `custom`；
   - **反向 `RS` 门控（双后端分级支持）**：
     - **`custom` 模式（零额外权重驻留）**：反向梯度算完后**先立即释放 BF16 未切分权重**，仅将 `ReduceScatter` 通信封装为延迟任务挂到目标锚点；
     - **`native` 模式（全兼容兜底）**：在未达锚点前整体暂存参数组反向规约步骤，待锚点到达或步末兜底时再注入门控事件并执行原规约流程（权重随梯度多驻留数毫秒，96 GB HBM 裕度充足）。
3. **配置互斥与零干扰**：`comm_stagger.enabled: false` 时主干原有开关按原逻辑 100% 透传；启用 `comm_stagger` 时集中校验与零散开关互斥，由协调器统一接管全部 `AG` / `RS` 门控。

---

## 6. 核心调度机制：如何做到「零 Host 阻塞」的跨流等待？

### 6.1 底层约束：「Future Event（未来事件）」失效悖论

在 CUDA 与昇腾 CANN 异步流模型中，存在一条硬件铁律：

> **Host 侧下发顺序铁律**：生产者流上的事件记录（`record`）**必须在 Host 侧严格早于**消费者流上的事件等待（`wait_event`）入队。

若沿用原生 FSDP2 的习惯——在 `Layer L` 入口就立刻触发 `Layer L+1` 预取并让 `all_gather_stream` 去等待尚未入队的 `CP_L` 完成事件——此时 Python 主线程尚未执行到 `CP_L`，该事件尚未被记录，底层驱动会将其视作无效等待（No-Op），导致 `FSDP AG` 立刻抢跑并撞死 `CP_L`。

### 6.2 正确解：「Host 侧延迟下发 + Device 侧硬件门控」

核心范式是**将 FSDP2 的任务入队时机后移到锚点通信刚完成 Host 入队的微秒瞬间**，借助硬件 `Event` 实现设备端精确挂起与零 Host 阻塞：

1. **零 Host 阻塞流水**：
   - Python 主线程始终保持高速异步向设备任务队列下发算子，**全程不执行任何 Host 侧阻塞同步**；
   - `CP_L` 刚完成 Host 入队时，立即在 `compute_stream` 尾部压入轻量记录事件，并在数微秒内把 `L+1` 的 `WaitEvent + AllGather` 压入 `all_gather_stream` 队列；
   - 主线程随即继续下发 `FlashAttention_L`，NPU 硬件调度器在设备端精确挂起 `all_gather_stream`，待 `CP_L` 硬件执行完毕的同一微秒自动唤醒预取流。
2. **反向 `RS` 满足「立即释放权重 + 双 Event 门控」**：
   - 当某层参数梯度计算完成后，**先立即释放本层 `1~2 GB` 未切分 BF16 权重**，绝不因延迟 `RS` 滞留权重显存；
   - 随后在 `compute_stream` 记录梯度就绪事件 `ev_wgrad_ready`，并将规约任务暂存至反向目标锚点；
   - 待目标锚点（如 `EP Disp Bwd`、重算 `KV-AG` 或 `Ulysses CP Bwd #1`）完成 Host 入队并记录 `ev_anchor` 时，向 `reduce_scatter_stream` 同时注入 `wait_event(ev_wgrad_ready)`（数据依赖）与 `wait_event(ev_anchor)`（错峰门控），随后发射 `ReduceScatter`。

### 6.3 前向跨流 Event 门控握手时序图

```mermaid
sequenceDiagram
    autonumber
    participant Host as Python Host 线程
    participant Comp as compute_stream (计算 + CP/EP)
    participant Coord as CommStaggerCoordinator
    participant AG as all_gather_stream
    participant HW as Ascend Device 硬件调度器

    Note over Host,HW: 进入 Layer L 前向 (L 权重已就绪，预取 Layer L+1)
    Host->>Coord: Layer L 入口拦截原生激进预取
    Coord->>Coord: 查表属于共享 UB 平面且含 CP 通信
    Coord->>Coord: 暂存 [Attn_L+1, Shared_L+1, MoE_L+1] 预取任务至 FWD_CP_PRIMARY_DONE

    Host->>Comp: 下发 QKV_L GEMM (异步入队)
    Host->>Comp: 下发 CP_L 末次通信 (KV-AG 或 Ulysses V A2A，异步入队)
    Host->>Comp: 记录事件 ev_cp1 到 compute_stream
    Host->>Coord: 通知完成 (L, FWD_CP_PRIMARY_DONE, ev_cp1)

    Note over Host,AG: 仅耗时数微秒 · 零 Host 阻塞
    Coord->>AG: 注入 wait_event(ev_cp1)
    Coord->>AG: 按序下发预取: 1.Attn_L+1 -> 2.Shared_L+1 -> 3.MoE_L+1
    Host->>Comp: 继续下发 FlashAttn_L (纯计算黄金空窗)

    Note over Comp,HW: ===== NPU 硬件真实并发执行时间轴 =====
    HW->>Comp: 执行 QKV_L -> 执行 CP_L (独占 100% UB 带宽)
    HW-->>AG: 硬件挂起等待 ev_cp1 (0 UB 流量 · 0 竞争)
    Comp-->>HW: CP_L 硬件完成 -> 触发 ev_cp1
    par 完美错峰重叠执行
        HW->>Comp: 立即执行 FlashAttn_L (AI Core 满载)
    and
        HW->>AG: 瞬间唤醒，依次执行 Attn_L+1 -> Shared_L+1 -> MoE_L+1 AG
    end
```

### 6.4 反向 AG / RS 双流分离错峰握手时序图

```mermaid
sequenceDiagram
    autonumber
    participant Host as Python Host 线程
    participant Comp as compute_stream (反向计算 + EP/CP)
    participant Coord as CommStaggerCoordinator
    participant AG as all_gather_stream (预取 L-1)
    participant RS as reduce_scatter_stream (规约 L 梯度)

    Note over Host,RS: 进入 Layer L 反向 (EP Comb -> MoE GEMM -> EP Disp -> Attn -> CP Bwd)
    Host->>Comp: 下发 EP_L Combine Bwd A2A
    Host->>Comp: 记录事件 ev_comb 到 compute_stream
    Host->>Coord: 通知完成 (L, BWD_EP_COMBINE_DONE, ev_comb)
    Coord->>AG: wait_event(ev_comb) -> 按序下发: 1.MoE_L-1 AG -> 2.Dense_L-1 AG
    Note right of AG: 精准吃满窗口 1 (MoE_L GEMM Bwd · 2x 计算窗)

    Host->>Comp: 下发 MoE_L GroupedGEMM Bwd (产出梯度)
    Host->>Coord: MoE_L 梯度就绪: 立即释放权重并记录 ev_wgrad
    Coord->>Coord: 暂存 MoE_L RS 任务挂载到目标反向锚点

    Host->>Comp: 下发 EP_L Dispatch Bwd A2A (无 RS 抢占)
    alt 无重算 & KV-AG (KV 已保留)
        Host->>Comp: 记录 ev_ep_disp 到 compute_stream
        Host->>Coord: 通知完成 (L, BWD_EP_DISPATCH_DONE, ev_ep_disp)
    else 开启重算 (Recompute KV-AG)
        Host->>Comp: 下发重算 KV-AG 并记录 ev_recomp
        Host->>Coord: 通知完成 (L, BWD_RECOMP_CP_DONE, ev_recomp)
    else Ulysses CP 反向 (2x A2A)
        Host->>Comp: 下发 Gate+O Bwd -> CP Bwd A2A #1 并记录 ev_cp_bwd1
        Host->>Coord: 通知完成 (L, BWD_CP_PRIMARY_DONE, ev_cp_bwd1)
    end

    Coord->>RS: wait_event(ev_wgrad) + wait_event(ev_anchor)
    Coord->>RS: 下发 MoE_L 梯度 ReduceScatter
    Host->>Comp: 下发 Attn_L Bwd (纯计算 2.5x 巨窗，与 RS 完美并发)
    Note over AG,RS: AG 与 RS 走独立流且落入不同计算窗，全程零互抢、零撞 EP/CP
```

> **HCCL 通信域流视角与关键实现约束**：
> 1. **PyTorch 逻辑流 vs HCCL 通信域流两层映射**：上层 FSDP2 将 `AG` 与 `RS` 拆为两条逻辑流，而底层 HCCL 则按通信域将 `Dense FSDP` 与 `eFSDP` 各自汇为单流。因此：① 同域 `eFSDP AG` 与 `eFSDP RS` 会在底层排队（需通过窗口 1 与窗口 2 错窗才不互堵）；② `Dense AG` 与 `eFSDP AG` 共用一条逻辑流天然串行；③ **`Dense_L RS`（逻辑 RS 流 / Dense 域）与 `eFSDP AG`（逻辑 AG 流 / eFSDP 域）两层均隔离，可真并发互抢**（实测可导致 `eFSDP AG` 膨胀 `1.90×`）。
> 2. **`Dense_L RS → Bwd AG` 单 Event 接力防跨域互抢**：共享 UB 平面下，当 `BWD_EP_COMBINE_DONE(L-1)` 触发时，**先放行 `Dense_L RS`（~1.5 ms）并在规约流记录 `ev_dense_rs`，再由预取流等待 `ev_dense_rs` 后接力放行 `[eFSDP AG (L-2), Dense AG (L-2)]`**（末层步末排空），确保全轴任意时刻共享 UB 仅 1 个集合通信在运行。
> 3. **内外层反向顺序接管**：由于外层 Dense 模块嵌套包裹内层 Experts，反向会先进入外层再进入内层，需同时拦截外层与内层的反向预取并统一绑定至 `BWD_EP_COMBINE_DONE(L)`。
> 4. **Host 同步点与异步通信打点铁律**：前向 EP 预处理包含 Host 同步点，前向 `DeferredPrefetchTask` 须在 `CP_L` 出口即刻入队；若通信算子以异步方式发射，**必须在等待通信算子同步回流之后才允许记录事件**。

### 6.5 全场景冲突 vs 错峰优化前后对比流水图

同轴对比「默认并发（冲突基线）」与「错峰优化后（Event 门控）」在硬件流上的执行时序：

> **图内编号索引**：图中涉及的基线实验编号（`Exp 2/3`、`Exp D2/D4` 等）详见 [第 4.2 节（分阶段实验矩阵）](#42-分阶段实验矩阵)；错峰里程碑编号（`M1`~`M5`）详见 [第 10.2 节（里程碑规划与验证矩阵）](#102-m1--m6-里程碑规划与验证矩阵)（速查：`M1` 前向 AG 错峰、`M2` 反向 AG 错峰、`M3` 反向 RS 门控、`M4` 前向 `eFSDP` 拆窗、`M5` 重算协同）。

1. **场景一：前向 `KV-AllGather CP` + 稀疏短计算窗（`DeepSeek-V4.1`）**

   ![前向 KV-AG CP 冲突 vs 错峰流水图](figures/fig1_fwd_kvag_stagger.svg)

   - **要点**：前向错峰等到本层末次 `KV-AG` 完成后放行 `Dense_{L+1} AG` 吃稀疏 Attn 窗；针对短稀疏窗下的长 `eFSDP AG` 拖尾，进一步将其拆挂至 `EP Dispatch` 之后借 `MoE GEMM` 窗预取，实现与 `KV-AG` 及 `EP` 全链路零重叠。

2. **场景二：前向 `Ulysses CP`（`Qwen3-MoE`）**

   ![前向 Ulysses CP 冲突 vs 错峰流水图](figures/fig2_fwd_ulysses_stagger.svg)

   - **要点**：拦截入口预取并等到前向第 3 次（`V`）`A2A` 完成后再按「先 `Dense` 后 `eFSDP`」串行放行，避开前序 `Q/K/V` 通信与上层 `EP Combine`，完整吃满 `FlashAttn` 计算窗。

3. **场景三：反向 `AG / RS` 错峰（统一 HCCL 域视角）**

   ![反向错峰（HCCL 通信域视角）冲突 vs 错峰流水图](figures/fig3_bwd_dual_stream_stagger.svg)

   - **要点**：将 `Bwd AG (L-1)` 放进窗口 1（`MoE GEMM Bwd`），将 `eFSDP_L RS` 立即释放权重并延迟至窗口 2（`Attn Bwd`），消除同域堵车与反向 `dOut A2A` 碰撞；同时通过 `ev_dense_rs` 接力串行放行 `Dense_L RS` 与 `Bwd AG (L-2)`，确保共享 UB 任意时刻仅运行单个集合通信。

4. **场景四：`Recompute=true` 反向重算协同（`DeepSeek-V4.1 64K`）**

   ![Recompute 重算协同冲突 vs 错峰流水图](figures/fig4_bwd_recompute_stagger.svg)

   - **要点**：通过阶段识别禁止重算期误发前向预取，并将 `Bwd AG (L-1)` 锁在 `EP Combine Bwd` 后堵死向重算期倒灌；`MoE_L RS` 顺移至重算 CP 之后，`Dense_L RS` 改挂下一层重算 CP 出口吃满长计算窗（防坑细节见[第 7.3 节](#73-信号埋点与机制因果映射)与[第 9.3 节](#93-场景-3激活重算recompute-开启-vs-关闭)）。

5. **场景五：通算融合 `MegaMoE / MC2 / Domino` 前向错峰（对应[第 9.8 节](#98-场景-8megamoemc2domino-通算融合-moe-算子适配策略)）**

   ![MegaMoE 前向冲突 vs 错峰流水图](figures/fig5a_megamoe_fwd_stagger.svg)

   - **要点**：通算融合使前向 `MoE GMM` 纯计算窗消失且层间空窗极短，因此关闭前向拆窗且绝不将 `eFSDP AG` 后移过 `MegaMoE`，沿用前向串行门控在末次 `KV-AG` 后按 `[Dense → eFSDP]` 放行以优先救回 `KV-AG` 关键路径；高负载下残余 `eFSDP` 尾部重叠需叠加第 9.8 节的系统级协同手段根治。

6. **场景六：通算融合 `MegaMoE / MC2 / Domino` 反向错峰（对应[第 9.8 节](#98-场景-8megamoemc2domino-通算融合-moe-算子适配策略)）**

   ![MegaMoE 通算融合冲突 vs 错峰流水图](figures/fig5_megamoe_fused_stagger.svg)

   - **要点**：融合算子使窗口 1 消失，反向切为 `moe_input` 策略，待整段融合 EP 反向彻底结束后，在 `Attn Bwd` 巨窗内按「`Dense_L RS`（顺延）→ `Bwd AG (L-1)` → `MoE_L RS`」单 Event 串行接力，实现融合 EP 带与计算窗内双零竞争。

---

## 7. 核心抽象与配置接口

### 7.1 核心组件类图

```mermaid
classDiagram
    class CommStaggerConfig {
        +bool enabled
        +string plane_policy
        +int supernode_size
        +bool enable_forward_stagger
        +bool enable_backward_ag_stagger
        +bool enable_backward_rs_stagger
        +string bwd_ag_anchor_policy
        +bool split_fwd_efsdp_to_moe_window
    }

    class AnchorPoint {
        <<enumeration>>
        FWD_LAYER_ENTER
        FWD_CP_PRIMARY_DONE
        FWD_EP_DISPATCH_DONE
        BWD_EP_COMBINE_DONE
        BWD_EP_DISPATCH_DONE
        BWD_MEGAMOE_DONE
        BWD_RECOMP_CP_DONE
        BWD_CP_PRIMARY_DONE
    }

    class ExecutionPhase {
        <<enumeration>>
        IDLE
        FORWARD
        RECOMPUTE_FORWARD
        BACKWARD
    }

    class CommPlane {
        <<enumeration>>
        SHARED_UB
        ISOLATED_PLANE
    }

    class CommPlaneClassifier {
        +classify_fsdp_group() CommPlane
        +build_plane_map()
    }

    class LayerStaggerPlan {
        +int layer_idx
        +int expected_fwd_cp_calls
        +AnchorPoint fwd_prefetch_anchor
        +AnchorPoint bwd_ag_anchor
        +AnchorPoint bwd_rs_anchor
    }

    class StaggerPlanBuilder {
        +build_layer_plans()
    }

    class DeferredPrefetchTask {
        +int src_layer_idx
        +execute(gate_event)
    }

    class DeferredReduceTask {
        +int layer_idx
        +Event wgrad_ready_event
        +execute(gate_event)
    }

    class CommStaggerCoordinator {
        +bool enabled
        +enter_layer(layer_idx, phase)
        +exit_layer(layer_idx, phase)
        +register_prefetch(layer_idx, anchor, task)
        +register_reduce(layer_idx, anchor, task)
        +signal(anchor, event, is_cp_call)
        +flush_pending_tasks()
    }

    CommStaggerConfig --> StaggerPlanBuilder : 配置输入
    CommPlaneClassifier --> StaggerPlanBuilder : 提供平面分类
    StaggerPlanBuilder --> LayerStaggerPlan : 生成逐层计划
    CommStaggerCoordinator o-- LayerStaggerPlan : 持有
    CommStaggerCoordinator o-- DeferredPrefetchTask : 暂存AG任务
    CommStaggerCoordinator o-- DeferredReduceTask : 暂存RS任务
    LayerStaggerPlan --> AnchorPoint : 绑定锚点
    CommStaggerCoordinator --> ExecutionPhase : 跟踪执行阶段
```

### 7.2 配置接口规范（向后完全兼容）

在分布式配置段下新增可选配置项 `comm_stagger:`（默认关闭）：

```yaml
distributed:
  fsdp_plan:
    fsdp_implementation: custom   # 同时兼容 native 与 custom（custom 模式延迟 RS 零额外权重滞留）
    num_to_forward_prefetch: 1
    num_to_backward_prefetch: 1
    prefetch_wait_a2a: false              # 启用 comm_stagger 时保持 false（由协调器统一接管）
    backward_prefetch_on_moe_input: false # 启用 comm_stagger 时保持 false（由协调器统一接管）

  comm_stagger:
    enabled: true
    # auto: 按物理平面/Peer 重叠度自动决定是否门控（隔离平面自动直发抢跑）
    # always: 强制门控（用于 8 卡消融实验）；off: 等价关闭
    plane_policy: auto
    # 可选：集群单超节点卡数（如 8 / 384）；不填时按当前全局卡数判定机内共享平面
    supernode_size: 8
    enable_forward_stagger: true
    enable_backward_ag_stagger: true
    enable_backward_rs_stagger: true
    # auto: 非融合 all2all + CP 场景放 BWD_EP_COMBINE_DONE 后（吃 MoE GEMM 窗）；
    #       无 CP 或 MegaMoE / MC2 / Domino 通算融合 MoE 场景自动/显式切为 moe_input
    bwd_ag_anchor_policy: auto
    # 可选：仅适用于非融合 all2all MoE 的稀疏短窗拆分，将前向 eFSDP AG 拆到 FWD_EP_DISPATCH_DONE(L) 后；
    #       MegaMoE / MC2 / Domino 通算融合算子须保持 false（详见第 9.8 节）
    split_fwd_efsdp_to_moe_window: false
    # 可选：无前向主 KV 通信的复用层索引（空则按 CP 模式与层属性自动推导）
    reuse_layer_indices: []
    # 可选：单层前向主 Attention 前连续 CP 集体通信次数（0 表示自动推导）
    expected_fwd_cp_calls_per_layer: 0
```

### 7.3 信号埋点与机制因果映射

在 CP 与 EP 集合通信出口通过统一轻量信号接口发出完成通知（错峰关闭时仅一次空判定跳过，零额外开销）：

- **`KV-AllGather CP` 出口**：前向 `KV-AG` 完成后发出信号，协调器根据执行阶段自动路由——正常前向累加层内 CP 计数，达末次时触发 `FWD_CP_PRIMARY_DONE`；反向重算阶段达末次时触发 `BWD_RECOMP_CP_DONE`。
- **`Ulysses CP` 出口**：前向末次 `Q/K/V` `All-to-All` 后触发 `FWD_CP_PRIMARY_DONE`（重算阶段触发 `BWD_RECOMP_CP_DONE`）；反向首段 `Out` 梯度 `All-to-All` 后触发 `BWD_CP_PRIMARY_DONE`。
- **`EP / 通算融合 MoE` 出口**：前向 `Combine` 复用主干已有出口事件通知 `FWD_EP_COMBINE_DONE`（非融合模式可选在 `Dispatch` 出口补发 `FWD_EP_DISPATCH_DONE`）；反向在非融合 `Combine` / `Dispatch` 出口分别触发 `BWD_EP_COMBINE_DONE` 与 `BWD_EP_DISPATCH_DONE`，通算融合算子则在整段融合反向通信结束后发射 `BWD_MEGAMOE_DONE`（半融合模式可选补发夹缝事件，详见第 9.8 节）。

| 核心机制 | 解决的底层痛点（因果机制） | 对应消除的冲突场景 |
| :--- | :--- | :--- |
| **入口暂存预取任务 + 锚点延迟下发与等待** | **破解 Future Event 失效悖论**：层入口时本层 CP 尚未入队，直接等待会被驱动当成无效操作。入口仅暂存任务，直到 CP 刚完成 Host 入队并记录事件后再下发预取并注入等待事件，保证先记录后等待且设备零阻塞。 | 前向 `Dense AG vs KV-AG/Ulysses`、`Bwd AG vs EP Combine` |
| **逐层 CP 调用计数门控** | **防止多层/多阶段提前开闸**：DeepSeek-V4.1 Source 层有 3 次串行 `KV-AG`、Reuse 层有 1 次；Ulysses 前向有 `Q/K/V` 3 次 `A2A`。仅在达到本层预期末次调用时开闸，避免第 1 次完成就放行撞死后续 CP。 | Source `3× KV-AG` 与 `Ulysses Q/K/V` 内部连撞 |
| **有序放行 + 稀疏短窗前向拆分** | **保障急需权重优先落袋并防拖尾穿窗**：预取流固定按前向「先 Dense 后 eFSDP」（反向「先 eFSDP 后 Dense」）入队；稀疏计算窗短于 `eFSDP AG` 时，将其拆挂到前向 `EP Dispatch` 之后借 `MoE GEMM` 窗完成预取。 | `Dense` 被 `eFSDP` 队头阻塞、`S3` 稀疏窗下 `eFSDP AG` 穿窗双撞 `EP` |
| **立即释放权重 + 双 Event 门控延迟 RS + `ev_dense_rs` 接力** | **兼顾「零权重滞留 + 零撞 CP/EP + 零跨域互抢」**：梯度就绪立即释放 1~2 GB 未切分权重并记录梯度事件，延迟至反向锚点后以双事件放行 `MoE_L RS`；同时 `BWD_EP_COMBINE_DONE(L-1)` 先放 `Dense_L RS` 并通过事件接力再放行 `Bwd AG(L-2)`，消除两层流隔离导致的跨域互抢。 | 反向 `eFSDP RS vs Ulysses dOut A2A`、`Dense RS vs EP Combine Bwd`、跨域 `Dense RS vs eFSDP AG` |
| **Recompute 阶段识别与锚点双顺移** | **隔离重算期并堵死反向预取倒灌**：根据执行阶段压入 `RECOMPUTE_FORWARD`，严禁重算期误发前向预取并改为记录 `BWD_RECOMP_CP_DONE`；同时将 `Bwd AG(L-1)` 锁死在 `EP Combine Bwd` 后堵住异步倒灌，将 `MoE_L RS` 与 `Dense_L RS` 分别顺移吃满重算与反向计算窗。 | `Exp D4` 重算期误触前向预取、`Bwd AG` 倒灌撞 `Recomp EP`、`Dense RS` 撞重算 `KV-AG` |
| **层退出与步末兜底排空** | **动态路由与首尾边界层安全兜底**：若条件分支跳过某层通信，层退出时自动补发残留预取，步末同步前强制排空全部残留规约任务并重置步态，确保零死锁、零丢梯度。 | 首尾边界层、跳层或异常分支兜底 |

---

## 8. 调度核心流程图与生命周期状态机

### 8.1 调度决策流程图

```mermaid
flowchart TD
    A["FSDP2 触发权重预取或反向梯度规约"] --> B{"是否开启 comm_stagger?"}
    B -- "否" --> Z0["走原 FSDP2 立即下发路径"]
    B -- "是" --> C{"通信平面分类器判定"}
    C -- "隔离平面 (跨超节点 RoCE / 物理正交)" --> Z1["自动旁路门控 · 直接抢跑掩盖慢速通信"]
    C -- "共享 UB 平面" --> D{"查询本层目标锚点"}

    D -- "锚点为层入口 (无 CP 干扰)" --> Z2["无需等待 · 层头按序直发"]
    D -- "锚点为 CP / EP 通信出口" --> E["注册延迟任务至协调器队列 (RS 场景先立即释放权重并记录梯度事件)"]

    E --> F["等待主计算流执行至对应 CP/EP 出口"]
    F --> G{"收到出口信号 · 检查阶段与计数"}
    G -- "尚未达到本层末次 CP 调用" --> F
    G -- "达到目标触发条件" --> H["在计算流记录硬件锚点事件 (零 Host 阻塞)"]
    H --> I["按优先级弹出延迟队列: 前向 Attn -> Shared -> MoE; 反向 AG: MoE -> Dense"]
    I --> J["向目标通信流注入 wait_event 后下发 HCCL AG / RS"]

    J --> K{"层退出 / 步末兜底检查"}
    K -- "存在未触发的残留任务" --> L["自动补发或步末强制排空 (零死锁 · 零丢梯度)"]
    K -- "队列已空" --> M["本层完成 · 零竞争进入下一层"]
```

### 8.2 单层生命周期状态机（含 Recompute 分支）

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> FWD_ENTER : Layer L 前向进入
    FWD_ENTER --> FWD_AG_ISSUED : 无CP干扰 / 隔离平面 (直发 L+1 AG)
    FWD_ENTER --> FWD_WAIT_CP : 共享UB且含CP (挂起 L+1 AG)
    FWD_WAIT_CP --> FWD_AG_ISSUED : 收到末次 CP 信号 (放行 L+1 AG)
    FWD_WAIT_CP --> FWD_AG_ISSUED : Layer L 退出兜底排空
    FWD_AG_ISSUED --> BWD_WAIT_EP_COMB : 进入 Layer L 反向

    BWD_WAIT_EP_COMB --> BWD_AG_ISSUED : 收到 EP Combine Bwd 信号 (放行 L-1 AG)
    BWD_WAIT_EP_COMB --> BWD_AG_ISSUED : 无 EP 场景 (反向入口直发 L-1 AG)

    BWD_AG_ISSUED --> BWD_RS_DEFERRED : MoE_L 反向梯度就绪 (立即释放权重 + 暂存 RS)
    BWD_RS_DEFERRED --> BWD_RECOMP_CP : 开启重算 (进入重算阶段)
    BWD_RECOMP_CP --> BWD_RS_ISSUED : 重算 CP 完成 (放行 MoE_L RS)
    BWD_RS_DEFERRED --> BWD_RS_ISSUED : 无重算 -> 收到 EP Dispatch Bwd 或 CP Bwd #1 信号
    BWD_RS_DEFERRED --> BWD_RS_ISSUED : 步末兜底强制排空

    BWD_RS_ISSUED --> IDLE : 步末清理重置状态
```

---

## 9. 全场景适配与边界策略

### 9.1 场景 1：`Ulysses CP`（前反向双段 `A2A`）与拖尾临界控制

- **前向**：`Ulysses` 在 Attention 前依次对 `Q`、`K`、`V` 执行 **3 次连续 `All-to-All`**（预期调用数 = `3`），Attention 后对 `Out` 执行第 2 阶段 `A2A`。协调器必须等到 **第 3 次（`V`）`A2A` 完成入队后** 才放行 `L+1` 预取，绝不能在 `Q` 刚结束时开闸撞死紧随其后的 `K`/`V` 通信。当高负载档位下 `AG` 总耗时贴近前向 Attention 计算窗上限时，通过「**先 `Dense` 后 `eFSDP`**」放行序确保下一层急需的 Dense 权重不被队头阻塞。
- **反向**：`Bwd AG (L-1)` 挂在 `EP_L Combine Bwd` 后吃满 **窗口 1（`MoE GEMM Bwd`, 2×）**；`Bwd RS (MoE_L)` 挂在 **`CP Bwd A2A #1`（`Out` 梯度 `A2A`）之后**，落入 **窗口 2（`FlashAttn Bwd`, 2.5×）**，两端避开 `EP Dispatch Bwd` 与两段反向 `CP A2A`。

### 9.2 场景 2：`DeepSeek-V4.1` 异构层与稀疏短窗拖尾控制

- **逐层 `KV-AG` 精确计数**：在 BSND `KV-AllGather CP` 下，Source 层进入稀疏 MLA 前串行触发 **3 次 `KV-AG`**（`raw_kv → index_k → compress_kv`），Reuse / 纯滑窗层仍需为滑窗触发 **1 次 `KV-AG`**（仅纯前缀复用架构才会出现 0 次主 `KV-AG`，可通过复用层列表配置直发）。协调器逐层匹配预期次数开闸，防止 Source 层第 1 次 `raw_kv` 结束即放行撞死后续 `index_k` / `compress_kv`。
- **稀疏短窗下的 `eFSDP AG` 拖尾防撞**：由于稀疏 MLA 计算窗在无 Indexer 层短于 `eFSDP AG`（`6~12 ms`），系统通过三层防线应对：① 固定「先 `Dense` 后 `eFSDP`」放行序，确保小体积 `Dense AG (~1 ms)` 安全落袋；② 支持配置 `split_fwd_efsdp_to_moe_window: true`（仅非融合 `all2all` MoE），将大体积 `eFSDP_{L+1} AG` 拆挂到 `FWD_EP_DISPATCH_DONE(L)` 之后借 `MoE_L GEMM` 窗预取（通算融合算子避让见[第 9.8 节](#98-场景-8megamoemc2domino-通算融合-moe-算子适配策略)）；③ 跨超节点隔离平面自动旁路直发。

### 9.3 场景 3：激活重算（`Recompute` 开启 vs 关闭）

- **两类固有冲突**：① 开启重算后，反向阶段重放本层前向计算会重复触发 CP 通信，若不区分阶段会误触下一层前向预取；② Host 主线程异步入队远快于硬件执行，会提前将下一层 `Bwd AG (L-1)` 塞入空闲预取流并倒灌进当前重算期，正面撞死 `Recomp EP Dispatch`（`Exp D4` 实测 `EP` 拉至 `12.23 ms`，`Dense AG` 最大拉至 `17.75 ms`）。
- **协同解法（阶段隔离 + 锚点双顺移）**：
  - 自动识别重算阶段并切换执行状态为 `RECOMPUTE_FORWARD`，严禁重算期发射任何前向预取，改为在末次重算 CP 出口发射 **`BWD_RECOMP_CP_DONE`**；
  - 将 `Bwd AG (L-1)` 严格锁死在 `BWD_EP_COMBINE_DONE(L)` 之后放行，**彻底堵死向重算期倒灌**；
  - `MoE_L RS` 锚点顺移至 `BWD_RECOMP_CP_DONE(L)`（叠加 `EP Dispatch Bwd` 约束）落入 `Attn_L Bwd` 窗口 2；层末 `Dense_L RS` 挂载至下一层的 `BWD_RECOMP_CP_DONE(L-1)`，精准吃满长达 `~38 ms` 的重算计算空窗，零撞重算 `KV-AG`。

### 9.4 场景 4：通信平面感知（8 卡直连 vs 384+ 卡跨超节点双平面）

依据「共享物理链路并发劣化 `2.0×~2.4×` vs 物理隔离干扰仅 `3%~6%`」实测规律，通信平面分类器按如下规则自动判定：

| 部署形态 | 通信组 | 判定逻辑 | 判定结果 | 调度策略 |
| :--- | :--- | :--- | :---: | :--- |
| **8 卡单机全维强冲突** | `Dense FSDP=8`、`eFSDP=4` | 对端集合与 `CP=8` / `EP=2` 存在交集 | `SHARED_UB` | **强制 Event 错峰门控** |
| **8 卡单机正交无冲突** | `eFSDP=2` vs `CP=4` | 对端集合与 `CP` / `EP` 完全互斥且无交换机 | `ISOLATED_PLANE` | **`auto` 下自动直发抢跑** |
| **跨超节点集群**（如 `supernode_size=384`） | 超节点内 `FSDP` / 分层 `eFSDP` | 同组内存在至少两张卡位于同一超节点（共享 UB 上行口） | `SHARED_UB` | **强制 Event 错峰门控** |
| **跨超节点集群**（如 `supernode_size=384`） | 纯跨超节点 `eFSDP` | 同组内每超节点仅 1 卡（纯走 RoCE，与 UB 物理隔离） | `ISOLATED_PLANE` | **自动直发抢跑，最大化掩盖慢速 RoCE** |

### 9.5 场景 5：部分并行维度关闭时的自动降级矩阵

计划构建器根据实际开启的并行维度自动降级选择锚点，保证任意合法并行组合优雅工作：

| 开启的并行组合 | 前向预取锚点 | 反向 `AG` 锚点 | 反向 `RS` 锚点（无重算 / 有重算） |
| :--- | :---: | :---: | :---: |
| **`FSDP + eFSDP + CP + EP`（全开）** | `FWD_CP_PRIMARY_DONE`（复用直发层除外） | `BWD_EP_COMBINE_DONE` | KV-AG: `BWD_EP_DISPATCH_DONE` / `BWD_RECOMP_CP_DONE`<br>Ulysses: `BWD_CP_PRIMARY_DONE` |
| **`FSDP + CP`（稠密模型，无 EP）** | `FWD_CP_PRIMARY_DONE` | `BWD_LAYER_ENTER`（直发） | `BWD_CP_PRIMARY_DONE` / `BWD_RECOMP_CP_DONE` |
| **`FSDP + eFSDP + EP`（短序列，无 CP）** | `FWD_LAYER_ENTER`（无 CP 干扰，直接借 Attn 窗） | `BWD_EP_COMBINE_DONE` | `BWD_EP_DISPATCH_DONE` |
| **`+ TP > 1` 或 `+ KCP > 1`** | 同上（TP 不作阻塞锚点；KCP 复用 `CP` 锚点） | 同上 | 同上 |

### 9.6 场景 6：首尾边界层、梯度累积与显存开销

- **首尾层边界**：`Layer 0` 前向无前置预取，在 `CP_0` 后正常预取 `Layer 1`；末层前向无后继层可预取，直接跳过挂起；`Layer 0` 反向无前驱层可预取，末尾梯度规约由步末回调立即排空同步。
- **梯度累积**：非最后微步仅累积本地梯度，不产生跨卡规约通信，不创建延迟规约任务。
- **显存开销定量分析**：前向权重双缓冲与原生 1 步预取一致，**额外权重显存增量为 `0 GB`**；反向因梯度算完立即释放未切分权重，仅将梯度缓冲生命周期延后单层局部窗口（`~4~12 ms`）且在 `Attn_L Bwd` 内即刻释放，相比原生并发单卡额外梯度暂存仅 **`~1.0 GB` (`S2`) / `~2.0 GB` (`S3`)**，在 96 GB HBM 内完全可控。

### 9.7 场景 7：零死锁与防漏释放安全保障（3 道防线）

1. **DAG 单调性保证理论上永不死锁**：所有等待事件均在对应记录事件已经在 Host 侧入队之后才下发，不存在环路等待或空等；
2. **层退出兜底排空**：若某层因动态路由或特殊分支跳过 CP 通信导致预取未触发，退出该层时立即无阻塞补发；
3. **步末终结强制排空**：步末反向同步之前强制排空所有残留规约任务并清空上下文栈与事件引用，确保 **100% 梯度归约完整性**与 **0 显存泄漏**。

### 9.8 场景 8：`MegaMoE / MC2 / Domino` 通算融合 MoE 算子适配策略

生产环境中常开启 **`MegaMoE`**（全融合）、**`MC2`**（半融合）或 **`Domino`**（微切片流水）等通算融合 MoE 算子（对比流水见[第 6.5 节前向场景五](figures/fig5a_megamoe_fwd_stagger.svg)与[反向场景六](figures/fig5_megamoe_fused_stagger.svg)）。相比非融合 `all2all`，通算融合会重塑 MoE 通信时序，错峰策略须按以下规范切换：

1. **通算融合带来的两大本质变化**：
   - 非融合 `all2all` 严格拆分为 `Dispatch → [纯 MoE GMM 计算窗] → Combine` 三段式；
   - 通算融合将 EP 与 `GroupedMatMul` 在片上细粒度交叠后，导致**内部中间锚点（前向 `FWD_EP_DISPATCH_DONE` 与反向 `BWD_EP_COMBINE_DONE`）消失**，且前反向纯 `MoE GMM` 计算窗退化为**持续 EP 通信带**。
2. **前向错峰策略：关闭前向拆窗、绝不后移过 `MegaMoE`、沿用串行排队**：
   - 保持 `split_fwd_efsdp_to_moe_window: false`；且绝不能将 `eFSDP_{L+1} AG` 后移至 `MegaMoE_L` 之后（层间空窗仅 `~1.5~2.5 ms`，后移必 100% 撞死下层 `KV-AG` 并阻塞下层入口）；
   - 保持在 **`FWD_CP_PRIMARY_DONE`**（叠加保留上一层 `MegaMoE_{L-1}` 出口事件）后，在共享预取流按 **`[Dense_{L+1} AG → eFSDP_{L+1} AG]`** 串行放行，先保住 `KV-AG` 关键路径与 `Dense AG` 吃满 `Attn` 窗。
3. **反向错峰策略：`bwd_ag_anchor_policy: moe_input` + `Attn Bwd` 窗内单 Event 接力**：
   - 反向切为 `moe_input` 策略，在整段融合 EP 反向通信彻底结束后发射 **`BWD_MEGAMOE_DONE`**，跳过整段融合 EP 带；
   - 在 `2.5× Attn_L Bwd` 巨窗内（Ulysses 场景须额外等待 `dOut A2A` 完成）按「**先 `Bwd AG (L-1)` 保证权重落袋 → 记录 `ev_bwd_ag_done` → 接力 `MoE_L RS`**」严格串行放行，实现融合 EP 带与 `Attn Bwd` 窗内双零竞争：

   ```text
   compute_stream : [ ======== MegaMoE_L Bwd (连续融合EP带) ======== ]--(ev_megamoe)--> [ ============= Attn_L Bwd (2.5× 纯计算窗) ============= ]-->
   all_gather_strm: (挂起等待 ev_megamoe, 期间零FSDP通信)              └─wait─> [ eFSDP(L-1) AG ] -> [ Dense(L-1) AG ]--(ev_bwd_ag_done)
   reduce_sct_strm: (已立即释放权重并记录ev_wgrad)                                                                  └─wait(ev_bwd_ag_done)─> [ MoE_L RS ]
   ```

   - **半融合 `MC2` 进阶切缝**：`MC2` 反向在两段通信之间保留 `Down wgrad + SwiGLU Bwd` 纯计算夹缝，超稀疏窗下可选在前半段反向出口补发 `BWD_EP_COMBINE_DONE`，仅将小体积 `Dense_{L-1} AG (~1 ms)` 塞入该夹缝。
4. **层末 `Dense_L RS` 与 `Recompute` 协同**：非重算模式下，层末 `Dense_L RS` 顺延至 `BWD_MEGAMOE_DONE(L-1)` 窗首并用事件接力 `Bwd AG`；重算模式下行为不变，仍锚定在下一层 `BWD_RECOMP_CP_DONE(L-1)` 吃满 `~38 ms` 重算空窗。
5. **极限场景 3 项系统级协同手段**：当短稀疏窗、`MegaMoE` 与 `S3` 大专家叠加触碰物理通信总量极限时，需联动：① **跨超节点物理平面隔离**（UB 承载 `CP + EP`，RoCE 承载 `eFSDP`）；② **低精度 `AllGather` 减量压缩**（通信时长压半）；③ **交换机硬件低优 QoS 兜底**（保障融合 EP 高优低抖动）。
6. **非融合 `all2all` vs 通算融合策略对照表**：

| 调度维度 | 非融合 `all2all` MoE | 通算融合 `MegaMoE / MC2 / Domino` |
| :--- | :--- | :--- |
| **前向 `Dense / eFSDP AG` 锚点** | `FWD_CP_PRIMARY_DONE`（稀疏短窗可拆分 `eFSDP` 至 `FWD_EP_DISPATCH_DONE`） | 沿用 `FWD_CP_PRIMARY_DONE`（+ 上层出口事件）；**关闭前向拆窗**，绝不后移过 `MegaMoE` |
| **反向 `Bwd AG (L-1)` 锚点** | `BWD_EP_COMBINE_DONE(L)`（吃 `MoE_L GMM Bwd` 窗） | 切换 `moe_input` 锚点 **`BWD_MEGAMOE_DONE(L)`**（Ulysses 叠加 `ev_cp_bwd1`），移入 `Attn_L Bwd` 窗前端<br>*(半融合 `MC2` 可选将小 `Dense AG` 切入 `Down wgrad` 夹缝)* |
| **反向 `MoE_L RS` 锚点** | 非重算：`BWD_EP_DISPATCH_DONE(L)` / `BWD_CP_PRIMARY_DONE(L)`<br>重算：`BWD_RECOMP_CP_DONE(L)` + `ev_ep_disp` | 规约流经 **`ev_bwd_ag_done`** 接力跟在 `Bwd AG (L-1)` 之后，同吃 `Attn_L Bwd` 巨窗（零跨域互抢） |
| **层末 `Dense_L RS` 锚点** | 非重算：`BWD_EP_COMBINE_DONE(L-1)`（接力 `AG`）<br>重算：`BWD_RECOMP_CP_DONE(L-1)` | 非重算：顺延至 **`BWD_MEGAMOE_DONE(L-1)`** 窗首（接力 `AG`）<br>重算：不变，仍挂 **`BWD_RECOMP_CP_DONE(L-1)`** |
| **关键配置差异** | `bwd_ag_anchor_policy: auto`<br>`split_fwd_efsdp_to_moe_window: true/false` | `bwd_ag_anchor_policy: moe_input`<br>`split_fwd_efsdp_to_moe_window: false` |

---

## 10. 增量演进路线与里程碑规划（M1 → M6）

> **当前进度**：`Phase 1`（`Qwen3-MoE` Ulysses CP `Exp 1~3`）与 `Phase 1.5`（`DeepSeek-V4.1-Flash` 原生 BSND KV-AG CP `Exp D1~D4`）基线取证已全部完成，实测见 [8卡950DT_FSDP2通信冲突基线实测报告.md](实验报告/8卡950DT_FSDP2通信冲突基线实测报告.md)；**`M1`（错峰底座 + 前向 AG 错峰）已完成开发与 8 卡实机验收**，实测见 [8卡950DT_M1前向AG错峰实测报告.md](实验报告/8卡950DT_M1前向AG错峰实测报告.md)。

### 10.1 增量演进原则

按「**低风险先验真、通信平面感知后置、由简入繁叠加验证**」原则拆解为 **M1 → M6** 六个里程碑：
- **通信平面感知后置至 M6 的原因**：`CommPlaneClassifier` 的核心生产价值在于区分「超节点内共享 UB」与「跨超节点隔离 RoCE」，放行慢速 RoCE 通信抢跑掩盖；当前 8×950DT 为机内直连 FullMesh，既无 UB Switch 也无 RoCE 双平面。因此在 M1~M5 仅预留平面策略配置与最小判定桩（默认判定为共享 UB 执行门控），待核心错峰全链路在 8 卡打通后，再于 M6 补全平面分类逻辑并结合多机超节点（Phase 3）实测掩盖收益。

### 10.2 M1 → M6 里程碑规划与验证矩阵

| 里程碑 | 功能模块拆分 | 核心能力与复用范围 | 对应消除的实测冲突数据 | 验证靶点与当前状态 | 优先级 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **M1** | **错峰底座 + 前向 `AG` 错峰** | 配置校验、协调器事件总线与延迟队列、逐层 CP 计数、层退出兜底排空、前向 `AG` 等待门控、前向 CP Emitter 及复用主干前向 EP 出口事件 | **前向 `Dense AG vs KV-AG`**（`Exp D2` 5/5 稳态层 100% 命中，Dense AG `3.9×~8.6×`、CP `2.0×~8.6×`）+ 前向 `AG vs 上层 EP Combine` | ✅ **已完成并实机验收**（`DS-V4.1 Exp D2` + `Qwen3-MoE Exp 2`，见 [M1 实测报告](实验报告/8卡950DT_M1前向AG错峰实测报告.md)） | **P0** |
| **M2** | **反向 `AG` 错峰** | 复用主干隐式反向预取禁闭；补齐反向 `EP Combine Bwd` Emitter；按 `[MoE_{L-1}, Dense_{L-1}]` 反转序释放 `Bwd AG` | **反向 `Dense/eFSDP AG vs EP Combine Bwd`**（双模型 **6/6 层 100% 命中**：EP `1.16×~1.89×`、Dense AG `1.65×~3.31×`） | **`DS-V4.1 Exp D2/D3`** + **`Qwen3-MoE Exp 2/3`**（待推进） | **P0** |
| **M3** | **反向 `RS` 门控（核心增量）** | 延迟规约队列与双 Event 门控、步末强制排空；补 `Ulysses dOut A2A` 与 `EP Dispatch Bwd` 信号；`custom` 立即释放权重 / `native` 兜底暂存；同步纳管 `Dense_L RS` 与 `eFSDP_L RS` 并加 `ev_dense_rs` 接力 | **反向 `eFSDP RS vs Ulysses dOut A2A`**（6/6 层 100% 命中：`S2` `1.70×~2.19×`、`S3` `2.49×~2.85×`）+ **`Dense RS vs EP Combine Bwd`**（`~1.85×`）+ **跨域 `Dense RS vs eFSDP AG`**（`1.90×`） | **`Qwen3-MoE Exp 2 & 3`** + `DS-V4.1 Exp D2` + 梯度精度/显存校验 | **P0** |
| **M4** | **稀疏短窗前向 `eFSDP AG` 拆分（仅非融合 `all2all`）** | 前向拆窗开关与前向 `EP Dispatch` 信号；`Dense_{L+1} AG` 留在 `CP` 后，`eFSDP_{L+1} AG` 拆至 `EP Dispatch` 后借 `MoE GEMM` 窗（通算融合算子须关闭，见第 9.8 节） | 专治 **`DS-V4.1 S3`** 短稀疏窗下 **`eFSDP AG (14.6 ms)` 10/10 双撞 `EP Dispatch + Combine`** 与 `L0` 撞 `KV-AG`（最高 `13.2×` 抖动） | **`DS-V4.1 Exp D3`**（`S3 2.26GB`, `32K`）与 `Exp D2` | **P1** |
| **M5** | **Recompute 阶段感知与锚点顺移** | 识别重算阶段严禁误发前向预取；重算 CP 出口顺移 `bwd_rs_anchor`，堵死 `Bwd AG` 向重算期倒灌 | **`Exp D4 (64K + recompute)`** 中翻倍的重算 `AG vs EP`（11+ 次碰撞，Dense AG 拉长至 `17.75 ms`）与重算 `KV-AG` 冲突 | **`DS-V4.1 Exp D4`**（`64K` + 重算）+ `Qwen3-MoE` 重算回归 | **P1** |
| **M6** | **通信平面感知 + 全并行降级矩阵 + 大集群回归** | 补全平面分类器（区分共享 UB 与隔离平面）与无 CP / 无 EP / 纯 Dense / 梯度累积降级矩阵，外推 384+ 卡跨超节点与 `packed-TND` 场景 | 避免跨超节点 RoCE 隔离平面被误门控，保障多并行维组合与超节点双平面通用性 | 8 卡单元测试 Mock + 正交对照；跨超节点收益于 **Phase 3** 多机验证 | **P2** |

### 10.3 由简入繁的增量验证递进路径

```text
[S2 32K 非重算] M1 (前向 AG 错峰: Exp D2 / Exp 2) ✅ 已验收
       │
       ▼
[S2 32K 非重算] M2 (补齐反向 AG 错峰: 双模型全链路 AG 错峰)
       │
       ▼
[Ulysses S2/S3] M3 (攻克反向 RS 双 Event 门控: 消除 eFSDP RS vs dOut A2A + 梯度精度/显存校验)
       │
       ▼
[DS-V4.1 S3 32K] M4 (开启前向 eFSDP 拆窗: Exp D3 解决短稀疏窗 eFSDP AG 穿窗双撞 EP)
       │
       ▼
[DS-V4.1 64K 重算] M5 (开启 Recompute 阶段感知: Exp D4 消除重算期 AG/RS 与 EP/KV-AG 碰撞)
       │
       ▼
[单元测试 + 多机] M6 (平面感知 + 全降级矩阵 + Phase 3 超节点回归)
```

---

## 11. 遗留挑战与潜在演进方向

### 11.1 现存局限与挑战

1. **掩盖窗口不足时的收益上限**：当层内纯计算空窗较短而单层权重通信体量较大时，软件级错峰的可隐藏时间预算有限，延迟发射后仍可能出现通信外溢，整体端到端收益不一定显著；
2. **通算融合（`MegaMoE` 等）场景的调度局限**：通算融合将计算与通信交叠执行后，原有的独立 `MoE` 纯计算窗口与中间锚点随之消失，大幅压缩了软件错峰的可调度空间，仅靠层间/模块级粗粒度门控较难彻底消除带宽争抢。

### 11.2 潜在演进方向

1. **硬件与网络 QoS 优先级调度**：为关键路径上的 `CP / EP` 与背景 `FSDP / eFSDP` 通信分配差异化优先级及独立通道/队列，在物理带宽无法完全错开时保障高优通信低抖动执行；
2. **通信切小包与细粒度调度**：将大体积权重 `AllGather` / `ReduceScatter` 切分为更细粒度的子块任务，化整为零地填入分散的碎片计算空窗中，最大化通信掩盖窗口利用率；
3. **物理平面隔离与通信减量**：在大规模超节点集群中结合跨平面解耦（如机内 UB 与跨节点 RoCE 隔离）及低精度权重传输等手段，从物理通道与总流量根源上进一步消减冲突。
