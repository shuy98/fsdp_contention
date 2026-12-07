# 8 卡昇腾 950DT 基于 FSDPTurbo 的原生 FSDP2 模拟训练与通信竞争构造设计方案（v2）

> **文档目的**：基于仓库内现有的 **`FSDPTurbo`** 框架，设计一版 8 卡 Ascend 950DT（96 GB HBM / 机内 FullMesh UB）上的简化 `Attn + MoE` 模拟训练与通信竞争构造方案，用于：
> 1. 复用 `FSDPTurbo` 已就绪的 `FSDP2 / eFSDP / EP / CP (Ulysses & KV-AllGather) / Profiler` 基础设施，以最小工程代价构造贴近 **20T 外推单层 Shape** 的端到端前反向训练流；
> 2. 结合对 `FSDPTurbo` 源码（`parallel_state.py`、`fully_shard_parallel.py`、`expert_fully_shard_parallel.py`、`ulysses_attention.py`）的深度审计，**规避现有配置中的 8 卡正交陷阱与 `eFSDP` 预取盲区**，在不写任何错峰代码的前提下稳定构造出 5 类通信冲突；
> 3. 采集原生 FSDP2 基线 Profiling 数据，为下一步在 `FSDPTurbo` 中落地「硬件 Event 错峰门控调度」提供同框架、同口径的端到端对比基线。
>
> **状态**：v2 审阅稿（已结合 `FSDPTurbo` 源码审计重构，**暂未编写任何代码**，待审阅确认后进入实验配置与脚本实现）。

---

## 1. 框架选型评估：为什么直接基于 `FSDPTurbo` 构造模拟实验？

### 1.1 `FSDPTurbo` vs 从零手写原生 PyTorch 脚本

经逐文件审计 `FSDPTurbo/` 源码，**强烈建议直接基于 `FSDPTurbo` 构造本轮 8 卡模拟实验**，核心理由如下：

| 评估维度 | 直接基于 `FSDPTurbo` ✅ **强烈推荐** | 从零手写独立 PyTorch 脚本 |
| :--- | :--- | :--- |
| **CP / EP / eFSDP / FSDP2 适配成本** | **零重复造轮子**：框架已完整内置 `fully_shard_parallel`（native/custom FSDP2）、`expert_fully_shard_parallel`（eFSDP）、`expert_parallel`（`fused`/`eager`/`mc2`/`domino` Dispatcher + 内置 `fixed_router: true`）、`ulysses` & `kv_allgather` & `kcp` CP 包装与 `split_sequence_batch` / `apply_cp_loss_patches`，全靠 YAML 切换 | 需手写自定义 Autograd A2A/AG、EP 均衡路由与分片、eFSDP 梯度缩放因子、CP Loss 修正等大量胶水代码 |
| **与后续「错峰代码」的衔接度** | **同框架零迁移成本**：最终错峰方案要落地到生产训练框架；`FSDPTurbo` 已有 `fine_grained_fully_shard`（`FSDPState` / `FSDPParamGroup` / `hook_module` / `global_comm_ctx`），现在用 `FSDPTurbo` 抓基线，后续加错峰可做 **100% 同口径 Apples-to-Apples 对比** | 独立脚本测完仍需重新迁移到 `FSDPTurbo` 再抓一次基线 |
| **已有通信压测范式参考** | 仓内已有 `examples/deepseekv4/train_pro_comm.py`（Meta 初始化 → `FSDPTurbo` 包装 → `to_empty()` → 随机权重前反向 + `create_profiler`）与 `examples/qwen3_moe/`，可直接借鉴复用 | 无现成工程模板 |
| **需要规避的框架级细节（已审出）** | 经源码审计发现 **3 个隐蔽坑点**（下文逐一拆解）：① `ParallelState` 默认轴序在 `ep=4, efsdp=2, cp=2` 下正交；② `expert_fully_shard_parallel.py` 未自动给 `eFSDP` 挂前向预取；③ `ulysses_attention.py` 会按 `S_global²` 构造显式因果 Mask | 需自行规避所有 PyTorch 2.10 + `torch_npu` 坑点 |

### 1.2 `FSDPTurbo` 内模型骨架选型：`Qwen3MoeForCausalLM` vs `DeepSeek-V4`

| 模型选项 | 优点 | 局限 / 风险 | 结论 |
| :--- | :--- | :--- | :--- |
| **`Qwen3MoeForCausalLM`**（`transformers` 标准类，见 `examples/qwen3_moe/`） | 结构最纯净（标准 `GQA Attn + Sparse MoE`），**原生支持 `attn_implementation: sdpa`**（无 $O(S^2)$ 激活爆显存，轻松跑 `32K` 长文），同时原生兼容 `FSDPTurbo` 的 `ulysses` 与 `kv_allgather`（`type: full_attention`），无需修改任何模型代码，纯 JSON 即可缩放到 20T 单层宽度 | 无 Shared Experts（可选在二阶段按需子类化补充，当前 `Attn + Router` 走 `Dense FSDP=8` 已足以触发 `Dense vs EP/CP` 冲突） | ✅ **本轮模拟主推骨架** |
| **`DeepseekV4ForCausalLM`**（见 `examples/deepseekv4/train_pro_comm.py`） | 内置 CSA2 / HCA 压缩注意力与 Shared Experts | 当前 `examples/deepseekv4/modeling_deepseek_v4.py` 走的是 **`eager_attention_forward`**（显式物化 `(B, H, S_q, S_k)` 矩阵，超过 `4K~8K` 即 OOM），且含 mHC / Sinkhorn 额外算子噪声；现有 `config_pro_comm_8p.yaml` 还踩中了 8 卡正交陷阱 | 作为**短序列补充对照**（仅需改 YAML 并行度即可复用） |

---

## 2. 源码审计与 8 卡非正交并行策略设计

### 2.1 `FSDPTurbo` `ParallelState` 通信域划分审计（避开正交陷阱！）

查看 `fsdp_turbo/distributed/parallel_state.py`（L70–L99），`FSDPTurbo` 通过 **3 次独立的 `init_device_mesh`** 建立 4 类通信域（**天然保证了 `fsdp`、`efsdp`、`ep`、`cp` 拥有各自独立的 HCCL ProcessGroup，不会发生同域隐式串行化**）：

1. **Dense 网格**：`('dp', 'fsdp', 'tp')`
2. **专家网格**：`('edp', 'efsdp', 'ep')` —— **`ep` 在最内层（步长 1），`efsdp` 在外层（步长 = `ep`）**
3. **上下文网格**：`('data', 'kvallgather', 'ulysses', 'ctp')` —— **`kvallgather / ulysses` 在最内层（步长 1）**

据此精确推演 8 卡（`world_size = 8, tp = 1, fsdp = 8`）下各配置的物理 UB 链路重叠情况（以 Rank 0 为例，共 7 条直连 UB 链路 `{1..7}`）：

| 配置方案 | `FSDPTurbo` YAML 参数 | Rank 0 `ep` Peer | Rank 0 `efsdp` Peer | Rank 0 `cp` Peer | **`eFSDP` vs `CP` 物理 UB 重叠** | **`Dense FSDP(8)` vs `CP`/`EP`** | 冲突构造判定 |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **反面教材（现有配置）**<br>`config_pro_comm_8p.yaml` | `fsdp=8, ep=4, efsdp=2`<br>`kv_allgather=2` | `{1,2,3}`<br>(3 链路) | `{4}`<br>(1 链路) | `{1}`<br>(1 链路) | **0%（正交陷阱!）**<br>`{4} ∩ {1} = ∅` ❌ | CP: 1/1<br>EP: 3/3 | ❌ **`eFSDP` 与 `CP` 物理零冲突**（等价 Round 1 `T2`） |
| **`F1_CP8_Conflict`** ✅ **主力推荐（零改框架）** | **`fsdp=8, ep=2, efsdp=4`**<br>**`cp=8`** (`ulysses=8` 或 `kv_allgather=8`) | **`{1}`**<br>(1 链路, `42 GB/s`) | **`{2,4,6}`**<br>(3 链路, `139 GB/s`) | **`{1,2,3,4,5,6,7}`**<br>(7 链路, `324/278 GB/s`) | **`eFSDP` 3/3 链路（100%）全撞 `CP=8`！**<br>木桶效应同步拖慢 `CP=8` 至 ~1.8×~2.0× ✅ | **CP: 7/7 (100% 满撞!)**<br>**EP: 1/1 (100% 满撞!)** ✅ | ✅ **不改 `parallel_state.py`，全维强冲突！** |
| **`F2_CP4_Partial`**<br>（可选对照） | `fsdp=8, ep=2, efsdp=4`<br>`cp=4` (`ulysses=4` 或 `kv_allgather=4`) | `{1}`<br>(1 链路) | `{2,4,6}`<br>(3 链路) | `{1,2,3}`<br>(3 链路) | 仅 **1/3 链路重合 (`{2}`)**，靠单条慢链路拖累整体 ⚠️ | CP: 3/3<br>EP: 1/1 | ⚠️ 可撞车但对称性弱于 `F1` |
| **`F3_EP4_CP8`**<br>（可选高 EP 对照） | `fsdp=8, ep=4, efsdp=2`<br>`cp=8` | `{1,2,3}`<br>(3 链路, `119 GB/s`) | `{4}`<br>(1 链路, `46.8 GB/s`) | `{1..7}`<br>(7 链路) | `eFSDP` 1/1 链路撞 `CP=8`（1/7 慢链路拖累） ✅ | **CP: 7/7**<br>**EP: 3/3** ✅ | `Dense vs EP` 更强，但 `eFSDP=2` 静态显存翻倍且单流偏慢 |

### 2.2 推荐主力拓扑 `F1_CP8_Conflict` 的物理链路与拓扑边界

```mermaid
flowchart TB
    subgraph ALL["Dense FSDP = 8 & CP = 8 (Ranks 0..7) · 共享全部 7 条 UB 链路 (324 / 278 GB/s)"]
        subgraph EF0["eFSDP Group 0 (偶数卡: 0,2,4,6) · 3 条 UB 链路 (139 GB/s) · 100% 落入 CP=8"]
            R0["Rank 0 (Exp 0..E/2-1, S0)"]
            R2["Rank 2 (Exp 0..E/2-1, S1)"]
            R4["Rank 4 (Exp 0..E/2-1, S2)"]
            R6["Rank 6 (Exp 0..E/2-1, S3)"]
        end
        subgraph EF1["eFSDP Group 1 (奇数卡: 1,3,5,7) · 3 条 UB 链路 (139 GB/s) · 100% 落入 CP=8"]
            R1["Rank 1 (Exp E/2..E-1, S0)"]
            R3["Rank 3 (Exp E/2..E-1, S1)"]
            R5["Rank 5 (Exp E/2..E-1, S2)"]
            R7["Rank 7 (Exp E/2..E-1, S3)"]
        end
    end
    R0 <-->|"EP 0 (42 GB/s) · 与 Dense FSDP=8 重叠"| R1
    R2 <-->|"EP 1"| R3
    R4 <-->|"EP 2"| R5
    R6 <-->|"EP 3"| R7
```

**为什么 `F1_CP8_Conflict` 是基于 `FSDPTurbo` 的最优解？**
1. **零侵入 `FSDPTurbo` 核心**：无需改动 `parallel_state.py` 的网格构造顺序，仅通过 YAML 配置即可同时满足：
   - **`Dense FSDP (8)` vs `CP (8)`**：7/7 条 UB 链路 100% 重合（与 Round 1/2 `T1_overlap_8x8` 完全一致，预期 `2.0×~2.4×` 劣化）；
   - **`eFSDP (4)` vs `CP (8)`**：`eFSDP` 的全部 3 条物理 UB 链路（如 Rank 0 的 `{2,4,6}`）100% 撞入 `CP = 8`，同步集合通信受最慢 3 条链路木桶效应制约，双方同时膨胀 `~1.8×~2.0×`；
   - **`Dense FSDP (8)` vs `EP (2)`**：`EP` 的物理链路（如 `0↔1`）100% 落入 `Dense FSDP = 8` 覆盖范围，预期 `~1.8×~2.0×` 劣化；
   - **`eFSDP = 4` 的 HBM 与带宽红利**：相比 `eFSDP = 2`，同单卡专家体量下静态参数/优化器显存减半，且 `eFSDP` 单流带宽为 `139 GB/s`（`1 GB` 专家 `AllGather` 净耗时 **`~5.4 ms`**，**1:1 对齐 20T S3 实测 `5.8 ms`**）。
2. **8 卡无交换机 FullMesh 的拓扑边界说明**：
   - 数学上，任何满足 $\text{EP} \times \text{eFSDP} = 8$ 的二维专家网格，`EP` Peer 与 `eFSDP` Peer 必然互斥（`{1} ∩ {2,4,6} = ∅`）。
   - 在真实 20T 超节点（带 UB Switch）中，`EP` 与 `eFSDP` 会共享 NPU 进入 Switch 的物理上行端口而剧烈碰撞；在 8 卡直连 FullMesh 中，我们由 **`Dense FSDP = 8` vs `EP`** 复现 FSDP 与 EP 的物理链路碰撞，并同步通过 **`eFSDP RS` vs `EP Dispatch Bwd` + 计算流** 核查前序 PPT Slide 10 遗留的**片内 AIV 规约核 / HBM 三路竞争盲区**。

---

## 3. 基于 `FSDPTurbo` 的 20T 缩放模型结构与参数设计

### 3.1 `Qwen3MoeForCausalLM` 20T 外推配置（存放在 `examples/comm_contention_8p/`）

遵循 `FSDPTurbo` 开发守则（规则 12：参数 JSON 放在 `examples/` 而非 `fsdp_turbo/models/`），复用 `transformers.models.qwen3_moe.Qwen3MoeForCausalLM` + `examples/qwen3_moe/modeling_qwen3_moe.py`（融合 RMSNorm），仅通过 JSON 构造 20T 单层宽度：

| 配置字段 | `S2_1GB`（**主力档**） | `S3_2GB`（**高压拖尾档**） | 20T 外推对应与整除校验 |
| :--- | :---: | :---: | :--- |
| `num_hidden_layers` | `6` | `6` | `L1~L4` 共 4 层连续稳态前反向流水 |
| `hidden_size` ($H$) | `10240` | `10240` | **1:1 对齐 20T 宽度**；整除 `eFSDP=4` (`Shard(1)`) |
| `num_attention_heads` | `80` | `80` | `head_dim = 128`；整除 `CP=8`（每卡 10 Q 头） |
| `num_key_value_heads` | `16` | `16` | 5:1 GQA；**整除 `CP=8`（每卡 2 KV 头，避免 `ulysses_attention.py` 触发隐式 KV 膨胀）** |
| `moe_intermediate_size` ($d_{ff}$) | `4096` | `4096` | **1:1 对齐 20T 单专家尺寸（`251.66 MB` BF16）**；整除 `eFSDP=4` |
| `num_experts` ($E$) / `E_local` | **`8` / `4`** | **`16` / `8`** | `EP=2` 下每卡本地专家权重 **`1.01 GB` (S2)** / **`2.01 GB` (S3)** |
| `num_experts_per_tok` ($k$) | `2`（可选 `4`） | `2`（可选 `4`） | 配合 `fixed_router: true`，跨卡净流量稳定 `168 MB` (`~4.0 ms`) |
| `vocab_size` | `32768` | `32768` | 缩小词表避免 Embed/LM Head 挤占 96 GB 显存，聚焦 6 层核心冲突 |
| `attn_implementation` | **`sdpa`** | **`sdpa`** | 走 Ascend FlashAttention，杜绝 `eager` $O(S^2)$ 显存爆炸 |
| `data.batch_size` ($B$) / `max_seq_length` ($S$) | **`2` / `32768`** | **`2` / `32768`** | `CP=8` 下每卡 `S_local = 4096`，每卡总 Token 数 = **`8192`** |

### 3.2 `FSDPTurbo` CP 双模式对接与源码级注意点

在 YAML 的 `distributed.cp_plan` 中一键切换两种 CP 模式，复现 PPT 全部前反向 CP 形态：

1. **Ulysses CP 模式（`ulysses_parallel_size: 8, kv_allgather_parallel_size: 1`）**：
   - Patch 目标：`transformers.models.qwen3_moe.modeling_qwen3_moe.sdpa_attention_forward`（或 `transformers.integrations.sdpa_attention.sdpa_attention_forward`），`type: full_attention`。
   - 单层前向产生 `Q/K/V` A2A（`168 + 34 + 34 = 235 MB`）+ `Out` A2A（`168 MB`），反向对称产生 2 组 A2A。
   - ⚠️ **源码审计提示（`ulysses_attention.py` L48–59 因果 Mask 显存）**：`FSDPTurbo` 现有 `ulysses_context_parallel_attention` 在 `attention_mask is None` 时会调用 `_full_causal_mask_from_local()` 构造 `(B, 1, S_global, S_global)` 的 BF16 显式掩码。在 `B=2, S_global=32768` 下该临时 Mask 占 `4.3 GB`（`B=1, S_global=32768` 为 `2.15 GB`），96 GB HBM 可容纳（算完 SDPA 即释放）；若开启 `recompute: false` 时显存紧张，可在实验脚本中确认或切换 `B=4, S_global=16384`（仅 `2.15 GB`）兜底。
2. **KV-AllGather 模式（CSA2 Full 风格：`kv_allgather_parallel_size: 8, ulysses_parallel_size: 1`）**：
   - Patch 目标同上，`type: full_attention`（由 `kv_allgather_attention.py` 包装，前向 `all_gather_tensor_autograd` 聚合 `K`、`V`，反向自动 `reduce_scatter_tensor` 规约 `dK`、`dV`）。
   - 单层聚合后全局 `K + V` = `2 × (8 × 33.6 MB) = 537 MB`（净流量 `470 MB` @ `324 GB/s` → 单跑 **`~1.45 ms`**，**精准对齐 Round 1/2 S3 CSA2 基线 `1.45 ms`！**），且**无额外 $O(S^2)$ Mask 显存开销**。
3. **EP 与 `fixed_router` 对接**：
   - 直接在 YAML 设置 `ep_plan.dispatcher: fused` + **`ep_plan.fixed_router: true`**，复用 `FSDPTurbo` 内置的 `fixed_router_for_debug()`（轮询均衡分配 Token 到各专家），确保 8 卡负载均衡、零长尾抖动、稳定触发 `torch_npu` 融合 `grouped_matmul` 与 `all_to_all_single_autograd`。

---

## 4. 96 GB HBM 显存预算与计算/通信配比校验

### 4.1 单卡 HBM 峰值显存预算（`L = 6, B = 2, S_global = 32768, CP = 8, EP = 2, eFSDP = 4, FSDP = 8`）

| 显存项 | `S2_1GB`（有 AdamW / 无优化器） | `S3_2GB`（有 AdamW / 无优化器） | 计算明细 |
| :--- | :---: | :---: | :--- |
| **Dense 切分静态显存** (`FSDP=8`) | `3.02 GB` / `0.76 GB` | `3.02 GB` / `0.76 GB` | `Attn 251.7M × 6L + Emb/Head ~671M`，按 `16 B` (AdamW) / `4 B` (无优化器) |
| **MoE 切分静态显存** (`eFSDP=4`) | `12.08 GB` / `3.02 GB` | `24.16 GB` / `6.04 GB` | `S2: 503.3M/4 × 6L`；`S3: ×2` |
| **未切分权重双缓冲峰值** (1 层预取) | `3.02 GB` | `5.03 GB` | 同时驻留最多 2 层 BF16 完整权重 (`Dense 0.50 GB + MoE 1.01/2.01 GB`) |
| **反向未切分梯度缓冲峰值** | `~3.20 GB` | `~5.20 GB` | 当前层完整梯度 + 重叠 RS 缓冲 |
| **激活值显存**（默认关闭重算） | `~12.0 GB`（重算 `~3.5 GB`） | `~12.0 GB`（重算 `~3.5 GB`） | 每卡 `8192` tokens，`~2.0 GB/层 × 6L` |
| **Ulysses 临时 Mask 峰值**（仅 Ulysses） | `~4.3 GB`（KV-AG 为 `0`） | `~4.3 GB`（KV-AG 为 `0`） | `B=2, S=32K` 单层临时缓冲，用完即释 |
| **CANN / HCCL Buffer / Workspace** | `~8.0 GB` | `~8.0 GB` | 实测基座 `~5 GB` + 4 独立 HCCL 域缓冲 |
| **单卡预估峰值 HBM 合计** | **`~45.6 GB`**（无优 `~34.3 GB`）✅ | **`~61.7 GB`**（无优 `~41.3 GB`）✅ | **远低于 96 GB 显存红线，安全余量充足** |

> 建议遵循 `examples/deepseekv4/train_pro_comm.py` 的轻量设计，通过 `--enable-optimizer` 开关支持「纯前反向通信 Profiling（无优化器，显存更宽裕、单步更纯粹）」与「含 AdamW 完整训练步」一键切换。

### 4.2 计算空窗 vs 通信时长配比（基于 Round 1/2 950DT 实测带宽）

| 阶段 / 通信算子 | 通信域 / Stream | 单卡净流量 / 计算量 | 预期无冲突单跑耗时 | 预期并发冲突后耗时 |
| :--- | :--- | :---: | :---: | :---: |
| **QKV 投影 GEMM** | `compute_stream` | `2.47 TFLOPs` | `~3.0 ~ 4.2 ms` | — |
| **SDPA FlashAttention Fwd** (`2×32K` causal) | `compute_stream` | `5.50 TFLOPs` | **`~11 ~ 18 ms`** | 后续错峰黄金空窗 |
| **MoE Routed GroupedGEMM** (`top_k=2`) | `compute_stream` | `4.12 TFLOPs` | **`~6.0 ~ 8.0 ms`** | 反向约 `2×` (`~14 ms`) |
| **Dense FSDP AG (`layer.self_attn` 等)** | `FSDP2 AG` (`8` 卡, 7 链路) | `503 MB` (`440 MB`) | **`~1.36 ms`** | `~2.6 ms` |
| **eFSDP AG (`layer.mlp.experts`)** | `FSDP2 AG` (`4` 卡, 3 链路) | `S2: 1007 MB (755 MB)`<br>`S3: 2013 MB (1510 MB)` | **`S2: ~5.43 ms`**<br>**`S3: ~10.86 ms`** | **`S2: ~9.8 ms`**<br>**`S3: ~19 ms`** |
| **CP KV-AG (`kv_allgather=8`)** | `compute_stream` (`8` 卡, 7 链路) | `537 MB` (`470 MB`) | **`~1.45 ms`** | **`~2.8 ~ 3.0 ms`** |
| **CP Ulysses A2A (`ulysses=8`)** | `compute_stream` (`8` 卡, 7 链路) | `QKV 235 MB` + `Out 168 MB` | **`~0.9 + 0.6 ms`** | **`~1.9 + 1.3 ms`** |
| **EP Dispatch / Combine A2A (`ep=2`)** | `compute_stream` (`2` 卡, 1 链路) | `168 MB` 跨卡净流量 | **`~4.0 ms` × 2** | 撞 Dense FSDP 时 **`~7~8 ms`** |

---

## 5. 关键源码审计：`FSDPTurbo` 原生 FSDP2 预取行为与冲突构造要点

### 5.1 必须注意的 `FSDPTurbo` 预取现状（审计发现！）

阅读 `fsdp_turbo/distributed/expert_parallel/expert_fully_shard_parallel.py` 与 `fsdp_turbo/distributed/fully_shard_parallel/fully_shard_parallel.py` 发现一个极其关键的现状行为：

- **现状 1（`fsdp_implementation: native` 模式）**：
  - `fully_shard_parallel_modules()` 仅对 `fsdp_plan.apply_modules`（如 `model.layers.{*}`）调用 `set_modules_to_forward/backward_prefetch`；
  - `expert_fully_shard_modules()` **并未对 `mlp.experts`（`eFSDP`）配置前向预取**！
  - 这意味着如果完全按默认 YAML 跑 `native` 模式：
    - **前向**：只有 `Dense FSDP AG (Layer L+1)` 会提前预取并与 `CP_L / EP_L` 碰撞；而体积最大的 **`eFSDP AG (Layer L experts)` 会在进入 `mlp.experts` 时才同步触发，不会与前向 `CP_L` 重叠**！
    - **反向**：`mlp.experts` 的 `post_backward` 会自动异步发射 `eFSDP RS`，且 PyTorch 原生 FSDP2 反向隐式预取会按 `post_forward_order` 逆序预取，因此反向碰撞会自动发生。
- **现状 2（`fsdp_implementation: custom` + `hook_modules: [model.layers.{*}]` 模式）**：
  - `FSDPTurbo` 自研的 `fine_grained_fully_shard` 支持通过 `hook_modules` 把 `eFSDP` 的 pre-forward Hook 挂到外层 `model.layers.{L}` 上，并分配独立 `comm_ctx_index` 流，使得 `eFSDP AG` 在**进入 `Layer L` 的瞬间即与 `Dense FSDP AG` 同步并发启动**，天然直接撞上 `Layer L` 内部的 `CP_L`！

### 5.2 本轮基线实验的原生预取配置方案（无任何错峰代码）

为了同时看清「**PyTorch 原生 FSDP2 标准 1 层预取**」与「**`FSDPTurbo` 现网 `custom` `hook_modules` 形态**」下的完整 5 类竞争，设计两种零错峰配置（均无需改 `fsdp_turbo/` 核心库）：

1. **基线形态 A（主力 · 原生 FSDP2 显式 1 步全链路预取，`fsdp_implementation: native`）**：
   - YAML 配置 `fsdp_plan.apply_modules` 包装 `model.layers.{*}`（`reshard_after_forward: true`），`ep_plan.apply_efsdp_modules` 包装 `model.layers.{*}.mlp.experts`。
   - 在实验启动脚本完成 `model = FSDPTurbo(config, model)` 后，仅调用 PyTorch 原生 API `set_modules_to_forward_prefetch` / `set_modules_to_backward_prefetch`，将 `eFSDP` 模块也纳入标准 1 步执行链：
     - **前向原生 1 步链**：`layer[L]`（Dense FSDP）──► 预取 `[layer[L].mlp.experts]`（eFSDP）；`layer[L].mlp.experts` ──► 预取 `[layer[L+1]]`（Dense FSDP）。
       - **效果**：进入 `layer[L]`（执行 `QKV → CP_L`）时，后台 `eFSDP AG (1GB/2GB)` 正在跑 3 条 UB 链路 → **前向正面撞死 `CP_L`（`F1 / E1`）**；进入 `mlp.experts` 附近（执行 `EP_L`）时，后台 `Dense FSDP AG (8卡)` 正在跑 → **前向撞上 `EP_L`（`F2`）**！
     - **反向原生 1 步链**：`layer[L].mlp.experts` ──► 预取 `[layer[L]]`（`Dense FSDP AG` 撞 `EP_L Combine Bwd`）；`layer[L]` ──► 预取 `[layer[L-1].mlp.experts]`（`eFSDP AG` 撞 `CP_L Bwd`）；同时 `post_backward` 自动发射的 **`eFSDP RS` + `Dense RS`** 与 **`EP_L Dispatch Bwd` / `CP_L Bwd`** 形成 `B1 / B2` 碰撞！
2. **基线形态 B（补充对照 · `FSDPTurbo` 原生 `custom` + `hook_modules`）**：
   - 纯 YAML 切换 `fsdp_implementation: custom`、`hook_modules: ["model.layers.{*}"]`，直接观测 `FSDPTurbo` 现网细粒度多流策略下的真实竞争现状。
3. **无冲突标定对照（`P0_Serial_Ref`）**：
   - 关闭前后向预取（`num_to_forward_prefetch: 0, num_to_backward_prefetch: 0`，不挂 `eFSDP` 预取链），用于精确读取 `CP`、`EP`、`FSDP` 在无重叠时的硬件单跑基准耗时。

---

## 6. 目录规划、Profiler 采集与验收标准

### 6.1 严格遵循 `FSDPTurbo` 开发守则的落位规划

严格遵守 `FSDPTurbo/AGENTS.md` 与 `fsdp-turbo-dev-guide` 全部 17 条规则：
- **零侵入 `fsdp_turbo/` 核心代码**：本轮基线实验全部收口在独立示例目录 **`FSDPTurbo/examples/comm_contention_8p/`** 下（作为 `examples/` 使用方，不触碰 `fsdp_turbo/` 内部模块、不在 `models/` 下放 JSON、不散落 `torch.npu.*` / `print`）；
- **规划文件清单（待审阅通过后再创建）**：
  - `model_config_20t_s2.json` / `model_config_20t_s3.json`：20T 缩放 `Qwen3Moe` 模型参数（`S2_1GB` / `S3_2GB`）；
  - `config_8p_ulysses_s2.yaml` / `config_8p_kvag_s2.yaml` / `config_8p_kvag_s3.yaml`：`FSDPTurbo` 分布式、EP、CP 与 Profiler 配置；
  - `train_contention_bench.py`：复用 `FSDPTurbo`、`split_sequence_batch`、`create_profiler`、`torch.accelerator`、`print_rank` 的 8 卡模拟训练与打点入口；
  - `run_contention_8p.sh`：一键运行 4 组基线实验并导出 Trace 与汇总日志。

### 6.2 Profiling 采集与首批实验矩阵

- **环境变量**：`HCCL_BLOCKING_WAIT=0`、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`、`TASK_QUEUE_ENABLE=1`。
- **Profiler 配置**：直接复用 `fsdp_turbo/training/profiler.py` 的 `create_profiler`（自动开启 `ProfilerLevel.Level1` + `PipeUtilization`），Schedule 设为 `wait_steps=2, warmup_steps=2, active_steps=2`（总计 6 Steps，取 Step 4~5 稳态 Trace），开启 `record_shapes: true`、`profile_memory: true`。
- **首批 4 组核心实验（总运行时间 `< 10` 分钟）**：

| 实验编号 | FSDP2 / 预取配置 | 并行拓扑 | CP 模式 | 规模档位 | 观测目标 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp 1** | `P0_Serial_Ref`（关预取） | `F1_CP8_Conflict` | `kv_allgather` | `S2_1GB` | 标定 `KV-AG / EP / eFSDP / Dense FSDP` 无冲突单跑基线 |
| **Exp 2** | `native` 1 步全链路预取（无错峰） | `F1_CP8_Conflict` | `kv_allgather` | `S2_1GB` | 观测前反向 `F1 (AG vs KV-AG)`、`F2/B2 (FSDP vs EP)`、`B1 (RS vs dKV-RS)` 冲突倍率 |
| **Exp 3** | `native` 1 步全链路预取（无错峰） | `F1_CP8_Conflict` | `ulysses` | `S2_1GB` | 观测前反向 `E1 (eFSDP AG vs Ulysses A2A)` 与 `B2 (RS vs A2A)` 冲突与总带宽损失 |
| **Exp 4** | `native` 1 步预取（可选加测 `custom`） | `F1_CP8_Conflict` | `kv_allgather` | `S3_2GB` | 验证 `2 GB` MoE 在 96 GB 内安全运行，观测长 AG/RS 拖尾二次碰撞 |

**验收判据**：
1. **显存合规**：`S2_1GB` 峰值 HBM `< 55 GB`，`S3_2GB` 峰值 HBM `< 75 GB`，全程零 OOM；
2. **真并发校验**：Ascend Profiler Trace 中 FSDP2 的 HCCL 通信流（`AG/RS`）与主计算流上的 `CP`/`EP` HCCL 通信在时间轴上真实重叠（Overlap > 50%）；
3. **冲突显著可量化**：对比 `Exp 1` 与 `Exp 2/3/4`，稳态层 `L1~L4` 中 `CP` 耗时膨胀达到 **`~1.6×~2.0×+`**、`EP` 在与 `Dense FSDP` 重叠处出现明显拉长，端到端单步耗时呈现可复现的通信暴露损失，为下一步在 `FSDPTurbo` 中实现「错峰门控」提供清晰基准。

---

# 第二部分：适配 `FSDPTurbo` 框架的通信错峰调度系统设计

> **设计目标**：在第一部分 8 卡基线实验完成冲突取证后，将「平面感知 + 硬件 Event 门控错峰调度」以**低侵入、高内聚、零模型耦合、严格符合 `FSDPTurbo` 17 条开发守则**的方式集成进 `fsdp_turbo/distributed/`，覆盖前向权重预取（`AG`）与反向双流分离（`Bwd AG` / `Bwd RS`）全流程。

---

## 7. 总体系统架构设计（适配 `FSDPTurbo` 分层与边界约束）

### 7.1 模块边界与开发守则合规性

对照 `FSDPTurbo/.agent/skills/fsdp-turbo-dev-guide/SKILL.md` 核心约束，错峰子系统全部收口在 **`fsdp_turbo/distributed/comm_stagger/`** 下：

- **规则 4（高内聚、禁止跨业务模块依赖）**：`comm_stagger` 位于 `distributed/` 内部，仅依赖标准库、`torch`、`fsdp_turbo.utils`、`fsdp_turbo.fsdp_turbo_config` 与同域 `distributed/` 子模块，**不依赖 `memory/`、`quantization/`、`training/`**；
- **规则 8（`models/` 叶子隔离）**：**绝不导入任何 `fsdp_turbo.models`**；CSA2 Reuse 层等结构差异全部通过配置元信息或通用 `has_cp_comm` 声明表达；
- **规则 1 & 2（设备无关）**：所有跨流同步原语统一调用 `torch.accelerator.Event()` 与 `torch.accelerator.current_stream()`，**零 `torch.npu` / `torch.cuda` 硬编码**；
- **规则 5（配置集中校验）**：在 `DistributedConfig` 中新增 `comm_stagger: CommStaggerConfig`，校验逻辑统一收敛到 `FSDPTurboConfig.validate_comm_stagger_config()`，运行期只读；
- **关闭即零开销**：`comm_stagger.enabled: false` 时，所有 Emitter 与 Consumer 走原路径（单次布尔判断跳过），对现有训练与基线实验 **0 副作用**。

### 7.2 框架分层架构图

```mermaid
flowchart TB
    subgraph CFG["1. 配置与校验层 (fsdp_turbo_config.py)"]
        C1["FSDPTurboConfig.__post_init__()"]
        C2["DistributedConfig.comm_stagger: CommStaggerConfig"]
        C1 --> C2
    end

    subgraph ORCH["2. 顶层装配层 (fsdp_turbo.py)"]
        O1["FSDPTurbo.__init__()"]
        O2["CommPlaneClassifier\n(识别共享UB vs 隔离RoCE/正交平面)"]
        O3["StaggerPlanBuilder\n(构建逐层静态前/反向锚点与放行优先级表)"]
        O1 --> O2
        O1 --> O3
    end

    subgraph CORE["3. 错峰调度核心 (distributed/comm_stagger/)"]
        S1["CommStaggerCoordinator (Event Bus)"]
        S2["ExecutionContext Stack\n(当前 layer_idx & FORWARD / RECOMPUTE / BACKWARD)"]
        S3["DeferredPrefetchQueue\n(按 AnchorKey 暂存待下发 AG 任务)"]
        S4["DeferredReduceQueue\n(按 AnchorKey 暂存待下发 RS 任务)"]
        S1 --- S2
        S1 --- S3
        S1 --- S4
    end

    subgraph EMIT["4. 信号发射侧 · Signal Emitters (CP / EP 集合通信出口)"]
        E1["ulysses/utils.py\n(A2A #1 Fwd / Bwd & Recomp 计数触发)"]
        E2["kv_allgather/utils.py\n(末次 KV AG / Recomp KV AG 触发)"]
        E3["expert_parallel/dispatcher.py\n(EP Combine Bwd / EP Dispatch Bwd 触发)"]
    end

    subgraph CONS["5. 门控消费侧 · Gate Consumers (fine_grained_fully_shard/)"]
        G1["FSDPState\n(_pre_forward / _pre_backward 拦截激进预取\n_root_post_backward_final_callback 兜底排空)"]
        G2["FSDPParamGroup\n(unshard 注入 AG/CopyIn wait_event\npost_backward 立即 reshard + 暂存 RS)"]
    end

    subgraph HW["6. 设备硬件执行层 (Ascend CANN Task Scheduler · 零 Host 阻塞)"]
        H1["compute_stream (AI Core + CP/EP + RecordEvent)"]
        H2["all_gather_copy_in_stream & all_gather_stream (WaitEvent -> AG)"]
        H3["reduce_scatter_stream (WaitEvent(wgrad & anchor) -> RS)"]
        H1 -. "Hardware Event Signal" .-> H2
        H1 -. "Hardware Event Signal" .-> H3
    end

    C2 --> O1
    O2 --> S1
    O3 --> S1
    EMIT -- "record_event() & signal(layer, anchor, ev)" --> S1
    S1 -- "按优先级回调释放 AG / RS 任务" --> CONS
    G1 --> G2
    EMIT --> H1
    G2 --> H2
    G2 --> H3
```

---

## 8. 核心机制深度解析：如何做到「零 Host 阻塞」的跨流等待？

### 8.1 必须避开的底层陷阱：「Future Event（未来事件）」失效悖论

在 CUDA 与昇腾 CANN（`aclrtStreamWaitEvent`）异步流模型中，存在一条硬件铁律：

> **Host 侧下发顺序铁律**：`producer_stream` 上的 `event.record()` **必须在 Host 侧严格早于** `consumer_stream` 上的 `stream.wait_event(event)` 被调用！

若沿用原生 FSDP2 的习惯——在 `Layer L` 入口（`t_host = 0`）就立刻调用 `Layer L+1.unshard()` 并让 `fsdp_ag_stream` 去 `wait_event(ev_cp_done)`——此时 Python 主线程尚未执行到 `CP_L`，`ev_cp_done` 尚未被 `record()`，底层驱动会将对未记录事件的 `wait_event` 视作 **No-Op（立即完成）**，导致 `FSDP AG` 立刻抢跑并撞死 `CP_L`！

### 8.2 正确解：「Host 侧延迟下发（Deferred Enqueue） + Device 侧硬件门控（Hardware WaitEvent）」

解决上述悖论的核心范式是 **把 FSDP2 的 Host 侧任务入队时机，后移到锚点通信刚完成 Host 入队的微秒瞬间**，同时利用硬件 `Event` 保障 Device 侧零 Host 阻塞：

1. **为什么「零 Host 阻塞」？**
   - Python 主线程始终在高速异步向 CANN `TASK_QUEUE` 推送算子（`TASK_QUEUE_ENABLE=1`），**全程不调用 `synchronize()` 或 `event.synchronize()`**；
   - `CP_L` 刚完成 Host 入队（此时 NPU 硬件可能还在算上一层的 GEMM），Emitter 立刻在 `compute_stream` 队列尾部压入一个轻量 `RecordEvent(ev_anchor)` 指令，随后在微秒内把 `L+1` 的 `WaitEvent(ev_anchor) + AllGather` 压入 `fsdp_ag_stream` 队列；
   - Host 立即继续下发 `FlashAttention_L`，NPU 硬件 Task Scheduler 在设备端精确挂起 `fsdp_ag_stream`，待 `CP_L` 硬件执行完毕的**同一微秒**自动唤醒 `fsdp_ag_stream`！
2. **前向 `AG` 必须双流同时门控（`copy_in` + `all_gather`）**：
   - 审阅 PyTorch FSDP2 与 `fine_grained_fully_shard/param_group.py` 可知，一次 `unshard()` 涉及两条内部流：`all_gather_copy_in_stream`（把分片参数拷入连续通信缓冲）与 `all_gather_stream`（执行 HCCL `AllGather`）。
   - 若只对 `all_gather_stream` 插 `wait_event`，`copy_in` 会提前起跑抢占 HBM 带宽或打破流间事件假设；因此门控必须在两条流上同步注入 `wait_event(ev_anchor)`。
3. **反向 `RS` 必须满足「立即 `reshard` + 双 Event 门控」**：
   - 在 `FSDPParamGroup.post_backward()` 被 Autograd 触发时：
     - **先立即执行 `self.reshard()`**：立刻释放本层 `1~2 GB` 未切分 BF16 权重，**绝不因延迟 RS 而额外滞留权重显存**；
     - **记录数据就绪事件 `ev_wgrad_ready`**：在 `compute_stream` 打点，保证 `wgrad` 计算结果落盘；
     - **暂存 `DeferredReduceTask`**，直到 `EP Disp Bwd`（或重算 `KV AG` / `Ulysses CP Bwd #1`）完成 Host 入队并记录 `ev_anchor` 时，才向 `reduce_scatter_stream` 同时注入：
       - `reduce_scatter_stream.wait_event(ev_wgrad_ready)`（数据正确性依赖）
       - `reduce_scatter_stream.wait_event(ev_anchor)`（错峰防碰撞门控）
       - 随后下发 `_call_foreach_reduce(...)`。

### 8.3 前向跨流 Event 门控握手时序图（Sequence Diagram）

```mermaid
sequenceDiagram
    autonumber
    participant Host as Python Host 线程
    participant Comp as compute_stream (AI Core + CP/EP)
    participant Coord as CommStaggerCoordinator
    participant AG as fsdp_ag_stream (含 copy_in 流)
    participant HW as Ascend Device Task Scheduler

    Note over Host,HW: 进入 Layer L 前向 (L 权重已就绪，需要预取 Layer L+1)
    Host->>Coord: Layer L _pre_forward 拦截原生预取
    Coord->>Coord: 查表 Layer L 属于共享 UB 平面且含 CP 通信
    Coord->>Coord: 注册 DeferredPrefetchTask([Attn_L+1, Shared_L+1, MoE_L+1]) 挂在 FWD_CP_PRIMARY_DONE

    Host->>Comp: 下发 QKV_L GEMM (异步入队)
    Host->>Comp: 下发 CP_L #1 (KV AG 或 Ulysses QKV A2A，异步入队)
    Host->>Comp: ev_cp1 = Event() ev_cp1.record(compute_stream)
    Host->>Coord: signal(L, FWD_CP_PRIMARY_DONE, ev_cp1)

    Note over Host,AG: 仅耗时数微秒 · 零 Host 阻塞
    Coord->>AG: all_gather_copy_in_stream.wait_event(ev_cp1)
    Coord->>AG: all_gather_stream.wait_event(ev_cp1)
    Coord->>AG: 按顺序下发 unshard(): 1.Attn_L+1 -> 2.Shared_L+1 -> 3.MoE_L+1
    Host->>Comp: 继续下发 FlashAttn_L (纯计算黄金空窗)

    Note over Comp,HW: ===== 以下为 NPU 硬件真实并发执行时间轴 =====
    HW->>Comp: 执行 QKV_L -> 执行 CP_L #1 (独占 100% UB 带宽!)
    HW-->>AG: 硬件挂起等待 ev_cp1 (0 UB 流量 · 0 竞争)
    Comp-->>HW: CP_L #1 硬件完成 -> 触发 ev_cp1
    par 完美错峰重叠执行
        HW->>Comp: 立即执行 FlashAttn_L (AI Core 满载)
    and
        HW->>AG: 瞬间唤醒! 依次执行 Attn_L+1 -> Shared_L+1 -> MoE_L+1 AG
    end
```

### 8.4 反向 AG / RS 双流分离错峰握手时序图（Sequence Diagram）

```mermaid
sequenceDiagram
    autonumber
    participant Host as Python Host 线程
    participant Comp as compute_stream (反向计算 + EP/CP)
    participant Coord as CommStaggerCoordinator
    participant AG as fsdp_ag_stream (Bwd 预取 L-1)
    participant RS as fsdp_rs_stream (Bwd 规约 L 梯度)

    Note over Host,RS: 进入 Layer L 反向 (执行序: EP Comb -> MoE GEMM -> EP Disp -> Attn -> CP Bwd)
    Host->>Comp: 下发 EP_L Combine Bwd A2A
    Host->>Comp: ev_comb.record(compute_stream)
    Host->>Coord: signal(L, BWD_EP_COMBINE_DONE, ev_comb)
    Coord->>AG: wait_event(ev_comb) -> 按反转优先级下发: 1.MoE_L-1 AG -> 2.Dense_L-1 AG
    Note right of AG: 精准吃满窗口 1 (MoE_L GEMM Bwd · 2x 计算窗)

    Host->>Comp: 下发 MoE_L GroupedGEMM Bwd (产出 dgrad + wgrad)
    Host->>Coord: MoE_L post_backward() 立即 reshard() 释放权重并记录 ev_wgrad
    Coord->>Coord: 暂存 DeferredReduceTask(MoE_L) 挂载到目标反向锚点

    Host->>Comp: 下发 EP_L Dispatch Bwd A2A (无 RS 抢占!)
    alt 无重算 & CSA2 (KV 已保留)
        Host->>Comp: ev_anchor = ev_ep_disp.record(compute_stream)
        Host->>Coord: signal(L, BWD_EP_DISPATCH_DONE, ev_anchor)
    else 开启重算 (Recompute KV AG)
        Host->>Comp: 下发重算 KV AllGather -> ev_recomp.record()
        Host->>Coord: signal(L, BWD_RECOMP_CP_DONE, ev_recomp)
    else Ulysses CP 反向 (2x A2A)
        Host->>Comp: 下发 Gate+O Bwd -> 下发 CP Bwd A2A #1 -> ev_cp_bwd1.record()
        Host->>Coord: signal(L, BWD_CP_PRIMARY_DONE, ev_cp_bwd1)
    end

    Coord->>RS: wait_event(ev_wgrad) + wait_event(ev_anchor)
    Coord->>RS: 下发 _call_foreach_reduce(MoE_L 梯度 RS)
    Host->>Comp: 下发 Attn_L Bwd (纯计算 2.5x 巨窗，与 RS 完美并发!)
    Note over AG,RS: AG 与 RS 走独立 Stream 且落入不同计算窗，全程零互抢、零撞 EP/CP!
```

---

## 9. 核心接口契约与 UML 类图

### 9.1 UML 类图（`fsdp_turbo/distributed/comm_stagger/` 及扩展点）

```mermaid
classDiagram
    class CommStaggerConfig {
        +bool enabled = False
        +Literal~auto,always,off~ plane_policy = "auto"
        +Optional~int~ supernode_size = None
        +bool enable_forward_stagger = True
        +bool enable_backward_ag_stagger = True
        +bool enable_backward_rs_stagger = True
        +list~int~ reuse_layer_indices
        +int expected_fwd_cp_calls_per_layer = 0
        +bool strict_safety_flush = True
    }

    class AnchorPoint {
        <<enumeration>>
        FWD_LAYER_ENTER
        FWD_CP_PRIMARY_DONE
        FWD_LAYER_EXIT
        BWD_LAYER_ENTER
        BWD_EP_COMBINE_DONE
        BWD_EP_DISPATCH_DONE
        BWD_RECOMP_CP_DONE
        BWD_CP_PRIMARY_DONE
        BWD_STEP_FINALIZE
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
        -ParallelState parallel_state
        -Optional~int~ supernode_size
        +classify_fsdp_group(group: ProcessGroup, vs_groups: Sequence~ProcessGroup~) CommPlane
        +build_plane_map() dict~str, CommPlane~
    }

    class LayerStaggerPlan {
        +int layer_idx
        +bool has_fwd_cp_comm
        +int expected_fwd_cp_calls
        +AnchorPoint fwd_prefetch_anchor
        +list~FSDPState~ fwd_prefetch_targets
        +AnchorPoint bwd_ag_anchor
        +list~FSDPState~ bwd_ag_targets
        +AnchorPoint bwd_rs_anchor
        +bool bypass_efsdp_gate
    }

    class StaggerPlanBuilder {
        -FSDPTurboConfig config
        -CommPlaneClassifier classifier
        +build(model: Module, fsdp_states: Sequence~FSDPState~) dict~int, LayerStaggerPlan~
    }

    class DeferredPrefetchTask {
        +int src_layer_idx
        +list~FSDPState~ targets
        +bool issued
        +execute(gate_event: Optional~Event~) None
    }

    class DeferredReduceTask {
        +int layer_idx
        +FSDPParamGroup param_group
        +list~FSDPParam~ params_with_grad
        +list~Tensor~ unsharded_grads
        +Event wgrad_ready_event
        +bool issued
        +execute(gate_event: Optional~Event~) None
    }

    class CommStaggerCoordinator {
        +bool enabled
        -dict~int, LayerStaggerPlan~ layer_plans
        -list~tuple~int, ExecutionPhase~~ phase_stack
        -dict~tuple, list~DeferredPrefetchTask~~ pending_prefetches
        -dict~tuple, list~DeferredReduceTask~~ pending_reduces
        -dict~tuple, int~ cp_call_counters
        +enter_layer(layer_idx: int, phase: ExecutionPhase) None
        +exit_layer(layer_idx: int, phase: ExecutionPhase) None
        +register_prefetch(layer_idx: int, anchor: AnchorPoint, task: DeferredPrefetchTask) None
        +register_reduce(layer_idx: int, anchor: AnchorPoint, task: DeferredReduceTask) None
        +signal(anchor: AnchorPoint, event: Event, is_cp_call: bool) None
        +flush_layer_prefetches(layer_idx: int) None
        +flush_all_pending_reduces() None
        +reset_step() None
    }

    class FSDPState_Ext {
        <<fine_grained_fully_shard/state.py>>
        +Optional~CommStaggerCoordinator~ stagger_coordinator
        +int layer_idx
        +_pre_forward(...)
        +_pre_backward(...)
        +_root_post_backward_final_callback()
    }

    class FSDPParamGroup_Ext {
        <<fine_grained_fully_shard/param_group.py>>
        +unshard_with_gate(gate_event: Optional~Event~)
        +post_backward(...)
        +_launch_foreach_reduce(params, grads, wgrad_ev, gate_ev)
    }

    CommStaggerConfig --> StaggerPlanBuilder : configures
    CommPlaneClassifier --> StaggerPlanBuilder : feeds CommPlane
    StaggerPlanBuilder --> LayerStaggerPlan : produces
    CommStaggerCoordinator o-- LayerStaggerPlan : owns
    CommStaggerCoordinator o-- DeferredPrefetchTask : queues
    CommStaggerCoordinator o-- DeferredReduceTask : queues
    LayerStaggerPlan --> AnchorPoint : references
    CommStaggerCoordinator --> ExecutionPhase : tracks
    FSDPState_Ext --> CommStaggerCoordinator : delegates prefetch & flush
    FSDPParamGroup_Ext --> CommStaggerCoordinator : defers RS & accepts gate_event
```

### 9.2 YAML 配置接口规范（向后完全兼容）

在现有 `distributed:` 下新增可选字段 `comm_stagger:`（默认关闭）：

```yaml
distributed:
  # ... 现有 fsdp_plan / ep_plan / cp_plan 保持完全不变 ...
  fsdp_plan:
    fsdp_implementation: custom   # 错峰调度依托 fine_grained_fully_shard 扩展点
    num_to_forward_prefetch: 1
    num_to_backward_prefetch: 1
    # ...

  comm_stagger:
    enabled: true
    # auto: 按物理平面/Peer 重叠度自动决定是否门控（隔离平面自动直发抢跑）
    # always: 强制门控（用于 8 卡消融实验）；off: 等价关闭
    plane_policy: auto
    # 可选：集群单超节点卡数（如 8 / 384）；不填时默认按当前 world_size 判定机内共享平面
    supernode_size: 8
    enable_forward_stagger: true
    enable_backward_ag_stagger: true
    enable_backward_rs_stagger: true
    # 可选：CSA2 Reuse 等 0 主 KV 通信层索引（空则所有层按 CP 模式统一推导）
    reuse_layer_indices: []
    # 可选：单层前向主 Attention 前连续 CP 集体通信次数（0 表示由 CP 类型自动推导，如 KV-AG K+V=2 次，Ulysses QKV=3 次）
    expected_fwd_cp_calls_per_layer: 0
```

### 9.3 Signal Emitter 极简接入契约（仅 2~3 行无侵入埋点）

在 `ulysses/utils.py`、`kv_allgather/utils.py`、`expert_parallel/dispatcher.py` 的集合通信出口，统一通过一个模块级轻量接口 `emit_comm_done(kind: CommKind)` 发出事件（`coordinator` 未启用时为单次 `None` 判定，零额外开销）：

- **`kv_allgather/utils.py` (`kv_allgather`)**：
  - 前向 `all_gather_tensor_autograd` 返回后调用 `emit_comm_done(CommKind.CP_KV_AG)`；
  - Coordinator 根据当前 `phase_stack` 自动路由：`FORWARD` → 累加本层 CP 计数，达末次时触发 `FWD_CP_PRIMARY_DONE`；`RECOMPUTE_FORWARD` → 达末次时触发 `BWD_RECOMP_CP_DONE`。
- **`ulysses/utils.py` (`ulysses_all_to_all`)**：
  - 通过薄 `autograd.Function` 或 Tensor Backward Hook，在前向 QKV 末次 A2A 后触发 `FWD_CP_PRIMARY_DONE`（若在 `RECOMPUTE_FORWARD` 则触发 `BWD_RECOMP_CP_DONE`）；在反向第 1 次 A2A（即 `Out` 梯度 A2A）后触发 `BWD_CP_PRIMARY_DONE`。
- **`expert_parallel/dispatcher.py` (`alltoall_dispatch` / `alltoall_combine`)**：
  - 在 `alltoall_combine` 的反向出口触发 `BWD_EP_COMBINE_DONE`（放行 `Bwd AG`）；
  - 在 `alltoall_dispatch` 的反向出口触发 `BWD_EP_DISPATCH_DONE`（无重算/CSA2 时放行 `Bwd RS`）。

---

## 10. 调度核心流程图与生命周期状态机

### 10.1 `CommStaggerCoordinator` 调度决策流程图

```mermaid
flowchart TD
    A["FSDP2 触发预取 (unshard) 或 反向规约 (post_backward)"] --> B{"comm_stagger.enabled?"}
    B -- "否" --> Z0["走原 FSDP2 立即下发路径"]
    B -- "是" --> C{"CommPlaneClassifier 判定该组平面"}
    C -- "ISOLATED_PLANE\n(纯跨超节点 RoCE / 物理正交)" --> Z1["自动 Bypass 门控\n直接抢跑掩盖慢速通信"]
    C -- "SHARED_UB\n(共享物理 UB 链路)" --> D{"查 LayerStaggerPlan 目标锚点"}

    D -- "锚点为 LAYER_ENTER\n(如 CSA2 Reuse 层 / 无 CP 场景)" --> Z2["无需等待不存在的 CP\n层头直接顺序放行"]
    D -- "锚点为 CP / EP 通信出口" --> E["注册 DeferredTask 到 Coordinator 队列\n(若为 RS: 当场立即 reshard 释放权重并记录 ev_wgrad)"]

    E --> F["等待主计算流执行至对应 CP/EP 通信出口"]
    F --> G{"Emitter 收到完成信号\n检查 phase_stack 与计数"}
    G -- "尚未达到本层末次 CP 调用\n(例如 K 完但 V 尚未完)" --> F
    G -- "达到末次调用!" --> H["在 compute_stream 记录硬件 ev_anchor\n(零 Host 阻塞)"]
    H --> I["按优先级弹出挂起队列:\n前向: Attn -> SharedExp -> eFSDP MoE\n反向 AG: eFSDP MoE -> Dense\n反向 RS: MoE RS -> Dense RS"]
    I --> J["向目标 FSDP 流注入 wait_event(ev_anchor)\n(RS 额外 wait_event(ev_wgrad))\n随后下发 HCCL AG / RS"]

    J --> K{"层退出 / 反向终结兜底检查"}
    K -- "存在因异常分支未触发的残留任务" --> L["flush_layer_prefetches / flush_all_pending_reduces\n强制兜底排空 (绝不死锁/绝不丢梯度)"]
    K -- "队列已空" --> M["本层完成 · 零竞争进入下一层"]
```

### 10.2 单层生命周期状态机（含 Recompute 分支）

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> FWD_ENTER : Layer L 前向进入
    FWD_ENTER --> FWD_AG_ISSUED : Reuse层 / 隔离平面 (直发 L+1 AG)
    FWD_ENTER --> FWD_WAIT_CP : 共享UB且有CP (挂起 L+1 AG)
    FWD_WAIT_CP --> FWD_AG_ISSUED : 收到末次 CP #1 ev_cp1 (放行 L+1 AG)
    FWD_WAIT_CP --> FWD_AG_ISSUED : Layer L 退出兜底 flush
    FWD_AG_ISSUED --> BWD_WAIT_EP_COMB : 进入 Layer L 反向

    BWD_WAIT_EP_COMB --> BWD_AG_ISSUED : 收到 EP Comb Bwd ev_comb (放行 L-1 AG)
    BWD_WAIT_EP_COMB --> BWD_AG_ISSUED : 无EP场景 (反向入口直发 L-1 AG)

    BWD_AG_ISSUED --> BWD_RS_DEFERRED : MoE_L post_backward (立即reshard + 暂存RS)
    BWD_RS_DEFERRED --> BWD_RECOMP_CP : 开启 Recompute (进入 RECOMPUTE_FORWARD)
    BWD_RECOMP_CP --> BWD_RS_ISSUED : 重算 CP 完成 ev_recomp (放行 MoE_L RS)
    BWD_RS_DEFERRED --> BWD_RS_ISSUED : 无重算 -> 收到 EP Disp Bwd 或 CP Bwd #1 信号
    BWD_RS_DEFERRED --> BWD_RS_ISSUED : 步末 _root_post_backward 兜底 flush

    BWD_RS_ISSUED --> IDLE : reset_step() 清理状态
```

---

## 11. 全场景深度讨论与边界处理策略

### 11.1 场景 1：Ulysses CP（前反向各 2 次 A2A）与「拖尾撞车」临界控制

- **前向**：
  - `FSDPTurbo` 的 `ulysses_attention.py` 在 Attention 前依次对 `Q`、`K`、`V` 执行 **3 次连续 `ulysses_all_to_all`**（`expected_fwd_cp_calls = 3`），在 Attention 后对 `Out` 执行第 2 阶段 `A2A`。
  - **关键计数门控**：Coordinator 必须等到 **第 3 次（`V`）A2A 完成入队后** 才发射 `FWD_CP_PRIMARY_DONE` 放行 `L+1` 预取，**绝不能在 `Q` A2A 刚结束时开闸**，否则会直接撞上紧随其后的 `K`/`V` A2A！
  - **拖尾溢出风险区判据**：当单层 `T_FSDP_AG(Dense + eFSDP) > T_FlashAttn_Fwd` 时（例如 `S3_2GB` 档位下 `12.9 ms` 贴近 `11~18 ms` 窗口上限），`eFSDP AG` 尾部可能伸入第 2 次 `Out A2A`。框架通过 **「先小后大」放行序（`Attn → SharedExp → eFSDP MoE`）** 确保 `Layer L+1` 急需的 Dense 权重绝不被队头阻塞，且即使极端拖尾也只影响最末一小段；未来在带 UB Switch 的大集群中，还可叠加硬件低优 QoS 对拖尾区做次级兜底。
- **反向**：
  - `Bwd AG (L-1)` 挂在 `EP_L Combine Bwd` 后吃满 **窗口 1（`MoE GEMM Bwd`, 2× 计算窗）**；
  - `Bwd RS (MoE_L)` 挂在 **`CP Bwd A2A #1`（`Out` 梯度 A2A）之后**，精准落入 **窗口 2（`FlashAttn Bwd`, 2.5× 超长计算窗）**，两端避开 `EP Disp Bwd`、`CP Bwd #1` 和 `CP Bwd #2`！

### 11.2 场景 2：CSA2 Full 层、CSA2 Reuse 层与多张量 `KV AllGather`

- **多张量串行 `KV AG` 计数保护**：
  - 审阅 `kv_allgather_attention.py` 可知：标准 GQA 调用 2 次 `kv_allgather`（`key` + `value`）；DeepSeek-V4 压缩注意力非共享 KV 最多调用 4 次（`sliding_k`, `compressed_k`, `sliding_v`, `compressed_v`），共享 KV 调用 2 次。
  - `StaggerPlanBuilder` 在初始化阶段自动（或按配置 `expected_fwd_cp_calls_per_layer`）确定每层前置 CP 调用次数 $N_{\text{cp}}$；Emitter 仅在 `counter == N_cp` 时记录最终 `ev_anchor` 并开闸，避免在 `key` 完、`value` 刚起跑时提前误放。
- **CSA2 Reuse 层防漏触发机制**：
  - CSA2 Reuse 层直接复用前序 Full 层的压缩 KV 与稀疏索引，**主路径为 0 次 KV AG**。
  - 若机械地把 Reuse 层也挂在 `FWD_CP_PRIMARY_DONE` 上，该层的下层预取会一直拖到层退出兜底才触发，丧失掩盖窗口！
  - 因此 `StaggerPlanBuilder` 根据 `comm_stagger.reuse_layer_indices`（或 `layer_types` 元信息），直接将 Reuse 层的 `fwd_prefetch_anchor` 设为 **`FWD_LAYER_ENTER`**——层头无阻塞直发 `L+1` 预取，远在 `EP_L Dispatch` 之前即全部落袋！

### 11.3 场景 3：Activation Checkpointing（Recompute 开启 vs 关闭）

这是工程上最容易出隐蔽 Bug 的场景，需要特别拆解：

- **潜在 Bug**：当 `memory.recompute: true` 时，反向计算 `Layer L` 会由 `torch.utils.checkpoint` **重跑一次 `Layer L.forward()`**。此时 `kv_allgather` / `ulysses_all_to_all` 会在反向阶段再次被调用！若不做阶段区分，就会在反向里错误触发 `FWD_CP_PRIMARY_DONE`，导致反复误预取 `Layer L+1`！
- **框架解法（`ExecutionPhase` 自动感知）**：
  - 复用 `fine_grained_fully_shard/state.py` 已有的 `TrainingState` 语义（见 `state.py` L153：重算重放 `forward()` 时，`FSDPState._training_state` 为 `TrainingState.PRE_BACKWARD` 而非 `TrainingState.FORWARD`），配合 `Coordinator.phase_stack`：
    - 当 `TrainingState.FORWARD` 进入层时，压栈 `ExecutionPhase.FORWARD` → CP 出口发射 `FWD_CP_PRIMARY_DONE`；
    - 当 `TrainingState.PRE_BACKWARD` 期间再次重入层 `forward()` 时，压栈 **`ExecutionPhase.RECOMPUTE_FORWARD`** → 严禁触发前向预取，改为在末次重算 CP 出口发射 **`BWD_RECOMP_CP_DONE`**！
  - **锚点自动顺移**：当 `config.memory.recompute == True` 时，`StaggerPlanBuilder` 自动把 `Layer L` 的 `bwd_rs_anchor` 从 `BWD_EP_DISPATCH_DONE` 顺移至 **`BWD_RECOMP_CP_DONE`**——使得 `eFSDP RS (MoE_L)` 同时躲过 `EP_L Disp Bwd` 和 `重算 KV AG`，精准落入 `Attn_L Bwd` 窗口！

### 11.4 场景 4：通信平面感知（8 卡直连 vs 384+ 卡跨超节点 RoCE/UB 双平面）

结合 Round 1 实测铁律（`T1` 共享 UB 链路劣化 `2.0×~2.4×` vs `T2` 物理隔离干扰仅 `3%~6%`），`CommPlaneClassifier` 实现自动平面感知判定：

| 部署形态 | 通信组 | `CommPlaneClassifier` 判定逻辑 | 判定结果 | 调度策略 |
| :--- | :--- | :--- | :---: | :--- |
| **8 卡单机冲突配置** (`F1_CP8_Conflict`) | `Dense FSDP=8`、`eFSDP=4` | Peer 集合与 `CP=8` / `EP=2` 存在直接交集 | `SHARED_UB` | **强制 Event 错峰门控** |
| **8 卡单机正交配置** (`T2` / `P3_Ortho`) | `eFSDP=2 ({4})` vs `CP=4 ({1,2,3})` | `peers(eFSDP) ∩ peers(CP) == ∅` 且无共享 Switch | `ISOLATED_PLANE` | **`plane_policy=auto` 下自动直发抢跑** |
| **20T 跨超节点集群** (`supernode_size=384`) | `Dense FSDP` / 超节点内分层 `eFSDP` | 同超节点内同组 Rank 数 `> 1`（必走共享 UB 上行口） | `SHARED_UB` | **强制 Event 错峰门控** |
| **20T 跨超节点集群** (`supernode_size=384`) | 纯跨超节点 `eFSDP`（每超节点同组仅 1 卡） | 同超节点内同组 Rank 数 `== 1`（纯走 RoCE 网卡，与 UB 物理端口隔离） | `ISOLATED_PLANE` | **自动直发抢跑，最大化掩盖慢速 RoCE！** |

> 判定公式极其简洁：设 `node_id(r) = r // supernode_size`。若 `supernode_size` 大于单机 8 卡（带 UB Switch 超节点），只要某 FSDP 组内存在任意两张卡满足 `node_id(r1) == node_id(r2)`，即判定为 `SHARED_UB`；若单机无 Switch（`supernode_size == 8`），则精确比较 `peers(fsdp_group) ∩ (peers(cp_group) ∪ peers(ep_group)) != ∅`。

### 11.5 场景 5：部分并行维度关闭时的自动降级矩阵

`StaggerPlanBuilder` 根据 `ParallelState` 实际开启的并行度自动选择锚点，保证任意合法组合均优雅工作：

| 开启的并行组合 | `fwd_prefetch_anchor` | `bwd_ag_anchor` | `bwd_rs_anchor` (无重算 / 有重算) |
| :--- | :---: | :---: | :---: |
| **`FSDP + eFSDP + CP + EP`（全开）** | `FWD_CP_PRIMARY_DONE` (Reuse 层直发) | `BWD_EP_COMBINE_DONE` | CSA2: `BWD_EP_DISPATCH_DONE` / `BWD_RECOMP_CP_DONE`<br>Ulysses: `BWD_CP_PRIMARY_DONE` |
| **`FSDP + CP`（稠密模型，无 EP）** | `FWD_CP_PRIMARY_DONE` | `BWD_LAYER_ENTER`（直发） | `BWD_CP_PRIMARY_DONE` / `BWD_RECOMP_CP_DONE` |
| **`FSDP + eFSDP + EP`（短文，无 CP）** | `FWD_LAYER_ENTER`（无 CP 干扰，直接借 Attn 空窗） | `BWD_EP_COMBINE_DONE` | `BWD_EP_DISPATCH_DONE` |
| **`+ TP > 1` 或 `+ KCP > 1`** | 同上（TP 通信细碎，不作为阻塞锚点；KCP 复用 `CP` 锚点） | 同上 | 同上 |

### 11.6 场景 6：首尾边界层、梯度累积与显存峰值分析

- **首尾层边界**：
  - **Layer 0 前向**：无上层预取，同步就绪后正常在 `CP_0` 后预取 `Layer 1`；
  - **Last Layer (`L-1`) 前向**：无 `Layer L` 可预取，`fwd_prefetch_targets = []`（不挂起）；进入反向时正常在 `EP_{L-1} Comb Bwd` 后预取 `Layer L-2`；
  - **Layer 0 反向**：无 `Layer -1` 可预取，`bwd_ag_targets = []`；`Layer 0` 末尾的 `Dense Attn_0 RS` 由 `_root_post_backward_final_callback` 立即排空并同步。
- **梯度累积（Gradient Accumulation / `reduce_grads = False`）**：
  - 在 `FSDPParamGroup.post_backward()` L172 中，非最后微步（`not self.reduce_grads`）直接走原逻辑 `reshard()` + 累积本地梯度，**不创建 `DeferredReduceTask`**，零干扰。
- **显存开销定量分析**：
  - **前向**：双缓冲（`MoE_L + MoE_{L+1}`）与原生 1 层预取完全一致，**额外权重显存增量为 `0 GB`**；
  - **反向**：因 `post_backward()` 当场立即 `reshard()` 释放未切分权重，仅将本层 `unsharded_grads` 的生命周期延后 `~4~12 ms`（跨过 `EP Disp Bwd` + 可选重算窗口），且在 `Attn_L Bwd` 内即刻完成 `RS` 释放、绝不跨层堆积；相比原生并发，单卡额外峰值梯度暂存仅 `~1.0 GB` (`S2`) / `~2.0 GB` (`S3`)，在 96 GB HBM 中（总峰值仍 `< 48 GB` / `< 64 GB`）完全可控。

### 11.7 场景 7：零死锁与防漏释放安全保障（3 道防线）

1. **DAG 单调性保证理论上永不死锁**：所有 `wait_event(ev)` 均在 `ev.record()` 已经在 Host 侧入队之后才下发，不存在环路等待，也不存在对未记录事件的空等或死等；
2. **层退出兜底（`flush_layer_prefetches`）**：若某层因动态路由或特殊分支跳过 CP 通信导致 `DeferredPrefetchTask` 未被触发，在 `Layer L` `_post_forward` 退出瞬间自动无阻塞补发，避免下层退化为完全无预取；
3. **步末终结兜底（`flush_all_pending_reduces` + `reset_step`）**：在 `FSDPState._root_post_backward_final_callback()` 同步 `reduce_scatter_state.event` 之前，强制排空所有残留 `DeferredReduceTask` 并清空上下文栈与事件引用，确保 **100% 梯度归约完整性**与 **0 Event/Tensor 显存泄漏**。

---

## 12. 分阶段落地路线图

| 阶段 | 核心交付物 | 改动范围 | 验证目标 |
| :--- | :--- | :--- | :--- |
| **Phase 1（当前下一步）** | 8 卡原生 FSDP2 模拟训练与冲突基线取证 | 仅新建 `FSDPTurbo/examples/comm_contention_8p/`（**零改 `fsdp_turbo/` 核心**） | 跑通 `Exp 1~4`，在 Ascend Profiler 中固化 5 类冲突倍率与单步耗时基线 |
| **Phase 2（框架错峰实现）** | 落地 `distributed/comm_stagger/` + `CommStaggerConfig` + Emitter/Consumer 最小接线 + 单元测试 | `fsdp_turbo/distributed/comm_stagger/`、`fine_grained_fully_shard/`、CP/EP 出口 2 行埋点、`fsdp_turbo_config.py`、`fsdp_turbo.py` 及同步文档 | 在同一套 `comm_contention_8p` 实验上开启 `comm_stagger.enabled: true`，验证 CP 膨胀从 `~2.0×` 压回 `~1.0×`、端到端 Step Time 显著缩短 |
| **Phase 3（生产模型与大集群外推）** | 适配 DeepSeek-V4 CSA2 Full/Reuse 混合层 + Recompute 开启回归 + 跨超节点平面感知验证 | 配置与模型 Adapter 回归测试 | 覆盖 20T 超节点双平面生产场景 |

---

## 13. 综合审阅确认清单

请综合审阅第一部分（8 卡基线实验）与第二部分（`FSDPTurbo` 错峰框架设计），确认以下 5 项后我即可进入 **Phase 1** 编码：

1. **Phase 1 模型与 8 卡冲突配置**：确认采用 `FSDPTurbo` + `Qwen3MoeForCausalLM (sdpa)` + `F1_CP8_Conflict (fsdp=8, cp=8, ep=2, efsdp=4)`，并在实验脚本中补齐 `native` 1 步含 `eFSDP` 预取链；
2. **Phase 1 优化器开关**：确认默认是否关闭 `AdamW`（仅前反向通信压测，与 `train_pro_comm.py` 一致，通过 `--enable-optimizer` 按需开启），或默认开启 `AdamW`；
3. **Phase 2 错峰框架落位**：确认将错峰调度子系统落位在 `fsdp_turbo/distributed/comm_stagger/`，依托 `fine_grained_fully_shard`（`FSDPState` / `FSDPParamGroup`）扩展点接入，遵循「Host 延迟下发 + Device 硬件 Event 门控」范式；
4. **Phase 2 跨流门控细节**：确认前向双流（`copy_in` + `all_gather`）联合门控 + 末次 CP 计数触发、反向立即 `reshard()` + `ev_wgrad_ready & ev_anchor` 双重门控 + `RECOMPUTE_FORWARD` 自动顺移策略；
5. **Phase 2 平面感知策略**：确认 `CommPlaneClassifier` 按 `auto`（隔离平面自动直发抢跑、共享 UB 强制错峰）作为默认策略，并保留 `always` 开关便于 8 卡消融验证。
