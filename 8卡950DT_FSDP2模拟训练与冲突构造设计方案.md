# 8 卡昇腾 950DT 基于 FSDPTurbo 的原生 FSDP2 模拟训练与通信竞争构造设计方案（v3.1）

> **文档目的**：基于仓库内最新的 **`FSDPTurbo`（`official/main` 主干，已合入 DeepSeek-V4.1 原生 BSND/TND `KV-AllGather CP`、`SparseFlashMla`、`split_com_groups`、以及局部 EP-A2A 预取错峰能力 `prefetch_wait_a2a` / `backward_prefetch_on_moe_input`）**，设计一版 8 卡 Ascend 950DT（96 GB HBM / 机内 FullMesh UB）上的**双模型互补**模拟训练与通信竞争构造方案，用于：
> 1. **双场景精准分工**：
>    - **`DeepSeek-V4.1-Flash`（新增主力 · `KV-AllGather CP + 稀疏注意力`）**：复用 `fsdp_turbo/models/deepseek/deepseek_v41/` 原生 `BSND KV-AllGather CP` + 昇腾 950DT CANN 融合算子（`SparseFlashMla` + `QuantLightningIndexer / QuantSparseLightningIndexer` + `Compressor`），真实还原**稀疏短计算窗、`Source (3× AG) / Reuse (1× AG)` 异构层、以及长 `eFSDP AG` 拖尾撞入 `EP Dispatch`** 等生产级痛点；
>    - **`Qwen3MoeForCausalLM`（专职 `Ulysses CP` 基线，已清理历史 KV-AG 并重跑）**：已清理历史 KV-AG 代码/输出并升级至主干原生 `_fsdp_turbo_flash_causal` + `dispatcher: all2all` + `split_com_groups: true`，在 8×950DT 完成 `Exp 1~3` 重跑取证，专职覆盖 **`Ulysses CP`（前反向双段 `All-to-All` + 原生 `is_causal=True` 下三角）** 竞争与错峰验证（因 DeepSeek-V4.1 原生仅支持 KV-AllGather、不支持 Ulysses）。
> 2. 结合对最新 `FSDPTurbo` 源码的深度审计，规避 8 卡正交陷阱、同域串行、`transformers 5.x` SDPA 陷阱、以及 DeepSeek-V4.1 mHC 异构 dtype / Engram 显存 / 稀疏算子 ABI 约束，在不写任何错峰代码的前提下稳定构造核心通信冲突；
> 3. **基于 `official/main` 已有 `EP-A2A/FSDP` 预取机制进行增量演进**：复用主干的 `get_layer_expert_units`、`disable_default_backward_prefetch`、`record_last_expert_a2a_event` 与 `is_backward_recompute`，补齐 **CP（`Ulysses` / `KV-AG`）锚点、反向 `ReduceScatter` 门控、前向 `eFSDP` 拆分、Recompute 阶段感知与通信平面分类**，同时兼容 `native` 与 `custom` 双后端。
>
> **状态**：v3.1（**Phase 1 `Qwen3Moe` Ulysses CP 已在最新主干重跑完成**，结果见 [8卡950DT_FSDP2基线冲突实测报告.md](8卡950DT_FSDP2基线冲突实测报告.md)；**Phase 1.5 `DeepSeek-V4.1-Flash` 稀疏 KV-AG 冲突基线方案已定稿待编码实测**；**Phase 2 错峰方案已更新为基于主干机制的增量开发架构，待确认后启动**）。

---

## 1. 框架选型评估：为什么直接基于 `FSDPTurbo` 构造模拟实验？

### 1.1 `FSDPTurbo` vs 从零手写原生 PyTorch 脚本

经逐文件审计 `FSDPTurbo/` 源码，**强烈建议直接基于 `FSDPTurbo` 构造本轮 8 卡模拟实验**，核心理由如下：

| 评估维度 | 直接基于 `FSDPTurbo` ✅ **强烈推荐** | 从零手写独立 PyTorch 脚本 |
| :--- | :--- | :--- |
| **CP / EP / eFSDP / FSDP2 适配成本** | **零重复造轮子**：框架已完整内置 `fully_shard_parallel`（native/custom FSDP2）、`expert_fully_shard_parallel`（eFSDP）、`expert_parallel`（`fused`/`eager`/`mc2`/`domino` Dispatcher + 内置 `fixed_router: true`）、`ulysses` & `kv_allgather` & `kcp` CP 包装与 `split_sequence_batch` / `apply_cp_loss_patches`，全靠 YAML 切换 | 需手写自定义 Autograd A2A/AG、EP 均衡路由与分片、eFSDP 梯度缩放因子、CP Loss 修正等大量胶水代码 |
| **与后续「错峰代码」的衔接度** | **同框架零迁移成本**：最终错峰方案要落地到生产训练框架；`FSDPTurbo` 已有 `fine_grained_fully_shard`（`FSDPState` / `FSDPParamGroup` / `hook_module` / `global_comm_ctx`），现在用 `FSDPTurbo` 抓基线，后续加错峰可做 **100% 同口径 Apples-to-Apples 对比** | 独立脚本测完仍需重新迁移到 `FSDPTurbo` 再抓一次基线 |
| **已有通信压测范式参考** | 仓内已有 `examples/deepseekv4/train_pro_comm.py`（Meta 初始化 → `FSDPTurbo` 包装 → `to_empty()` → 随机权重前反向 + `create_profiler`）与 `examples/qwen3_moe/`，可直接借鉴复用 | 无现成工程模板 |
| **需要规避的框架级细节（已审出并按最新 `official/main` 更新）** | 经源码与实机审计总结 **5 个隐蔽坑点及最新主干演进**：① `ParallelState` 默认轴序在 `ep=4, efsdp=2, cp=2` 下正交（需选用 `F1_CP8_Conflict`）；② 8 卡满域下 `fsdp=8` 与 `cp=8` 默认复用 `WORLD` 导致串行（**最新 `official/main` 已内置 `distributed.split_com_groups: true` 一键拆域**）；③ `ep_plan` 演进（**最新主干已将 `dispatcher: "fused"` 改为 `dispatcher: "all2all"` + `use_fused_ops: true`**，并新增 `enable_efsdp_prefetch` 控制反向预取，前向 `eFSDP` 预取与 `serial` 关闭隐式反向预取仍需实验脚本显式配链）；④ `Qwen3Moe` 走 `transformers 5.15` `sdpa_attention_forward` 存在 KV-AG 静默截断与禁 GQA（`comm_bench_sdpa` 已规避；**且 KV-AG 场景现升级由 `DeepSeek-V4.1` 原生 `SparseFlashMla` 承接**）；⑤ `ulysses_attention.py` 默认构造 `(B,1,S,S)` 显式 Mask 导致约 `20 GiB` 显存与 2× 降速（最新主干新增 `_fsdp_turbo_flash_causal` 标记，同时 `comm_bench_sdpa` 的 `pre-hook` 依然完全兼容） | 需自行规避所有 PyTorch 2.10 + `torch_npu` 坑点 |

### 1.2 双模型骨架选型分工：`DeepSeek-V4.1-Flash`（KV-AG + 稀疏）× `Qwen3Moe`（Ulysses）

基于 `official/main` 最新代码审计，**推荐采用「双模型精准分工」而非单一模型硬套所有场景**：

| 模型选项 | 核心职责与优势 | 局限 / 注意事项 | 结论 |
| :--- | :--- | :--- | :--- |
| **`DeepSeek-V4.1-Flash`**<br>（`fsdp_turbo/models/deepseek/deepseek_v41/`） | **100% 真实还原生产稀疏长文 KV-AG 场景**：① 内置原生 `BSND KV-AllGather CP`（`set_context_parallel_group`）及 `packed-TND CP`；② 昇腾 950DT CANN 融合算子全家桶（`SparseFlashMla` + `QuantLightningIndexer / QuantSparseLightningIndexer` + `Compressor` + `mHC`），彻底消除稠密模拟“Attention 计算空窗偏长”的失真，真实压出**短稀疏窗口下 `eFSDP AG` 拖尾撞入 `EP Dispatch`**；③ 原生含 Shared Experts、`kv_source / index_source / Reuse` 异构层与 `Block Recompute` | 原生**不支持 Ulysses CP**（`configure_context_parallel` 显式拒绝 `ulysses > 1`）；模拟实验需设 `engram_storage_backend: null`、`vision_n_layers: 0` 剥离 183 GiB Engram 表与视觉塔，并在 `fsdp_plan` 保持 `output_dtype: null` / `cast_forward_inputs: false` 以保护 FP32 mHC 系数 | ✅ **KV-AllGather CP + 稀疏注意力主力骨架（Phase 1.5 新增）** |
| **`Qwen3MoeForCausalLM`**<br>（`examples/comm_contention_8p/`，Phase 1 已完成） | **Ulysses CP 最纯净骨架**：标准 `GQA Attn + Sparse MoE`，配合示例侧 `comm_bench_sdpa` + `pre-hook` 跳过稠密 Mask，直走硬件 `is_causal=True` + `enable_gqa=True`，无多余算子噪声，已稳定复现反向 6 层 100% `eFSDP RS vs Ulysses Bwd A2A`（`1.7×~1.8×`）与 `Dense vs EP`（`1.88×`）冲突 | 其 `KV-AG` 模式走的是稠密 `4K×32K`（显式梯形 Mask），计算窗较真实稀疏层偏宽；后续仅保留作为**稠密对照参考** | ✅ **Ulysses CP 主力骨架（完整保留 Phase 1 代码与结果）** |
| **`DeepseekV4ForCausalLM`**<br>（旧版 `examples/deepseekv4/`） | 早期简易建模脚本 | 走纯 PyTorch `eager_attention_forward`（超过 `8K` 即 OOM），已被 `deepseek_v41` 完全取代 | ❌ **弃用**（仅留历史提交） |

---

## 2. 源码审计与 8 卡非正交并行策略设计

### 2.1 `FSDPTurbo` `ParallelState` 通信域划分审计（避开正交陷阱！）

查看 `fsdp_turbo/distributed/parallel_state.py`（L70–L99），`FSDPTurbo` 通过 **3 次独立的 `init_device_mesh`** 建立 4 类通信域：

1. **Dense 网格**：`('dp', 'fsdp', 'tp')`
2. **专家网格**：`('edp', 'efsdp', 'ep')` —— **`ep` 在最内层（步长 1），`efsdp` 在外层（步长 = `ep`）**
3. **上下文网格**：`('data', 'kvallgather', 'ulysses', 'ctp')` —— **`kvallgather / ulysses` 在最内层（步长 1）**

> ⚠️ **实机 Trace 审计修正（`WORLD` 通信域复用陷阱与最新主干适配）**：PyTorch 的 `init_device_mesh` 在 1D mesh 覆盖全部 `world_size=8` 卡时，默认会复用全局 `dist.group.WORLD`，导致 `fsdp=8` 与 `cp=8` 同域串行。**最新 `official/main` 已在 `ParallelState` 中内置 `distributed.split_com_groups: true`（通过 `backend_override` 为每个 1D/扁平子域创建独立 HCCL 通信域）**；`examples/comm_contention_8p/` 已同步启用 `split_com_groups: true`（同时保留 `--dedicated-cp-group` 兼容兜底），实机 Profiler 已确认拆分为 **4 个完全独立的 HCCL 通信域**（`Dense FSDP` / `CP` / `eFSDP` / `EP`）。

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
| `attn_implementation` | **`comm_bench_sdpa`** | **`comm_bench_sdpa`** | 基于 PyTorch `F.scaled_dot_product_attention(..., enable_gqa=True)` 的示例侧薄包装，修复 `transformers 5.15` KV-AG 截断与 `repeat_kv` 显存膨胀 |
| `data.batch_size` ($B$) / `max_seq_length` ($S$) | **`2` / `32768`** | **`2` / `32768`** | `CP=8` 下每卡 `S_local = 4096`，每卡总 Token 数 = **`8192`** |

### 3.2 `FSDPTurbo` CP 双模式对接与源码/实机修正点

在 YAML 的 `distributed.cp_plan` 中一键切换两种 CP 模式，复现前反向 CP 形态；为规避 `transformers 5.15` 与 `ulysses_attention.py` 的两处实现坑点，同时保持 **零修改 `fsdp_turbo/` 核心**，示例侧通过 [attention_utils.py](file:///home/y00609984/code/FSDPTurbo/examples/comm_contention_8p/attention_utils.py) 注册 `comm_bench_sdpa` 作为 Patch 目标（`examples.comm_contention_8p.attention_utils.bench_sdpa_attention_forward`）：

1. **Ulysses CP 模式（`ulysses_parallel_size: 8, kv_allgather_parallel_size: 1`）**：
   - 单层前向产生 `Q/K/V` A2A（`168 + 34 + 34 = 235 MB`）+ `Out` A2A（`168 MB`），反向对称产生 2 组 A2A。
   - ⚠️ **源码与实机校验修正（`ulysses_attention.py` L48–59 显式 Mask 膨胀）**：实测 `ulysses_attention.py` 构造 `(B, 1, 32768, 32768)` BF16 Mask + out-of-place `masked_fill` 瞬时占用 `8 GiB`，且转 `bool` 后会被 SDPA **保存至反向**（`recompute=false` 下 6 层额外占用 `~20 GiB`），同时 950DT 上显式 Mask 使 SDPA 降速 ~2×（`42.3/69.3 ms` vs 原生 `is_causal=True` 的 `19.0/36.5 ms`）。基线脚本通过给 `layer.self_attn` 挂 pre-hook 局部注入 `is_causal=False`（避免泄漏进 `ForCausalLMLoss`）跳过该稠密 Mask，并在 `comm_bench_sdpa` 中走硬件 `is_causal=True`（同时保留 `--use-native-ulysses-mask` 供对照）。
2. **KV-AllGather 模式（CSA2 Full 风格：`kv_allgather_parallel_size: 8, ulysses_parallel_size: 1`）**：
   - 前向 `all_gather_tensor_autograd` 聚合 `K`、`V`，反向自动 `reduce_scatter_tensor` 规约 `dK`、`dV`。
   - ⚠️ **实机校验修正（`transformers 5.15` `sdpa_attention_forward` 静默截断）**：`transformers 5.15.0` 的 `sdpa_attention_forward` L75 在 `is_causal and attention_mask is None and kv_length > q_length` 时会把 `key/value` 静默切片回 `:q_length`（`32K → 4K`），且传入显式 Mask 时 `use_gqa_in_sdpa` 返回 `False` 强制执行 `repeat_kv`（单层暴涨 `~8 GiB`）。`comm_bench_sdpa` 通过缓存单份 `[1, 1, S_local, S_global]` 布尔因果掩码（全层共享仅 `128 MB`）+ `enable_gqa=True` 彻底规避上述两个问题。
3. **EP、`fixed_router` 与 `meta` 初始化细节**：
   - YAML 设置 `ep_plan.dispatcher: all2all` + `ep_plan.use_fused_ops: true`（已适配最新 `official/main` 校验）+ **`ep_plan.fixed_router: true`**，确保 8 卡负载均衡、稳定触发 `grouped_matmul` 与 `all_to_all_single_autograd`。
   - 使用 `torch.device("meta")` + `FSDPTurbo` + `to_empty()` 构造大模型时，`Qwen3MoeRotaryEmbedding.inv_freq / original_inv_freq` 为非持久 buffer 不会被 `_init_weights` 重算，且 `DTensor` 权重需走 `.to_local()` 初始化；脚本已在 `_initialize_materialized_model()` 中显式处理。

### 3.3 新增主力骨架：`DeepSeek-V4.1-Flash`（`KV-AllGather CP + 稀疏注意力 SparseFlashMla`）冲突构造方案

> **为什么要新增 `DeepSeek-V4.1-Flash` 专职承接 `KV-AllGather CP`？**
> Phase 1 的 `Qwen3Moe` 模拟在 `KV-AG` 模式下跑的是**稠密 `4K×32K`（且因显式梯形 Mask 无法跳过上三角，算满全矩阵）**，Attention 计算空窗明显长于真实稀疏模型，容易掩盖掉“稀疏短计算窗下 `eFSDP AG` 拖尾二次撞入 `EP Dispatch`”的真实风险。`official/main` 现已原生支持 `DeepSeek-V4.1` `BSND KV-AllGather CP` + `SparseFlashMla` + 融合 `LightningIndexer`，使我们可以 1:1 还原生产级稀疏 KV-AG 冲突场景。

#### 3.3.1 6 层异构 `DeepSeek-V4.1-Flash` 模拟模型配置（对齐 950DT A5 融合算子 ABI）

基于仓内官方 `examples/deepseek_v41/model_config/config_8p_A5.json` 裁切，**剥离 183 GiB Engram 表与 32 层 ViT 视觉塔**（`engram_layer_ids: []`, `vision_n_layers: 0`, `n_mtp_layers: 0`），用 **6 层**完整覆盖 DeepSeek-V4.1 全部真实层型，并与 `F1_CP8_Conflict`（`FSDP=8, KV-AG CP=8, EP=2, eFSDP=4, TP=1, split_com_groups=true`）无缝对接：

| 配置字段 | `DS41_S2_1GB`（**主力档**） | `DS41_S3_2GB`（**高压拖尾档**） | 950DT CANN 算子 ABI 与并行整除校验 |
| :--- | :---: | :---: | :--- |
| `n_layers` | `6` | `6` | 覆盖全部 4 类真实层型（见下表） |
| `dim` ($H$) | `5120` | `5120` | 1:1 对齐官方 `config_8p_A5.json`；整除 `FSDP=8` 与 `eFSDP=4` |
| `n_heads` / `head_dim` | `64` / `512` | `64` / `512` | 满足 `SparseFlashMla` 硬性契约 `head_dim==512, 1<=n_heads<=128` |
| `q_lora_rank` / `o_groups` / `o_lora_rank` | `1280` / `8` / `1024` | `1280` / `8` / `1024` | 对齐官方 `config_8p_A5.json` |
| `window_size` / `index_topk` | `128` / `512` | `128` / `512` | 对齐 950DT `QuantLightningIndexer` AOT 固定 `index_topk=512` |
| `index_n_heads` / `index_head_dim` | `32` / `128` | `32` / `128` | 满足 `QLI/QSLI` 硬性校验 `(32, 128)` |
| `compress_ratios` | `[0, 2, 2, 1, 1, 1]` | `[0, 2, 2, 1, 1, 1]` | 覆盖滑窗-only (`0`)、2×压缩稀疏 (`2`)、非压缩稀疏 (`1`) |
| `kv_source_layers` / `index_source_layers` | `[1, 3]` / `[1, 3, 5]` | `[1, 3]` / `[1, 3, 5]` | `candidate_source_layer: 3` (`candidate_topk_blocks=2048, block_size=8`) |
| `moe_inter_dim` / `n_shared_experts` | `2304` / `1` | `2304` / `1` | 单专家 BF16 权重 `70.78 MB`；含 1 个 Shared Expert 走 `Dense FSDP=8` |
| `n_routed_experts` / `E_local` | **`32` / `16`** | **`64` / `32`** | `EP=2` 下每卡本地路由专家 **`1.13 GB` (S2)** / **`2.26 GB` (S3)** |
| `n_activated_experts` (`top_k`) | `6` | `6` | `fixed_router: true`，`EP=2` 跨卡净流量 **`251.7 MB` (`~6.0 ms`)** |
| `engram_layer_ids` / `vision_n_layers` | `[]` / `0` | `[]` / `0` | 剥离 Engram 与 ViT，免 tokenizer，聚焦纯文本长文通信冲突 |
| `vocab_size` | `32768`（或 `129280` + `chunk_loss`） | `32768` | 缩小词表或开 `memory.chunk_loss: true`，控制 Embed/Head 显存 |
| `data.batch_size` / `max_seq_length` | `2` / `32768`（加测 `65536`） | `2` / `32768` | `S_local = 4096`（`64K` 为 `8192`），整除 `LCM(compress_ratios)=2` |

#### 3.3.2 源码审计：`DeepSeek-V4.1` BSND CP 的真实逐层 `kv_allgather` 次数与算子流

审阅 `official/main` 的 [context_parallel.py](file:///home/y00609984/code/FSDPTurbo/fsdp_turbo/models/deepseek/deepseek_v41/context_parallel.py#L207-L399) 与 [indexer.py](file:///home/y00609984/code/FSDPTurbo/fsdp_turbo/models/deepseek/deepseek_v41/indexer.py#L44-L47)（`owns_k = layer_id in kv_source_layers`），6 层中每层在进入 `SparseFlashMla` 前触发的 `kv_allgather` 次数与通信体量如下（按 `B=2, S_global=32768, CP=8`；若升至 `65536` 全部翻倍）：

| 层号 | 层角色 | `compress_ratio` | 前向 `kv_allgather` 序列（在 `SparseFlashMla` 之前） | 单层 KV-AG 次数 / 全量体积 (`32K` / `64K`) | 注意力计算特点 |
| :---: | :--- | :---: | :--- | :---: | :--- |
| **L0** | 滑窗层（Sliding-only） | `0` | `raw kv` (`[B,S,512]`) | **1 次** (`64` / `128 MiB`) | 仅 `window_size=128`（极短计算窗！） |
| **L1** | 2× 压缩 Full Source 层 | `2` | `raw kv` → `index_k` (`[B,S/2,128]`) → `compress_kv` (`[B,S/2,512]`) | **3 次** (`104` / `208 MiB`) | `Compressor` + `QLI` + `SparseFlashMla` |
| **L2** | 2× 压缩 Full Reuse 层 | `2` | `raw kv`（复用 L1 `compress_kv` & `topk_idxs`） | **1 次** (`64` / `128 MiB`) | 无 Indexer，仅 `SparseFlashMla`（极短计算窗！） |
| **L3** | 1× 非压缩 Candidate Source 层 | `1` | `raw kv` → `index_k` (`[B,S,128]`) → `compress_kv` (`[B,S,512]`) | **3 次** (`144` / `288 MiB`) | `QLI (candidate gen)` + `SparseFlashMla` |
| **L4** | 1× 非压缩 Full Reuse 层 | `1` | `raw kv`（复用 L3 `compress_kv` & `topk_idxs`） | **1 次** (`64` / `128 MiB`) | 无 Indexer，仅 `SparseFlashMla`（极短计算窗！） |
| **L5** | KV Reuse + Candidate Consumer 层 | `1` | `raw kv`（`owns_k=False`，复用 L3 `index_k / compress_kv / candidates`） | **1 次** (`64` / `128 MiB`) | `QSLI (candidate consumer)` + `SparseFlashMla` |

> **关键发现（修正 v2.1 认知！）**：在 `DeepSeek-V4.1` BSND CP 中，**即便是 Reuse 层也并非 0 次 KV-AG**——每层都需要为自己的滑窗 `raw kv` 执行 **1 次 `kv_allgather`**（`context_parallel.py` L340），而 KV Source 层则会在 `SparseFlashMla` 之前串行触发 **3 次 `kv_allgather`**（`raw kv → index_k → compress_kv`）。同时，由于 `SparseFlashMla` 只算 `128 + 512` 个稀疏位置（复杂度 $O(S)$ 而非 $O(S^2)$），**L0 / L2 / L4 等无 Indexer 的层计算窗口极短，极易在 `S2 (1.13GB, ~6.1ms)` / `S3 (2.26GB, ~12.2ms)` 下把 `eFSDP AG` 尾巴拖进本层的 `EP Dispatch`（`~6.0 ms`）**，完美复现生产级稀疏长文二次冲突！

#### 3.3.3 `DeepSeek-V4.1` 模拟脚本对接的 5 条硬性约束（避免踩坑）

1. **原生 CP 禁配 `kv_allgather_function_patches`**：`DeepseekV41ForCausalLMAdapter` 已实现 `set_context_parallel_group(cp_group)`，`cp_plan.kv_allgather_function_patches` **必须置空 `[]`**，否则 `kv_allgather_context_parallel.py` 会直接报错；且 `ulysses_parallel_size` 与 `tensor_parallel_size` 必须为 `1`。
2. **`fsdp_plan` 必须保活异构 FP32 mHC 系数**：必须设置 **`output_dtype: null`** 与 **`cast_forward_inputs: false`**；FSDP 模块路径为 `model.embed`、`model.layers.{*}`、`model.head`，EP 与 eFSDP 路径为 **`model.layers.{*}.ffn.experts`**（区别于 Qwen3Moe 的 `mlp.experts`）。
3. **BSND CP 输入契约**：`prepare_cp_inputs` 要求每卡传入本地分片 `input_ids: [B, S_local]`、全局连续 `position_ids: [B, S_local]`，但 **`labels` 必须保持完整未移位的 `[B, S_global]`**（不能按 Qwen3Moe 那样切分 `labels`）。
4. **CANN 算子后端选择**：默认开启 `ops.sparse_flash_mla: ascendc`、`ops.compressor: ascendc`、`ops.quant_lightning_indexer_v2: ascendc`、`ops.quant_sparse_lightning_indexer: ascendc`、`ops.rope: ascendc`、`ops.inplace_rope: triton`、`ops.partial_rope: triton`；若容器内 CANN 算子包的 `mhc_pre_sinkhorn_premix: ascendc` 暂不支持 `dim=5120`，自动回退为 `mhc_pre_sinkhorn_premix: eager` / `mhc_post: eager`（与官方文档 BSND CP 示例一致）。
5. **模型构造与初始化**：直接复用 `fsdp_turbo.models.deepseek.deepseek_v41.adapter` 提供的 `build_deepseek_v41_model(..., tokenizer=None, engram_storage_backend=None)` → `prepare_deepseek_v41_model_for_fsdp(...)` → `FSDPTurbo(config, model)` → `initialize_deepseek_v41_model(model.model)`；开启 `recompute: true` 时按官方要求配置 `recompute_plan: {apply_modules: ["model.layers.{*}"], flatten_inputs: true, early_stop: false}`。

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

#### 4.1.1 新增 `DeepSeek-V4.1-Flash` 单卡 HBM 峰值预算与通信/计算配比（`L=6, B=2, S=32K/64K, CP=8, EP=2, eFSDP=4, FSDP=8`）

- **单卡峰值 HBM 估算**（`engram_layer_ids=[]`, `vision_n_layers=0`, `vocab_size=32768`）：
  - Dense 静态参数（`~168M/层 × 6L + Embed/Head ~336M ≈ 1.34B`，`FSDP=8`）：无优化器 `0.34 GB` / 含 AdamW `2.68 GB`；
  - MoE 静态参数（`eFSDP=4`，`S2: 1.13 GB/层 × 6L`, `S3: 2.26 GB/层 × 6L`）：无优化器 `1.70 / 3.40 GB` / 含 AdamW `13.6 / 27.2 GB`；
  - 未切分权重双缓冲 + 反向梯度缓冲：`S2: ~6.0 GB` / `S3: ~10.5 GB`；
  - 稀疏注意力激活值（`SparseFlashMla` 线性显存，无稠密 $S^2$ 矩阵，含 6 层共享 `compress_kv` / `raw_kv` / `mHC`）：`32K` 不开重算 `~16~20 GB`（`64K` 配合 `Block Recompute` 压回 `~12 GB`）；
  - CANN / HCCL / 4 独立通信域缓冲：`~8~10 GB`；
  - **单卡合计峰值**：**`S2` 约 `32~36 GB`（含 AdamW `~48 GB`）**、**`S3` 约 `38~42 GB`（含 AdamW `~66 GB`）**，均安全低于 96 GB 红线！
- **关键通信 vs 稀疏计算配比（为什么比 Qwen3Moe 更逼真）**：
  - `Dense FSDP AG (FSDP=8)`：`~294 MB` 跨卡净流量 → 无冲突 **`~1.0 ms`**；
  - `eFSDP AG (eFSDP=4)`：`S2: 849 MB (~6.1 ms)` / `S3: 1.70 GB (~12.2 ms)`；
  - `KV-AllGather (CP=8)`：Reuse/Sliding 层 1 次 `~56 MB (~0.25 ms)`；Source 层 3 次串联 `~91~126 MB (~0.6~0.9 ms)`（`64K` 翻倍至 `~1.2~1.8 ms`）；
  - `EP Dispatch / Combine A2A (EP=2, top_k=6)`：`251.7 MB` 跨卡净流量 → 无冲突 **`~6.0 ms` × 2**；
  - **`SparseFlashMla` 前向计算窗**：仅计算 `window_size=128 + index_topk=512` 稀疏块，在 L0/L2/L4 等无 Indexer 层计算窗显著短于 `eFSDP AG (S2/S3)`，能**真实观测并压测「短稀疏窗下 `eFSDP AG` 拖尾二次撞进 `EP Dispatch`」的极限边界**！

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

### 5.1 必须注意的 `FSDPTurbo` 预取现状（Rebase `official/main` 源码审计）

阅读最新 `official/main` 的 [expert_fully_shard_parallel.py](file:///home/y00609984/code/FSDPTurbo/fsdp_turbo/distributed/expert_parallel/expert_fully_shard_parallel.py)、[fully_shard_parallel.py](file:///home/y00609984/code/FSDPTurbo/fsdp_turbo/distributed/fully_shard_parallel/fully_shard_parallel.py) 与 [fine_grained_fully_shard/](file:///home/y00609984/code/FSDPTurbo/fsdp_turbo/distributed/fine_grained_fully_shard/state.py)，当前主干预取与避让现状分为三层：

- **主干现状 1（统一前向预取链 + 隐式反向预取禁闭器）**：
  - `fully_shard_parallel.py` 新增 `get_layer_expert_units()` 与 `set_modules_to_prefetch()`（L134–181, L266–325）：当 `num_to_forward_prefetch > 0` 时，由外层 `layer[L]` 统一预取 `[本层 eFSDP experts, layer[L+1], layer[L+1].experts]`（补齐了旧版 `expert_fully_shard_modules()` 未配置前向预取的缺口）；
  - `fully_shard_parallel/prefetch.py` 的 `disable_default_backward_prefetch()` 已在 `num_to_backward_prefetch == 0` 时通过实例级覆写 `param_group.pre_backward` 强制传入 `default_prefetch=False`，彻底解决了 PyTorch 原生空列表仍触发隐式反向预取的陷阱。
- **主干现状 2（已合入针对 `EP A2A` 的局部错峰开关，默认均关闭 `False`）**：
  - **`prefetch_wait_a2a: true`**：在 `dispatcher.py / dispatcher_mc2.py / domino_dispatcher.py` 的 `alltoall_combine` 出口通过 `record_last_expert_a2a_event()` 打点，并在下一层 `layer[L]` 入口挂 `forward_pre_hook`（`wait_last_expert_a2a_before_prefetch()`）令 `all_gather_stream.wait_event(a2a_event)`，避免本层前向预取 `AG` 撞进**上一层尚未跑完的 `EP Combine`**；
  - **`backward_prefetch_on_moe_input: true`（强制要求 `fsdp_implementation: "native"`）**：通过自预取 `[layer]` 屏蔽默认反向预取，改为在 MoE Block 前向输入 Tensor 上注册梯度 Hook（`_register_backward_prefetch_on_moe_input()`），将 `L-1` 的 `[experts, dense]` 反向 `AG` 推迟到**本层 `EP_L Dispatch Bwd A2A` 完成之后**再发射；
  - **已确认缺口**：上述两个开关仅覆盖了「无 CP、仅管 `AG`」的 EP 单点错峰——① **完全不感知 CP（`Ulysses` / `KV-AG`）**：前向 `AG` 仍撞 `KV-AG / Ulysses QKV`，反向 `AG` 推迟到 `EP Dispatch Bwd` 后反而可能撞入 `Ulysses Bwd` / `Recompute KV-AG`；② **完全不管控反向 `ReduceScatter`**：实测 6 层 100% 命中的 `eFSDP RS vs Ulysses dOut A2A`（`1.70×~2.85×`）与 `Dense RS vs EP Combine Bwd`（`~1.85×`）依然存在；③ **未管前向 `eFSDP AG` 拖尾撞本层 `EP Dispatch`**，也无 Recompute 阶段感知与共享 UB / 隔离 RoCE 平面识别。
- **主干现状 3（`fsdp_implementation: custom` + `hook_modules`）**：
  - `fine_grained_fully_shard`（`custom` 模式）的职责是**通过 `hook_modules` 将子模块钩子上提到外层 `model.layers.{L}`**，并给同层不同 FSDP 单元分配独立 `comm_ctx_index`（`all_gather_state / reduce_scatter_state` 仅跨不同 `hook_module` 相互 `wait_event`，物理 `all_gather_stream / reduce_scatter_stream` 仍由 `copy_fsdp_comm_ctx` 共享），主要服务于嵌套 FSDP 与 Recompute 生命周期，**本身不包含任何 CP/EP 通信错峰逻辑**。

> **基线脚本设计说明**：为了保持与 PyTorch 原生 FSDP2 行为严格可控及与 `P0_Serial_Ref` 口径对齐，Phase 1/1.5 基线压测脚本显式配置了零错峰预取链（默认不开启 `prefetch_wait_a2a` 与 `backward_prefetch_on_moe_input`），以忠实复现原生冲突；Phase 2 则直接在主干已有基础设施上做**增量演进**。

### 5.2 本轮基线实验的原生预取配置方案（无任何错峰代码 · 已按实测修正）

为了同时看清「**PyTorch 原生 FSDP2 标准 1 层预取**」与「**`FSDPTurbo` 现网 `custom` `hook_modules` 形态**」下的竞争，设计零错峰配置（均无需改 `fsdp_turbo/` 核心库）：

1. **基线形态 A（主力 · 原生 FSDP2 显式 1 步全链路预取，`fsdp_implementation: native`）**：
   - YAML 配置 `fsdp_plan.apply_modules` 包装 `model.layers.{*}`（`reshard_after_forward: true`），`ep_plan.apply_efsdp_modules` 包装 `model.layers.{*}.mlp.experts`。
   - 在实验启动脚本完成 `model = FSDPTurbo(config, model)` 后，调用 PyTorch 原生 API `set_modules_to_forward_prefetch` / `set_modules_to_backward_prefetch` 将 `eFSDP` 纳入完整 1 步链：
     - **前向原生 1 步链**：`embed_tokens -> [layer[0]]`；`layer[L]`（Dense FSDP）──► `[layer[L].mlp.experts]`（eFSDP）；`layer[L].mlp.experts` ──► `[layer[L+1]]`（Dense FSDP，末层预取 `lm_head`）。
       - **实测效果**：前向 `Dense FSDP AG (L+1)` 与 `KV-AG (L)` 硬件正面碰撞（`3.3×~4.5×`）；`eFSDP AG (L)` 与上一层 `MoE/EP` 并发膨胀（`1.9×~2.3×`），且在 `S3 (2GB)` 档位拖尾二次撞进 `KV-AG`（`2.2×`）。
     - **反向原生 1 步链（按真实 `_post_forward` 逆序修正！）**：
       - 由于外层 `layer[L]` 嵌套包裹内层 `layer[L].mlp.experts`，`_post_forward` 顺序为先 `experts` 后 `layer`，因此反向 `_pre_backward` **先触发 `layer[L]`、后触发 `layer[L].mlp.experts`**。
       - 正确反向预取链为：`lm_head -> [layer[N-1], layer[N-1].mlp.experts]`；`layer[L].mlp.experts -> [layer[L-1], layer[L-1].mlp.experts]`（`L=0` 预取 `embed_tokens`）；同时对外层 `layer[L]` 设置自预取 `[layer[L]]` 以关闭 PyTorch 默认隐式反向预取。
       - **实测效果**：反向 `Dense RS + Dense AG` 在全部 6 层 100% 稳态撞死 `EP Combine Bwd`（`1.75×~1.88×`）；Ulysses 模式下 `eFSDP RS` 在全部 6 层 100% 稳态撞上 `Ulysses Out Grad A2A`（`1.7×~1.8×`）。
2. **基线形态 B（可选对照 · `FSDPTurbo` `custom` + `hook_modules`）**：
   - `fsdp_implementation: custom`、`hook_modules: ["model.layers.{*}"]`，并配齐 `layer[L] -> [layer[L+1], layer[L+1].mlp.experts]` 前向预取与同上反向预取链。
3. **无冲突标定对照（`P0_Serial_Ref` · 修正 PyTorch 隐式反向预取陷阱）**：
   - PyTorch 2.10 `FSDPState._pre_backward` 中 `default_prefetch = len(self._states_to_backward_prefetch) == 0`，仅配 `num_to_backward_prefetch: 0` **并不会关闭反向隐式预取**。
   - 基线 `serial` 模式对全部 FSDP 模块显式调用 `set_modules_to_forward_prefetch([])` 与 `set_modules_to_backward_prefetch([mod])`（自预取令 `default_prefetch=False` 且自身已 unshard 为 No-Op），真正关闭前/反向 AG 预取以标定单跑基准。

---

## 6. 目录规划、Profiler 采集与验收标准

### 6.1 严格遵循 `FSDPTurbo` 开发守则的落位规划

严格遵守 `FSDPTurbo/AGENTS.md` 与 `fsdp-turbo-dev-guide` 全部 17 条规则：
- **零侵入 `fsdp_turbo/` 核心代码**：本轮基线实验全部收口在独立示例目录 **`FSDPTurbo/examples/comm_contention_8p/`** 下（作为 `examples/` 使用方，不触碰 `fsdp_turbo/` 内部模块、不在 `models/` 下放 JSON、不散落 `torch.npu.*` / `print`）；
- **已落位与规划文件清单（均收口在 `FSDPTurbo/examples/comm_contention_8p/`）**：
  - **Phase 1（`Qwen3Moe` · 专职 `Ulysses CP` 基线，已清理历史 KV-AG 并适配 `official/main` 重跑完成）**：
    - `__init__.py` / `attention_utils.py`：注册 `comm_bench_sdpa` 并设置 `_fsdp_turbo_flash_causal = True`，直走主干 `ulysses_attention.py` 原生 `is_causal=True` 路径；
    - `model_config_20t_s2.json` / `model_config_20t_s3.json`：20T 缩放 `Qwen3Moe` 参数；
    - `config_8p_ulysses_s2.yaml` / `config_8p_ulysses_s3.yaml`（已升级 `dispatcher: "all2all"`, `use_fused_ops: true`, `split_com_groups: true`）；
    - `train_contention_bench.py` / `run_contention_8p.sh`；
  - **Phase 1.5（`DeepSeek-V4.1-Flash` · 新增主力 `KV-AllGather CP + 稀疏注意力 SparseFlashMla`，待确认后落位）**：
    - `model_config_dsv41_s2.json` / `model_config_dsv41_s3.json`：6 层异构 `DeepSeek-V4.1-Flash` 参数（`S2: 32 专家 / 1.13GB`，`S3: 64 专家 / 2.26GB`，关闭 Engram 与 ViT）；
    - `config_8p_dsv41_kvag_s2.yaml` / `config_8p_dsv41_kvag_s3.yaml`：原生 BSND `KV-AllGather CP=8` + `split_com_groups: true` + `ops.sparse_flash_mla: ascendc` + `QLI/QSLI` 配置；
    - `train_dsv41_contention_bench.py` / `run_dsv41_contention_8p.sh`：基于 `build_deepseek_v41_model` + `prepare_deepseek_v41_model_for_fsdp` + `initialize_deepseek_v41_model` 的合成长文前反向压测脚本，支持 `serial / native_1step / custom_hook` 预取链与 `--recompute true/false`、`--seq-len 32768/65536` 一键切换。

### 6.2 Profiling 采集与首批实验矩阵

- **必备环境变量与容器注意点**：
  - `HCCL_NPU_SOCKET_PORT_RANGE="auto"`（多并发 HCCL 通信域必配）、`TORCH_HCCL_BLOCKING_WAIT=0`、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`、`TASK_QUEUE_ENABLE=1`；
  - 容器 `ys_debug_fsdp` 内需前置 `PYTHONPATH=/home/y00609984/code/FSDPTurbo`（避免命中镜像内旧版 `/FSDPTurbo`），且无 CLOS 交换机环境需使用适配直连的 `/etc/hccl_rootinfo.json`；
  - PyTorch 2.10 NPU 上显存统计调用 `torch.get_device_module(device)`（或 `torch_npu.npu`），避免 `torch.accelerator.reset_peak_memory_stats()` 的 `DeviceAllocator` 报错。
- **Profiler 配置**：直接复用 `fsdp_turbo/training/profiler.py` 的 `create_profiler`（自动开启 `ProfilerLevel.Level1` + `PipeUtilization`），Schedule 设为 `wait_steps=2, warmup_steps=2, active_steps=2`（总计 6 Steps，取 Step 4~5 稳态 Trace），开启 `record_shapes: true`、`profile_memory: true`。
- **Phase 1 实验矩阵（`Qwen3Moe` · 专职 `Ulysses CP` 主基线，已清理历史 KV-AG 并在最新主干重跑完成）**：

| 实验编号 | 模型与 FSDP2 预取配置 | 并行拓扑 | CP 模式 | 规模档位 | 观测目标与状态 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp 1** | `Qwen3Moe` · `P0_Serial_Ref` | `F1_CP8_Conflict` | `ulysses` (`CP=8`) | `S2_1GB` | ✅ 已重跑完成：标定无冲突单算子基准（`Ulysses 140MB = 0.53 ms`, `EP = 3.53 ms`, `Dense AG = 1.48 ms`, `eFSDP AG S2 = 5.52 ms`） |
| **Exp 2** ⭐ | **`Qwen3Moe` · `native_1step`** | `F1_CP8_Conflict` | **`ulysses` (`CP=8`)** | `S2_1GB` | ✅ **已重跑完成（主力 S2 基线）**：反向 6 层 100% 命中 `eFSDP RS vs Ulysses dOut A2A`（`1.70×~2.19×`）与 `Dense vs EP Combine Bwd`（`1.80×~1.89×`） |
| **Exp 3** ⭐ | **`Qwen3Moe` · `native_1step`** | `F1_CP8_Conflict` | **`ulysses` (`CP=8`)** | `S3_2GB` | ✅ **已重跑完成（高压 S3 基线）**：峰值显存 `27.70 / 34.55 GiB`；反向 `Ulysses dOut A2A` 膨胀至 `2.49×~2.85×`，前向 `eFSDP AG` 10 次撞 EP 且 3 次拖尾撞 `Ulysses Q/K/V A2A`（`2.04×~3.36×`） |

- **新增 Phase 1.5 核心实验矩阵（`DeepSeek-V4.1-Flash` · 专职 `KV-AllGather CP + 稀疏注意力 SparseFlashMla` 主基线）**：

| 实验编号 | 模型与 FSDP2 预取配置 | 并行拓扑 | CP 与稀疏模式 | 规模 / 序列 / 重算 | 观测目标 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp D1** | `DS-V4.1` · `P0_Serial_Ref`（关预取） | `F1_CP8_Conflict` | 原生 BSND `KV-AG=8` + `SparseFlashMla` | `S2_1.1GB` / `32K` / `recompute=false` | 标定 V4.1 下 `raw_kv / index_k / compress_kv AG`、`SparseFlashMla`、`EP(top_k=6)`、`Dense/eFSDP` 真实无冲突耗时 |
| **Exp D2** ⭐ | `DS-V4.1` · `native_1step`（无错峰） | `F1_CP8_Conflict` | 原生 BSND `KV-AG=8` + `SparseFlashMla` | `S2_1.1GB` / `32K` / `recompute=false` | 观测 Source 层（3× AG）与 Reuse 层（1× AG）碰撞倍率，**重点核查短稀疏窗下 `eFSDP AG` 拖尾撞 `EP Dispatch`** |
| **Exp D3** ⭐ | `DS-V4.1` · `native_1step`（无错峰） | `F1_CP8_Conflict` | 原生 BSND `KV-AG=8` + `SparseFlashMla` | **`S3_2.3GB`** / `32K` / `recompute=false` | 高压 2.3 GB 专家拖尾：复现 `eFSDP AG` 穿破短稀疏窗强撞 `EP Dispatch` 与次层 `KV-AG` |
| **Exp D4** | `DS-V4.1` · `native_1step` / `custom_hook` | `F1_CP8_Conflict` | 原生 BSND `KV-AG=8` + `SparseFlashMla` | `S2_1.1GB` / **`64K`** / **`recompute=true`** | 验证 64K 长文 + Block 重算下反向重算 `KV-AG` 与 `eFSDP RS` 碰撞（直接对齐 Phase 2 `BWD_RECOMP_CP_DONE` 锚点） |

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

### 7.3 基于 `official/main` 已有机制的增量演进策略与兼容边界

鉴于 `official/main` 已内置 `prefetch_wait_a2a`、`backward_prefetch_on_moe_input`、`get_layer_expert_units()`、`disable_default_backward_prefetch()` 与 `is_backward_recompute()` 等基础能力，Phase 2 **无需推翻重写，而是直接在其之上增量演进**，兼顾零重复造轮子与 `native / custom` 双后端统一支持：

1. **直接复用的主干基础设施**：
   - **层—专家映射与预取序**：直接调用 [fully_shard_parallel.py](file:///home/y00609984/code/FSDPTurbo/fsdp_turbo/distributed/fully_shard_parallel/fully_shard_parallel.py) 的 `get_layer_expert_units()` 与 `get_prefetch_order()` 建立 `Layer ↔ (Dense FSDP, eFSDP, MoE Block)` 映射表，无需自行扫描模型；
   - **隐式反向预取禁闭**：直接复用 [prefetch.py](file:///home/y00609984/code/FSDPTurbo/fsdp_turbo/distributed/fully_shard_parallel/prefetch.py) 的 `disable_default_backward_prefetch()`；
   - **已有事件源与触发范式**：直接复用 [dispatcher.py](file:///home/y00609984/code/FSDPTurbo/fsdp_turbo/distributed/expert_parallel/dispatcher.py) 等 3 个 dispatcher 中已埋点的前向 `record_last_expert_a2a_event()`（用于前向 `EP Combine` 避让）；复用 `is_backward_recompute()`（`torch._C._current_graph_task_id() != -1`）识别 Recompute 阶段，无需依赖 `custom` 状态；借鉴 `_register_backward_prefetch_on_moe_input()` 的「对 `target_param_group.unshard()` 延迟调用 + `ag_stream.wait_event()`」无侵入模式。

2. **增量补齐的能力矩阵（对比主干现有两个开关）**：

| 维度 | `official/main` 现有能力 | Phase 2 `comm_stagger` 增量扩展 |
| :--- | :--- | :--- |
| **前向 `AG` 错峰** | 仅 `prefetch_wait_a2a`（等待上一层 `EP Combine`） | 保留对上一层 `EP Combine` 的等待，并新增 **CP 出口门控（`FWD_CP_PRIMARY_DONE`）** 与 **可选拆分 `eFSDP AG` 至 `FWD_EP_DISPATCH_DONE`**（防稀疏短窗拖尾撞 `EP`） |
| **反向 `AG` 错峰** | 仅 `backward_prefetch_on_moe_input`（固定推迟到 `EP Dispatch Bwd` 后，限 `native`） | 扩展为策略可配（`bwd_ag_anchor_policy: auto \| ep_combine \| moe_input`）：`auto` 在含 `CP` 场景优先放到 **`EP Combine Bwd` 后**吃 `MoE GEMM` 窗（避开后续 `Ulysses Bwd` / `Recompute KV-AG`）；无 CP 场景可直接兼容 `moe_input`（放 `EP Dispatch Bwd` 后） |
| **反向 `RS` 错峰** | ❌ **完全空白** | **核心增量**：对 `Dense RS` 与 `eFSDP RS` 实施**双 Event 门控**（`wait(ev_wgrad) + wait(ev_anchor)`），彻底消除 `eFSDP RS vs Ulysses dOut A2A` 与 `Dense RS vs EP Combine Bwd` 碰撞 |
| **Recompute 与平面感知** | ❌ **完全空白** | **核心增量**：通过 `is_backward_recompute()` 区分 `RECOMPUTE_FORWARD`，将 `bwd_rs_anchor` 自动顺移至 `BWD_RECOMP_CP_DONE`；通过 `CommPlaneClassifier` 自动对跨超节点隔离 RoCE 平面放行抢跑 |

3. **`native` 与 `custom` 双后端统一支持策略**：
   - **前向 / 反向 `AG` 门控（后端完全无关）**：统一通过 `_get_module_state(mod)` + `target_param_group.unshard()` + `all_gather_stream / all_gather_copy_in_stream.wait_event()` 实现，天然同时支持 `fsdp_implementation: native` 与 `custom`；
   - **反向 `RS` 门控（双后端分级支持）**：
     - **`custom` 模式（推荐，零额外权重驻留）**：在 `fine_grained_fully_shard/param_group.py` 的 `post_backward()` 中**先取梯度并立即执行 `self.reshard()` 释放 BF16 权重**，再将 `_call_foreach_reduce()` 封装为 `DeferredReduceTask` 延迟到锚点下发；
     - **`native` 模式（全兼容兜底）**：沿用 `prefetch.py` 同款实例级属性覆写模式包装 `param_group.post_backward`，在未达锚点前暂存整次 `post_backward` 调用至 `DeferredReduceTask`，待锚点触发（或 `_root_post_backward_final_callback` 步末兜底）后再注入 `ev_anchor` 并执行原 `post_backward`（权重随梯度多驻留 `~4~10 ms`，约 `+1~2 GB` 瞬时峰值，96 GB HBM 裕度充足）。

4. **配置兼容与互斥校验**：
   - `comm_stagger.enabled: false`（默认）：完全不介入，`prefetch_wait_a2a` 与 `backward_prefetch_on_moe_input` 按主干原逻辑 100% 透传；
   - `comm_stagger.enabled: true`：在 `validate_comm_stagger_config()` 中强制校验不允许同时开启 `prefetch_wait_a2a` 或 `backward_prefetch_on_moe_input`（避免重复注册 Hook 造成双倍事件等待），由 `CommStaggerCoordinator` 统一接管前反向全部 `AG/RS` 门控。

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

> **Phase 1 实测补充（Phase 2 编码前同步注意 3 点）**：
> 1. **`Dense_L RS` 同步纳入门控**：实测 `Exp 2/3/4` 中每层 `Layer L` 末尾触发的 `Dense_L RS` 会直接撞上进入 `Layer L-1` 反向的 `EP_{L-1} Combine Bwd`（`1.85×` 膨胀），Phase 2 需将 `Dense_L RS` 同样挂载到 `BWD_EP_COMBINE_DONE(L-1)`（`L=0` 步末兜底排空）；
> 2. **外层 `layer[L]` 与内层 `mlp.experts` 的反向顺序**：当 `layer[L]` 包裹 `mlp.experts` 时，`layer[L]._pre_backward` 先于 `EP_L Combine Bwd` 触发，Phase 2 需同时拦截外层与内层的隐式/显式反向预取并统一绑定至 `BWD_EP_COMBINE_DONE(L)`；
> 3. **Host 同步点与流复用边界**：`dispatcher.py` 的 `output_splits.tolist()` 每层前向同步一次 `compute_stream`，因此前向 `DeferredPrefetchTask` 务必在 `CP_L` 出口即刻入队（早于 `FlashAttn_L` 与 `dispatch_preprocess`）；另外 `fine_grained_fully_shard` 的 `copy_fsdp_comm_ctx` 共用同一条 `all_gather_stream`，天然保证共享 UB 下「先 Dense 后 eFSDP」串行入队，若未来需要跨超节点 RoCE 隔离平面独立抢跑，再按平面分配独立流。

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
    fsdp_implementation: custom   # 同时兼容 native 与 custom（推荐 custom，Deferred RS 零额外权重滞留）
    num_to_forward_prefetch: 1
    num_to_backward_prefetch: 1
    prefetch_wait_a2a: false              # 启用 comm_stagger 时需保持 false（由协调器统一接管）
    backward_prefetch_on_moe_input: false # 启用 comm_stagger 时需保持 false（由协调器统一接管）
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
    # auto: 含 CP 场景放 EP Combine Bwd 后（吃 MoE GEMM 窗）；无 CP 可选 moe_input 放 EP Dispatch Bwd 后
    bwd_ag_anchor_policy: auto
    # 可选：稀疏短窗下将前向 eFSDP AG 拆到 FWD_EP_DISPATCH_DONE(L) 后，借 MoE GEMM 窗预取
    split_fwd_efsdp_to_moe_window: false
    # 可选：CSA2 Reuse 等 0 主 KV 通信层索引（空则所有层按 CP 模式统一推导）
    reuse_layer_indices: []
    # 可选：单层前向主 Attention 前连续 CP 集体通信次数（0 表示由 CP 类型自动推导，如 KV-AG K+V=2 次，Ulysses QKV=3 次）
    expected_fwd_cp_calls_per_layer: 0
```

### 9.3 Signal Emitter 极简接入契约（仅 2~3 行无侵入埋点）

在 `context_parallel/communication.py`、`kv_allgather/utils.py`、`expert_parallel/dispatcher*.py` 的集合通信出口，统一通过一个模块级轻量接口 `emit_comm_done(kind: CommKind)` 发出事件（`coordinator` 未启用时为单次 `None` 判定，零额外开销）：

- **`kv_allgather/utils.py` (`kv_allgather`)**（以及 `DeepSeek-V4.1` BSND CP 的 `all_gather_tensor_autograd` 封装点）：
  - 前向 `all_gather_tensor_autograd` 返回后调用 `emit_comm_done(CommKind.CP_KV_AG)`；
  - Coordinator 根据当前 `phase_stack` 与 `is_backward_recompute()` 自动路由：`FORWARD` → 累加本层 CP 计数，达末次时触发 `FWD_CP_PRIMARY_DONE`；`RECOMPUTE_FORWARD` → 达末次时触发 `BWD_RECOMP_CP_DONE`。
- **`context_parallel/communication.py` (`all_to_all`，覆盖 `ulysses_attention.py` 与 `ulysses/utils.py`)**：
  - 通过薄 `autograd.Function` 或 Tensor Backward Hook，在前向 QKV 末次 A2A 后触发 `FWD_CP_PRIMARY_DONE`（若在 `RECOMPUTE_FORWARD` 则触发 `BWD_RECOMP_CP_DONE`）；在反向第 1 次 A2A（即 `Out` 梯度 A2A）后触发 `BWD_CP_PRIMARY_DONE`。
- **`expert_parallel/dispatcher.py` / `dispatcher_mc2.py` / `domino_dispatcher.py` (`alltoall_dispatch` / `alltoall_combine`)**：
  - 前向 `alltoall_combine` 出口直接复用主干已有的 `record_last_expert_a2a_event()` 机制（同步通知 `FWD_EP_COMBINE_DONE`），可选在 `alltoall_dispatch` 出口补发 `FWD_EP_DISPATCH_DONE`；
  - 在 `alltoall_combine` 的反向出口触发 `BWD_EP_COMBINE_DONE`（放行 `Bwd AG` 与上一层 `Dense RS`）；
  - 在 `alltoall_dispatch` 的反向出口触发 `BWD_EP_DISPATCH_DONE`（无重算/CSA2 时放行 `Bwd RS`，或在 `moe_input` 策略下放行 `Bwd AG`）。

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

### 11.2 场景 2：DeepSeek-V4.1 CSA2 Source / Reuse 异构层与稀疏短窗拖尾控制

- **按最新 `official/main` 源码审计修正的逐层 `KV-AG` 计数**：
  - 审阅 `fsdp_turbo/models/deepseek/deepseek_v41/context_parallel.py` 可知，在 **BSND KV-AllGather CP** 下：
    - **KV + Index Source 层**（`layer_id in kv_source_layers` 且 `compress_ratio > 0`）：进入 `SparseFlashMla` 前串行调用 **3 次 `kv_allgather`**（`1. raw kv` → `2. index_k` → `3. compress_kv`）；
    - **Reuse 层 / Sliding-only 层 / Candidate Consumer 层**（`owns_k = False`）：仍需为本层滑窗调用 **1 次 `kv_allgather`**（`raw kv`，并非 0 次）；
    - 仅在 `packed-TND` 且采用 `halo_prefix`（或未来纯 0-AG 模型层）时，Reuse 层才可能出现 0 次主 KV-AG（对应配置 `reuse_layer_indices` 走 `FWD_LAYER_ENTER` 直发）。
  - `StaggerPlanBuilder` 支持**逐层指定** `expected_fwd_cp_calls[layer_idx]`（或从模型层的 `is_kv_source / compress_ratio` 属性自动推导：Source 层 = `3`、Reuse/Sliding 层 = `1`）；Emitter 仅在 `counter == expected_fwd_cp_calls[layer_idx]` 时记录 `ev_anchor` 开闸，确保绝不在第 1 次 `raw kv` 刚结束时提前放行撞死紧随其后的 `index_k / compress_kv` AG！
- **稀疏短计算窗下的 `eFSDP AG` 拖尾二次防撞策略**：
  - 由于 `SparseFlashMla` 仅算 `window_size(128) + index_topk(512)` 稀疏块，无 Indexer 的 Reuse 层前向计算窗可能短于 `S2/S3` 的 `eFSDP AG`（`6~12 ms`），导致 `eFSDP AG` 尾部伸入本层 `EP_L Dispatch`；
  - 错峰框架通过三层防线应对：① **固定「先 Dense 后 eFSDP」放行序**，确保体积小的 `Dense_{L+1} AG (~1 ms)` 必在稀疏窗内安全落袋；② **支持前向分拆锚点（可选扩展）**：当配置 `split_fwd_efsdp_to_moe_window: true` 且 `eFSDP` 与 `EP` 处于同一共享 UB 平面时，仅将 `Dense_{L+1} AG` 挂在 `FWD_CP_PRIMARY_DONE`，而把大体积 `eFSDP_{L+1} AG` 挂到 `FWD_EP_DISPATCH_DONE(L)` 之后、借 `MoE_L GroupedGEMM` 窗口完成预取（`L+1` 专家直到 `L+1` 进 MoE 时才使用，时间充裕）；③ 跨超节点 RoCE 隔离平面由 `CommPlaneClassifier` 自动识别并直发抢跑，免除拖尾顾虑。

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
| **Phase 1（✅ 已完成清理并在 `official/main` 重跑）** | 8 卡 `Qwen3Moe` 模拟训练与冲突基线取证（专职 **`Ulysses CP`** 主基线） | `FSDPTurbo/examples/comm_contention_8p/`（已清理 KV-AG，采用 `_fsdp_turbo_flash_causal` + `all2all` + `split_com_groups`） | 已在 `ys_debug_fsdp` 跑通 `Exp 1~3`（S2 Serial/Native + S3 Native），实测结果见 [8卡950DT_FSDP2基线冲突实测报告.md](8卡950DT_FSDP2基线冲突实测报告.md) |
| **Phase 1.5（📋 方案已定稿 · 待编码实测）** | 8 卡 **`DeepSeek-V4.1-Flash`（`BSND KV-AG CP=8 + SparseFlashMla + QLI/QSLI`）** 稀疏冲突基线取证 | `FSDPTurbo/examples/comm_contention_8p/` 新增 `train_dsv41_contention_bench.py` 与配置（**零改 `fsdp_turbo/` 核心**） | 跑通 `Exp D1~D4`（32K S2/S3 + 64K Recompute），量化 Source/Reuse 异构层冲突及**短稀疏窗下 `eFSDP AG` 拖尾撞 `EP Dispatch`** |
| **Phase 2（基于主干机制增量演进）** | 复用 `fully_shard_parallel` 现有预取/Event 基础设施，增量落地 `distributed/comm_stagger/` + `CommStaggerConfig` + `RS`/CP 门控与单元测试（兼顾 `native / custom`） | `fsdp_turbo/distributed/comm_stagger/`、复用 `fully_shard_parallel/` 与 `record_last_expert_a2a_event`、CP/EP Bwd 2 行埋点、`fine_grained_fully_shard/`、`fsdp_turbo_config.py`、`fsdp_turbo.py` | 在 **`Qwen3Moe`（Ulysses）** 与 **`DeepSeek-V4.1-Flash`（稀疏 KV-AG + Recompute）** 两套基线上同步验证错峰收益，将 CP/EP 碰撞膨胀压回 `~1.0×` |
| **Phase 3（大集群外推与生产回归）** | 384+ 卡跨超节点 RoCE/UB 双平面感知验证 + `packed-TND CP` 适配回归 | 配置与多机回归测试 | 覆盖 20T 超节点双平面生产场景 |

---

## 13. 综合审阅确认清单

请审阅 v3.1 更新后的双模型基线与增量错峰方案，确认以下 4 项后即可推进 **Phase 1.5（DeepSeek-V4.1 编码实测）** 与 **Phase 2（错峰框架增量开发）**：

1. **双模型基线分工**：确认以 **`DeepSeek-V4.1-Flash`**（6 层异构 `SparseFlashMla + QLI/QSLI`，剥离 Engram/ViT）专职承接 **`KV-AllGather CP + 稀疏注意力`** 冲突与错峰验证，同时以重跑后的 **`Qwen3Moe`**（Phase 1 已完成）专职承接 **`Ulysses CP`** 场景；
2. **Phase 1.5 算子开关确认**：确认目标 950DT 容器内已安装支持 `SparseFlashMla` + `QuantLightningIndexer` + `Compressor` 的 `cann_ops_transformer` 算子包（以及 `mhc_pre_sinkhorn_premix` 对 `dim=5120` 是否走 `ascendc` 或先用 `eager`）；
3. **Phase 2 基于主干机制增量演进**：确认直接复用 `official/main` 已有的 `get_layer_expert_units`、`disable_default_backward_prefetch`、`record_last_expert_a2a_event` 与 `is_backward_recompute` 增量落地 `comm_stagger`（同时兼容 `native` 与 `custom`），并在启用 `comm_stagger.enabled: true` 时校验其与零散开关 `prefetch_wait_a2a` / `backward_prefetch_on_moe_input` 互斥，由协调器统一覆盖 CP/EP 与 `AG/RS`；
4. **Phase 2 逐层计数、短窗与平面感知**：确认 `StaggerPlanBuilder` 按真实源码支持逐层 `expected_fwd_cp_calls`（Source 层 `3` 次、Reuse/Sliding 层 `1` 次），支持按需开启 `split_fwd_efsdp_to_moe_window`，且 `comm_stagger.enabled` 默认 `false`（关闭零开销）、开启时 `plane_policy: auto` 自动识别共享 UB 平面与跨超节点 RoCE 隔离平面。

---

## 14. Phase 2 增量分阶段开发与验证路线（M1 → M6）

> **背景同步**：截至当前，`Phase 1`（`Qwen3Moe` Ulysses CP `Exp 1~3`）与 `Phase 1.5`（`DeepSeek-V4.1-Flash` 原生 BSND KV-AG CP `Exp D1~D4`）基线收集与冲突复现已全部完成，实测细节分别见 [8卡950DT_Qwen3_MoE_UCP基线冲突实测报告.md](8卡950DT_Qwen3_MoE_UCP基线冲突实测报告.md) 与 [8卡950DT_DeepSeekV41_KVAG基线冲突实测报告.md](8卡950DT_DeepSeekV41_KVAG基线冲突实测报告.md)。基于两套同口径基线，Phase 2 错峰调度系统按「**低风险先验真、通信平面感知后置、由简入繁叠加验证**」原则拆解为 **M1 → M6** 六个增量里程碑。

### 14.1 总体增量策略与通信平面感知优先级说明

- **为什么将通信平面感知（`CommPlaneClassifier`）放低至最后（M6）？**
  1. **8 卡 FullMesh 硬件边界限制**：`CommPlaneClassifier` 的核心生产价值在于区分「超节点内共享 UB（`SHARED_UB`）」与「纯跨超节点 RoCE（`ISOLATED_PLANE`）」，从而放行慢速跨超节点 RoCE 通信抢跑掩盖；当前 8×950DT 为机内直连 FullMesh 环境，既无 UB Switch 也无 RoCE 双平面，仅能构造少量正交 Peer（如 `T2`），无法实机验证跨超节点 RoCE 掩盖收益。
  2. **极简解耦策略**：M1~M5 开发阶段仅在 `CommStaggerConfig` 中预留 `plane_policy: Literal["auto", "always", "off"]` 配置项与一个 10 行极简 Stub（默认均判定为 `SHARED_UB` 并执行门控）。待核心错峰全链路在 8 卡打通后，再于 **M6** 通过纯 Python 单元测试 Mock `supernode_size=384` 与正交拓扑补全 `CommPlaneClassifier` 逻辑，实机性能验证留待 Phase 3 多机超节点集群展开。

### 14.2 M1 → M6 六阶段功能模块拆分与验证矩阵

| 里程碑 | 功能模块拆分 | 核心改动与复用范围 | 对应消除的实测冲突数据 | 优先验证靶点（由简到繁） | 优先级 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **M1** | **错峰底座 + 前向 `AG` 错峰** | `CommStaggerConfig`（配置与互斥校验）、`CommStaggerCoordinator` 最小核心（事件总线 + `DeferredPrefetchTask` + 逐层 CP 计数 + 层退出 `flush` 兜底）、前向 `AG` 双流 `wait_event`（`all_gather_copy_in_stream` + `all_gather_stream`）、前向 CP Emitter（KV-AG 与 Ulysses QKV 末次 A2A）+ 复用主干 `record_last_expert_a2a_event` | **前向 `Dense FSDP AG vs KV-AG`**（`Exp D2` 5/5 稳态层 100% 命中，Dense AG 膨胀 **`3.9×~8.6×`**，CP 膨胀 **`2.0×~8.6×`**）+ 前向 `AG vs 上层 EP Combine` | **`DeepSeek-V4.1 Exp D2`**（`S2`, `32K`, `recompute=false`）为主；`Qwen3Moe Exp 2` 辅助回归 | **P0（首选第一步）** |
| **M2** | **反向 `AG` 错峰** | 复用主干 `prefetch.py` 的 `disable_default_backward_prefetch()`；在 `dispatcher*.py` 补反向 `EP Combine Bwd` Emitter（`BWD_EP_COMBINE_DONE`）；按 `[MoE_{L-1}, Dense_{L-1}]` 反转序释放 `Bwd AG`（复用 M1 延迟队列与双流门控） | **反向 `Dense/eFSDP AG vs EP Combine Bwd`**（双模型 **6/6 层 100% 命中**：`Exp 2/3` 中 EP 膨胀 **`1.73×~1.89×`**、Dense AG 膨胀 **`1.65×~1.84×`**；`Exp D2/D3` 中 Dense AG 膨胀 **`1.86×~3.31×`**、EP 膨胀 **`1.16×~1.42×`**） | **`DeepSeek-V4.1 Exp D2/D3`** + **`Qwen3Moe Exp 2/3`**（双模型同步见效） | **P0（紧接 M1）** |
| **M3** | **反向 `RS` 门控（主干空白区核心增量）** | 新增 `DeferredReduceTask`、双 Event 门控（`wait(ev_wgrad) + wait(ev_anchor)`）、步末 `_root_post_backward_final_callback` 强制排空；补 `Ulysses dOut A2A`（`BWD_CP_PRIMARY_DONE`）与 `EP Dispatch Bwd`（`BWD_EP_DISPATCH_DONE`）Emitter；改造 `fine_grained_fully_shard/param_group.py`（`custom` 立即 `reshard` 零额外权重滞留 + `native` 实例级包装兜底），同步纳管 `Dense_L RS` 与 `eFSDP_L RS` | **反向 `eFSDP RS vs Ulysses dOut A2A`**（`Exp 2/3` 6/6 层 100% 命中：`S2` **`1.70×~2.19×`**、`S3` **`2.49×~2.85×`**）+ **`Dense RS vs EP Combine Bwd`**（**`~1.85×`**） | **`Qwen3Moe Exp 2 & Exp 3`**（`S2/S3` Ulysses CP）+ 梯度数值一致性与显存峰值校验 | **P0（核心高收益）** |
| **M4** | **稀疏短窗前向 `eFSDP AG` 拆分** | 新增 `split_fwd_efsdp_to_moe_window` 开关 + 前向 `EP Dispatch` 出口 Emitter（`FWD_EP_DISPATCH_DONE`）；将小体积 `Dense_{L+1} AG` 留在 `FWD_CP_PRIMARY_DONE`（吃稀疏 Attn 窗），将大体积 `eFSDP_{L+1} AG` 拆到 `FWD_EP_DISPATCH_DONE(L)` 后借 `MoE_L GEMM` 窗口预取 | 专治 **`DeepSeek-V4.1 S3`** 短稀疏窗（`0.47~3.31 ms`）下 **`eFSDP AG (14.6 ms)` 10/10 双撞 `EP Dispatch + Combine`** 与 `L0` 撞 `KV-AG`（最高 **`13.2×`** Elapse 抖动） | **`DeepSeek-V4.1 Exp D3`**（`S3 2.26GB`, `32K`）与 `Exp D2` | **P1（高压短窗进阶）** |
| **M5** | **Recompute 阶段感知与锚点顺移** | 结合 `is_backward_recompute()` 与 `ExecutionPhase`（区分 `FORWARD` 与 `RECOMPUTE_FORWARD`），防重算期误触发前向预取；在重算 CP 出口发射 `BWD_RECOMP_CP_DONE` 并自动顺移 `bwd_rs_anchor`，同时协同重算期 `Dense/eFSDP AG vs EP` | **`Exp D4 (64K + recompute=true)`** 中翻倍的反向重算 `Dense/eFSDP AG vs EP`（11+ 次碰撞，单次重叠最高 `10.64 ms`，Dense AG 最大拉长至 `17.75 ms`）与重算 `KV-AG` 冲突 | **`DeepSeek-V4.1 Exp D4`**（`64K` + `recompute=true`）+ `Qwen3Moe` 开启 `recompute=true` 回归 | **P1（长文重算进阶）** |
| **M6** | **通信平面感知 + 全并行降级矩阵** | 补全 `CommPlaneClassifier`（按 `supernode_size` / Peer 交集区分 `SHARED_UB` 与 `ISOLATED_PLANE`）与无 CP / 无 EP / 纯 Dense / 梯度累积降级矩阵 | 避免跨超节点 RoCE 隔离平面被误门控，保障多并行维组合通用性 | 8 卡以**单元测试 Mock + 正交拓扑对照**为主；跨超节点收益留待 Phase 3 多机验证 | **P2（低优先级后置）** |

### 14.3 由简入繁的增量验证递进路径

```text
[S2 32K 非重算] M1 (前向 AG 错峰: Exp D2 / Exp 2)
       │
       ▼
[S2 32K 非重算] M2 (补齐反向 AG 错峰: Exp D2 & Exp 2 双模型全链路 AG 错峰)
       │
       ▼
[Ulysses S2/S3] M3 (攻克反向 RS 双 Event 门控: Exp 2/3 消除 eFSDP RS vs dOut A2A + 梯度精度/显存校验)
       │
       ▼
[DS-V4.1 S3 32K] M4 (开启 split_fwd_efsdp_to_moe_window: Exp D3 解决短稀疏窗 eFSDP AG 穿窗双撞 EP)
       │
       ▼
[DS-V4.1 64K 重算] M5 (开启 Recompute 阶段感知: Exp D4 消除重算期 AG/RS 与 EP/KV-AG 碰撞)
       │
       ▼
[单元测试 + 多机] M6 (CommPlaneClassifier 平面感知 + 全降级矩阵 + Phase 3 超节点回归)
```

### 14.4 首个启动里程碑（M1）建议与验收判据

1. **首选切入点**：立即启动 **M1（错峰底座骨架 + 前向 `AG` 错峰）**，首个验证靶点选定 **`DeepSeek-V4.1 Exp D2`（`S2`, `32K`, `recompute=false`）**，并在验证通过后用 `Qwen3Moe Exp 2` 跑一轮零回归确认。
2. **核心选择理由**：
   - **底层范式一次验真、风险最低**：M1 即可在 8×950DT 真机跑通全系统最关键的「Host 侧延迟下发 + Device 侧双流 `wait_event`（零 Host 阻塞）+ 逐层 CP 计数（Source 3× / Reuse 1×）+ 层退出兜底 `flush`」机制，且完全不触碰反向 Autograd 梯度归约路径，无丢梯度或数值正确性风险。
   - **冲突靶点最显著、对比最直观**：`Exp D2` 基线中前向 `Dense FSDP AG vs KV-AG` 为 **5/5 稳态层 100% 必现**，且膨胀倍率最高（Dense AG `3.9×~8.6×`、KV-AG `2.0×~8.6×`），M1 上线后可在 Profiler `communication.json` 中直观验证前向并发碰撞清零。
   - **同口径平滑衔接 M2**：M1 可直接在现有 `native` 基线配置上做同口径对比，且搭好 `CommStaggerConfig` 与 `CommStaggerCoordinator` 底座后，M2（反向 `AG` 错峰）仅需极小增量即可同步闭环双模型的前反向 `AG` 冲突。
3. **M1 验收判据**：
   - `comm_stagger.enabled: false` 时与既有 `Exp D2` / `Exp 2` 基线性能、显存及行为完全一致（零开销）；
   - `comm_stagger.enabled: true` 时，`Exp D2` Step 4/5 Profiler 中前向稳态层 `Dense FSDP AG vs KV-AG` 重叠对数降至 **0**，前向 `KV-AG` 与 `Dense AG` 耗时回落至接近 `Exp D1` 无冲突单跑基准（`~1.0×`），无死锁且单步耗时较基线 `1083.6 ms` 净改善。
