# MegaMoE 与 FSDP2 通信竞争分析及优化设计方案

---

## 背景与问题挑战

### 背景介绍

- **超大规模 MoE 训练的主通信瓶颈**：万亿至 20T 级稀疏 MoE 训练通常叠加 Dense FSDP、eFSDP 与 EP 多维并行，专家通信以及 FSDP 的 `AllGather`、`ReduceScatter` 占据整网绝大部分通信开销，是端到端吞吐的主要瓶颈。
- **MegaMoE 通算融合带来的共享带宽竞争**：MegaMoE 把专家计算与通信深度融合，压缩了层内纯计算空窗，执行期间与 FSDP 的前反向 `prefetch` 和 `ReduceScatter` 并发抢占机内互联带宽，制约了训练扩展效率。

### 核心问题与工程挑战

1. **掩盖窗口变窄、错峰切入点消失**：融合算子将 Token 分发、专家计算和结果汇聚在片上交叠执行，原有的独立纯计算窗与阶段边界不复存在，FSDP 通信极易直接撞上 MegaMoE。
2. **异构通信引擎共享底层互联带宽且缺乏仲裁**：MegaMoE 核内通信与 FSDP 集合通信分属不同的软件栈和 `stream`，但底层争抢同一套机内互联链路与显存带宽，并发时容易拖慢关键路径并带来耗时抖动。
3. **大体积通信、短 Attention 窗口与整层重计算加剧并发冲突**：专家分片变大、Attention 窗口变短或开启整层重计算后，FSDP 通信很容易超出计算窗口、提前抢跑并连续撞上 MegaMoE；后续优化还需要避免阻塞 CPU，并控制好单卡显存峰值。

---

# 第一部分：MegaMoE 与 FSDP 通信竞争场景及 8 卡模拟构造

## 1. 通信竞争场景与默认调度流水分析

在 FSDP2 默认异步 `prefetch` 与 `ReduceScatter` 调度下，前向、反向及整层重计算三个阶段都会和 MegaMoE 并发抢占机内互联带宽。

### 1.1 前向默认调度冲突

![MegaMoE 前向默认调度冲突流水图](figures/fig_megamoe_fwd_default.svg)

- **冲突场景**：层入口立即发起下一层 Dense FSDP 与 eFSDP 的 `prefetch`。小体积的 `Dense AllGather` 通常在 Attention 前段就能跑完，但紧随其后的大体积 `eFSDP AllGather` 会直接撞进当前层 MegaMoE。
- **冲突成因**：稀疏 Attention 前向窗口远短于 `eFSDP AllGather` 耗时，而 MegaMoE 执行期间持续占用互联带宽，没有纯计算空窗，导致两个 `stream` 正面抢占带宽。

### 1.2 反向默认调度冲突

![MegaMoE 反向默认调度冲突流水图](figures/fig_megamoe_bwd_default.svg)

- **冲突场景**：进入当前层反向后，下一层 eFSDP 与 Dense 的 `prefetch` 立即启动并贯穿整个 MegaMoE 反向；同时上一层末尾发起的 `Dense ReduceScatter` 跨层进入当前层入口，和 `Bwd prefetch`、MegaMoE 反向三路并发抢占带宽。
- **冲突成因**：反向没有独立的纯专家计算窗可以承接 `prefetch`，而大专家规模下 `eFSDP ReduceScatter` 耗时较长，梯度算完立即发起后还容易延续到下一层。

### 1.3 整层重计算默认调度冲突

![MegaMoE 整层重计算默认调度冲突流水图](figures/fig_megamoe_recomp_default.svg)

- **冲突场景**：单层反向要先跑重计算前向、再跑正式反向，出现两段连续的 MegaMoE。CPU 异步提前下发会让下一层 `Bwd prefetch` 提前抢跑进入重计算阶段，直接撞上重计算 MegaMoE。
- **冲突成因**：重计算让单层融合通信占比翻倍，同时默认反向 `prefetch` 没有区分重计算阶段，叠加上一层跨入的 `Dense ReduceScatter` 持续占带宽，进一步放大了并发劣化。

---

## 2. 8 卡模拟训练与冲突构造方案

### 2.1 框架与模拟模型裁剪

模拟实验直接基于 FSDPTurbo 挂载 MegaMoE 融合算子，确保基线复现与后续优化在同一套框架和口径下对比。模型采用 DeepSeek-V4.1-Flash 外推到 10T 与 20T 级单层宽度后的 6 层裁剪版，去掉非核心外挂模块并保留短稀疏 Attention 计算窗，全程使用完全均衡路由消除长尾波动。

| 规模档位 | 定位 | 裁剪与外推特征 |
| :--- | :--- | :--- |
| **`S1`** | 快速验证档 | 轻量化隐藏维度与专家规模，用于链路打通与快速回归 |
| **`S2`** | 10T 主力档 | 外推至 10T 级单层宽度与单卡专家体量，作为默认并发对比档位 |
| **`S3`** | 20T 高压档 | 外推至 20T 级单层宽度与更大单卡专家体量，专门压测大体积通信超出计算窗与跨层重叠的场景 |

### 2.2 8 卡并行拓扑组合

将 8 卡统一视为单一测试范围，开启独立通信域拆分，确保 Dense FSDP、eFSDP 与 EP 在硬件上真正并发抢占带宽。

| 拓扑组合 | 并行特征 | 竞争侧重与用途 |
| :--- | :--- | :--- |
| **`FSDP=8 + EP=8`** | 全卡大 EP，专家权重不分片 | Dense FSDP 与 MegaMoE 全卡链路完全重叠，聚焦全局参数同步与融合通信竞争 |
| **`FSDP=8 + eFSDP=2 + EP=4`** | 均衡混合并行 | Dense FSDP 与 EP、eFSDP 双向重叠，作为主力配置 |
| **`FSDP=8 + eFSDP=4 + EP=2`** | 高专家分片、长通信耗时 | 降低单卡静态专家显存并拉长 eFSDP 通信耗时，专门压测长耗时通信连续撞击 MegaMoE |

在 8 卡直连环境下，全局 Dense FSDP 叠加 MegaMoE 链路即可复现机内共享互联带宽的核心冲突；外推至大规模超节点集群时，交换网络下的 EP 与 eFSDP 会进一步共享上行链路，而跨超节点维度则呈现 SO / SU 双平面分离特征。

---

# 第二部分：优化方案设计

围绕易于验证和工程落地的方向，后续优化从三条主线展开：一是通过多流错峰调度把能挪动的 FSDP 通信移出 MegaMoE 执行期间；二是通过细粒度切分与小包通信降低必然重叠段的并发冲击；三是在超节点集群中利用 SO / SU 双平面隔离从物理层面解耦两类流量。

## 3. 多流错峰调度方案

### 3.1 核心调度思路

1. **基于 `event` 的延迟下发**：先暂存层入口发起的 FSDP `prefetch` 与 `ReduceScatter` 请求，等 MegaMoE 在 compute `stream` 上下发完成并 `record` 一个 `event` 后，再让通信 `stream` 执行 `wait` 该 `event` 并启动通信，同步完全发生在设备侧，不阻塞 CPU。
2. **延后 `ReduceScatter` 前先释放权重**：反向梯度算完后先立即释放当前层未切分权重，再把 `ReduceScatter` 延后到目标计算窗内执行，避免拖高显存峰值。

### 3.2 反向多流错峰

![MegaMoE 反向多流错峰优化对比图](figures/fig_megamoe_bwd_stagger_opt.svg)

- **方案**：将层入口的下一层 `Bwd prefetch` 与上一层跨入的 `Dense ReduceScatter` 统一延后到当前层 MegaMoE 反向结束之后，再通过 `event` 在较宽的反向 Attention 计算窗内按 `跨层 Dense RS → 下一层 eFSDP AG → 下一层 Dense AG → 当前层 eFSDP RS` 依次串行执行。
- **效果**：MegaMoE 反向期间不再有 FSDP 抢占带宽，反向 Attention 窗口内同一时刻也只有一条通信 `stream` 在跑，消除跨域并发互抢并缩短两层总耗时。

### 3.3 整层重计算多流错峰

![MegaMoE 整层重计算多流错峰优化对比图](figures/fig_megamoe_recomp_stagger_opt.svg)

- **方案**：在重计算前向阶段不提前下发下一层 `Bwd prefetch`，避免提前抢跑撞上重计算 MegaMoE；上一层跨入的小体积 `Dense ReduceScatter` 留在重计算前段的 Attention 计算窗内跑完，下一层 `Bwd prefetch` 和当前层 `eFSDP ReduceScatter` 统一延后到正式 MegaMoE 反向结束后的反向 Attention 窗内依次串行执行。
- **效果**：重计算 MegaMoE 和正式反向 MegaMoE 两段融合执行期间都没有 FSDP 干扰，消除重计算带来的冲突放大。

### 3.4 前向策略与边界

- **方案**：前向固定按先 `Dense AllGather`、再 `eFSDP AllGather` 的顺序下发，保证小体积的 Dense 权重在短 Attention 窗前段先跑完；因为前向层间空窗很短，不能把 `eFSDP AllGather` 延后到 MegaMoE 之后，否则会直接卡住下一层启动。
- **边界**：大专家规模下，前向 `eFSDP AllGather` 耗时依然会超出短 Attention 窗口，并与 MegaMoE 产生重叠，这部分残余竞争交给第 4、5 章的细粒度切分与小包通信、以及 SO / SU 双平面隔离来处理。

---

## 4. 细粒度切分与小包通信方案

### 4.1 解决的核心问题

前向稀疏 Attention 窗口很短，单靠多流错峰无法把大体积 `eFSDP AllGather` 完全移出 MegaMoE 执行期间。默认情况下，FSDP 以大粒度整包连续占满共享互联链路，导致核内对时延敏感的 MegaMoE 通信长时间抢不到带宽，耗时成倍放大。

### 4.2 两种实现路径

| 方案 | 核心做法 | 主要优势 | 权衡与注意 |
| :--- | :--- | :--- | :--- |
| **通信域小 `buffer` 切分** | 为与 MegaMoE 共享机内链路的 FSDP 通信域配置更小的底层 `buffer` 粒度，将单次大包自动切分为多轮小包传输 | 改动集中在配置层、落地最快，能让 MegaMoE 在链路仲裁时更容易拿到带宽 | 会给无并发重叠的纯通信阶段带来一定同步开销 |
| **上层 `chunk` 细粒度拆分** | 底层通信域保留默认大 `buffer`，在框架层仅对容易撞上 MegaMoE 的 `eFSDP AllGather` 或 `ReduceScatter` 拆分为多个 `chunk` 循环下发，且不插入占用计算核的额外等待算子 | 既能压低 MegaMoE 耗时膨胀，又不影响其余无冲突通信的满速带宽 | 需要合理选择拆分位置与 `chunk` 数量，避免过多下发开销 |

### 4.3 前向细粒度切分流水对比

![MegaMoE 前向细粒度切分优化对比图](figures/fig_megamoe_fwd_chunking_opt.svg)

- **方案**：将前向大体积 `eFSDP AllGather` 拆分为多个连续小包 `chunk`，前半部分利用 Attention 与共享专家窗口先发，后半部分以小包粒度与 MegaMoE 温和并发。
- **效果**：`eFSDP AllGather` 自身耗时略有增加，但仍可在本层结束前完成而不阻塞下一层；MegaMoE 获得的链路带宽明显恢复，从而缩短关键路径与整层总耗时。

### 4.4 工程权衡与协同关系

- **粒度权衡**：`buffer` 或 `chunk` 切分不宜过细，否则小包启动与同步开销会反噬 FSDP 自身带宽，导致 `eFSDP AllGather` 无法在本层内完成反而阻塞下一层计算，需要在保护 MegaMoE 与保住 FSDP 掩盖效率之间取平衡点。
- **与多流错峰协同**：细粒度切分与小包通信主要弥补前向无法完全避开的并发重叠区间；反向和整层重计算仍优先采用第 3 章的多流错峰调度，两者配合覆盖前反向全流程。

---

## 5. SO / SU 双平面隔离方案

### 5.1 解决的核心问题

第 3 章多流错峰与第 4 章细粒度切分，都是在两类通信共享同一机内物理链路的前提下做软件侧避让和削峰。外推至百卡至千卡级 950DT 超节点集群时，可进一步依托超节点天然的 SU 高速 UB 互联平面与 SO 跨超节点 RoCE 或 UBoE 网络平面，从物理通道层面解耦两类流量。

### 5.2 SO / SU 双平面隔离与平面感知调度

![SO 与 SU 双平面物理隔离架构图](figures/fig_megamoe_dual_plane_arch.svg)

- **并行轴与物理平面映射**：在多超节点集群中，将对时延最敏感的 `MegaMoE EP` 收敛在单超节点的 SU 平面内，将大体积 `eFSDP` 切分轴优先放到跨超节点的 SO 平面，使两类主要通信流量走各自独立的物理网络，从源头消除链路争抢。
- **平面感知与自动放行**：框架初始化阶段自动识别各 FSDP 通信域所在的物理平面。对纯跨超节点走 SO 平面的 `eFSDP`，自动关闭多流错峰和小包切分，允许 `prefetch` 与 `ReduceScatter` 全速提前执行以最大化掩盖跨节点耗时；对留在 SU 平面内与 MegaMoE 共享 UB 链路的 `Dense FSDP` 或分层 `eFSDP`，则自动启用第 3、4 章的错峰与小包切分策略。

### 5.3 三条优化主线的协同全景

| 优化主线 | 主要适用场景 | 生效层面 | 解决的核心问题 |
| :--- | :--- | :--- | :--- |
| **多流错峰调度** | 反向与整层重计算阶段 | 软件 `stream` 与 `event` 调度 | 把可挪动的 `prefetch` 与 `ReduceScatter` 移入 Attention 反向纯计算窗，避开 MegaMoE 执行期间 |
| **细粒度切分与小包通信** | 前向短 Attention 窗重叠段 | 通信域 `buffer` 与上层 `chunk` 切分 | 避免大包连续占满互联链路，压低无法避开的并发重叠对 MegaMoE 的耗时放大 |
| **SO / SU 双平面隔离** | 百卡至千卡级超节点集群 | 物理网络平面与拓扑规划 | 从物理通道上隔离 EP 与 eFSDP，自动放行纯 SO 流量以最大化掩盖跨节点通信 |
