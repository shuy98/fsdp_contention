#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ascend 950DT Single-Op Concurrency & Fine-Grained Chunking Benchmark:
  MegaMoE (cann_ops_transformer.ops.mega_moe) vs FSDP (AllGather / ReduceScatter)

Evaluates baseline contention across configurable FSDP/EP topologies and compares
software-controllable FSDP fine-grained splitting and small-buffer profiles:
  - Q0 : Baseline (default FSDP ~200MB buffer, 1 chunk)
  - E  : hccl_buffer_size on FSDP (64 / 32 / 16 / 8 / 4 MB)
  - F  : Software FSDP chunking (8 / 16 / 32 chunks) + optional on-device MatMul pacing
  - X1 : Combined E_fsdp_buf16 + F_chunk8_pace0.0
"""

import argparse
import csv
import json
import math
import os
import platform
import re
import socket
import statistics
from contextlib import nullcontext
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

try:
    import torch_npu  # noqa: F401
except ImportError as exc:
    raise RuntimeError("Failed to import torch_npu") from exc

try:
    from cann_ops_transformer.ops import get_symm_buffer_for_mega_moe, mega_moe
except ImportError as exc:
    raise RuntimeError("Failed to import cann_ops_transformer.ops mega_moe APIs") from exc


# (bs, hidden, intermediate_hidden, e_per_rank, topk, fsdp_mb, desc)
SHAPE_PRESETS: Dict[str, Tuple[int, int, int, int, int, int, str]] = {
    "M1_BS256_H4096_N2048_F1024": (
        256, 4096, 2048, 4, 8, 1024,
        "S1 quick verify: MegaMoE(BS=256,H=4096,N=2048,E=4/rank,K=8) vs FSDP 1024MB",
    ),
    "M2_BS512_H7168_N4096_F1024": (
        512, 7168, 4096, 8, 8, 1024,
        "S2 10T main: MegaMoE(BS=512,H=7168,N=4096,E=8/rank,K=8) vs FSDP 1024MB",
    ),
    "M3_BS512_H7168_N4096_F2048": (
        512, 7168, 4096, 8, 8, 2048,
        "S3 20T heavy: MegaMoE(BS=512,H=7168,N=4096,E=8/rank,K=8) vs FSDP 2048MB",
    ),
}

OP_PAIR_PRESETS: Dict[str, Tuple[str, str]] = {
    "fsdp_ag_vs_megamoe": ("all_gather", "FSDP AllGather vs MegaMoE (Fwd)"),
    "fsdp_rs_vs_megamoe": ("reduce_scatter", "FSDP ReduceScatter vs MegaMoE (Bwd)"),
}

TOPOLOGY_NAMES = [
    "full_overlap",
    "fsdp8_ep8",
    "fsdp8_ep4",
    "fsdp8_ep2",
    "efsdp2_ep4",
    "efsdp4_ep2",
]

DEFAULT_PROFILES = [
    "Q0_baseline",
    "E_fsdp_buf64",
    "E_fsdp_buf32",
    "E_fsdp_buf16",
    "E_fsdp_buf8",
    "E_fsdp_buf4",
    "F_chunk8_pace0.0",
    "F_chunk16_pace0.0",
    "F_chunk32_pace0.0",
    "X1_buf16_chunk8",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ascend 950DT MegaMoE vs FSDP Contention & Chunking Benchmark")
    p.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save outputs (default: ./results/megamoe_fsdp_<timestamp>)",
    )
    p.add_argument(
        "--topologies",
        type=str,
        default="full_overlap",
        help=f"Comma-separated topologies (available: {','.join(TOPOLOGY_NAMES)})",
    )
    p.add_argument("--profiles", type=str, default=",".join(DEFAULT_PROFILES))
    p.add_argument("--op-pairs", type=str, default="fsdp_ag_vs_megamoe,fsdp_rs_vs_megamoe")
    p.add_argument("--shapes", type=str, default="M1_BS256_H4096_N2048_F1024,M2_BS512_H7168_N4096_F1024")
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--gate-pad-ms", type=float, default=1.0)
    p.add_argument("--enable-profiler", action="store_true", default=False)
    p.add_argument("--profiler-ranks", type=str, default="0")
    p.add_argument("--profiler-level", type=str, default="Level1", choices=["Level0", "Level1", "Level2"])
    return p.parse_args()


def get_dtype(name: str) -> Tuple[torch.dtype, int]:
    return {"bf16": (torch.bfloat16, 2), "fp16": (torch.float16, 2), "fp32": (torch.float32, 4)}[name]


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def log_rank0(rank: int, msg: str) -> None:
    if rank == 0:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def percentile(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (q / 100.0)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (idx - lo)


def summarize_samples(samples: List[float]) -> Dict[str, float]:
    if not samples:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "p95": 0.0, "std": 0.0}
    return {
        "mean": float(statistics.mean(samples)),
        "median": float(statistics.median(samples)),
        "min": float(min(samples)),
        "max": float(max(samples)),
        "p95": float(percentile(samples, 95.0)),
        "std": float(statistics.pstdev(samples)) if len(samples) > 1 else 0.0,
    }


def compute_bw_gbps(total_bytes: int, group_size: int, time_ms: float) -> Tuple[float, float]:
    if time_ms <= 0.0:
        return 0.0, 0.0
    algobw = total_bytes / (time_ms * 1e6)
    busbw = algobw * ((group_size - 1.0) / float(group_size))
    return algobw, busbw


def build_topology_rank_lists(topo_name: str, world_size: int) -> Tuple[List[List[int]], List[List[int]], str]:
    """Return (fsdp_groups, ep_groups, description) partitioning 0..world_size-1."""
    if topo_name == "full_overlap":
        if world_size < 2:
            raise ValueError(f"Topology '{topo_name}' requires world_size >= 2, got {world_size}")
        all_ranks = list(range(world_size))
        return [all_ranks], [all_ranks], f"Full overlap: FSDP={world_size} + EP={world_size}"

    if world_size != 8:
        raise ValueError(f"Topology '{topo_name}' requires world_size == 8, got {world_size}")

    all8 = list(range(8))
    if topo_name == "fsdp8_ep8":
        return [all8], [all8], "FSDP=8 + EP=8 (full-node overlap)"
    if topo_name == "fsdp8_ep4":
        return (
            [all8],
            [[0, 1, 2, 3], [4, 5, 6, 7]],
            "FSDP=8 + EP=4 (matches FSDP=8 + eFSDP=2 + EP=4 Dense vs EP view)",
        )
    if topo_name == "fsdp8_ep2":
        return (
            [all8],
            [[0, 1], [2, 3], [4, 5], [6, 7]],
            "FSDP=8 + EP=2 (matches FSDP=8 + eFSDP=4 + EP=2 Dense vs EP view)",
        )
    if topo_name == "efsdp2_ep4":
        return (
            [[0, 4], [1, 5], [2, 6], [3, 7]],
            [[0, 1, 2, 3], [4, 5, 6, 7]],
            "eFSDP=2 + EP=4 (balanced hybrid sharding)",
        )
    if topo_name == "efsdp4_ep2":
        return (
            [[0, 2, 4, 6], [1, 3, 5, 7]],
            [[0, 1], [2, 3], [4, 5], [6, 7]],
            "eFSDP=4 + EP=2 (high expert sharding, long eFSDP comm)",
        )

    raise ValueError(f"Unknown topology '{topo_name}'. Available: {TOPOLOGY_NAMES}")


def build_profile_spec(name: str, suffix: str = "") -> Dict[str, Any]:
    spec: Dict[str, Any] = {
        "name": name,
        "desc": name,
        "fsdp_hccl_cfg": {"group_name": f"mm_{name}{suffix}_fsdp"},
        "ep_hccl_cfg": {"group_name": f"mm_{name}{suffix}_ep"},
        "fsdp_chunks": 1,
        "fsdp_pace_ms": 0.0,
    }

    if name == "Q0_baseline":
        spec["desc"] = "Baseline (default FSDP PG, 1 chunk, no throttling)"
        return spec
    m_buf = re.fullmatch(r"E_fsdp_buf(\d+)", name)
    if m_buf:
        b = int(m_buf.group(1))
        spec["desc"] = f"FSDP hccl_buffer_size={b}MB (EP default)"
        spec["fsdp_hccl_cfg"]["hccl_buffer_size"] = b
        return spec
    m_chk = re.fullmatch(r"F_chunk(\d+)_pace([0-9.]+)", name)
    if m_chk:
        k, pms = int(m_chk.group(1)), float(m_chk.group(2))
        spec["desc"] = f"FSDP chunked {k}x with ~{pms}ms gap pacing"
        spec["fsdp_chunks"] = k
        spec["fsdp_pace_ms"] = pms
        return spec
    if name == "X1_buf16_chunk8":
        spec["desc"] = "Combined FSDP hccl_buffer_size=16MB + 8 chunks"
        spec["fsdp_hccl_cfg"]["hccl_buffer_size"] = 16
        spec["fsdp_chunks"] = 8
        return spec

    raise ValueError(f"Unknown MegaMoE FSDP profile: {name}")


def make_pg_options(hccl_cfg: Dict[str, Any]) -> Any:
    opts = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    opts.hccl_config = hccl_cfg
    return opts


def destroy_groups(pgs: List[dist.ProcessGroup]) -> None:
    for pg in pgs:
        if pg is not None:
            try:
                dist.destroy_process_group(pg)
            except Exception:
                pass


def setup_groups(
    spec: Dict[str, Any],
    topo_name: str,
    rank: int,
    world_size: int,
    device: torch.device,
) -> Tuple[
    bool,
    str,
    Optional[dist.ProcessGroup],
    int,
    Optional[dist.ProcessGroup],
    int,
    Optional[torch.npu.Stream],
    Optional[torch.npu.Stream],
    List[dist.ProcessGroup],
]:
    fsdp_groups, ep_groups, _ = build_topology_rank_lists(topo_name, world_size)
    local_err = ""
    my_fsdp_pg = my_ep_pg = None
    my_fsdp_size = my_ep_size = 0
    fsdp_stream = ep_stream = None
    all_created_pgs: List[dist.ProcessGroup] = []
    try:
        for gi, grp_ranks in enumerate(fsdp_groups):
            cfg = dict(spec["fsdp_hccl_cfg"])
            cfg["group_name"] = f"{cfg['group_name']}_g{gi}"
            opts = make_pg_options(cfg)
            pg = dist.new_group(ranks=grp_ranks, backend="hccl", pg_options=opts)
            all_created_pgs.append(pg)
            if rank in grp_ranks:
                my_fsdp_pg = pg
                my_fsdp_size = len(grp_ranks)

        for gi, grp_ranks in enumerate(ep_groups):
            cfg = dict(spec["ep_hccl_cfg"])
            cfg["group_name"] = f"{cfg['group_name']}_g{gi}"
            opts = make_pg_options(cfg)
            pg = dist.new_group(ranks=grp_ranks, backend="hccl", pg_options=opts)
            all_created_pgs.append(pg)
            if rank in grp_ranks:
                my_ep_pg = pg
                my_ep_size = len(grp_ranks)

        if my_fsdp_pg is None or my_ep_pg is None:
            raise RuntimeError(f"Rank {rank} not assigned to FSDP/EP group for topology {topo_name}")

        fsdp_stream = torch.npu.Stream(device=device)
        ep_stream = torch.npu.Stream(device=device)

        # Eagerly initialize HCCL communicators on both PGs before SymmBuffer creation
        t1 = torch.ones(my_fsdp_size * 64, dtype=torch.bfloat16, device=device)
        t2 = torch.ones(my_ep_size * 64, dtype=torch.bfloat16, device=device)
        with torch.npu.stream(fsdp_stream):
            dist.all_reduce(t1, group=my_fsdp_pg)
        with torch.npu.stream(ep_stream):
            dist.all_reduce(t2, group=my_ep_pg)
        torch.npu.synchronize()
        del t1, t2
    except Exception as exc:
        local_err = f"Setup failed for {topo_name}/{spec['name']}: {exc}"

    errs: List[Any] = [None] * world_size
    dist.all_gather_object(errs, local_err)
    joined = "; ".join(sorted(set(e for e in errs if e)))
    if joined:
        return (
            False,
            joined,
            my_fsdp_pg,
            my_fsdp_size,
            my_ep_pg,
            my_ep_size,
            fsdp_stream,
            ep_stream,
            all_created_pgs,
        )
    return (
        True,
        "",
        my_fsdp_pg,
        my_fsdp_size,
        my_ep_pg,
        my_ep_size,
        fsdp_stream,
        ep_stream,
        all_created_pgs,
    )


class PacerCalibrator:
    """Calibrates on-device MatMulV3 gate (~1.0ms) and optional inter-chunk pacing."""

    def __init__(self, device: torch.device, gate_target_ms: float = 1.0):
        self.ga = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
        self.gb = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
        self.pa = torch.randn((1024, 1024), dtype=torch.bfloat16, device=device)
        self.pb = torch.randn((1024, 1024), dtype=torch.bfloat16, device=device)
        for _ in range(5):
            _ = torch.matmul(self.ga, self.gb)
            _ = torch.matmul(self.pa, self.pb)
        torch.npu.synchronize()

        e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        e0.record()
        for _ in range(10):
            _ = torch.matmul(self.ga, self.gb)
        e1.record()
        torch.npu.synchronize()
        g_single = max(e0.elapsed_time(e1) / 10.0, 0.01)
        g_loc = max(1, min(64, int(round(gate_target_ms / g_single))))

        e2, e3 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        e2.record()
        for _ in range(20):
            _ = torch.matmul(self.pa, self.pb)
        e3.record()
        torch.npu.synchronize()
        self.pace_single_ms = max(e2.elapsed_time(e3) / 20.0, 0.005)

        t = torch.tensor([g_loc], dtype=torch.int64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        self.gate_repeats = int(t.item())
        self.calibrated_gate_ms = self.gate_repeats * g_single

    def run_gate(self) -> None:
        for _ in range(self.gate_repeats):
            _ = torch.matmul(self.ga, self.gb)

    def pace_repeats_for(self, target_ms: float) -> int:
        if target_ms <= 0.0:
            return 0
        return max(1, int(round(target_ms / self.pace_single_ms)))

    def run_pace(self, repeats: int) -> None:
        for _ in range(repeats):
            _ = torch.matmul(self.pa, self.pb)


class FSDPCollectiveOp:
    def __init__(
        self,
        op_type: str,
        pg: dist.ProcessGroup,
        group_size: int,
        target_total_bytes: int,
        dtype: torch.dtype,
        dtype_bytes: int,
        device: torch.device,
        num_chunks: int = 1,
        pace_repeats: int = 0,
        pacer: Optional[PacerCalibrator] = None,
    ):
        self.op_type = op_type
        self.pg = pg
        self.group_size = group_size
        self.num_chunks = max(1, num_chunks)
        self.pace_repeats = max(0, pace_repeats)
        self.pacer = pacer

        align_elems = group_size * self.num_chunks * 256
        raw_elems = max(align_elems, target_total_bytes // dtype_bytes)
        self.total_elems = ((raw_elems + align_elems - 1) // align_elems) * align_elems
        self.shard_elems = self.total_elems // group_size
        self.total_bytes = self.total_elems * dtype_bytes

        self.inps: List[torch.Tensor] = []
        self.outs: List[torch.Tensor] = []
        c_total = self.total_elems // self.num_chunks
        c_shard = self.shard_elems // self.num_chunks

        for _ in range(self.num_chunks):
            if op_type == "all_gather":
                self.inps.append(torch.ones(c_shard, dtype=dtype, device=device))
                self.outs.append(torch.empty(c_total, dtype=dtype, device=device))
            elif op_type == "reduce_scatter":
                self.inps.append(torch.ones(c_total, dtype=dtype, device=device))
                self.outs.append(torch.empty(c_shard, dtype=dtype, device=device))
            else:
                raise ValueError(f"Unsupported FSDP op_type: {op_type}")

    def launch_and_wait(self) -> None:
        for k in range(self.num_chunks):
            if self.op_type == "all_gather":
                w = dist.all_gather_into_tensor(self.outs[k], self.inps[k], group=self.pg, async_op=True)
            else:
                w = dist.reduce_scatter_tensor(self.outs[k], self.inps[k], group=self.pg, async_op=True)
            w.wait()
            if self.pace_repeats > 0 and self.pacer is not None and k < self.num_chunks - 1:
                self.pacer.run_pace(self.pace_repeats)

    def release(self) -> None:
        self.inps.clear()
        self.outs.clear()


class MegaMoeOp:
    """Wraps A8W8-FP (MXFP8) MegaMoE operator and SymmBuffer lifecycle."""

    def __init__(
        self,
        ep_group: dist.ProcessGroup,
        ep_world_size: int,
        bs: int,
        hidden: int,
        inter_hidden: int,
        e_per_rank: int,
        topk: int,
        rank: int,
        device: torch.device,
    ):
        self.ep_world_size = ep_world_size
        self.num_experts = e_per_rank * ep_world_size
        self.bs = bs
        self.hidden = hidden
        self.inter_hidden = inter_hidden
        self.topk = min(topk, self.num_experts)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(2026 + rank)

        self.x = (torch.randn((bs, hidden), generator=gen, dtype=torch.bfloat16) * 0.1).to(device)
        self.topk_ids = torch.stack(
            [torch.randperm(self.num_experts, generator=gen)[: self.topk] for _ in range(bs)]
        ).to(dtype=torch.int32, device=device)
        self.topk_weights = torch.softmax(
            torch.randn((bs, self.topk), generator=gen, dtype=torch.float32), dim=-1
        ).to(dtype=torch.bfloat16, device=device)

        w1_fp32 = torch.clamp(torch.randn((e_per_rank, inter_hidden, hidden), generator=gen) * 0.1, -1.0, 1.0)
        w2_fp32 = torch.clamp(torch.randn((e_per_rank, hidden, inter_hidden // 2), generator=gen) * 0.1, -1.0, 1.0)
        sf1_u8 = torch.randint(125, 130, (e_per_rank, inter_hidden, ceil_div(hidden, 64), 2), generator=gen, dtype=torch.uint8)
        sf2_u8 = torch.randint(125, 130, (e_per_rank, hidden, ceil_div(inter_hidden // 2, 64), 2), generator=gen, dtype=torch.uint8)

        self.w1 = w1_fp32.to(torch.float8_e5m2).to(device)
        self.w2 = w2_fp32.to(torch.float8_e5m2).to(device)
        self.sf1 = sf1_u8.to(device).view(torch.float8_e8m0fnu)
        self.sf2 = sf2_u8.to(device).view(torch.float8_e8m0fnu)

        self.sym_buffer = get_symm_buffer_for_mega_moe(
            ep_group,
            num_experts=self.num_experts,
            num_max_tokens_per_rank=bs,
            num_topk=self.topk,
            hidden=hidden,
            intermediate_hidden=inter_hidden,
            dispatch_quant_mode=4,
            dispatch_quant_out_dtype=torch.float8_e5m2,
        )

    def run(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return mega_moe(
            x=self.x,
            topk_ids=self.topk_ids,
            topk_weights=self.topk_weights,
            l1_weights=[self.w1],
            l2_weights=[self.w2],
            sym_buffer=self.sym_buffer,
            l1_weights_sf=[self.sf1],
            l2_weights_sf=[self.sf2],
        )

    def check_finite(self, stream: torch.npu.Stream) -> bool:
        with torch.npu.stream(stream):
            y, tok_nums = self.run()
        torch.npu.synchronize()
        return bool(torch.isfinite(y).all().item() and (tok_nums.sum().item() > 0))

    def release(self) -> None:
        try:
            self.sym_buffer.destroy()
        except Exception:
            pass
        for attr in ("x", "topk_ids", "topk_weights", "w1", "w2", "sf1", "sf2"):
            setattr(self, attr, None)


def run_m0_serial(
    fn, stream: torch.npu.Stream, pacer: PacerCalibrator, iters: int, warmup: int, rf_name: Optional[str] = None
) -> List[Dict[str, float]]:
    default_stream = torch.npu.current_stream()
    dist.barrier()
    torch.npu.synchronize()

    gate_ev = torch.npu.Event(enable_timing=True)
    total = max(1, warmup) + iters
    starts = [torch.npu.Event(enable_timing=True) for _ in range(total)]
    ends = [torch.npu.Event(enable_timing=True) for _ in range(total)]

    ctx = torch.autograd.profiler.record_function(rf_name) if rf_name else nullcontext()
    with ctx:
        pacer.run_gate()
        gate_ev.record(default_stream)
        with torch.npu.stream(stream):
            stream.wait_event(gate_ev)
            for k in range(total):
                starts[k].record(stream)
                fn()
                ends[k].record(stream)
        default_stream.wait_stream(stream)
        torch.npu.synchronize()

    return [{"op_ms": float(starts[k].elapsed_time(ends[k]))} for k in range(max(1, warmup), total)]


def run_m1_aligned(
    moe_fn,
    fsdp_fn,
    moe_stream: torch.npu.Stream,
    fsdp_stream: torch.npu.Stream,
    pacer: PacerCalibrator,
    iters: int,
    warmup: int,
    rf_name: Optional[str] = None,
) -> List[Dict[str, float]]:
    default_stream = torch.npu.current_stream()
    recs: List[Dict[str, float]] = []
    for i in range(warmup + iters):
        dist.barrier()
        torch.npu.synchronize()
        gate_ev = torch.npu.Event(enable_timing=True)
        ms, me = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        fs, fe = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)

        ctx = torch.autograd.profiler.record_function(rf_name) if (rf_name and i >= warmup) else nullcontext()
        with ctx:
            pacer.run_gate()
            gate_ev.record(default_stream)
            with torch.npu.stream(moe_stream):
                moe_stream.wait_event(gate_ev)
                ms.record(moe_stream)
                moe_fn()
                me.record(moe_stream)
            with torch.npu.stream(fsdp_stream):
                fsdp_stream.wait_event(gate_ev)
                fs.record(fsdp_stream)
                fsdp_fn()
                fe.record(fsdp_stream)
            default_stream.wait_stream(moe_stream)
            default_stream.wait_stream(fsdp_stream)
            torch.npu.synchronize()

        if i >= warmup:
            mms = float(ms.elapsed_time(me))
            fms = float(fs.elapsed_time(fe))
            mt0, ft0 = float(gate_ev.elapsed_time(ms)), float(gate_ev.elapsed_time(fs))
            mt1, ft1 = float(gate_ev.elapsed_time(me)), float(gate_ev.elapsed_time(fe))
            ov = max(0.0, min(mt1, ft1) - max(mt0, ft0))
            recs.append({
                "moe_ms": mms,
                "fsdp_ms": fms,
                "overlap_ms": ov,
                "moe_overlap_ratio": ov / mms if mms > 0 else 0.0,
                "fsdp_overlap_ratio": ov / fms if fms > 0 else 0.0,
            })
    return recs


def _select_steady_subset(
    spans: List[Tuple[float, float]], other_window: Tuple[float, float]
) -> Tuple[float, float]:
    """Selects inner calls with >=0.90 overlap with other_window, returning (median_dur, mean_overlap_ratio)."""
    o_start, o_end = other_window
    n = len(spans)
    entries = []
    for idx, (s, e) in enumerate(spans):
        dur = max(0.0, e - s)
        ov = max(0.0, min(e, o_end) - max(s, o_start))
        ratio = ov / dur if dur > 0 else 0.0
        entries.append((idx, dur, ratio))

    inner = [x for x in entries if 0 < x[0] < n - 1]
    inner_hi = [x for x in inner if x[2] >= 0.90]
    chosen = inner_hi
    if not chosen:
        chosen = [x for x in entries if x[2] >= 0.90]
    if not chosen:
        pool = inner if inner else entries
        best_r = max(x[2] for x in pool)
        chosen = [x for x in pool if x[2] >= max(0.0, best_r - 0.05)]

    return float(statistics.median(x[1] for x in chosen)), float(statistics.mean(x[2] for x in chosen))


def run_m2_steady(
    moe_fn,
    fsdp_fn,
    moe_stream: torch.npu.Stream,
    fsdp_stream: torch.npu.Stream,
    pacer: PacerCalibrator,
    n_moe: int,
    n_fsdp: int,
    iters: int,
    warmup: int,
    rf_name: Optional[str] = None,
) -> List[Dict[str, float]]:
    default_stream = torch.npu.current_stream()
    recs: List[Dict[str, float]] = []
    for i in range(warmup + iters):
        dist.barrier()
        torch.npu.synchronize()
        gate_ev = torch.npu.Event(enable_timing=True)
        ms_list = [torch.npu.Event(enable_timing=True) for _ in range(n_moe)]
        me_list = [torch.npu.Event(enable_timing=True) for _ in range(n_moe)]
        fs_list = [torch.npu.Event(enable_timing=True) for _ in range(n_fsdp)]
        fe_list = [torch.npu.Event(enable_timing=True) for _ in range(n_fsdp)]

        ctx = torch.autograd.profiler.record_function(rf_name) if (rf_name and i >= warmup) else nullcontext()
        with ctx:
            pacer.run_gate()
            gate_ev.record(default_stream)
            with torch.npu.stream(fsdp_stream):
                fsdp_stream.wait_event(gate_ev)
                for k in range(n_fsdp):
                    fs_list[k].record(fsdp_stream)
                    fsdp_fn()
                    fe_list[k].record(fsdp_stream)
            with torch.npu.stream(moe_stream):
                moe_stream.wait_event(gate_ev)
                for k in range(n_moe):
                    ms_list[k].record(moe_stream)
                    moe_fn()
                    me_list[k].record(moe_stream)
            default_stream.wait_stream(fsdp_stream)
            default_stream.wait_stream(moe_stream)
            torch.npu.synchronize()

        if i >= warmup:
            moe_spans = [(float(gate_ev.elapsed_time(ms_list[k])), float(gate_ev.elapsed_time(me_list[k]))) for k in range(n_moe)]
            fsdp_spans = [(float(gate_ev.elapsed_time(fs_list[k])), float(gate_ev.elapsed_time(fe_list[k]))) for k in range(n_fsdp)]
            moe_win = (moe_spans[0][0], moe_spans[-1][1])
            fsdp_win = (fsdp_spans[0][0], fsdp_spans[-1][1])

            moe_med, moe_ov = _select_steady_subset(moe_spans, fsdp_win)
            fsdp_med, fsdp_ov = _select_steady_subset(fsdp_spans, moe_win)
            recs.append({
                "moe_ms": moe_med,
                "fsdp_ms": fsdp_med,
                "moe_overlap_ratio": moe_ov,
                "fsdp_overlap_ratio": fsdp_ov,
            })
    return recs


def build_npu_profiler(prof_dir: str, level_name: str, rank: int):
    pm = torch_npu.profiler
    lvl = getattr(pm.ProfilerLevel, level_name, getattr(pm.ProfilerLevel, "Level1", None))
    exp_kw: Dict[str, Any] = {"l2_cache": False, "data_simplification": False}
    if hasattr(pm, "ExportType") and hasattr(pm.ExportType, "Text"):
        exp_kw["export_type"] = pm.ExportType.Text
    if lvl is not None:
        exp_kw["profiler_level"] = lvl
    try:
        exp_cfg = pm._ExperimentalConfig(**exp_kw)
    except TypeError:
        exp_cfg = pm._ExperimentalConfig(profiler_level=lvl)
    try:
        handler = pm.tensorboard_trace_handler(prof_dir, worker_name=f"rank{rank}")
    except TypeError:
        handler = pm.tensorboard_trace_handler(prof_dir)
    return pm.profile(
        activities=[pm.ProfilerActivity.CPU, pm.ProfilerActivity.NPU],
        schedule=pm.schedule(wait=0, warmup=1, active=4, repeat=1),
        on_trace_ready=handler,
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
        experimental_config=exp_cfg,
    )


def run_profiler_pass(
    case_name: str,
    prof_root: str,
    prof_ranks: List[int],
    prof_level: str,
    rank: int,
    moe_op: MegaMoeOp,
    fsdp_op: FSDPCollectiveOp,
    moe_stream: torch.npu.Stream,
    fsdp_stream: torch.npu.Stream,
    pacer: PacerCalibrator,
    n_moe: int,
    n_fsdp: int,
) -> str:
    cdir = os.path.join(prof_root, case_name)
    if rank == 0:
        os.makedirs(cdir, exist_ok=True)
        with open(os.path.join(cdir, "step_mapping.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "step0_warmup": "warmup_M1",
                    "step1": "M0_serial_megamoe",
                    "step2": "M0_serial_fsdp",
                    "step3": "M1_aligned",
                    "step4": f"M2_steady(n_moe={n_moe},n_fsdp={n_fsdp})",
                },
                f,
                indent=2,
            )
    dist.barrier()
    do_prof = rank in prof_ranks
    pctx = build_npu_profiler(cdir, prof_level, rank) if do_prof else nullcontext()
    with pctx as prof:
        run_m1_aligned(moe_op.run, fsdp_op.launch_and_wait, moe_stream, fsdp_stream, pacer, iters=1, warmup=0, rf_name="WARMUP")
        if do_prof:
            prof.step()
        run_m0_serial(moe_op.run, moe_stream, pacer, iters=2, warmup=1, rf_name=f"{case_name}__M0_megamoe")
        if do_prof:
            prof.step()
        run_m0_serial(fsdp_op.launch_and_wait, fsdp_stream, pacer, iters=2, warmup=1, rf_name=f"{case_name}__M0_fsdp")
        if do_prof:
            prof.step()
        run_m1_aligned(moe_op.run, fsdp_op.launch_and_wait, moe_stream, fsdp_stream, pacer, iters=1, warmup=0, rf_name=f"{case_name}__M1_aligned")
        if do_prof:
            prof.step()
        run_m2_steady(moe_op.run, fsdp_op.launch_and_wait, moe_stream, fsdp_stream, pacer, n_moe, n_fsdp, iters=1, warmup=0, rf_name=f"{case_name}__M2_steady")
        if do_prof:
            prof.step()
    dist.barrier()
    return cdir


def gather_iter_records(local_recs: List[Dict[str, float]], world_size: int) -> List[List[Dict[str, float]]]:
    out: List[Any] = [None] * world_size
    dist.all_gather_object(out, local_recs)
    return out


def aggregate_ranks(all_recs: List[List[Dict[str, float]]], key: str) -> Dict[str, float]:
    n = len(all_recs[0])
    imax = [max(all_recs[r][i][key] for r in range(len(all_recs))) for i in range(n)]
    iavg = [statistics.mean(all_recs[r][i][key] for r in range(len(all_recs))) for i in range(n)]
    sm, sa = summarize_samples(imax), summarize_samples(iavg)
    return {
        "rank_max_median": sm["median"],
        "rank_max_p95": sm["p95"],
        "rank_avg_mean": sa["mean"],
    }


def write_summary_md(rows: List[Dict[str, Any]], md_path: str, env_info: Dict[str, Any]) -> None:
    lines = [
        "# 昇腾 950DT MegaMoE 与 FSDP 并发竞争与细粒度切分汇总",
        "",
        f"- **时间**: `{env_info['timestamp']}`",
        f"- **设备**: `{env_info['device_name']}` × {env_info['world_size']} | PyTorch `{env_info['torch_version']}` / torch_npu `{env_info['torch_npu_version']}`",
        "",
        "| Topology | Op Pair | Shape | Profile | Status | M0 MegaMoE (ms) | M2稳态 MegaMoE (ms) | **MoE 膨胀** | M0 FSDP (ms / BW) | M2稳态 FSDP (ms / BW) | **FSDP 膨胀** | M1 MoE/FSDP (ms) | M2重叠率(MoE/FSDP) |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        if r["status"] != "OK":
            lines.append(
                f"| `{r['topology']}` | `{r['op_pair']}` | `{r['shape_name']}` | `{r['profile']}` | FAILED | - | - | - | - | - | - | - | `{r['error']}` |"
            )
            continue
        lines.append(
            f"| `{r['topology']}` | `{r['op_pair']}` | `{r['shape_name']}` | `{r['profile']}` | OK "
            f"| {r['m0_moe_med_ms']:.2f} "
            f"| {r['m2_moe_med_ms']:.2f} "
            f"| **{r['m2_moe_slowdown']:.2f}x** "
            f"| {r['m0_fsdp_med_ms']:.2f} ({r['m0_fsdp_busbw_gbps']:.1f}) "
            f"| {r['m2_fsdp_med_ms']:.2f} ({r['m2_fsdp_busbw_gbps']:.1f}) "
            f"| **{r['m2_fsdp_slowdown']:.2f}x** "
            f"| {r['m1_moe_med_ms']:.2f} / {r['m1_fsdp_med_ms']:.2f} "
            f"| {r['m2_moe_overlap_ratio']:.2f} / {r['m2_fsdp_overlap_ratio']:.2f} |"
        )
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", str(local_rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size < 2:
        raise RuntimeError(f"Expected at least 2 NPUs, got {world_size}")

    topologies = [x.strip() for x in args.topologies.split(",") if x.strip()]
    profiles = [x.strip() for x in args.profiles.split(",") if x.strip()]
    op_pairs = [x.strip() for x in args.op_pairs.split(",") if x.strip()]
    shape_names = [x.strip() for x in args.shapes.split(",") if x.strip()]

    # Validate topologies, op pairs, shapes, and profiles upfront before running
    for topo_name in topologies:
        build_topology_rank_lists(topo_name, world_size)
    for op_name in op_pairs:
        if op_name not in OP_PAIR_PRESETS:
            raise ValueError(f"Unknown op_pair '{op_name}'. Available: {list(OP_PAIR_PRESETS.keys())}")
    for sname in shape_names:
        if sname not in SHAPE_PRESETS:
            raise ValueError(f"Unknown shape '{sname}'. Available: {list(SHAPE_PRESETS.keys())}")
    for pname in profiles:
        build_profile_spec(pname)

    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    dist.init_process_group(backend="hccl", init_method="env://", world_size=world_size, rank=rank)
    dist.barrier()

    if args.output_dir:
        out_dir = os.path.abspath(args.output_dir)
    else:
        default_dir = [
            os.path.abspath(os.path.join("results", f"megamoe_fsdp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"))
            if rank == 0
            else ""
        ]
        dist.broadcast_object_list(default_dir, src=0)
        out_dir = default_dir[0]

    if rank == 0:
        os.makedirs(os.path.join(out_dir, "raw_metrics"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "profiler"), exist_ok=True)
    dist.barrier()

    dev_name = torch.npu.get_device_name(rank)
    env_info = {
        "timestamp": datetime.now().isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torch_npu_version": getattr(torch_npu, "__version__", "unknown"),
        "device_name": dev_name,
        "world_size": world_size,
        "args": vars(args),
    }
    if rank == 0:
        with open(os.path.join(out_dir, "env_info.json"), "w", encoding="utf-8") as f:
            json.dump(env_info, f, indent=2, ensure_ascii=False)

    dtype, dtype_bytes = get_dtype(args.dtype)
    prof_ranks = [int(x.strip()) for x in args.profiler_ranks.split(",") if x.strip()]

    pacer = PacerCalibrator(device=device, gate_target_ms=args.gate_pad_ms)
    log_rank0(
        rank,
        f"Device: {dev_name} x {world_size} | Gate: {pacer.calibrated_gate_ms:.2f}ms | "
        f"Pace1x: {pacer.pace_single_ms:.4f}ms | Out: {out_dir}",
    )

    summary_rows: List[Dict[str, Any]] = []
    total_cases = len(topologies) * len(profiles) * len(op_pairs) * len(shape_names)
    idx = 0

    for t_idx, topo_name in enumerate(topologies):
        _, _, topo_desc = build_topology_rank_lists(topo_name, world_size)
        log_rank0(rank, f"###### Topology [{topo_name}]: {topo_desc} ######")
        for pname in profiles:
            for s_idx, sname in enumerate(shape_names):
                spec = build_profile_spec(pname, suffix=f"_t{t_idx}_s{s_idx}")
                log_rank0(rank, f"=== Topo [{topo_name}] Profile [{pname}] Shape [{sname}]: {spec['desc']} ===")
                (
                    ok,
                    err_msg,
                    fsdp_pg,
                    my_fsdp_size,
                    ep_pg,
                    my_ep_size,
                    fsdp_stream,
                    ep_stream,
                    all_created_pgs,
                ) = setup_groups(spec, topo_name, rank, world_size, device)
                if not ok:
                    destroy_groups(all_created_pgs)
                    log_rank0(rank, f"  [SKIPPED] {topo_name}/{pname} ({sname}): {err_msg}")
                    if rank == 0:
                        for op_name in op_pairs:
                            idx += 1
                            summary_rows.append({
                                "case_name": f"{topo_name}__{pname}__{op_name}__{sname}",
                                "topology": topo_name,
                                "profile": pname,
                                "op_pair": op_name,
                                "shape_name": sname,
                                "status": "FAILED",
                                "error": err_msg,
                            })
                    continue

                assert fsdp_pg and ep_pg and fsdp_stream and ep_stream
                pace_rep = pacer.pace_repeats_for(spec["fsdp_pace_ms"])

                bs, hidden, inter_h, e_per_rank, topk, fsdp_mb, _ = SHAPE_PRESETS[sname]
                moe_op = None
                finite_ok = False
                try:
                    moe_op = MegaMoeOp(ep_pg, my_ep_size, bs, hidden, inter_h, e_per_rank, topk, rank, device)
                    finite_ok = moe_op.check_finite(ep_stream)
                    m0_moe_all = gather_iter_records(
                        run_m0_serial(moe_op.run, ep_stream, pacer, args.iters, args.warmup), world_size
                    )
                    m0_moe_st = aggregate_ranks(m0_moe_all, "op_ms")
                except Exception as exc:
                    if moe_op is not None:
                        moe_op.release()
                    destroy_groups(all_created_pgs)
                    if rank == 0:
                        for op_name in op_pairs:
                            idx += 1
                            summary_rows.append({
                                "case_name": f"{topo_name}__{pname}__{op_name}__{sname}",
                                "topology": topo_name,
                                "profile": pname,
                                "op_pair": op_name,
                                "shape_name": sname,
                                "status": "FAILED",
                                "error": f"MegaMoE setup/run failed: {exc}",
                            })
                    dist.barrier()
                    continue

                for op_name in op_pairs:
                    idx += 1
                    fsdp_type, _ = OP_PAIR_PRESETS[op_name]
                    cname = f"{topo_name}__{pname}__{op_name}__{sname}"
                    log_rank0(rank, f"--- [{idx}/{total_cases}] {cname} ---")

                    fsdp_op = FSDPCollectiveOp(
                        fsdp_type,
                        fsdp_pg,
                        my_fsdp_size,
                        fsdp_mb * 1024 * 1024,
                        dtype,
                        dtype_bytes,
                        device,
                        num_chunks=spec["fsdp_chunks"],
                        pace_repeats=pace_rep,
                        pacer=pacer,
                    )
                    m0_fsdp_all = gather_iter_records(
                        run_m0_serial(fsdp_op.launch_and_wait, fsdp_stream, pacer, args.iters, args.warmup), world_size
                    )
                    m0_fsdp_st = aggregate_ranks(m0_fsdp_all, "op_ms")

                    if rank == 0:
                        t_moe = max(m0_moe_st["rank_max_median"], 0.05)
                        t_fsdp = max(m0_fsdp_st["rank_max_median"], 0.05)
                        t_target = max(24.0, 4.0 * max(t_moe, t_fsdp))
                        n_fsdp = max(4, min(8, int(math.ceil(t_target / t_fsdp))))
                        est_fsdp_span = n_fsdp * t_fsdp
                        n_moe = max(4, min(120, int(math.ceil((est_fsdp_span * 1.8) / t_moe))))
                    else:
                        n_moe, n_fsdp = 8, 4
                    rb = [n_moe, n_fsdp]
                    dist.broadcast_object_list(rb, src=0)
                    n_moe, n_fsdp = rb

                    m1_all = gather_iter_records(
                        run_m1_aligned(moe_op.run, fsdp_op.launch_and_wait, ep_stream, fsdp_stream, pacer, args.iters, args.warmup),
                        world_size,
                    )
                    m2_all = gather_iter_records(
                        run_m2_steady(moe_op.run, fsdp_op.launch_and_wait, ep_stream, fsdp_stream, pacer, n_moe, n_fsdp, args.iters, args.warmup),
                        world_size,
                    )

                    prof_dir_case = ""
                    if args.enable_profiler:
                        prof_dir_case = run_profiler_pass(
                            cname,
                            os.path.join(out_dir, "profiler"),
                            prof_ranks,
                            args.profiler_level,
                            rank,
                            moe_op,
                            fsdp_op,
                            ep_stream,
                            fsdp_stream,
                            pacer,
                            n_moe,
                            n_fsdp,
                        )

                    if rank == 0:
                        m1_moe_st = aggregate_ranks(m1_all, "moe_ms")
                        m1_fsdp_st = aggregate_ranks(m1_all, "fsdp_ms")
                        m1_ov_moe = aggregate_ranks(m1_all, "moe_overlap_ratio")
                        m1_ov_fsdp = aggregate_ranks(m1_all, "fsdp_overlap_ratio")
                        m2_moe_st = aggregate_ranks(m2_all, "moe_ms")
                        m2_fsdp_st = aggregate_ranks(m2_all, "fsdp_ms")
                        m2_ov_moe = aggregate_ranks(m2_all, "moe_overlap_ratio")
                        m2_ov_fsdp = aggregate_ranks(m2_all, "fsdp_overlap_ratio")

                        m0_moe_med = m0_moe_st["rank_max_median"]
                        m0_fsdp_med = m0_fsdp_st["rank_max_median"]
                        m1_moe_med = m1_moe_st["rank_max_median"]
                        m1_fsdp_med = m1_fsdp_st["rank_max_median"]
                        m2_moe_med = m2_moe_st["rank_max_median"]
                        m2_fsdp_med = m2_fsdp_st["rank_max_median"]

                        _, m0_fsdp_bw = compute_bw_gbps(fsdp_op.total_bytes, my_fsdp_size, m0_fsdp_med)
                        _, m2_fsdp_bw = compute_bw_gbps(fsdp_op.total_bytes, my_fsdp_size, m2_fsdp_med)

                        row = {
                            "case_name": cname,
                            "topology": topo_name,
                            "fsdp_group_size": my_fsdp_size,
                            "ep_group_size": my_ep_size,
                            "profile": pname,
                            "profile_desc": spec["desc"],
                            "op_pair": op_name,
                            "shape_name": sname,
                            "status": "OK",
                            "error": "",
                            "finite_ok": finite_ok,
                            "fsdp_mb": fsdp_mb,
                            "n_moe": n_moe,
                            "n_fsdp": n_fsdp,
                            "m0_moe_med_ms": round(m0_moe_med, 4),
                            "m0_moe_p95_ms": round(m0_moe_st["rank_max_p95"], 4),
                            "m0_fsdp_med_ms": round(m0_fsdp_med, 4),
                            "m0_fsdp_busbw_gbps": round(m0_fsdp_bw, 2),
                            "m1_moe_med_ms": round(m1_moe_med, 4),
                            "m1_moe_slowdown": round(m1_moe_med / m0_moe_med, 3),
                            "m1_fsdp_med_ms": round(m1_fsdp_med, 4),
                            "m1_fsdp_slowdown": round(m1_fsdp_med / m0_fsdp_med, 3),
                            "m1_moe_overlap_ratio": round(m1_ov_moe["rank_avg_mean"], 4),
                            "m1_fsdp_overlap_ratio": round(m1_ov_fsdp["rank_avg_mean"], 4),
                            "m2_moe_med_ms": round(m2_moe_med, 4),
                            "m2_moe_p95_ms": round(m2_moe_st["rank_max_p95"], 4),
                            "m2_moe_slowdown": round(m2_moe_med / m0_moe_med, 3),
                            "m2_moe_overlap_ratio": round(m2_ov_moe["rank_avg_mean"], 4),
                            "m2_fsdp_med_ms": round(m2_fsdp_med, 4),
                            "m2_fsdp_p95_ms": round(m2_fsdp_st["rank_max_p95"], 4),
                            "m2_fsdp_slowdown": round(m2_fsdp_med / m0_fsdp_med, 3),
                            "m2_fsdp_busbw_gbps": round(m2_fsdp_bw, 2),
                            "m2_fsdp_overlap_ratio": round(m2_ov_fsdp["rank_avg_mean"], 4),
                            "profiler_dir": os.path.relpath(prof_dir_case, out_dir) if prof_dir_case else "",
                        }
                        summary_rows.append(row)
                        with open(os.path.join(out_dir, "raw_metrics", f"{cname}.json"), "w", encoding="utf-8") as f:
                            json.dump({"summary": row, "spec": spec}, f, indent=2, ensure_ascii=False)
                        log_rank0(
                            rank,
                            f"    M0(MoE={m0_moe_med:.2f}ms finite={finite_ok}, FSDP={m0_fsdp_med:.2f}ms/{m0_fsdp_bw:.1f}) | "
                            f"M2(MoE={m2_moe_med:.2f}ms/{row['m2_moe_slowdown']:.2f}x ov={row['m2_moe_overlap_ratio']:.2f}, "
                            f"FSDP={m2_fsdp_med:.2f}ms/{row['m2_fsdp_slowdown']:.2f}x ov={row['m2_fsdp_overlap_ratio']:.2f}) | "
                            f"M1(MoE={m1_moe_med:.2f}ms/{row['m1_moe_slowdown']:.2f}x, FSDP={m1_fsdp_med:.2f}ms/{row['m1_fsdp_slowdown']:.2f}x)",
                        )

                    fsdp_op.release()
                    torch.npu.empty_cache()
                    dist.barrier()

                moe_op.release()
                torch.npu.synchronize()
                dist.barrier()
                destroy_groups(all_created_pgs)
                torch.npu.empty_cache()

    if rank == 0 and summary_rows:
        keys: List[str] = []
        for r in summary_rows:
            for k in r.keys():
                if k not in keys:
                    keys.append(k)
        csv_path = os.path.join(out_dir, "summary.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(summary_rows)
        md_path = os.path.join(out_dir, "summary.md")
        write_summary_md(summary_rows, md_path, env_info)
        log_rank0(rank, f"DONE -> {csv_path} & {md_path}")

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
