#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ascend 950 (8-NPU) eFSDP vs CP Communication Contention Micro-Benchmark (Round 1)
--------------------------------------------------------------------------------
Measures serial vs concurrent (aligned + steady-state background) HCCL contention
between eFSDP collectives (AllGather / ReduceScatter) and CP collectives
(Ulysses AlltoAll / CSA2 KV AllGather / ReduceScatter), without QoS tuning.

Outputs (saved under --output-dir):
  - env_info.json          : Device / PyTorch / torch_npu / HCCL env snapshot
  - summary.csv            : Primary aggregated metrics for all test cases
  - summary.md             : Human-readable Markdown comparison report
  - raw_metrics/*.json     : Per-rank, per-iteration raw timing details
  - profiler/<case_name>/  : Ascend Profiler traces (step1..step5 map to 5 modes)
  - profiler_verify.csv    : Auto-extracted HCCL kernel summary from profiler CSVs
"""

import argparse
import csv
import glob
import json
import math
import os
import platform
import socket
import statistics
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

try:
    import torch_npu  # noqa: F401
except ImportError as exc:
    raise RuntimeError(
        "Failed to import torch_npu. Please run this script in an Ascend PyTorch (torch_npu) environment."
    ) from exc


# ---------------------------------------------------------------------------
# Preset configurations (DeepSeek-V4-Pro -> 20T scaled shapes, BF16)
# ---------------------------------------------------------------------------
SHAPE_PRESETS: Dict[str, Tuple[int, int, str]] = {
    # name: (fsdp_mb, cp_mb, description)
    "S1_v4pro_512M_128M": (512, 128, "V4-Pro 1.6T baseline (EP=64~128, 64K~128K)"),
    "S2_20T_1024M_256M": (1024, 256, "20T typical (EP=256 or FP8/chunked, 128K~256K)"),
    "S3_20T_2048M_512M": (2048, 512, "20T heavy (EP=128 BF16, 256K~512K)"),
    "S4_20T_2048M_1024M": (2048, 1024, "20T ultra-long ctx (512K~1M CSA2 / wide Ulysses)"),
}

OP_PAIR_PRESETS: Dict[str, Tuple[str, str, str]] = {
    # name: (fsdp_op, cp_op, description)
    "ag_vs_a2a": ("all_gather", "all_to_all", "Forward Ulysses: eFSDP AG vs CP A2A"),
    "ag_vs_ag": ("all_gather", "all_gather", "Forward CSA2 Full: eFSDP AG vs CP KV AG"),
    "rs_vs_rs": ("reduce_scatter", "reduce_scatter", "Backward CSA2: eFSDP RS vs CP KV RS"),
    "rs_vs_a2a": ("reduce_scatter", "all_to_all", "Backward Ulysses: eFSDP RS vs CP A2A"),
}

TOPOLOGY_PRESETS: Dict[str, Tuple[int, int, str]] = {
    # name: (fsdp_size, cp_size, mode_desc)
    "T1_overlap_8x8": (8, 8, "Full overlap: CP=8 & eFSDP=8 (shared links + on-chip)"),
    "T2_ortho_cp4_fsdp2": (2, 4, "Orthogonal mesh: CP=4 x eFSDP=2 (disjoint peers)"),
    "T2_ortho_cp2_fsdp4": (4, 2, "Orthogonal mesh: CP=2 x eFSDP=4 (disjoint peers)"),
    "T3_nested_cp4_fsdp8": (8, 4, "Nested: CP=4 subset of FSDP=8"),
}

MODES_ORDER = [
    "M0_serial_cp",
    "M0_serial_fsdp",
    "M1_concurrent_aligned",
    "M2_bg_fsdp_probe_cp",
    "M2_bg_cp_probe_fsdp",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ascend 950 8-NPU eFSDP vs CP Communication Contention Benchmark (Round 1)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save all metrics and profiler outputs. Defaults to ./results/round1_<timestamp>",
    )
    parser.add_argument(
        "--topologies",
        type=str,
        default="T1_overlap_8x8,T2_ortho_cp4_fsdp2",
        help="Comma-separated topologies: T1_overlap_8x8,T2_ortho_cp4_fsdp2,T2_ortho_cp2_fsdp4,T3_nested_cp4_fsdp8",
    )
    parser.add_argument(
        "--op-pairs",
        type=str,
        default="ag_vs_a2a,ag_vs_ag",
        help="Comma-separated op pairs: ag_vs_a2a,ag_vs_ag,rs_vs_rs,rs_vs_a2a",
    )
    parser.add_argument(
        "--shapes",
        type=str,
        default="S1_v4pro_512M_128M,S2_20T_1024M_256M,S3_20T_2048M_512M",
        help="Comma-separated shape preset names or custom FSDP_MB:CP_MB specs",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        choices=["bf16", "fp16", "fp32"],
        help="Tensor dtype (default: bf16)",
    )
    parser.add_argument(
        "--align-net-bytes",
        action="store_true",
        default=True,
        help="For group_size < 8 (e.g. T2 ortho), scale tensor bytes so per-rank net traffic matches 8-rank (7/8 * V).",
    )
    parser.add_argument(
        "--no-align-net-bytes",
        action="store_false",
        dest="align_net_bytes",
        help="Disable per-rank net-traffic scaling for small group sizes.",
    )
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations per mode (default: 5)")
    parser.add_argument("--iters", type=int, default=20, help="Timed iterations per mode (default: 20)")
    parser.add_argument(
        "--gate-pad-ms",
        type=float,
        default=1.0,
        help="Target duration (ms) of dummy matmul before gate_event so host finishes enqueuing both streams (default: 1.0)",
    )
    parser.add_argument(
        "--enable-profiler",
        action="store_true",
        default=True,
        help="Run a dedicated Ascend Profiler validation pass after each case (default: True)",
    )
    parser.add_argument(
        "--no-profiler",
        action="store_false",
        dest="enable_profiler",
        help="Disable Ascend Profiler pass",
    )
    parser.add_argument(
        "--profiler-ranks",
        type=str,
        default="all",
        help="Ranks to capture profiler traces: 'all' or comma-separated rank ids like '0,1' (default: all)",
    )
    parser.add_argument(
        "--profiler-level",
        type=str,
        default="Level1",
        choices=["Level0", "Level1", "Level2"],
        help="Ascend ProfilerLevel (default: Level1)",
    )
    return parser.parse_args()


def get_dtype(name: str) -> Tuple[torch.dtype, int]:
    mapping = {
        "bf16": (torch.bfloat16, 2),
        "fp16": (torch.float16, 2),
        "fp32": (torch.float32, 4),
    }
    return mapping[name]


def parse_shape_specs(shapes_arg: str) -> List[Tuple[str, int, int, str]]:
    result = []
    for raw in [s.strip() for s in shapes_arg.split(",") if s.strip()]:
        if raw in SHAPE_PRESETS:
            fsdp_mb, cp_mb, desc = SHAPE_PRESETS[raw]
            result.append((raw, fsdp_mb, cp_mb, desc))
        elif ":" in raw:
            parts = raw.split(":")
            if len(parts) != 2:
                raise ValueError(f"Invalid custom shape '{raw}'. Expected FSDP_MB:CP_MB")
            fsdp_mb, cp_mb = int(parts[0]), int(parts[1])
            name = f"custom_{fsdp_mb}M_{cp_mb}M"
            result.append((name, fsdp_mb, cp_mb, f"Custom FSDP={fsdp_mb}MB, CP={cp_mb}MB"))
        else:
            raise ValueError(f"Unknown shape preset '{raw}'. Available: {list(SHAPE_PRESETS.keys())}")
    return result


def log_rank0(rank: int, msg: str) -> None:
    if rank == 0:
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"[{ts}] {msg}", flush=True)


def percentile(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (q / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def summarize_samples(samples: List[float]) -> Dict[str, float]:
    if not samples:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "p95": 0.0, "p99": 0.0, "std": 0.0}
    return {
        "mean": float(statistics.mean(samples)),
        "median": float(statistics.median(samples)),
        "min": float(min(samples)),
        "max": float(max(samples)),
        "p95": float(percentile(samples, 95.0)),
        "p99": float(percentile(samples, 99.0)),
        "std": float(statistics.pstdev(samples)) if len(samples) > 1 else 0.0,
    }


def compute_bw_gbps(total_bytes: int, group_size: int, time_ms: float) -> Tuple[float, float]:
    """Return (algobw_gbps, busbw_gbps) using SI GB/s (1e9 bytes/s)."""
    if time_ms <= 0.0:
        return 0.0, 0.0
    algobw = total_bytes / (time_ms * 1e6)  # bytes / (ms * 1e6) == GB/s
    busbw = algobw * ((group_size - 1.0) / float(group_size))
    return algobw, busbw


# ---------------------------------------------------------------------------
# Topology / ProcessGroup Builder (for 8 NPUs)
# ---------------------------------------------------------------------------
def build_topology_groups(
    topo_name: str, rank: int, world_size: int
) -> Tuple[dist.ProcessGroup, int, List[int], dist.ProcessGroup, int, List[int]]:
    """
    Create TWO independent HCCL ProcessGroups for (fsdp_group, cp_group).
    Important: Even for T1_overlap_8x8 (both size 8), we explicitly call dist.new_group
    twice so each gets its own distinct HCCL communicator and internal HCCL stream!
    """
    if world_size != 8:
        raise RuntimeError(f"This Round-1 script expects world_size=8, got {world_size}")

    all_ranks = list(range(world_size))

    if topo_name == "T1_overlap_8x8":
        fsdp_pg = dist.new_group(ranks=all_ranks, backend="hccl")
        cp_pg = dist.new_group(ranks=all_ranks, backend="hccl")
        return fsdp_pg, 8, all_ranks, cp_pg, 8, all_ranks

    if topo_name == "T2_ortho_cp4_fsdp2":
        # 2D mesh [fsdp=2, cp=4]:
        # CP groups  : [0,1,2,3], [4,5,6,7]
        # FSDP groups: [0,4], [1,5], [2,6], [3,7]
        cp_lists = [[0, 1, 2, 3], [4, 5, 6, 7]]
        fsdp_lists = [[0, 4], [1, 5], [2, 6], [3, 7]]
    elif topo_name == "T2_ortho_cp2_fsdp4":
        # 2D mesh [fsdp=4, cp=2]:
        # CP groups  : [0,1], [2,3], [4,5], [6,7]
        # FSDP groups: [0,2,4,6], [1,3,5,7]
        cp_lists = [[0, 1], [2, 3], [4, 5], [6, 7]]
        fsdp_lists = [[0, 2, 4, 6], [1, 3, 5, 7]]
    elif topo_name == "T3_nested_cp4_fsdp8":
        cp_lists = [[0, 1, 2, 3], [4, 5, 6, 7]]
        fsdp_lists = [all_ranks]
    else:
        raise ValueError(f"Unknown topology '{topo_name}'")

    my_fsdp_pg, my_fsdp_ranks = None, []
    for grp in fsdp_lists:
        pg = dist.new_group(ranks=grp, backend="hccl")
        if rank in grp:
            my_fsdp_pg = pg
            my_fsdp_ranks = grp

    my_cp_pg, my_cp_ranks = None, []
    for grp in cp_lists:
        pg = dist.new_group(ranks=grp, backend="hccl")
        if rank in grp:
            my_cp_pg = pg
            my_cp_ranks = grp

    assert my_fsdp_pg is not None and my_cp_pg is not None
    return my_fsdp_pg, len(my_fsdp_ranks), my_fsdp_ranks, my_cp_pg, len(my_cp_ranks), my_cp_ranks


# ---------------------------------------------------------------------------
# Collective Op Wrapper
# ---------------------------------------------------------------------------
class CollectiveOp:
    def __init__(
        self,
        name: str,
        op_type: str,
        pg: dist.ProcessGroup,
        group_size: int,
        target_total_bytes: int,
        dtype: torch.dtype,
        dtype_bytes: int,
        device: torch.device,
    ):
        self.name = name
        self.op_type = op_type
        self.pg = pg
        self.group_size = group_size
        self.dtype = dtype
        self.dtype_bytes = dtype_bytes
        self.device = device

        # Align total element count to be divisible by group_size * 256 (clean 512B/1KB alignment)
        align_elems = group_size * 256
        raw_elems = max(align_elems, target_total_bytes // dtype_bytes)
        self.total_elems = ((raw_elems + align_elems - 1) // align_elems) * align_elems
        self.shard_elems = self.total_elems // group_size
        self.total_bytes = self.total_elems * dtype_bytes
        self.net_bytes = int(round(self.total_bytes * (group_size - 1.0) / float(group_size)))

        if op_type == "all_gather":
            self.inp = torch.ones(self.shard_elems, dtype=dtype, device=device)
            self.out = torch.empty(self.total_elems, dtype=dtype, device=device)
        elif op_type == "reduce_scatter":
            self.inp = torch.ones(self.total_elems, dtype=dtype, device=device)
            self.out = torch.empty(self.shard_elems, dtype=dtype, device=device)
        elif op_type == "all_to_all":
            self.inp = torch.ones(self.total_elems, dtype=dtype, device=device)
            self.out = torch.empty(self.total_elems, dtype=dtype, device=device)
        else:
            raise ValueError(f"Unsupported op_type: {op_type}")

    def launch(self, async_op: bool = True):
        if self.op_type == "all_gather":
            return dist.all_gather_into_tensor(self.out, self.inp, group=self.pg, async_op=async_op)
        if self.op_type == "reduce_scatter":
            return dist.reduce_scatter_tensor(self.out, self.inp, group=self.pg, async_op=async_op)
        if self.op_type == "all_to_all":
            return dist.all_to_all_single(self.out, self.inp, group=self.pg, async_op=async_op)
        raise ValueError(f"Unsupported op_type: {self.op_type}")

    def release(self) -> None:
        del self.inp
        del self.out


# ---------------------------------------------------------------------------
# Hardware Gate Calibrator (ensures both streams enqueue before hardware release)
# ---------------------------------------------------------------------------
class GateCalibrator:
    def __init__(self, device: torch.device, target_ms: float = 1.0):
        self.device = device
        self.a = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
        self.b = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
        self.repeats = 1
        self.calibrated_ms = 0.0
        self._calibrate(target_ms)

    def _calibrate(self, target_ms: float) -> None:
        # Warmup
        for _ in range(5):
            _ = torch.matmul(self.a, self.b)
        torch.npu.synchronize()

        ev0 = torch.npu.Event(enable_timing=True)
        ev1 = torch.npu.Event(enable_timing=True)
        ev0.record()
        for _ in range(10):
            _ = torch.matmul(self.a, self.b)
        ev1.record()
        torch.npu.synchronize()
        single_ms = max(ev0.elapsed_time(ev1) / 10.0, 0.01)

        local_repeats = max(1, min(64, int(round(target_ms / single_ms))))
        # Use max across all ranks so every rank runs the exact same dummy kernel count
        t = torch.tensor([local_repeats], dtype=torch.int64, device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        self.repeats = int(t.item())
        self.calibrated_ms = self.repeats * single_ms

    def run_pad(self) -> None:
        for _ in range(self.repeats):
            _ = torch.matmul(self.a, self.b)


# ---------------------------------------------------------------------------
# Benchmark Runners for Each Mode
# ---------------------------------------------------------------------------
def run_serial_mode(
    op: CollectiveOp,
    stream: torch.npu.Stream,
    iters: int,
    warmup: int,
    use_record_fn: Optional[str] = None,
) -> List[Dict[str, float]]:
    default_stream = torch.npu.current_stream()
    records: List[Dict[str, float]] = []

    for i in range(warmup + iters):
        dist.barrier()
        torch.npu.synchronize()

        ev_start = torch.npu.Event(enable_timing=True)
        ev_end = torch.npu.Event(enable_timing=True)

        ctx = torch.autograd.profiler.record_function(use_record_fn) if (use_record_fn and i >= warmup) else nullcontext()
        with ctx:
            with torch.npu.stream(stream):
                ev_start.record(stream)
                work = op.launch(async_op=True)
                work.wait()
                ev_end.record(stream)
            default_stream.wait_stream(stream)
            torch.npu.synchronize()

        if i >= warmup:
            elapsed_ms = float(ev_start.elapsed_time(ev_end))
            records.append({"op_ms": elapsed_ms})
    return records


def run_concurrent_aligned_mode(
    fsdp_op: CollectiveOp,
    cp_op: CollectiveOp,
    fsdp_stream: torch.npu.Stream,
    cp_stream: torch.npu.Stream,
    gate: GateCalibrator,
    iters: int,
    warmup: int,
    use_record_fn: Optional[str] = None,
) -> List[Dict[str, float]]:
    """
    M1: Both streams wait on the same hardware gate_event recorded after a short dummy matmul.
    Guarantees both HCCL ops are enqueued on their respective internal HCCL streams BEFORE
    gate_event fires, eliminating host-side launch skew.
    """
    default_stream = torch.npu.current_stream()
    records: List[Dict[str, float]] = []

    for i in range(warmup + iters):
        dist.barrier()
        torch.npu.synchronize()

        gate_ev = torch.npu.Event(enable_timing=True)
        fsdp_start = torch.npu.Event(enable_timing=True)
        fsdp_end = torch.npu.Event(enable_timing=True)
        cp_start = torch.npu.Event(enable_timing=True)
        cp_end = torch.npu.Event(enable_timing=True)

        ctx = torch.autograd.profiler.record_function(use_record_fn) if (use_record_fn and i >= warmup) else nullcontext()
        with ctx:
            gate.run_pad()
            gate_ev.record(default_stream)

            with torch.npu.stream(fsdp_stream):
                fsdp_stream.wait_event(gate_ev)
                fsdp_start.record(fsdp_stream)
                w_fsdp = fsdp_op.launch(async_op=True)
                w_fsdp.wait()
                fsdp_end.record(fsdp_stream)

            with torch.npu.stream(cp_stream):
                cp_stream.wait_event(gate_ev)
                cp_start.record(cp_stream)
                w_cp = cp_op.launch(async_op=True)
                w_cp.wait()
                cp_end.record(cp_stream)

            default_stream.wait_stream(fsdp_stream)
            default_stream.wait_stream(cp_stream)
            torch.npu.synchronize()

        if i >= warmup:
            fsdp_ms = float(fsdp_start.elapsed_time(fsdp_end))
            cp_ms = float(cp_start.elapsed_time(cp_end))
            fsdp_t0 = float(gate_ev.elapsed_time(fsdp_start))
            cp_t0 = float(gate_ev.elapsed_time(cp_start))
            fsdp_t1 = float(gate_ev.elapsed_time(fsdp_end))
            cp_t1 = float(gate_ev.elapsed_time(cp_end))

            ov_start = max(fsdp_t0, cp_t0)
            ov_end = min(fsdp_t1, cp_t1)
            overlap_ms = max(0.0, ov_end - ov_start)
            makespan_ms = max(fsdp_t1, cp_t1) - min(fsdp_t0, cp_t0)

            records.append(
                {
                    "fsdp_ms": fsdp_ms,
                    "cp_ms": cp_ms,
                    "makespan_ms": makespan_ms,
                    "overlap_ms": overlap_ms,
                    "cp_overlap_ratio": overlap_ms / cp_ms if cp_ms > 0 else 0.0,
                    "fsdp_overlap_ratio": overlap_ms / fsdp_ms if fsdp_ms > 0 else 0.0,
                    "launch_skew_ms": abs(fsdp_t0 - cp_t0),
                }
            )
    return records


def run_steady_bg_probe_mode(
    bg_op: CollectiveOp,
    probe_op: CollectiveOp,
    bg_stream: torch.npu.Stream,
    probe_stream: torch.npu.Stream,
    gate: GateCalibrator,
    bg_repeats: int,
    iters: int,
    warmup: int,
    use_record_fn: Optional[str] = None,
) -> List[Dict[str, float]]:
    """
    M2: Launch `bg_repeats` back-to-back background ops on `bg_stream`.
    Right after bg op #0 finishes (`bg_mid_ev`), `probe_stream` fires `probe_op`
    simultaneously with bg op #1..#(bg_repeats-1), guaranteeing 100% steady-state overlap.
    """
    assert bg_repeats >= 3, "bg_repeats must be >= 3"
    default_stream = torch.npu.current_stream()
    records: List[Dict[str, float]] = []

    for i in range(warmup + iters):
        dist.barrier()
        torch.npu.synchronize()

        gate_ev = torch.npu.Event(enable_timing=True)
        bg_mid_ev = torch.npu.Event(enable_timing=True)
        bg_all_end = torch.npu.Event(enable_timing=True)
        probe_start = torch.npu.Event(enable_timing=True)
        probe_end = torch.npu.Event(enable_timing=True)

        ctx = torch.autograd.profiler.record_function(use_record_fn) if (use_record_fn and i >= warmup) else nullcontext()
        with ctx:
            gate.run_pad()
            gate_ev.record(default_stream)

            with torch.npu.stream(bg_stream):
                bg_stream.wait_event(gate_ev)
                for k in range(bg_repeats):
                    if k == 1:
                        bg_mid_ev.record(bg_stream)
                    w_bg = bg_op.launch(async_op=True)
                    w_bg.wait()
                bg_all_end.record(bg_stream)

            with torch.npu.stream(probe_stream):
                probe_stream.wait_event(bg_mid_ev)
                probe_start.record(probe_stream)
                w_p = probe_op.launch(async_op=True)
                w_p.wait()
                probe_end.record(probe_stream)

            default_stream.wait_stream(bg_stream)
            default_stream.wait_stream(probe_stream)
            torch.npu.synchronize()

        if i >= warmup:
            probe_ms = float(probe_start.elapsed_time(probe_end))
            bg_tail_ms = float(bg_mid_ev.elapsed_time(bg_all_end))
            probe_t0 = float(bg_mid_ev.elapsed_time(probe_start))
            probe_t1 = float(bg_mid_ev.elapsed_time(probe_end))
            # Overlap with bg ops [1 .. bg_repeats-1], which span [0, bg_tail_ms] relative to bg_mid_ev
            ov_start = max(0.0, probe_t0)
            ov_end = min(bg_tail_ms, probe_t1)
            overlap_ms = max(0.0, ov_end - ov_start)

            records.append(
                {
                    "probe_ms": probe_ms,
                    "bg_tail_total_ms": bg_tail_ms,
                    "bg_tail_avg_per_op_ms": bg_tail_ms / float(bg_repeats - 1),
                    "overlap_ms": overlap_ms,
                    "probe_overlap_ratio": overlap_ms / probe_ms if probe_ms > 0 else 0.0,
                    "bg_covered_probe": 1.0 if probe_t1 <= bg_tail_ms else 0.0,
                }
            )
    return records


# ---------------------------------------------------------------------------
# Ascend Profiler Pass (Separate from clean timing loop!)
# ---------------------------------------------------------------------------
def build_npu_profiler(prof_dir: str, level_name: str, rank: int):
    prof_mod = torch_npu.profiler

    level_map = {
        "Level0": getattr(prof_mod.ProfilerLevel, "Level0", None),
        "Level1": getattr(prof_mod.ProfilerLevel, "Level1", None),
        "Level2": getattr(prof_mod.ProfilerLevel, "Level2", None),
    }
    level_val = level_map.get(level_name) or level_map.get("Level1")

    exp_kwargs: Dict[str, Any] = {}
    if hasattr(prof_mod, "ExportType") and hasattr(prof_mod.ExportType, "Text"):
        exp_kwargs["export_type"] = prof_mod.ExportType.Text
    if level_val is not None:
        exp_kwargs["profiler_level"] = level_val
    # Keep overhead low and export human-readable CSV/JSON
    exp_kwargs["l2_cache"] = False
    exp_kwargs["data_simplification"] = False

    exp_cfg = None
    if hasattr(prof_mod, "_ExperimentalConfig"):
        try:
            exp_cfg = prof_mod._ExperimentalConfig(**exp_kwargs)
        except TypeError:
            # Fallback for older torch_npu versions with slightly different kwargs
            exp_cfg = prof_mod._ExperimentalConfig(profiler_level=level_val)

    try:
        trace_handler = prof_mod.tensorboard_trace_handler(prof_dir, worker_name=f"rank{rank}")
    except TypeError:
        trace_handler = prof_mod.tensorboard_trace_handler(prof_dir)

    prof_kwargs: Dict[str, Any] = {
        "activities": [
            prof_mod.ProfilerActivity.CPU,
            prof_mod.ProfilerActivity.NPU,
        ],
        # step0: warmup, step1..step5: active (5 modes)
        "schedule": prof_mod.schedule(wait=0, warmup=1, active=5, repeat=1),
        "on_trace_ready": trace_handler,
        "record_shapes": True,
        "profile_memory": False,
        "with_stack": False,
    }
    if exp_cfg is not None:
        prof_kwargs["experimental_config"] = exp_cfg

    return prof_mod.profile(**prof_kwargs)


def run_profiler_validation_pass(
    case_name: str,
    prof_root: str,
    profiler_ranks: List[int],
    profiler_level: str,
    rank: int,
    fsdp_op: CollectiveOp,
    cp_op: CollectiveOp,
    fsdp_stream: torch.npu.Stream,
    cp_stream: torch.npu.Stream,
    gate: GateCalibrator,
    bg_repeats_fsdp: int,
    bg_repeats_cp: int,
) -> str:
    case_prof_dir = os.path.join(prof_root, case_name)
    if rank == 0:
        os.makedirs(case_prof_dir, exist_ok=True)
        step_map = {
            "step0_warmup": "warmup_both",
            "step1": "M0_serial_cp",
            "step2": "M0_serial_fsdp",
            "step3": "M1_concurrent_aligned",
            "step4": f"M2_bg_fsdp_probe_cp (bg_repeats={bg_repeats_fsdp})",
            "step5": f"M2_bg_cp_probe_fsdp (bg_repeats={bg_repeats_cp})",
        }
        with open(os.path.join(case_prof_dir, "step_mapping.json"), "w", encoding="utf-8") as f:
            json.dump(step_map, f, indent=2, ensure_ascii=False)
    dist.barrier()

    do_prof = rank in profiler_ranks
    prof_ctx = build_npu_profiler(case_prof_dir, profiler_level, rank) if do_prof else nullcontext()

    with prof_ctx as prof:
        # Step 0: Warmup step
        run_concurrent_aligned_mode(fsdp_op, cp_op, fsdp_stream, cp_stream, gate, iters=1, warmup=0, use_record_fn="WARMUP")
        if do_prof:
            prof.step()

        # Step 1: M0_serial_cp
        run_serial_mode(cp_op, cp_stream, iters=1, warmup=0, use_record_fn=f"{case_name}__M0_serial_cp")
        if do_prof:
            prof.step()

        # Step 2: M0_serial_fsdp
        run_serial_mode(fsdp_op, fsdp_stream, iters=1, warmup=0, use_record_fn=f"{case_name}__M0_serial_fsdp")
        if do_prof:
            prof.step()

        # Step 3: M1_concurrent_aligned
        run_concurrent_aligned_mode(
            fsdp_op, cp_op, fsdp_stream, cp_stream, gate, iters=1, warmup=0, use_record_fn=f"{case_name}__M1_concurrent_aligned"
        )
        if do_prof:
            prof.step()

        # Step 4: M2_bg_fsdp_probe_cp
        run_steady_bg_probe_mode(
            fsdp_op,
            cp_op,
            fsdp_stream,
            cp_stream,
            gate,
            bg_repeats=bg_repeats_fsdp,
            iters=1,
            warmup=0,
            use_record_fn=f"{case_name}__M2_bg_fsdp_probe_cp",
        )
        if do_prof:
            prof.step()

        # Step 5: M2_bg_cp_probe_fsdp
        run_steady_bg_probe_mode(
            cp_op,
            fsdp_op,
            cp_stream,
            fsdp_stream,
            gate,
            bg_repeats=bg_repeats_cp,
            iters=1,
            warmup=0,
            use_record_fn=f"{case_name}__M2_bg_cp_probe_fsdp",
        )
        if do_prof:
            prof.step()

    dist.barrier()
    return case_prof_dir


# ---------------------------------------------------------------------------
# Cross-Rank Aggregation Helpers
# ---------------------------------------------------------------------------
def gather_iter_records(local_records: List[Dict[str, float]], world_size: int) -> List[List[Dict[str, float]]]:
    gathered: List[Any] = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, local_records)
    return gathered


def aggregate_metric_across_ranks(
    all_rank_records: List[List[Dict[str, float]]], key: str
) -> Dict[str, float]:
    """
    For collective communication, every iteration is gated by the SLOWEST rank (max across ranks).
    We compute:
      - iter_rank_max: for each iter i, max_r(val[r][i]) -> then mean/median/p95/p99/max across iters
      - rank0_mean   : mean on rank 0 for reference
    """
    n_iters = len(all_rank_records[0])
    iter_max_vals = [max(all_rank_records[r][i][key] for r in range(len(all_rank_records))) for i in range(n_iters)]
    iter_mean_vals = [
        statistics.mean(all_rank_records[r][i][key] for r in range(len(all_rank_records))) for i in range(n_iters)
    ]
    rank0_vals = [all_rank_records[0][i][key] for i in range(n_iters)]

    stats_max = summarize_samples(iter_max_vals)
    stats_mean = summarize_samples(iter_mean_vals)
    return {
        "rank_max_mean": stats_max["mean"],
        "rank_max_median": stats_max["median"],
        "rank_max_p95": stats_max["p95"],
        "rank_max_p99": stats_max["p99"],
        "rank_max_max": stats_max["max"],
        "rank_max_std": stats_max["std"],
        "rank_avg_mean": stats_mean["mean"],
        "rank0_mean": float(statistics.mean(rank0_vals)),
    }


# ---------------------------------------------------------------------------
# Post-Processing: Parse Ascend Profiler kernel_details.csv for Cross-Check
# ---------------------------------------------------------------------------
def parse_profiler_verification(prof_root: str, out_csv_path: str) -> int:
    rows = []
    if not os.path.isdir(prof_root):
        return 0

    for case_dir in sorted(os.listdir(prof_root)):
        full_case = os.path.join(prof_root, case_dir)
        if not os.path.isdir(full_case):
            continue
        kernel_csvs = sorted(glob.glob(os.path.join(full_case, "**", "ASCEND_PROFILER_OUTPUT", "kernel_details.csv"), recursive=True))
        for kcsv in kernel_csvs:
            # Extract trace folder name (contains hostname/rank/timestamp)
            rel_path = os.path.relpath(kcsv, full_case)
            try:
                with open(kcsv, "r", encoding="utf-8-sig", errors="ignore") as f:
                    reader = csv.DictReader(f)
                    hccl_kernels = []
                    for r in reader:
                        ktype = (r.get("Type") or r.get("Task Type") or "").upper()
                        kname = r.get("Name") or r.get("Op Name") or ""
                        if "HCCL" in ktype or "HCOM" in kname.upper() or "ALLGATHER" in kname.upper() or "ALLTOALL" in kname.upper() or "REDUCESCATTER" in kname.upper():
                            # Ascend kernel_details.csv usually reports Duration(us) and Start Time(us) (often with trailing \t)
                            dur_str = (r.get("Duration(us)") or r.get("Task Duration(us)") or "0").strip()
                            start_str = (r.get("Start Time(us)") or r.get("Task Start Time(us)") or "0").strip()
                            step_id = (r.get("Step Id") or r.get("Step ID") or "").strip()
                            try:
                                dur_us = float(dur_str)
                                start_us = float(start_str)
                            except ValueError:
                                continue
                            hccl_kernels.append((step_id, kname, start_us, dur_us))

                    # Group by step_id and detect hardware timestamp overlap among HCCL kernels
                    by_step: Dict[str, List[Tuple[str, float, float]]] = {}
                    for step_id, kname, start_us, dur_us in hccl_kernels:
                        by_step.setdefault(step_id, []).append((kname, start_us, start_us + dur_us))

                    for step_id, intervals in sorted(by_step.items()):
                        intervals.sort(key=lambda x: x[1])
                        overlap_pairs = 0
                        max_overlap_us = 0.0
                        for idx_a in range(len(intervals)):
                            for idx_b in range(idx_a + 1, len(intervals)):
                                ov = min(intervals[idx_a][2], intervals[idx_b][2]) - max(intervals[idx_a][1], intervals[idx_b][1])
                                if ov > 1.0:  # > 1 us real overlap
                                    overlap_pairs += 1
                                    if ov > max_overlap_us:
                                        max_overlap_us = ov
                        rows.append(
                            {
                                "case_name": case_dir,
                                "trace_file": rel_path,
                                "step_id": step_id,
                                "hccl_kernel_count": len(intervals),
                                "total_hccl_dur_ms": round(sum(x[2] - x[1] for x in intervals) / 1000.0, 4),
                                "overlap_pairs_gt_1us": overlap_pairs,
                                "max_overlap_ms": round(max_overlap_us / 1000.0, 4),
                            }
                        )
            except Exception as exc:
                rows.append(
                    {
                        "case_name": case_dir,
                        "trace_file": rel_path,
                        "step_id": "PARSE_ERROR",
                        "hccl_kernel_count": 0,
                        "total_hccl_dur_ms": 0.0,
                        "overlap_pairs_gt_1us": 0,
                        "max_overlap_ms": 0.0,
                        "error": str(exc),
                    }
                )

    if rows:
        fieldnames = [
            "case_name",
            "trace_file",
            "step_id",
            "hccl_kernel_count",
            "total_hccl_dur_ms",
            "overlap_pairs_gt_1us",
            "max_overlap_ms",
        ]
        with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    return len(rows)


# ---------------------------------------------------------------------------
# Environment Snapshot & Markdown Report
# ---------------------------------------------------------------------------
def collect_env_info(rank: int, world_size: int, args: argparse.Namespace) -> Dict[str, Any]:
    hccl_env = {k: v for k, v in sorted(os.environ.items()) if any(p in k.upper() for p in ["HCCL", "ASCEND", "TASK_QUEUE", "COMBINED", "MULTI_STREAM", "NPU"])}
    device_name = "unknown"
    try:
        device_name = torch.npu.get_device_name(rank)
    except Exception:
        pass
    return {
        "timestamp": datetime.now().isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "torch_npu_version": getattr(torch_npu, "__version__", "unknown"),
        "device_name": device_name,
        "world_size": world_size,
        "args": vars(args),
        "env_vars": hccl_env,
    }


def write_summary_markdown(summary_rows: List[Dict[str, Any]], md_path: str, env_info: Dict[str, Any]) -> None:
    lines = [
        "# Ascend 950 (8-NPU) eFSDP vs CP 通信并发冲突实验报告（Round 1 · 无 QoS）",
        "",
        f"- **运行时间**: `{env_info['timestamp']}`",
        f"- **主机 / 设备**: `{env_info['hostname']}` / `{env_info['device_name']}` (world_size={env_info['world_size']})",
        f"- **PyTorch / torch_npu**: `{env_info['torch_version']}` / `{env_info['torch_npu_version']}`",
        f"- **HCCL 关键环境变量**: `HCCL_BLOCKING_WAIT={env_info['env_vars'].get('HCCL_BLOCKING_WAIT', 'unset')}`, `HCCL_OP_EXPANSION_MODE={env_info['env_vars'].get('HCCL_OP_EXPANSION_MODE', 'unset')}`",
        "",
        "## 核心对比汇总（全部耗时取 8 卡最慢 Rank 的中位数，单位 ms；带宽为 BusBW，单位 GB/s）",
        "",
        "| Case | Topology | Op Pair | FSDP Tensor / Net (MB) | CP Tensor / Net (MB) | M0 CP (ms) | M0 FSDP (ms) | M1 CP (ms) / 膨胀 | M1 FSDP (ms) / 膨胀 | M1 CP重叠率 | M2稳态 CP (ms) / 膨胀 | M2稳态 FSDP (ms) / 膨胀 | 稳态聚合带宽效率 η |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_rows:
        lines.append(
            f"| `{r['case_name']}` | `{r['topology']}` | `{r['op_pair']}` "
            f"| {r['fsdp_tensor_mb']:.0f} / {r['fsdp_net_mb']:.0f} "
            f"| {r['cp_tensor_mb']:.0f} / {r['cp_net_mb']:.0f} "
            f"| {r['m0_cp_med_ms']:.3f} ({r['m0_cp_busbw_gbps']:.1f}) "
            f"| {r['m0_fsdp_med_ms']:.3f} ({r['m0_fsdp_busbw_gbps']:.1f}) "
            f"| {r['m1_cp_med_ms']:.3f} (**{r['m1_cp_slowdown']:.2f}x**) "
            f"| {r['m1_fsdp_med_ms']:.3f} (**{r['m1_fsdp_slowdown']:.2f}x**) "
            f"| {r['m1_cp_overlap_ratio']*100:.1f}% "
            f"| {r['m2_cp_med_ms']:.3f} (**{r['m2_cp_slowdown']:.2f}x**) "
            f"| {r['m2_fsdp_med_ms']:.3f} (**{r['m2_fsdp_slowdown']:.2f}x**) "
            f"| **{r['m2_agg_busbw_eff']:.3f}** |"
        )

    lines.extend(
        [
            "",
            "## 指标说明",
            "- **M0 (Serial)**: CP 与 eFSDP 分别单独运行，括号内为对应单流 BusBW (GB/s)。",
            "- **M1 (Concurrent Aligned)**: 同一硬件 `gate_event` 对齐同时起跑；由于 eFSDP 体积通常为 CP 的 4x，M1 中 CP 全程重叠，FSDP 仅头部重叠。",
            "- **M2 (Steady-State Background)**: 背景流连续发射多轮，目标流在稳态中段插入，确保 100% 稳态重叠。",
            "- **稳态聚合带宽效率 η**: `(BusBW_CP_M2 + BusBW_FSDP_M2) / max(BusBW_CP_M0, BusBW_FSDP_M0)`；`≈1.0` 表示公平分摊带宽，`<0.85` 表示发生严重拥塞/踩踏，`>1.0` 表示单流未打满总带宽。",
        ]
    )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Main Entry
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", str(local_rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")

    dist.init_process_group(backend="hccl", init_method="env://", world_size=world_size, rank=rank)
    dist.barrier()

    # Synchronize output directory name across all ranks
    if rank == 0:
        if args.output_dir:
            out_dir = os.path.abspath(args.output_dir)
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_dir = os.path.abspath(os.path.join(os.getcwd(), "results", f"round1_{ts}"))
        os.makedirs(os.path.join(out_dir, "raw_metrics"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "profiler"), exist_ok=True)
    else:
        out_dir = ""
    out_dir_list = [out_dir]
    dist.broadcast_object_list(out_dir_list, src=0)
    out_dir = out_dir_list[0]
    raw_dir = os.path.join(out_dir, "raw_metrics")
    prof_root = os.path.join(out_dir, "profiler")

    if os.environ.get("HCCL_BLOCKING_WAIT", "0") == "1":
        log_rank0(
            rank,
            "WARNING: HCCL_BLOCKING_WAIT=1 is set! Concurrent multi-stream event recording may serialize on host. "
            "Strongly recommend HCCL_BLOCKING_WAIT=0.",
        )

    env_info = collect_env_info(rank, world_size, args)
    if rank == 0:
        with open(os.path.join(out_dir, "env_info.json"), "w", encoding="utf-8") as f:
            json.dump(env_info, f, indent=2, ensure_ascii=False)

    # Parse experiment axes
    topologies = [t.strip() for t in args.topologies.split(",") if t.strip()]
    op_pairs = [o.strip() for o in args.op_pairs.split(",") if o.strip()]
    shapes = parse_shape_specs(args.shapes)
    dtype, dtype_bytes = get_dtype(args.dtype)

    if args.profiler_ranks.strip().lower() == "all":
        profiler_ranks = list(range(world_size))
    else:
        profiler_ranks = [int(x.strip()) for x in args.profiler_ranks.split(",") if x.strip()]

    log_rank0(rank, f"Output directory : {out_dir}")
    log_rank0(rank, f"Device           : {env_info['device_name']} x {world_size}")
    log_rank0(rank, f"Topologies       : {topologies}")
    log_rank0(rank, f"Op pairs         : {op_pairs}")
    log_rank0(rank, f"Shapes           : {[s[0] for s in shapes]}")
    log_rank0(rank, f"Profiler enabled : {args.enable_profiler} (ranks={profiler_ranks}, level={args.profiler_level})")

    # Calibrate hardware release gate
    gate = GateCalibrator(device=device, target_ms=args.gate_pad_ms)
    log_rank0(rank, f"Gate calibrator  : {gate.repeats}x MatMul(2048) ~= {gate.calibrated_ms:.2f} ms")

    fsdp_stream = torch.npu.Stream(device=device)
    cp_stream = torch.npu.Stream(device=device)

    summary_rows: List[Dict[str, Any]] = []
    total_cases = len(topologies) * len(op_pairs) * len(shapes)
    case_idx = 0

    for topo_name in topologies:
        log_rank0(rank, f"=== Initializing ProcessGroups for topology: {topo_name} ===")
        fsdp_pg, fsdp_size, fsdp_ranks, cp_pg, cp_size, cp_ranks = build_topology_groups(topo_name, rank, world_size)

        # Warm up communicators once to avoid first-use HCCL init noise
        tmp_f = torch.ones(fsdp_size * 256, dtype=dtype, device=device)
        tmp_c = torch.ones(cp_size * 256, dtype=dtype, device=device)
        dist.all_reduce(tmp_f, group=fsdp_pg)
        dist.all_reduce(tmp_c, group=cp_pg)
        torch.npu.synchronize()
        del tmp_f, tmp_c

        for op_pair_name in op_pairs:
            if op_pair_name not in OP_PAIR_PRESETS:
                raise ValueError(f"Unknown op pair '{op_pair_name}'")
            fsdp_op_type, cp_op_type, op_desc = OP_PAIR_PRESETS[op_pair_name]

            for shape_name, fsdp_mb, cp_mb, shape_desc in shapes:
                case_idx += 1
                case_name = f"{topo_name}__{op_pair_name}__{shape_name}"
                log_rank0(rank, f"--- [{case_idx}/{total_cases}] Running {case_name} ---")

                # Compute target tensor bytes (optionally align per-rank net traffic to 8-rank baseline 7/8)
                ref_factor = 7.0 / 8.0
                if args.align_net_bytes and fsdp_size < 8:
                    fsdp_scale = ref_factor / ((fsdp_size - 1.0) / float(fsdp_size))
                else:
                    fsdp_scale = 1.0
                if args.align_net_bytes and cp_size < 8:
                    cp_scale = ref_factor / ((cp_size - 1.0) / float(cp_size))
                else:
                    cp_scale = 1.0

                fsdp_target_bytes = int(round(fsdp_mb * 1024 * 1024 * fsdp_scale))
                cp_target_bytes = int(round(cp_mb * 1024 * 1024 * cp_scale))

                fsdp_op = CollectiveOp("fsdp", fsdp_op_type, fsdp_pg, fsdp_size, fsdp_target_bytes, dtype, dtype_bytes, device)
                cp_op = CollectiveOp("cp", cp_op_type, cp_pg, cp_size, cp_target_bytes, dtype, dtype_bytes, device)

                # ---- M0: Serial Baselines ----
                m0_cp_local = run_serial_mode(cp_op, cp_stream, iters=args.iters, warmup=args.warmup)
                m0_fsdp_local = run_serial_mode(fsdp_op, fsdp_stream, iters=args.iters, warmup=args.warmup)

                m0_cp_all = gather_iter_records(m0_cp_local, world_size)
                m0_fsdp_all = gather_iter_records(m0_fsdp_local, world_size)
                m0_cp_stats = aggregate_metric_across_ranks(m0_cp_all, "op_ms")
                m0_fsdp_stats = aggregate_metric_across_ranks(m0_fsdp_all, "op_ms")

                # Auto-size M2 steady-state background repeats (identical across all ranks via broadcast)
                if rank == 0:
                    t_cp0 = max(m0_cp_stats["rank_max_median"], 0.05)
                    t_fsdp0 = max(m0_fsdp_stats["rank_max_median"], 0.05)
                    # Ensure (bg_repeats - 1) * bg_time >= 3.0 * probe_time (leaves headroom even if probe slows down 2.5x)
                    bg_rep_fsdp = max(3, min(16, int(math.ceil(3.0 * t_cp0 / t_fsdp0)) + 1))
                    bg_rep_cp = max(4, min(20, int(math.ceil(3.0 * t_fsdp0 / t_cp0)) + 1))
                else:
                    bg_rep_fsdp, bg_rep_cp = 3, 4
                rep_bcast = [bg_rep_fsdp, bg_rep_cp]
                dist.broadcast_object_list(rep_bcast, src=0)
                bg_rep_fsdp, bg_rep_cp = rep_bcast

                # ---- M1: Concurrent Aligned ----
                m1_local = run_concurrent_aligned_mode(
                    fsdp_op, cp_op, fsdp_stream, cp_stream, gate, iters=args.iters, warmup=args.warmup
                )
                m1_all = gather_iter_records(m1_local, world_size)

                # ---- M2a: Steady-State FSDP Background, Probe CP ----
                m2_probe_cp_local = run_steady_bg_probe_mode(
                    bg_op=fsdp_op,
                    probe_op=cp_op,
                    bg_stream=fsdp_stream,
                    probe_stream=cp_stream,
                    gate=gate,
                    bg_repeats=bg_rep_fsdp,
                    iters=args.iters,
                    warmup=args.warmup,
                )
                m2_probe_cp_all = gather_iter_records(m2_probe_cp_local, world_size)

                # ---- M2b: Steady-State CP Background, Probe FSDP ----
                m2_probe_fsdp_local = run_steady_bg_probe_mode(
                    bg_op=cp_op,
                    probe_op=fsdp_op,
                    bg_stream=cp_stream,
                    probe_stream=fsdp_stream,
                    gate=gate,
                    bg_repeats=bg_rep_cp,
                    iters=args.iters,
                    warmup=args.warmup,
                )
                m2_probe_fsdp_all = gather_iter_records(m2_probe_fsdp_local, world_size)

                # ---- Dedicated Ascend Profiler Validation Pass ----
                prof_dir_case = ""
                if args.enable_profiler:
                    log_rank0(rank, f"    Capturing Ascend Profiler validation trace for {case_name} ...")
                    prof_dir_case = run_profiler_validation_pass(
                        case_name=case_name,
                        prof_root=prof_root,
                        profiler_ranks=profiler_ranks,
                        profiler_level=args.profiler_level,
                        rank=rank,
                        fsdp_op=fsdp_op,
                        cp_op=cp_op,
                        fsdp_stream=fsdp_stream,
                        cp_stream=cp_stream,
                        gate=gate,
                        bg_repeats_fsdp=bg_rep_fsdp,
                        bg_repeats_cp=bg_rep_cp,
                    )

                # ---- Rank 0 Aggregation & Export ----
                if rank == 0:
                    m1_cp_stats = aggregate_metric_across_ranks(m1_all, "cp_ms")
                    m1_fsdp_stats = aggregate_metric_across_ranks(m1_all, "fsdp_ms")
                    m1_makespan_stats = aggregate_metric_across_ranks(m1_all, "makespan_ms")
                    m1_cp_ov_stats = aggregate_metric_across_ranks(m1_all, "cp_overlap_ratio")
                    m1_fsdp_ov_stats = aggregate_metric_across_ranks(m1_all, "fsdp_overlap_ratio")
                    m1_skew_stats = aggregate_metric_across_ranks(m1_all, "launch_skew_ms")

                    m2_cp_stats = aggregate_metric_across_ranks(m2_probe_cp_all, "probe_ms")
                    m2_cp_ov_stats = aggregate_metric_across_ranks(m2_probe_cp_all, "probe_overlap_ratio")
                    m2_fsdp_stats = aggregate_metric_across_ranks(m2_probe_fsdp_all, "probe_ms")
                    m2_fsdp_ov_stats = aggregate_metric_across_ranks(m2_probe_fsdp_all, "probe_overlap_ratio")

                    # Bandwidth calculations (using 8-rank slowest median)
                    m0_cp_med = m0_cp_stats["rank_max_median"]
                    m0_fsdp_med = m0_fsdp_stats["rank_max_median"]
                    m1_cp_med = m1_cp_stats["rank_max_median"]
                    m1_fsdp_med = m1_fsdp_stats["rank_max_median"]
                    m2_cp_med = m2_cp_stats["rank_max_median"]
                    m2_fsdp_med = m2_fsdp_stats["rank_max_median"]

                    m0_cp_algo, m0_cp_bus = compute_bw_gbps(cp_op.total_bytes, cp_size, m0_cp_med)
                    m0_fsdp_algo, m0_fsdp_bus = compute_bw_gbps(fsdp_op.total_bytes, fsdp_size, m0_fsdp_med)
                    _, m1_cp_bus = compute_bw_gbps(cp_op.total_bytes, cp_size, m1_cp_med)
                    _, m1_fsdp_bus = compute_bw_gbps(fsdp_op.total_bytes, fsdp_size, m1_fsdp_med)
                    _, m2_cp_bus = compute_bw_gbps(cp_op.total_bytes, cp_size, m2_cp_med)
                    _, m2_fsdp_bus = compute_bw_gbps(fsdp_op.total_bytes, fsdp_size, m2_fsdp_med)

                    peak_single_busbw = max(m0_cp_bus, m0_fsdp_bus, 1e-6)
                    m2_agg_busbw_eff = (m2_cp_bus + m2_fsdp_bus) / peak_single_busbw

                    row = {
                        "case_name": case_name,
                        "topology": topo_name,
                        "fsdp_group_size": fsdp_size,
                        "cp_group_size": cp_size,
                        "op_pair": op_pair_name,
                        "fsdp_op": fsdp_op_type,
                        "cp_op": cp_op_type,
                        "shape_name": shape_name,
                        "nominal_fsdp_mb": fsdp_mb,
                        "nominal_cp_mb": cp_mb,
                        "fsdp_tensor_mb": round(fsdp_op.total_bytes / (1024 * 1024), 2),
                        "fsdp_net_mb": round(fsdp_op.net_bytes / (1024 * 1024), 2),
                        "cp_tensor_mb": round(cp_op.total_bytes / (1024 * 1024), 2),
                        "cp_net_mb": round(cp_op.net_bytes / (1024 * 1024), 2),
                        # M0 Serial
                        "m0_cp_med_ms": round(m0_cp_med, 4),
                        "m0_cp_p95_ms": round(m0_cp_stats["rank_max_p95"], 4),
                        "m0_cp_algobw_gbps": round(m0_cp_algo, 2),
                        "m0_cp_busbw_gbps": round(m0_cp_bus, 2),
                        "m0_fsdp_med_ms": round(m0_fsdp_med, 4),
                        "m0_fsdp_p95_ms": round(m0_fsdp_stats["rank_max_p95"], 4),
                        "m0_fsdp_algobw_gbps": round(m0_fsdp_algo, 2),
                        "m0_fsdp_busbw_gbps": round(m0_fsdp_bus, 2),
                        # M1 Aligned Concurrent
                        "m1_cp_med_ms": round(m1_cp_med, 4),
                        "m1_cp_p95_ms": round(m1_cp_stats["rank_max_p95"], 4),
                        "m1_cp_slowdown": round(m1_cp_med / m0_cp_med, 3) if m0_cp_med > 0 else 0.0,
                        "m1_cp_busbw_gbps": round(m1_cp_bus, 2),
                        "m1_fsdp_med_ms": round(m1_fsdp_med, 4),
                        "m1_fsdp_p95_ms": round(m1_fsdp_stats["rank_max_p95"], 4),
                        "m1_fsdp_slowdown": round(m1_fsdp_med / m0_fsdp_med, 3) if m0_fsdp_med > 0 else 0.0,
                        "m1_fsdp_busbw_gbps": round(m1_fsdp_bus, 2),
                        "m1_makespan_med_ms": round(m1_makespan_stats["rank_max_median"], 4),
                        "m1_serial_sum_ms": round(m0_cp_med + m0_fsdp_med, 4),
                        "m1_cp_overlap_ratio": round(m1_cp_ov_stats["rank_avg_mean"], 4),
                        "m1_fsdp_overlap_ratio": round(m1_fsdp_ov_stats["rank_avg_mean"], 4),
                        "m1_launch_skew_ms": round(m1_skew_stats["rank_max_median"], 4),
                        # M2 Steady-State Background
                        "m2_bg_repeats_fsdp": bg_rep_fsdp,
                        "m2_bg_repeats_cp": bg_rep_cp,
                        "m2_cp_med_ms": round(m2_cp_med, 4),
                        "m2_cp_p95_ms": round(m2_cp_stats["rank_max_p95"], 4),
                        "m2_cp_slowdown": round(m2_cp_med / m0_cp_med, 3) if m0_cp_med > 0 else 0.0,
                        "m2_cp_busbw_gbps": round(m2_cp_bus, 2),
                        "m2_cp_overlap_ratio": round(m2_cp_ov_stats["rank_avg_mean"], 4),
                        "m2_fsdp_med_ms": round(m2_fsdp_med, 4),
                        "m2_fsdp_p95_ms": round(m2_fsdp_stats["rank_max_p95"], 4),
                        "m2_fsdp_slowdown": round(m2_fsdp_med / m0_fsdp_med, 3) if m0_fsdp_med > 0 else 0.0,
                        "m2_fsdp_busbw_gbps": round(m2_fsdp_bus, 2),
                        "m2_fsdp_overlap_ratio": round(m2_fsdp_ov_stats["rank_avg_mean"], 4),
                        "m2_agg_busbw_gbps": round(m2_cp_bus + m2_fsdp_bus, 2),
                        "m2_agg_busbw_eff": round(m2_agg_busbw_eff, 4),
                        "profiler_dir": os.path.relpath(prof_dir_case, out_dir) if prof_dir_case else "",
                    }
                    summary_rows.append(row)

                    # Save full per-rank per-iter raw JSON for this case
                    raw_payload = {
                        "meta": {
                            "case_name": case_name,
                            "topology": topo_name,
                            "op_desc": op_desc,
                            "shape_desc": shape_desc,
                            "fsdp_group_size": fsdp_size,
                            "cp_group_size": cp_size,
                            "fsdp_total_bytes": fsdp_op.total_bytes,
                            "fsdp_net_bytes": fsdp_op.net_bytes,
                            "cp_total_bytes": cp_op.total_bytes,
                            "cp_net_bytes": cp_op.net_bytes,
                            "bg_repeats_fsdp": bg_rep_fsdp,
                            "bg_repeats_cp": bg_rep_cp,
                        },
                        "summary": row,
                        "stats": {
                            "m0_cp": m0_cp_stats,
                            "m0_fsdp": m0_fsdp_stats,
                            "m1_cp": m1_cp_stats,
                            "m1_fsdp": m1_fsdp_stats,
                            "m2_cp": m2_cp_stats,
                            "m2_fsdp": m2_fsdp_stats,
                        },
                        "per_rank_iters": {
                            "m0_serial_cp": m0_cp_all,
                            "m0_serial_fsdp": m0_fsdp_all,
                            "m1_concurrent_aligned": m1_all,
                            "m2_bg_fsdp_probe_cp": m2_probe_cp_all,
                            "m2_bg_cp_probe_fsdp": m2_probe_fsdp_all,
                        },
                    }
                    with open(os.path.join(raw_dir, f"{case_name}.json"), "w", encoding="utf-8") as f:
                        json.dump(raw_payload, f, indent=2, ensure_ascii=False)

                    log_rank0(
                        rank,
                        f"    [Result] M0(CP={m0_cp_med:.2f}ms/{m0_cp_bus:.1f}GB/s, FSDP={m0_fsdp_med:.2f}ms/{m0_fsdp_bus:.1f}GB/s) | "
                        f"M1(CP={row['m1_cp_slowdown']:.2f}x, FSDP={row['m1_fsdp_slowdown']:.2f}x, ov={row['m1_cp_overlap_ratio']*100:.0f}%) | "
                        f"M2_steady(CP={row['m2_cp_slowdown']:.2f}x, FSDP={row['m2_fsdp_slowdown']:.2f}x, eta={m2_agg_busbw_eff:.3f})",
                    )

                # Release NPU memory cleanly before next shape
                fsdp_op.release()
                cp_op.release()
                torch.npu.empty_cache()
                dist.barrier()

    # ---- Final Exports on Rank 0 ----
    if rank == 0 and summary_rows:
        csv_path = os.path.join(out_dir, "summary.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

        md_path = os.path.join(out_dir, "summary.md")
        write_summary_markdown(summary_rows, md_path, env_info)

        if args.enable_profiler:
            verify_csv = os.path.join(out_dir, "profiler_verify.csv")
            n_vrows = parse_profiler_verification(prof_root, verify_csv)
            log_rank0(rank, f"Profiler CSV verification rows extracted: {n_vrows} -> {verify_csv}")

        log_rank0(rank, "============================================================")
        log_rank0(rank, "ALL ROUND-1 EXPERIMENTS COMPLETED SUCCESSFULLY!")
        log_rank0(rank, f"  Summary CSV      : {csv_path}")
        log_rank0(rank, f"  Summary Markdown : {md_path}")
        log_rank0(rank, f"  Raw JSON Metrics : {raw_dir}")
        log_rank0(rank, f"  Ascend Profiler  : {prof_root}")
        log_rank0(rank, "============================================================")

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
