#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ascend 950 (8-NPU) eFSDP vs CP Differentiated QoS Contention Benchmark (Round 2)
--------------------------------------------------------------------------------
Standalone experiment to test whether per-communicator HCCL QoS
(qos_service_level / qos_traffic_class), NPU Stream priority, and soft buffer
throttling can protect critical-path CP collectives (AlltoAll / KV AllGather)
from eFSDP AllGather on 8x Ascend 950DT FullMesh (without external switch config).

Key upgrades over Round 1:
  1. Runtime probing of ProcessGroupHCCL.Options / hccl_config / Stream priority
     / set_stream_limit capabilities -> saved to qos_probe.json.
  2. Zero-skew steady-state M0 solo baseline (back-to-back on device after warmup
     op) so summary.csv & summary.md match Profiler hardware timings directly.
  3. Includes both forward QoS (CP high, FSDP low) AND reverse QoS control
     (CP low, FSDP high) to prove conclusively whether hardware QoS takes effect.
  4. Dedicated Ascend Profiler validation pass per case + kernel_details.csv check.
"""

import argparse
import csv
import glob
import inspect
import json
import math
import os
import platform
import socket
import statistics
import sys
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
# Presets
# ---------------------------------------------------------------------------
SHAPE_PRESETS: Dict[str, Tuple[int, int, str]] = {
    "S1_v4pro_512M_128M": (512, 128, "V4-Pro 1.6T baseline"),
    "S2_20T_1024M_256M": (1024, 256, "20T typical (1GB vs 256MB)"),
    "S3_20T_2048M_512M": (2048, 512, "20T heavy (2GB vs 512MB)"),
    "S4_20T_2048M_1024M": (2048, 1024, "20T ultra-long ctx (2GB vs 1GB)"),
}

OP_PAIR_PRESETS: Dict[str, Tuple[str, str, str]] = {
    "ag_vs_a2a": ("all_gather", "all_to_all", "Forward Ulysses: eFSDP AG vs CP A2A"),
    "ag_vs_ag": ("all_gather", "all_gather", "Forward CSA2 Full: eFSDP AG vs CP KV AG"),
    "rs_vs_rs": ("reduce_scatter", "reduce_scatter", "Backward CSA2: eFSDP RS vs CP KV RS"),
    "rs_vs_a2a": ("reduce_scatter", "all_to_all", "Backward Ulysses: eFSDP RS vs CP A2A"),
}

DEFAULT_PROFILES = [
    "Q0_no_qos",
    "Q1_hccl_sl_tc",
    "Q2_hccl_sl_tc_rev",
    "Q3_stream_prio",
    "Q4_combined_qos_buf",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ascend 950 8-NPU eFSDP vs CP Differentiated QoS Benchmark (Round 2)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save outputs (default: ./results/round2_qos_<timestamp>)",
    )
    parser.add_argument(
        "--profiles",
        type=str,
        default=",".join(DEFAULT_PROFILES),
        help=f"Comma-separated QoS profiles (available: {','.join(DEFAULT_PROFILES)})",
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
        default="S2_20T_1024M_256M,S3_20T_2048M_512M",
        help="Comma-separated shape presets or FSDP_MB:CP_MB",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        choices=["bf16", "fp16", "fp32"],
        help="Tensor dtype (default: bf16)",
    )
    # Customizable SL / TC / Buffer values for Q1 / Q2 / Q4
    parser.add_argument("--high-sl", type=int, default=6, help="High-priority qos_service_level (0~7, default: 6)")
    parser.add_argument("--low-sl", type=int, default=0, help="Low-priority qos_service_level (0~7, default: 0)")
    parser.add_argument("--high-tc", type=int, default=192, help="High-priority qos_traffic_class (0~255, mult of 4, default: 192)")
    parser.add_argument("--low-tc", type=int, default=0, help="Low-priority qos_traffic_class (0~255, mult of 4, default: 0)")
    parser.add_argument("--high-buf-mb", type=int, default=200, help="High-priority hccl_buffer_size in MB for Q4 (default: 200)")
    parser.add_argument("--low-buf-mb", type=int, default=64, help="Low-priority hccl_buffer_size in MB for Q4 (default: 64)")

    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations (default: 5)")
    parser.add_argument("--iters", type=int, default=20, help="Timed iterations (default: 20)")
    parser.add_argument("--gate-pad-ms", type=float, default=1.0, help="Dummy matmul gate pad target ms (default: 1.0)")
    parser.add_argument("--enable-profiler", action="store_true", default=True, help="Capture Ascend Profiler traces")
    parser.add_argument("--no-profiler", action="store_false", dest="enable_profiler", help="Disable profiler")
    parser.add_argument(
        "--profiler-ranks",
        type=str,
        default="0,1",
        help="Ranks to profile ('all' or comma-separated ids; default: '0,1' for fast turnaround)",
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
    return {"bf16": (torch.bfloat16, 2), "fp16": (torch.float16, 2), "fp32": (torch.float32, 4)}[name]


def parse_shape_specs(shapes_arg: str) -> List[Tuple[str, int, int, str]]:
    result = []
    for raw in [s.strip() for s in shapes_arg.split(",") if s.strip()]:
        if raw in SHAPE_PRESETS:
            fsdp_mb, cp_mb, desc = SHAPE_PRESETS[raw]
            result.append((raw, fsdp_mb, cp_mb, desc))
        elif ":" in raw:
            p = raw.split(":")
            fsdp_mb, cp_mb = int(p[0]), int(p[1])
            result.append((f"custom_{fsdp_mb}M_{cp_mb}M", fsdp_mb, cp_mb, f"Custom {fsdp_mb}MB vs {cp_mb}MB"))
        else:
            raise ValueError(f"Unknown shape '{raw}'")
    return result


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
    if time_ms <= 0.0:
        return 0.0, 0.0
    algobw = total_bytes / (time_ms * 1e6)
    busbw = algobw * ((group_size - 1.0) / float(group_size))
    return algobw, busbw


# ---------------------------------------------------------------------------
# Runtime QoS / Priority Capability Prober
# ---------------------------------------------------------------------------
def probe_qos_capabilities(device: torch.device) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "has_pg_hccl_options": False,
        "pg_hccl_options_attrs": [],
        "stream_priority_range": None,
        "stream_high_prio_val": -1,
        "stream_low_prio_val": 0,
        "stream_priority_probe": {},
        "has_set_stream_limit": hasattr(torch.npu, "set_stream_limit"),
        "default_stream_limit": None,
    }

    # 1. Inspect ProcessGroupHCCL.Options
    pg_cls = None
    if hasattr(torch_npu, "_C") and hasattr(torch_npu._C, "_distributed_c10d"):
        pg_cls = getattr(torch_npu._C._distributed_c10d, "ProcessGroupHCCL", None)
    if pg_cls is not None and hasattr(pg_cls, "Options"):
        info["has_pg_hccl_options"] = True
        try:
            opts = pg_cls.Options()
            info["pg_hccl_options_attrs"] = [a for a in dir(opts) if not a.startswith("__")]
        except Exception as exc:
            info["pg_hccl_options_err"] = str(exc)

    # 2. Inspect torch.npu.Stream priority support
    try:
        info["stream_init_sig"] = str(inspect.signature(torch.npu.Stream.__init__))
    except Exception:
        pass

    if hasattr(torch.npu.Stream, "priority_range"):
        try:
            s_tmp = torch.npu.Stream(device=device)
            pr = s_tmp.priority_range()
            info["stream_priority_range"] = list(pr) if isinstance(pr, (tuple, list)) else str(pr)
            if isinstance(pr, (tuple, list)) and len(pr) == 2:
                # PyTorch CUDA/NPU convention: priority_range() -> (least_priority, greatest_priority)
                info["stream_low_prio_val"] = int(pr[0])
                info["stream_high_prio_val"] = int(pr[1])
        except Exception as exc:
            info["stream_priority_range_err"] = str(exc)

    # Test creating streams with candidate priority values
    for pval in [-2, -1, 0, 1, 2]:
        try:
            s = torch.npu.Stream(device=device, priority=pval)
            actual = getattr(s, "priority", None)
            info["stream_priority_probe"][str(pval)] = {"ok": True, "reported_priority": actual}
        except Exception as exc:
            info["stream_priority_probe"][str(pval)] = {"ok": False, "error": str(exc)}

    # 3. Inspect stream core limit API
    if hasattr(torch.npu, "get_stream_limit"):
        try:
            lim = torch.npu.get_stream_limit(torch.npu.current_stream())
            info["default_stream_limit"] = str(lim)
        except Exception as exc:
            info["default_stream_limit_err"] = str(exc)

    return info


def make_hccl_options(hccl_cfg: Optional[Dict[str, Any]]) -> Tuple[Optional[Any], Optional[str]]:
    if not hccl_cfg:
        return None, None
    try:
        opts = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        opts.hccl_config = hccl_cfg
        return opts, None
    except Exception as exc:
        return None, f"Failed to set ProcessGroupHCCL.Options.hccl_config={hccl_cfg}: {exc}"


def build_qos_profile_spec(
    profile_name: str, args: argparse.Namespace, probe_info: Dict[str, Any]
) -> Dict[str, Any]:
    hi_prio = int(probe_info.get("stream_high_prio_val", -1))
    lo_prio = int(probe_info.get("stream_low_prio_val", 0))
    # Fallback if priority_range returned identical values
    if hi_prio == lo_prio:
        if probe_info.get("stream_priority_probe", {}).get("-1", {}).get("ok"):
            hi_prio, lo_prio = -1, 0
        elif probe_info.get("stream_priority_probe", {}).get("1", {}).get("ok"):
            hi_prio, lo_prio = 0, 1

    if profile_name == "Q0_no_qos":
        return {
            "desc": "No QoS baseline (same zero-skew benchmark harness)",
            "cp_hccl_cfg": {"group_name": "q0_cp"},
            "fsdp_hccl_cfg": {"group_name": "q0_fsdp"},
            "cp_stream_prio": 0,
            "fsdp_stream_prio": 0,
        }
    if profile_name == "Q1_hccl_sl_tc":
        return {
            "desc": f"HCCL QoS Forward: CP(SL={args.high_sl},TC={args.high_tc}) vs FSDP(SL={args.low_sl},TC={args.low_tc})",
            "cp_hccl_cfg": {
                "group_name": "q1_cp_hi",
                "qos_service_level": args.high_sl,
                "qos_traffic_class": args.high_tc,
            },
            "fsdp_hccl_cfg": {
                "group_name": "q1_fsdp_lo",
                "qos_service_level": args.low_sl,
                "qos_traffic_class": args.low_tc,
            },
            "cp_stream_prio": 0,
            "fsdp_stream_prio": 0,
        }
    if profile_name == "Q2_hccl_sl_tc_rev":
        return {
            "desc": f"HCCL QoS Reverse Control: CP(SL={args.low_sl},TC={args.low_tc}) vs FSDP(SL={args.high_sl},TC={args.high_tc})",
            "cp_hccl_cfg": {
                "group_name": "q2_cp_lo",
                "qos_service_level": args.low_sl,
                "qos_traffic_class": args.low_tc,
            },
            "fsdp_hccl_cfg": {
                "group_name": "q2_fsdp_hi",
                "qos_service_level": args.high_sl,
                "qos_traffic_class": args.high_tc,
            },
            "cp_stream_prio": 0,
            "fsdp_stream_prio": 0,
        }
    if profile_name == "Q3_stream_prio":
        return {
            "desc": f"NPU Stream Priority Only: CP(prio={hi_prio}) vs FSDP(prio={lo_prio})",
            "cp_hccl_cfg": {"group_name": "q3_cp_sp"},
            "fsdp_hccl_cfg": {"group_name": "q3_fsdp_sp"},
            "cp_stream_prio": hi_prio,
            "fsdp_stream_prio": lo_prio,
        }
    if profile_name == "Q4_combined_qos_buf":
        return {
            "desc": (
                f"Combined: CP(SL={args.high_sl},TC={args.high_tc},buf={args.high_buf_mb}M,prio={hi_prio}) vs "
                f"FSDP(SL={args.low_sl},TC={args.low_tc},buf={args.low_buf_mb}M,prio={lo_prio})"
            ),
            "cp_hccl_cfg": {
                "group_name": "q4_cp_all",
                "qos_service_level": args.high_sl,
                "qos_traffic_class": args.high_tc,
                "hccl_buffer_size": args.high_buf_mb,
            },
            "fsdp_hccl_cfg": {
                "group_name": "q4_fsdp_all",
                "qos_service_level": args.low_sl,
                "qos_traffic_class": args.low_tc,
                "hccl_buffer_size": args.low_buf_mb,
            },
            "cp_stream_prio": hi_prio,
            "fsdp_stream_prio": lo_prio,
        }
    raise ValueError(f"Unknown QoS profile '{profile_name}'. Available: {DEFAULT_PROFILES}")


def create_profile_groups_and_streams(
    profile_name: str,
    spec: Dict[str, Any],
    world_size: int,
    device: torch.device,
) -> Tuple[bool, str, Optional[dist.ProcessGroup], Optional[dist.ProcessGroup], Optional[torch.npu.Stream], Optional[torch.npu.Stream]]:
    """
    Safely create (fsdp_pg, cp_pg, fsdp_stream, cp_stream) with synchronized error handling
    across all 8 ranks so an unsupported QoS option never hangs distributed execution.
    """
    all_ranks = list(range(world_size))
    local_err = ""
    fsdp_pg = None
    cp_pg = None
    fsdp_stream = None
    cp_stream = None

    cp_opts, err1 = make_hccl_options(spec.get("cp_hccl_cfg"))
    fsdp_opts, err2 = make_hccl_options(spec.get("fsdp_hccl_cfg"))
    if err1 or err2:
        local_err = "; ".join([e for e in [err1, err2] if e])

    # Synchronize option-build status before calling collective dist.new_group
    err_list: List[Any] = [None for _ in range(world_size)]
    dist.all_gather_object(err_list, local_err)
    any_err = "; ".join(sorted(set(e for e in err_list if e)))
    if any_err:
        return False, any_err, None, None, None, None

    try:
        fsdp_pg = dist.new_group(ranks=all_ranks, backend="hccl", pg_options=fsdp_opts)
        cp_pg = dist.new_group(ranks=all_ranks, backend="hccl", pg_options=cp_opts)
        fsdp_stream = torch.npu.Stream(device=device, priority=spec["fsdp_stream_prio"])
        cp_stream = torch.npu.Stream(device=device, priority=spec["cp_stream_prio"])
        # Trigger communicator init & validate immediately with a tiny all_reduce
        t1 = torch.ones(world_size * 64, dtype=torch.bfloat16, device=device)
        t2 = torch.ones(world_size * 64, dtype=torch.bfloat16, device=device)
        dist.all_reduce(t1, group=fsdp_pg)
        dist.all_reduce(t2, group=cp_pg)
        torch.npu.synchronize()
        del t1, t2
    except Exception as exc:
        local_err = f"new_group/init failed for {profile_name}: {exc}"

    err_list2: List[Any] = [None for _ in range(world_size)]
    dist.all_gather_object(err_list2, local_err)
    any_err2 = "; ".join(sorted(set(e for e in err_list2 if e)))
    if any_err2:
        return False, any_err2, fsdp_pg, cp_pg, fsdp_stream, cp_stream

    return True, "", fsdp_pg, cp_pg, fsdp_stream, cp_stream


# ---------------------------------------------------------------------------
# Collective Wrapper & Gate Calibrator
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


class GateCalibrator:
    def __init__(self, device: torch.device, target_ms: float = 1.0):
        self.a = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
        self.b = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
        for _ in range(5):
            _ = torch.matmul(self.a, self.b)
        torch.npu.synchronize()
        e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        e0.record()
        for _ in range(10):
            _ = torch.matmul(self.a, self.b)
        e1.record()
        torch.npu.synchronize()
        single_ms = max(e0.elapsed_time(e1) / 10.0, 0.01)
        loc = max(1, min(64, int(round(target_ms / single_ms))))
        t = torch.tensor([loc], dtype=torch.int64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        self.repeats = int(t.item())
        self.calibrated_ms = self.repeats * single_ms

    def run_pad(self) -> None:
        for _ in range(self.repeats):
            _ = torch.matmul(self.a, self.b)


# ---------------------------------------------------------------------------
# Benchmark Runners (Zero-Skew M0 + M1 Aligned + M2 Steady-State Background)
# ---------------------------------------------------------------------------
def run_zero_skew_serial_mode(
    op: CollectiveOp,
    stream: torch.npu.Stream,
    gate: GateCalibrator,
    iters: int,
    warmup: int,
    use_record_fn: Optional[str] = None,
) -> List[Dict[str, float]]:
    """
    Zero-skew steady-state solo baseline:
    Enqueues (warmup + iters) back-to-back ops on the device behind a hardware gate_event.
    Op #0 absorbs all inter-rank host-launch skew; subsequent ops measure pure hardware
    collective time matching Ascend Profiler ground-truth kernel duration!
    """
    default_stream = torch.npu.current_stream()
    dist.barrier()
    torch.npu.synchronize()

    gate_ev = torch.npu.Event(enable_timing=True)
    total_runs = max(1, warmup) + iters
    starts = [torch.npu.Event(enable_timing=True) for _ in range(total_runs)]
    ends = [torch.npu.Event(enable_timing=True) for _ in range(total_runs)]

    ctx = torch.autograd.profiler.record_function(use_record_fn) if use_record_fn else nullcontext()
    with ctx:
        gate.run_pad()
        gate_ev.record(default_stream)
        with torch.npu.stream(stream):
            stream.wait_event(gate_ev)
            for k in range(total_runs):
                starts[k].record(stream)
                w = op.launch(async_op=True)
                w.wait()
                ends[k].record(stream)
        default_stream.wait_stream(stream)
        torch.npu.synchronize()

    records: List[Dict[str, float]] = []
    for k in range(max(1, warmup), total_runs):
        records.append({"op_ms": float(starts[k].elapsed_time(ends[k]))})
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
    default_stream = torch.npu.current_stream()
    records: List[Dict[str, float]] = []

    for i in range(warmup + iters):
        dist.barrier()
        torch.npu.synchronize()

        gate_ev = torch.npu.Event(enable_timing=True)
        fsdp_start, fsdp_end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        cp_start, cp_end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)

        ctx = torch.autograd.profiler.record_function(use_record_fn) if (use_record_fn and i >= warmup) else nullcontext()
        with ctx:
            gate.run_pad()
            gate_ev.record(default_stream)

            with torch.npu.stream(fsdp_stream):
                fsdp_stream.wait_event(gate_ev)
                fsdp_start.record(fsdp_stream)
                wf = fsdp_op.launch(async_op=True)
                wf.wait()
                fsdp_end.record(fsdp_stream)

            with torch.npu.stream(cp_stream):
                cp_stream.wait_event(gate_ev)
                cp_start.record(cp_stream)
                wc = cp_op.launch(async_op=True)
                wc.wait()
                cp_end.record(cp_stream)

            default_stream.wait_stream(fsdp_stream)
            default_stream.wait_stream(cp_stream)
            torch.npu.synchronize()

        if i >= warmup:
            fsdp_ms = float(fsdp_start.elapsed_time(fsdp_end))
            cp_ms = float(cp_start.elapsed_time(cp_end))
            ft0, ct0 = float(gate_ev.elapsed_time(fsdp_start)), float(gate_ev.elapsed_time(cp_start))
            ft1, ct1 = float(gate_ev.elapsed_time(fsdp_end)), float(gate_ev.elapsed_time(cp_end))
            ov = max(0.0, min(ft1, ct1) - max(ft0, ct0))
            records.append(
                {
                    "fsdp_ms": fsdp_ms,
                    "cp_ms": cp_ms,
                    "makespan_ms": max(ft1, ct1) - min(ft0, ct0),
                    "overlap_ms": ov,
                    "cp_overlap_ratio": ov / cp_ms if cp_ms > 0 else 0.0,
                    "fsdp_overlap_ratio": ov / fsdp_ms if fsdp_ms > 0 else 0.0,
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
    assert bg_repeats >= 3
    default_stream = torch.npu.current_stream()
    records: List[Dict[str, float]] = []

    for i in range(warmup + iters):
        dist.barrier()
        torch.npu.synchronize()

        gate_ev = torch.npu.Event(enable_timing=True)
        bg_mid_ev = torch.npu.Event(enable_timing=True)
        bg_all_end = torch.npu.Event(enable_timing=True)
        probe_start, probe_end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)

        ctx = torch.autograd.profiler.record_function(use_record_fn) if (use_record_fn and i >= warmup) else nullcontext()
        with ctx:
            gate.run_pad()
            gate_ev.record(default_stream)

            with torch.npu.stream(bg_stream):
                bg_stream.wait_event(gate_ev)
                for k in range(bg_repeats):
                    if k == 1:
                        bg_mid_ev.record(bg_stream)
                    w = bg_op.launch(async_op=True)
                    w.wait()
                bg_all_end.record(bg_stream)

            with torch.npu.stream(probe_stream):
                probe_stream.wait_event(bg_mid_ev)
                probe_start.record(probe_stream)
                wp = probe_op.launch(async_op=True)
                wp.wait()
                probe_end.record(probe_stream)

            default_stream.wait_stream(bg_stream)
            default_stream.wait_stream(probe_stream)
            torch.npu.synchronize()

        if i >= warmup:
            probe_ms = float(probe_start.elapsed_time(probe_end))
            bg_tail_ms = float(bg_mid_ev.elapsed_time(bg_all_end))
            pt0 = float(bg_mid_ev.elapsed_time(probe_start))
            pt1 = float(bg_mid_ev.elapsed_time(probe_end))
            ov = max(0.0, min(bg_tail_ms, pt1) - max(0.0, pt0))
            records.append(
                {
                    "probe_ms": probe_ms,
                    "bg_tail_total_ms": bg_tail_ms,
                    "overlap_ms": ov,
                    "probe_overlap_ratio": ov / probe_ms if probe_ms > 0 else 0.0,
                }
            )
    return records


# ---------------------------------------------------------------------------
# Ascend Profiler Pass & Verification Parser
# ---------------------------------------------------------------------------
def build_npu_profiler(prof_dir: str, level_name: str, rank: int):
    prof_mod = torch_npu.profiler
    level_val = getattr(prof_mod.ProfilerLevel, level_name, getattr(prof_mod.ProfilerLevel, "Level1", None))

    exp_kwargs: Dict[str, Any] = {"l2_cache": False, "data_simplification": False}
    if hasattr(prof_mod, "ExportType") and hasattr(prof_mod.ExportType, "Text"):
        exp_kwargs["export_type"] = prof_mod.ExportType.Text
    if level_val is not None:
        exp_kwargs["profiler_level"] = level_val

    exp_cfg = None
    if hasattr(prof_mod, "_ExperimentalConfig"):
        try:
            exp_cfg = prof_mod._ExperimentalConfig(**exp_kwargs)
        except TypeError:
            exp_cfg = prof_mod._ExperimentalConfig(profiler_level=level_val)

    try:
        trace_handler = prof_mod.tensorboard_trace_handler(prof_dir, worker_name=f"rank{rank}")
    except TypeError:
        trace_handler = prof_mod.tensorboard_trace_handler(prof_dir)

    prof_kwargs: Dict[str, Any] = {
        "activities": [prof_mod.ProfilerActivity.CPU, prof_mod.ProfilerActivity.NPU],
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
            "step1": "M0_zero_skew_serial_cp (1 warmup + 2 active)",
            "step2": "M0_zero_skew_serial_fsdp (1 warmup + 2 active)",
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
        run_concurrent_aligned_mode(fsdp_op, cp_op, fsdp_stream, cp_stream, gate, iters=1, warmup=0, use_record_fn="WARMUP")
        if do_prof:
            prof.step()

        run_zero_skew_serial_mode(cp_op, cp_stream, gate, iters=2, warmup=1, use_record_fn=f"{case_name}__M0_serial_cp")
        if do_prof:
            prof.step()

        run_zero_skew_serial_mode(fsdp_op, fsdp_stream, gate, iters=2, warmup=1, use_record_fn=f"{case_name}__M0_serial_fsdp")
        if do_prof:
            prof.step()

        run_concurrent_aligned_mode(fsdp_op, cp_op, fsdp_stream, cp_stream, gate, iters=1, warmup=0, use_record_fn=f"{case_name}__M1_aligned")
        if do_prof:
            prof.step()

        run_steady_bg_probe_mode(
            fsdp_op, cp_op, fsdp_stream, cp_stream, gate, bg_repeats=bg_repeats_fsdp, iters=1, warmup=0,
            use_record_fn=f"{case_name}__M2_bg_fsdp_probe_cp",
        )
        if do_prof:
            prof.step()

        run_steady_bg_probe_mode(
            cp_op, fsdp_op, cp_stream, fsdp_stream, gate, bg_repeats=bg_repeats_cp, iters=1, warmup=0,
            use_record_fn=f"{case_name}__M2_bg_cp_probe_fsdp",
        )
        if do_prof:
            prof.step()

    dist.barrier()
    return case_prof_dir


def parse_profiler_verification(prof_root: str, out_csv_path: str) -> int:
    rows = []
    if not os.path.isdir(prof_root):
        return 0
    for case_dir in sorted(os.listdir(prof_root)):
        full_case = os.path.join(prof_root, case_dir)
        if not os.path.isdir(full_case):
            continue
        kcsvs = sorted(glob.glob(os.path.join(full_case, "**", "ASCEND_PROFILER_OUTPUT", "kernel_details.csv"), recursive=True))
        for kcsv in kcsvs:
            rel_path = os.path.relpath(kcsv, full_case)
            try:
                with open(kcsv, "r", encoding="utf-8-sig", errors="ignore") as f:
                    reader = csv.DictReader(f)
                    by_step: Dict[str, List[Tuple[str, float, float]]] = {}
                    for r in reader:
                        kname = (r.get("Name") or r.get("Op Name") or "").strip()
                        if any(t in kname.lower() for t in ["hcom_allgather", "hcom_alltoall", "hcom_reducescatter"]):
                            dur_us = float((r.get("Duration(us)") or r.get("Task Duration(us)") or "0").strip())
                            start_us = float((r.get("Start Time(us)") or r.get("Task Start Time(us)") or "0").strip())
                            step_id = (r.get("Step Id") or r.get("Step ID") or "").strip()
                            by_step.setdefault(step_id, []).append((kname, start_us, start_us + dur_us))
                    for step_id, intervals in sorted(by_step.items()):
                        intervals.sort(key=lambda x: x[1])
                        ov_pairs, max_ov = 0, 0.0
                        for a in range(len(intervals)):
                            for b in range(a + 1, len(intervals)):
                                ov = min(intervals[a][2], intervals[b][2]) - max(intervals[a][1], intervals[b][1])
                                if ov > 1.0:
                                    ov_pairs += 1
                                    max_ov = max(max_ov, ov)
                        rows.append(
                            {
                                "case_name": case_dir,
                                "trace_file": rel_path,
                                "step_id": step_id,
                                "hcom_kernel_count": len(intervals),
                                "total_hcom_dur_ms": round(sum(x[2] - x[1] for x in intervals) / 1000.0, 4),
                                "overlap_pairs_gt_1us": ov_pairs,
                                "max_overlap_ms": round(max_ov / 1000.0, 4),
                            }
                        )
            except Exception as exc:
                rows.append({"case_name": case_dir, "trace_file": rel_path, "step_id": f"ERR:{exc}"})

    if rows:
        fieldnames = ["case_name", "trace_file", "step_id", "hcom_kernel_count", "total_hcom_dur_ms", "overlap_pairs_gt_1us", "max_overlap_ms"]
        with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    return len(rows)


# ---------------------------------------------------------------------------
# Cross-Rank Aggregation & Reporting
# ---------------------------------------------------------------------------
def gather_iter_records(local_records: List[Dict[str, float]], world_size: int) -> List[List[Dict[str, float]]]:
    gathered: List[Any] = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, local_records)
    return gathered


def aggregate_across_ranks(all_rank_records: List[List[Dict[str, float]]], key: str) -> Dict[str, float]:
    n_iters = len(all_rank_records[0])
    iter_max = [max(all_rank_records[r][i][key] for r in range(len(all_rank_records))) for i in range(n_iters)]
    iter_avg = [statistics.mean(all_rank_records[r][i][key] for r in range(len(all_rank_records))) for i in range(n_iters)]
    smax = summarize_samples(iter_max)
    savg = summarize_samples(iter_avg)
    return {
        "rank_max_median": smax["median"],
        "rank_max_mean": smax["mean"],
        "rank_max_p95": smax["p95"],
        "rank_max_p99": smax["p99"],
        "rank_avg_mean": savg["mean"],
    }


def write_summary_markdown(rows: List[Dict[str, Any]], md_path: str, env_info: Dict[str, Any], probe_info: Dict[str, Any]) -> None:
    lines = [
        "# Ascend 950 (8-NPU FullMesh) 分通信流 QoS 有效性验证报告（Round 2）",
        "",
        f"- **运行时间**: `{env_info['timestamp']}`",
        f"- **设备 / 框架**: `{env_info['device_name']}` × {env_info['world_size']} | PyTorch `{env_info['torch_version']}` / torch_npu `{env_info['torch_npu_version']}`",
        f"- **接口探测**: `ProcessGroupHCCL.Options={probe_info.get('has_pg_hccl_options')}`, `stream_priority_range={probe_info.get('stream_priority_range')}`, `set_stream_limit={probe_info.get('has_set_stream_limit')}`",
        f"- **零偏斜基线**: 本脚本 M0 采用设备侧背靠背零偏斜单跑，直接对齐 Profiler 硬件基线。",
        "",
        "## 各 QoS 配置横向对比（T1 8×8 全重叠，8 卡最慢 Rank 中位数，BusBW 单位 GB/s）",
        "",
        "| Op Pair | Shape | QoS Profile | Status | M0 CP (ms / BW) | M2稳态 CP (ms / BW) | **CP 膨胀** | M0 FSDP (ms / BW) | M2稳态 FSDP (ms / BW) | **FSDP 膨胀** | 稳态总BW / **η** |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        if r["status"] != "OK":
            lines.append(f"| `{r['op_pair']}` | `{r['shape_name']}` | `{r['qos_profile']}` | FAILED | - | - | - | - | - | - | `{r['error']}` |")
            continue
        lines.append(
            f"| `{r['op_pair']}` | `{r['shape_name']}` | `{r['qos_profile']}` | OK "
            f"| {r['m0_cp_med_ms']:.3f} ({r['m0_cp_busbw_gbps']:.1f}) "
            f"| {r['m2_cp_med_ms']:.3f} ({r['m2_cp_busbw_gbps']:.1f}) "
            f"| **{r['m2_cp_slowdown']:.2f}x** "
            f"| {r['m0_fsdp_med_ms']:.3f} ({r['m0_fsdp_busbw_gbps']:.1f}) "
            f"| {r['m2_fsdp_med_ms']:.3f} ({r['m2_fsdp_busbw_gbps']:.1f}) "
            f"| **{r['m2_fsdp_slowdown']:.2f}x** "
            f"| {r['m2_agg_busbw_gbps']:.1f} / **{r['m2_agg_busbw_eff']:.3f}** |"
        )
    lines.extend(
        [
            "",
            "## 判定准则（如何判断 QoS 是否在 8 卡 FullMesh 生效）",
            "- **正向生效判据**：`Q1_hccl_sl_tc` 的 CP 膨胀比显著低于 `Q0_no_qos`（如从 `2.0x` 降到 `≤1.2x`），同时 FSDP 膨胀比相应升高。",
            "- **镜像对照铁证**：`Q2_hccl_sl_tc_rev`（故意把 CP 设为低优、FSDP 设为高优）中 CP 膨胀比显著高于 `Q1` 且 FSDP 变快；若 `Q0 / Q1 / Q2` 三者数据无差异，则证明在无交换机配置的 8 卡直连 FullMesh 下，HCCL SL/TC 未触发硬件差异化仲裁。",
        ]
    )
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", str(local_rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if world_size != 8:
        raise RuntimeError(f"Expected world_size=8 for 8-NPU 950 FullMesh, got {world_size}")

    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    dist.init_process_group(backend="hccl", init_method="env://", world_size=world_size, rank=rank)
    dist.barrier()

    # Output directory
    if rank == 0:
        out_dir = os.path.abspath(args.output_dir) if args.output_dir else os.path.abspath(
            os.path.join(os.getcwd(), "results", f"round2_qos_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        )
        os.makedirs(os.path.join(out_dir, "raw_metrics"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "profiler"), exist_ok=True)
    else:
        out_dir = ""
    bcast = [out_dir]
    dist.broadcast_object_list(bcast, src=0)
    out_dir = bcast[0]
    raw_dir = os.path.join(out_dir, "raw_metrics")
    prof_root = os.path.join(out_dir, "profiler")

    # Probe QoS capabilities
    probe_info = probe_qos_capabilities(device)
    device_name = "unknown"
    try:
        device_name = torch.npu.get_device_name(rank)
    except Exception:
        pass
    env_info = {
        "timestamp": datetime.now().isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "torch_npu_version": getattr(torch_npu, "__version__", "unknown"),
        "device_name": device_name,
        "world_size": world_size,
        "args": vars(args),
        "env_vars": {k: v for k, v in sorted(os.environ.items()) if any(p in k.upper() for p in ["HCCL", "ASCEND", "TASK_QUEUE", "NPU"])},
    }
    if rank == 0:
        with open(os.path.join(out_dir, "env_info.json"), "w", encoding="utf-8") as f:
            json.dump(env_info, f, indent=2, ensure_ascii=False)
        with open(os.path.join(out_dir, "qos_probe.json"), "w", encoding="utf-8") as f:
            json.dump(probe_info, f, indent=2, ensure_ascii=False)

    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    op_pairs = [o.strip() for o in args.op_pairs.split(",") if o.strip()]
    shapes = parse_shape_specs(args.shapes)
    dtype, dtype_bytes = get_dtype(args.dtype)
    profiler_ranks = list(range(world_size)) if args.profiler_ranks.strip().lower() == "all" else [int(x.strip()) for x in args.profiler_ranks.split(",") if x.strip()]

    log_rank0(rank, f"Output directory : {out_dir}")
    log_rank0(rank, f"Device           : {device_name} x {world_size}")
    log_rank0(rank, f"QoS Probe        : PG.Options={probe_info['has_pg_hccl_options']}, stream_prio_range={probe_info['stream_priority_range']}, set_stream_limit={probe_info['has_set_stream_limit']}")
    log_rank0(rank, f"Profiles         : {profiles}")
    log_rank0(rank, f"Op pairs / Shapes: {op_pairs} / {[s[0] for s in shapes]}")

    gate = GateCalibrator(device=device, target_ms=args.gate_pad_ms)
    log_rank0(rank, f"Gate calibrator  : {gate.repeats}x MatMul(2048) ~= {gate.calibrated_ms:.2f} ms")

    summary_rows: List[Dict[str, Any]] = []
    total_cases = len(profiles) * len(op_pairs) * len(shapes)
    case_idx = 0

    for prof_name in profiles:
        spec = build_qos_profile_spec(prof_name, args, probe_info)
        log_rank0(rank, f"=== Setting up QoS Profile [{prof_name}]: {spec['desc']} ===")
        ok, err_msg, fsdp_pg, cp_pg, fsdp_stream, cp_stream = create_profile_groups_and_streams(prof_name, spec, world_size, device)

        if not ok:
            log_rank0(rank, f"  [SKIPPED] {prof_name} init failed: {err_msg}")
            if rank == 0:
                for op_pair_name in op_pairs:
                    for shape_name, fsdp_mb, cp_mb, _ in shapes:
                        summary_rows.append(
                            {
                                "case_name": f"{prof_name}__{op_pair_name}__{shape_name}",
                                "qos_profile": prof_name,
                                "qos_desc": spec["desc"],
                                "op_pair": op_pair_name,
                                "shape_name": shape_name,
                                "status": "FAILED",
                                "error": err_msg,
                            }
                        )
            continue

        assert fsdp_pg is not None and cp_pg is not None and fsdp_stream is not None and cp_stream is not None

        for op_pair_name in op_pairs:
            fsdp_op_type, cp_op_type, op_desc = OP_PAIR_PRESETS[op_pair_name]
            for shape_name, fsdp_mb, cp_mb, shape_desc in shapes:
                case_idx += 1
                case_name = f"{prof_name}__{op_pair_name}__{shape_name}"
                log_rank0(rank, f"--- [{case_idx}/{total_cases}] Running {case_name} ---")

                fsdp_op = CollectiveOp("fsdp", fsdp_op_type, fsdp_pg, world_size, fsdp_mb * 1024 * 1024, dtype, dtype_bytes, device)
                cp_op = CollectiveOp("cp", cp_op_type, cp_pg, world_size, cp_mb * 1024 * 1024, dtype, dtype_bytes, device)

                # M0: Zero-skew steady-state solo
                m0_cp_all = gather_iter_records(
                    run_zero_skew_serial_mode(cp_op, cp_stream, gate, iters=args.iters, warmup=args.warmup), world_size
                )
                m0_fsdp_all = gather_iter_records(
                    run_zero_skew_serial_mode(fsdp_op, fsdp_stream, gate, iters=args.iters, warmup=args.warmup), world_size
                )
                m0_cp_st = aggregate_across_ranks(m0_cp_all, "op_ms")
                m0_fsdp_st = aggregate_across_ranks(m0_fsdp_all, "op_ms")

                # Auto-size M2 background repeats
                if rank == 0:
                    t_cp0 = max(m0_cp_st["rank_max_median"], 0.05)
                    t_fsdp0 = max(m0_fsdp_st["rank_max_median"], 0.05)
                    bg_rep_fsdp = max(3, min(16, int(math.ceil(3.5 * t_cp0 / t_fsdp0)) + 1))
                    bg_rep_cp = max(4, min(20, int(math.ceil(3.5 * t_fsdp0 / t_cp0)) + 1))
                else:
                    bg_rep_fsdp, bg_rep_cp = 3, 4
                rb = [bg_rep_fsdp, bg_rep_cp]
                dist.broadcast_object_list(rb, src=0)
                bg_rep_fsdp, bg_rep_cp = rb

                # M1: Concurrent Aligned
                m1_all = gather_iter_records(
                    run_concurrent_aligned_mode(fsdp_op, cp_op, fsdp_stream, cp_stream, gate, iters=args.iters, warmup=args.warmup),
                    world_size,
                )

                # M2a: Steady FSDP bg -> Probe CP
                m2_cp_all = gather_iter_records(
                    run_steady_bg_probe_mode(fsdp_op, cp_op, fsdp_stream, cp_stream, gate, bg_rep_fsdp, iters=args.iters, warmup=args.warmup),
                    world_size,
                )

                # M2b: Steady CP bg -> Probe FSDP
                m2_fsdp_all = gather_iter_records(
                    run_steady_bg_probe_mode(cp_op, fsdp_op, cp_stream, fsdp_stream, gate, bg_rep_cp, iters=args.iters, warmup=args.warmup),
                    world_size,
                )

                # Profiler validation pass
                prof_dir_case = ""
                if args.enable_profiler:
                    prof_dir_case = run_profiler_validation_pass(
                        case_name, prof_root, profiler_ranks, args.profiler_level, rank,
                        fsdp_op, cp_op, fsdp_stream, cp_stream, gate, bg_rep_fsdp, bg_rep_cp,
                    )

                if rank == 0:
                    m1_cp_st = aggregate_across_ranks(m1_all, "cp_ms")
                    m1_fsdp_st = aggregate_across_ranks(m1_all, "fsdp_ms")
                    m1_ov_st = aggregate_across_ranks(m1_all, "cp_overlap_ratio")
                    m2_cp_st = aggregate_across_ranks(m2_cp_all, "probe_ms")
                    m2_cp_ov = aggregate_across_ranks(m2_cp_all, "probe_overlap_ratio")
                    m2_fsdp_st = aggregate_across_ranks(m2_fsdp_all, "probe_ms")
                    m2_fsdp_ov = aggregate_across_ranks(m2_fsdp_all, "probe_overlap_ratio")

                    m0_cp_med, m0_fsdp_med = m0_cp_st["rank_max_median"], m0_fsdp_st["rank_max_median"]
                    m1_cp_med, m1_fsdp_med = m1_cp_st["rank_max_median"], m1_fsdp_st["rank_max_median"]
                    m2_cp_med, m2_fsdp_med = m2_cp_st["rank_max_median"], m2_fsdp_st["rank_max_median"]

                    _, m0_cp_bw = compute_bw_gbps(cp_op.total_bytes, world_size, m0_cp_med)
                    _, m0_fsdp_bw = compute_bw_gbps(fsdp_op.total_bytes, world_size, m0_fsdp_med)
                    _, m1_cp_bw = compute_bw_gbps(cp_op.total_bytes, world_size, m1_cp_med)
                    _, m1_fsdp_bw = compute_bw_gbps(fsdp_op.total_bytes, world_size, m1_fsdp_med)
                    _, m2_cp_bw = compute_bw_gbps(cp_op.total_bytes, world_size, m2_cp_med)
                    _, m2_fsdp_bw = compute_bw_gbps(fsdp_op.total_bytes, world_size, m2_fsdp_med)

                    peak_bw = max(m0_cp_bw, m0_fsdp_bw, 1e-6)
                    eta = (m2_cp_bw + m2_fsdp_bw) / peak_bw

                    row = {
                        "case_name": case_name,
                        "qos_profile": prof_name,
                        "qos_desc": spec["desc"],
                        "op_pair": op_pair_name,
                        "shape_name": shape_name,
                        "status": "OK",
                        "error": "",
                        "fsdp_mb": fsdp_mb,
                        "cp_mb": cp_mb,
                        "cp_hccl_cfg": json.dumps(spec["cp_hccl_cfg"]),
                        "fsdp_hccl_cfg": json.dumps(spec["fsdp_hccl_cfg"]),
                        "cp_stream_prio": spec["cp_stream_prio"],
                        "fsdp_stream_prio": spec["fsdp_stream_prio"],
                        "m0_cp_med_ms": round(m0_cp_med, 4),
                        "m0_cp_busbw_gbps": round(m0_cp_bw, 2),
                        "m0_fsdp_med_ms": round(m0_fsdp_med, 4),
                        "m0_fsdp_busbw_gbps": round(m0_fsdp_bw, 2),
                        "m1_cp_med_ms": round(m1_cp_med, 4),
                        "m1_cp_slowdown": round(m1_cp_med / m0_cp_med, 3),
                        "m1_cp_busbw_gbps": round(m1_cp_bw, 2),
                        "m1_fsdp_med_ms": round(m1_fsdp_med, 4),
                        "m1_fsdp_slowdown": round(m1_fsdp_med / m0_fsdp_med, 3),
                        "m1_fsdp_busbw_gbps": round(m1_fsdp_bw, 2),
                        "m1_cp_overlap_ratio": round(m1_ov_st["rank_avg_mean"], 4),
                        "m2_cp_med_ms": round(m2_cp_med, 4),
                        "m2_cp_p95_ms": round(m2_cp_st["rank_max_p95"], 4),
                        "m2_cp_slowdown": round(m2_cp_med / m0_cp_med, 3),
                        "m2_cp_busbw_gbps": round(m2_cp_bw, 2),
                        "m2_cp_overlap_ratio": round(m2_cp_ov["rank_avg_mean"], 4),
                        "m2_fsdp_med_ms": round(m2_fsdp_med, 4),
                        "m2_fsdp_p95_ms": round(m2_fsdp_st["rank_max_p95"], 4),
                        "m2_fsdp_slowdown": round(m2_fsdp_med / m0_fsdp_med, 3),
                        "m2_fsdp_busbw_gbps": round(m2_fsdp_bw, 2),
                        "m2_fsdp_overlap_ratio": round(m2_fsdp_ov["rank_avg_mean"], 4),
                        "m2_agg_busbw_gbps": round(m2_cp_bw + m2_fsdp_bw, 2),
                        "m2_agg_busbw_eff": round(eta, 4),
                        "profiler_dir": os.path.relpath(prof_dir_case, out_dir) if prof_dir_case else "",
                    }
                    summary_rows.append(row)

                    with open(os.path.join(raw_dir, f"{case_name}.json"), "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "summary": row,
                                "spec": spec,
                                "per_rank_iters": {
                                    "m0_cp": m0_cp_all,
                                    "m0_fsdp": m0_fsdp_all,
                                    "m1_aligned": m1_all,
                                    "m2_probe_cp": m2_cp_all,
                                    "m2_probe_fsdp": m2_fsdp_all,
                                },
                            },
                            f,
                            indent=2,
                            ensure_ascii=False,
                        )

                    log_rank0(
                        rank,
                        f"    [Result] M0(CP={m0_cp_med:.2f}ms/{m0_cp_bw:.1f}, FSDP={m0_fsdp_med:.2f}ms/{m0_fsdp_bw:.1f}) | "
                        f"M2_steady(CP={m2_cp_med:.2f}ms/{row['m2_cp_slowdown']:.2f}x, FSDP={m2_fsdp_med:.2f}ms/{row['m2_fsdp_slowdown']:.2f}x, eta={eta:.3f})",
                    )

                fsdp_op.release()
                cp_op.release()
                torch.npu.empty_cache()
                dist.barrier()

        # Destroy profile-specific communicators cleanly before next profile
        torch.npu.synchronize()
        dist.barrier()
        try:
            dist.destroy_process_group(fsdp_pg)
            dist.destroy_process_group(cp_pg)
        except Exception:
            pass
        torch.npu.empty_cache()

    if rank == 0 and summary_rows:
        # Union all keys in case some rows failed
        all_keys: List[str] = []
        for r in summary_rows:
            for k in r.keys():
                if k not in all_keys:
                    all_keys.append(k)
        csv_path = os.path.join(out_dir, "summary.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=all_keys)
            w.writeheader()
            w.writerows(summary_rows)

        md_path = os.path.join(out_dir, "summary.md")
        write_summary_markdown(summary_rows, md_path, env_info, probe_info)

        if args.enable_profiler:
            vcsv = os.path.join(out_dir, "profiler_verify.csv")
            nv = parse_profiler_verification(prof_root, vcsv)
            log_rank0(rank, f"Profiler verification rows: {nv} -> {vcsv}")

        log_rank0(rank, "============================================================")
        log_rank0(rank, "ALL ROUND-2 QoS EXPERIMENTS COMPLETED!")
        log_rank0(rank, f"  QoS Probe        : {os.path.join(out_dir, 'qos_probe.json')}")
        log_rank0(rank, f"  Summary CSV      : {csv_path}")
        log_rank0(rank, f"  Summary Markdown : {md_path}")
        log_rank0(rank, "============================================================")

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
