#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyze Ascend Profiler outputs under results/<run>/profiler/ to verify:
1. Actual HCCL / MegaMoE kernel names & engines (MIX_AIC / CCU / SDMA / AIV / AICPU);
2. Per-step hardware durations and kernel overlap across FSDP and MegaMoE streams;
3. Impact of fine-grained chunking and buffer sizes at hardware execution granularity.
"""

import csv
import glob
import json
import os
import statistics
import sys
from typing import Any, Dict, List, Tuple


def classify_engine(kernel_name: str, task_type: str = "") -> str:
    kl = (kernel_name or "").lower()
    tl = (task_type or "").lower()
    if "megamoe" in kl or "mix_aic" in tl:
        return "MIX_AIC"
    if "aiv" in kl or "ai_vector" in tl or "vector_core" in tl or "mix_aiv" in tl:
        return "AIV"
    if "aicpu" in kl or "ai_cpu" in tl:
        return "AICPU"
    if "ccu" in kl:
        return "CCU"
    if "sdma" in kl or "rdma" in kl or "hcom_" in kl:
        return task_type or "HCOM_DEFAULT"
    return task_type or "OTHER"


def parse_kernel_details_csv(csv_path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8-sig", errors="ignore") as f:
        reader = csv.DictReader(f)
        for r in reader:
            kname = (r.get("Name") or r.get("Op Name") or "").strip()
            if not kname:
                continue
            ttype = (r.get("Type") or r.get("Task Type") or r.get("Accelerator Core") or "").strip()
            try:
                dur_us = float((r.get("Duration(us)") or r.get("Task Duration(us)") or "0").strip() or 0.0)
                start_us = float((r.get("Start Time(us)") or r.get("Task Start Time(us)") or "0").strip() or 0.0)
            except ValueError:
                continue
            step_id = (r.get("Step Id") or r.get("Step ID") or "").strip()
            rows.append({
                "name": kname,
                "type": ttype,
                "start_us": start_us,
                "end_us": start_us + dur_us,
                "dur_us": dur_us,
                "step_id": step_id,
            })
    return rows


def analyze_trace_view_hcom(trace_path: str) -> Dict[str, Any]:
    """Extract thread/pid/tid/stream events for hcom_* and megamoe from trace_view.json (if present)."""
    out: Dict[str, Any] = {"streams": {}, "hcom_events": 0, "megamoe_events": 0}
    try:
        with open(trace_path, "r", encoding="utf-8", errors="ignore") as f:
            data = json.load(f)
        events = data if isinstance(data, list) else data.get("traceEvents", [])
        thread_names: Dict[Tuple[Any, Any], str] = {}
        for ev in events:
            if ev.get("ph") == "M" and ev.get("name") == "thread_name":
                thread_names[(ev.get("pid"), ev.get("tid"))] = ev.get("args", {}).get("name", "")
        for ev in events:
            if ev.get("ph") != "X":
                continue
            name = ev.get("name", "")
            nl = name.lower()
            is_hcom = "hcom_" in nl
            is_mm = "megamoe" in nl
            if is_hcom or is_mm:
                if is_hcom:
                    out["hcom_events"] += 1
                if is_mm:
                    out["megamoe_events"] += 1
                tname = thread_names.get((ev.get("pid"), ev.get("tid")), str(ev.get("tid")))
                s = out["streams"].setdefault(tname, {"count": 0, "total_ms": 0.0, "ops": set()})
                s["count"] += 1
                s["total_ms"] += float(ev.get("dur", 0.0)) / 1000.0
                s["ops"].add(name)
        for v in out["streams"].values():
            v["total_ms"] = round(v["total_ms"], 3)
            v["ops"] = sorted(v["ops"])[:10]
    except Exception as exc:
        out["error"] = str(exc)
    return out


def analyze_profiler_root(prof_root: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    summary_rows: List[Dict[str, Any]] = []
    engine_summary: List[Dict[str, Any]] = []

    for case_dir in sorted(os.listdir(prof_root)):
        full_case = os.path.join(prof_root, case_dir)
        if not os.path.isdir(full_case):
            continue
        kcsvs = sorted(glob.glob(os.path.join(full_case, "**", "ASCEND_PROFILER_OUTPUT", "kernel_details.csv"), recursive=True))
        tviews = sorted(glob.glob(os.path.join(full_case, "**", "ASCEND_PROFILER_OUTPUT", "trace_view.json"), recursive=True))

        trace_info = analyze_trace_view_hcom(tviews[0]) if tviews else {}

        for kcsv in kcsvs:
            rel = os.path.relpath(kcsv, full_case)
            rank_tag = "rank0" if "rank0" in rel.lower() else ("rank1" if "rank1" in rel.lower() else rel.split(os.sep)[0])
            kernels = parse_kernel_details_csv(kcsv)

            # Group communication and MegaMoE kernels by step_id
            by_step: Dict[str, List[Dict[str, Any]]] = {}
            eng_counts: Dict[str, int] = {}
            eng_dur_ms: Dict[str, float] = {}
            sample_knames: List[str] = []

            for k in kernels:
                kl = k["name"].lower()
                is_target = any(t in kl for t in ("hcom_", "allgather", "alltoall", "reducescatter", "sdma", "ccu", "megamoe"))
                if not is_target:
                    continue
                if len(sample_knames) < 12 and k["name"] not in sample_knames:
                    sample_knames.append(f"{k['name']}[{k['type']}]")
                eng = classify_engine(k["name"], k["type"])
                eng_counts[eng] = eng_counts.get(eng, 0) + 1
                eng_dur_ms[eng] = eng_dur_ms.get(eng, 0.0) + k["dur_us"] / 1000.0
                by_step.setdefault(k["step_id"], []).append(k)

            engine_summary.append({
                "case_name": case_dir,
                "rank_tag": rank_tag,
                "engine_counts": eng_counts,
                "engine_dur_ms": {k: round(v, 3) for k, v in eng_dur_ms.items()},
                "sample_kernels": sample_knames,
                "trace_streams_rank0": trace_info.get("streams", {}) if rank_tag == "rank0" else {},
            })

            for step_id, klst in sorted(by_step.items()):
                klst.sort(key=lambda x: x["start_us"])
                ov_pairs = 0
                total_ov_us = 0.0
                max_ov_us = 0.0
                for i in range(len(klst)):
                    for j in range(i + 1, len(klst)):
                        ov = min(klst[i]["end_us"], klst[j]["end_us"]) - max(klst[i]["start_us"], klst[j]["start_us"])
                        if ov > 1.0:
                            ov_pairs += 1
                            total_ov_us += ov
                            max_ov_us = max(max_ov_us, ov)
                durs = [x["dur_us"] / 1000.0 for x in klst]
                summary_rows.append({
                    "case_name": case_dir,
                    "rank_tag": rank_tag,
                    "step_id": step_id,
                    "target_kernels": len(klst),
                    "total_target_ms": round(sum(durs), 3),
                    "median_kernel_ms": round(statistics.median(durs), 3) if durs else 0.0,
                    "overlap_pairs_gt_1us": ov_pairs,
                    "sum_overlap_ms": round(total_ov_us / 1000.0, 3),
                    "max_overlap_ms": round(max_ov_us / 1000.0, 3),
                })

    csv_out = os.path.join(out_dir, "profiler_kernel_summary.csv")
    if summary_rows:
        with open(csv_out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

    eng_out = os.path.join(out_dir, "profiler_engines.json")
    with open(eng_out, "w", encoding="utf-8") as f:
        json.dump(engine_summary, f, indent=2, ensure_ascii=False)

    print(f"Saved kernel summary ({len(summary_rows)} rows) -> {csv_out}")
    print(f"Saved engine breakdown ({len(engine_summary)} entries) -> {eng_out}")


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: analyze_profiler.py <profiler_root> [out_dir]")
        sys.exit(1)
    prof_root = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(prof_root))
    analyze_profiler_root(prof_root, out_dir)


if __name__ == "__main__":
    main()
