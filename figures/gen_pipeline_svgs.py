#!/usr/bin/env python3
"""Generate PPT-swimlane-style SVG pipeline comparison diagrams for FSDP+EP+CP contention & stagger."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
import xml.etree.ElementTree as ET


PALETTE = {
    "compute": ("#DCE6F0", "#6D8AA8", "#1F3A56"),
    "dense": ("#EBEEF0", "#8E99A2", "#2D3640"),
    "efsdp": ("#DCEBE3", "#5E8E76", "#1D4934"),
    "cp": ("#F5DFDF", "#B84A4F", "#7A1F24"),
    "ep": ("#F6ECD8", "#B88D48", "#6B4D17"),
    "wait": ("#FFFFFF", "#8C8C8C", "#595959"),
    "danger_zone": ("#FBF2F2", "#CFA0A2", "#A81C24"),
}

W = 1280
H = 720
LANE_X0 = 152
LANE_X1 = 1252
LANE_W = LANE_X1 - LANE_X0  # 1100


def est_text_width(text: str, font_size: float) -> float:
    return sum(font_size * 0.98 if ord(c) > 127 else font_size * 0.56 for c in text)


@dataclass
class Block:
    lane: int
    x: float
    w: float
    kind: str
    label: str
    sub: str = ""
    dashed: bool = False
    font_size: int = 11


@dataclass
class OverlapBand:
    x: float
    w: float
    badge: str
    lane_start: int = 0
    lane_end: int = 4
    badge_top: bool = False


@dataclass
class EventArrow:
    x: float
    from_lane: int
    to_lane: int
    label: str
    label_dx: float = 6
    label_dy: float = 0
    anchor: str = "start"


@dataclass
class LayerHeader:
    x: float
    w: float
    label: str
    divider_left: bool = False


@dataclass
class Panel:
    title: str
    lanes: list[str]
    headers: list[LayerHeader]
    blocks: list[Block]
    overlaps: list[OverlapBand]
    arrows: list[EventArrow]
    note: str = ""


class SvgBuilder:
    def __init__(self, width: int = W, height: int = H) -> None:
        self.width = width
        self.height = height
        self.parts: list[str] = []

    def add(self, s: str) -> None:
        self.parts.append(s)

    def header_chrome(self, title: str, badge: str, bullets: list[str]) -> None:
        self.add(f'<rect x="0" y="0" width="{self.width}" height="{self.height}" fill="#FFFFFF"/>')
        self.add(
            f'<text x="26" y="34" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
            f'font-size="19.5" font-weight="700" fill="#1F2328">{escape(title)}</text>'
        )
        self.add(f'<line x1="26" y1="48" x2="1254" y2="48" stroke="#D9D9D9" stroke-width="1.2"/>')
        self.add(f'<rect x="1126" y="0" width="154" height="32" rx="0" fill="#A81C24"/>')
        self.add(
            f'<text x="1203" y="21" text-anchor="middle" '
            f'font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
            f'font-size="13" font-weight="700" fill="#FFFFFF">{escape(badge)}</text>'
        )
        y = 66
        for b in bullets:
            self.add(
                f'<text x="28" y="{y}" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
                f'font-size="12" fill="#3B4046">{escape(b)}</text>'
            )
            y += 18

    def draw_panel(self, panel: Panel, top_y: int, panel_h: int) -> None:
        self.add(
            f'<text x="26" y="{top_y}" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
            f'font-size="13.5" font-weight="700" fill="#1F2328">{escape(panel.title)}</text>'
        )
        if panel.note:
            self.add(
                f'<text x="{LANE_X1}" y="{top_y}" text-anchor="end" '
                f'font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
                f'font-size="11.5" font-weight="600" fill="#595959">{escape(panel.note)}</text>'
            )

        hdr_y = top_y + 19
        grid_y0 = top_y + 27
        n_lanes = len(panel.lanes)
        lane_h = (panel_h - 32) / n_lanes

        for h in panel.headers:
            hx = LANE_X0 + h.x * LANE_W
            hw = h.w * LANE_W
            self.add(
                f'<text x="{hx + hw / 2:.1f}" y="{hdr_y}" text-anchor="middle" '
                f'font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
                f'font-size="12" font-weight="600" fill="#4A5058">{escape(h.label)}</text>'
            )
            if h.divider_left:
                self.add(
                    f'<line x1="{hx:.1f}" y1="{grid_y0 - 12:.1f}" x2="{hx:.1f}" y2="{grid_y0 + n_lanes * lane_h:.1f}" '
                    f'stroke="#C8CDD4" stroke-width="1.2" stroke-dasharray="4,3"/>'
                )

        # Overlap highlight bands (under blocks)
        for ov in panel.overlaps:
            ox = LANE_X0 + ov.x * LANE_W
            ow = ov.w * LANE_W
            oy0 = grid_y0 + ov.lane_start * lane_h + 1
            oy1 = grid_y0 + (ov.lane_end + 1) * lane_h - 1
            fill, stroke, _ = PALETTE["danger_zone"]
            self.add(
                f'<rect x="{ox:.1f}" y="{oy0:.1f}" width="{ow:.1f}" height="{oy1 - oy0:.1f}" '
                f'rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.2" stroke-dasharray="4,3" fill-opacity="0.90"/>'
            )

        # Swimlane grid lines and labels
        for idx, lname in enumerate(panel.lanes):
            ly = grid_y0 + idx * lane_h
            stroke_c = "#595959" if idx == 0 else "#D9D9D9"
            stroke_w = "1.4" if idx == 0 else "1.0"
            self.add(f'<line x1="{LANE_X0}" y1="{ly:.1f}" x2="{LANE_X1}" y2="{ly:.1f}" stroke="{stroke_c}" stroke-width="{stroke_w}"/>')
            self.add(
                f'<text x="{LANE_X0 - 10}" y="{ly + lane_h / 2 + 4:.1f}" text-anchor="end" '
                f'font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
                f'font-size="12" font-weight="600" fill="#2D333B">{escape(lname)}</text>'
            )
        bottom_y = grid_y0 + n_lanes * lane_h
        self.add(f'<line x1="{LANE_X0}" y1="{bottom_y:.1f}" x2="{LANE_X1}" y2="{bottom_y:.1f}" stroke="#D9D9D9" stroke-width="1.0"/>')

        # Blocks
        for blk in panel.blocks:
            bx = LANE_X0 + blk.x * LANE_W
            bw = blk.w * LANE_W
            by = grid_y0 + blk.lane * lane_h + 4
            bh = lane_h - 8
            fill, stroke, text_c = PALETTE[blk.kind]
            dash_attr = ' stroke-dasharray="4,3"' if (blk.dashed or blk.kind == "wait") else ""
            self.add(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                f'rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.25"{dash_attr}/>'
            )
            cx = bx + bw / 2
            fs = blk.font_size
            while fs > 9 and est_text_width(blk.label, fs) > bw - 6:
                fs -= 0.5
            if blk.sub:
                sfs = min(10.0, fs - 0.5)
                while sfs > 8.5 and est_text_width(blk.sub, sfs) > bw - 6:
                    sfs -= 0.5
                self.add(
                    f'<text x="{cx:.1f}" y="{by + bh / 2 - 1:.1f}" text-anchor="middle" '
                    f'font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
                    f'font-size="{fs:.1f}" font-weight="600" fill="{text_c}">{escape(blk.label)}</text>'
                )
                self.add(
                    f'<text x="{cx:.1f}" y="{by + bh / 2 + 11:.1f}" text-anchor="middle" '
                    f'font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
                    f'font-size="{sfs:.1f}" fill="{text_c}">{escape(blk.sub)}</text>'
                )
            else:
                self.add(
                    f'<text x="{cx:.1f}" y="{by + bh / 2 + 4:.1f}" text-anchor="middle" '
                    f'font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
                    f'font-size="{fs:.1f}" font-weight="600" fill="{text_c}">{escape(blk.label)}</text>'
                )

        # Overlap badges (drawn above blocks so never clipped by narrow band)
        for ov in panel.overlaps:
            if not ov.badge:
                continue
            ox = LANE_X0 + ov.x * LANE_W
            ow = ov.w * LANE_W
            oy0 = grid_y0 + ov.lane_start * lane_h + 1
            oy1 = grid_y0 + (ov.lane_end + 1) * lane_h - 1
            bw = est_text_width(ov.badge, 10.5) + 14
            cx = max(LANE_X0 + bw / 2 + 2, min(LANE_X1 - bw / 2 - 2, ox + ow / 2))
            by = (oy0 - 8) if ov.badge_top else (oy1 - 8)
            self.add(f'<rect x="{cx - bw / 2:.1f}" y="{by:.1f}" width="{bw:.1f}" height="16" rx="8" fill="#A81C24"/>')
            self.add(
                f'<text x="{cx:.1f}" y="{by + 11.5:.1f}" text-anchor="middle" '
                f'font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
                f'font-size="10.5" font-weight="700" fill="#FFFFFF">{escape(ov.badge)}</text>'
            )

        # Event signal arrows
        for arr in panel.arrows:
            ax = LANE_X0 + arr.x * LANE_W
            if arr.from_lane <= arr.to_lane:
                ay0 = grid_y0 + (arr.from_lane + 0.88) * lane_h
                ay1 = grid_y0 + (arr.to_lane + 0.14) * lane_h
            else:
                ay0 = grid_y0 + (arr.from_lane + 0.14) * lane_h
                ay1 = grid_y0 + (arr.to_lane + 0.88) * lane_h
            self.add(
                f'<line x1="{ax:.1f}" y1="{ay0:.1f}" x2="{ax:.1f}" y2="{ay1:.1f}" '
                f'stroke="#A81C24" stroke-width="1.6" stroke-dasharray="4,3" marker-end="url(#arrow-red)"/>'
            )
            ly = (ay0 + ay1) / 2 + arr.label_dy
            lw = est_text_width(arr.label, 11.0) + 10
            lx = ax + arr.label_dx
            if arr.anchor == "start":
                box_x = lx - 4
            elif arr.anchor == "end":
                box_x = lx - lw + 4
            else:
                box_x = lx - lw / 2
            self.add(f'<rect x="{box_x:.1f}" y="{ly - 11.5:.1f}" width="{lw:.1f}" height="15" rx="3" fill="#FFFFFF" fill-opacity="0.92"/>')
            self.add(
                f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{arr.anchor}" '
                f'font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
                f'font-size="11" font-weight="700" fill="#A81C24">{escape(arr.label)}</text>'
            )

    def legend(self, items: list[tuple[str, str, bool]]) -> None:
        y = 682
        self.add(f'<line x1="26" y1="{y - 12}" x2="1254" y2="{y - 12}" stroke="#E5E7EB" stroke-width="1"/>')
        x = 30
        for kind, label, dashed in items:
            fill, stroke, _ = PALETTE[kind]
            dash_attr = ' stroke-dasharray="3,2"' if dashed else ""
            self.add(f'<rect x="{x}" y="{y}" width="18" height="13" rx="2" fill="{fill}" stroke="{stroke}" stroke-width="1.2"{dash_attr}/>')
            self.add(
                f'<text x="{x + 23}" y="{y + 11}" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
                f'font-size="11.5" fill="#3B4046">{escape(label)}</text>'
            )
            x += 28 + est_text_width(label, 11.5) + 16
        self.add(
            f'<line x1="{x}" y1="{y + 6.5}" x2="{x + 20}" y2="{y + 6.5}" '
            f'stroke="#A81C24" stroke-width="1.6" stroke-dasharray="3,2" marker-end="url(#arrow-red)"/>'
        )
        self.add(
            f'<text x="{x + 25}" y="{y + 11}" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
            f'font-size="11.5" font-weight="600" fill="#A81C24">Device Event 放行信号 (零 Host 阻塞)</text>'
        )

    def build(self) -> str:
        defs = (
            '<defs>'
            '<marker id="arrow-red" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
            '<path d="M 0 1 L 8 5 L 0 9 z" fill="#A81C24"/>'
            '</marker>'
            '</defs>'
        )
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" width="{self.width}" height="{self.height}">\n'
            + defs + "\n"
            + "\n".join(self.parts)
            + "\n</svg>\n"
        )


def build_fig1_fwd_kvag() -> str:
    """Fig 1: DeepSeek-V4.1 Forward KV-AG CP + Sparse Short Window (M1 + M4)."""
    svg = SvgBuilder()
    svg.header_chrome(
        "前向 KV-AllGather CP + 稀疏短计算窗：默认并发冲突 vs M1+M4 分拆错峰",
        "前向 · KV-AG",
        [
            "• 基线冲突（Exp D2/D3）：Dense AG 与 KV-AG 5/5 稳态层 100% 正面撞车（3.9×~9.4×）；稀疏窗仅 0.47~3.31 ms，S3 2.26GB eFSDP AG 穿窗双撞 EP（10/10 命中）及 L0 KV-AG（13.2×）。",
            "• 错峰机制（M1+M4）：逐层 CP 计数等末次 KV-AG（Source 第3次 / Reuse 第1次）放行 Dense_{L+1} 吃稀疏窗；M4 可选在 ev_ep_disp 后放行 eFSDP_{L+1} 吃 MoE GEMM 窗。",
        ],
    )
    lanes = ["compute", "Dense FSDP", "CP (KV-AG)", "eFSDP", "EP"]

    p_top = Panel(
        title="① 默认并发（Exp D2/D3 基线）：Dense AG 100% 撞 KV-AG，短稀疏窗下 S3 eFSDP AG 双撞 EP",
        note="实测：Dense AG 3.9×~9.4× · eFSDP 双撞 EP 10/10",
        lanes=lanes,
        headers=[
            LayerHeader(0.00, 0.56, "Layer L · Source 层 (3× KV-AG + Indexer)", divider_left=False),
            LayerHeader(0.56, 0.44, "Layer L+1 · Reuse/Sliding 层 (1× KV-AG, 极短窗)", divider_left=True),
        ],
        overlaps=[
            OverlapBand(0.07, 0.16, "Dense vs 3×KV-AG (3.9×~8.6×)", 1, 2, badge_top=False),
            OverlapBand(0.32, 0.08, "撞 EP Disp", 3, 4, badge_top=False),
            OverlapBand(0.45, 0.08, "撞 EP Comb", 3, 4, badge_top=False),
            OverlapBand(0.565, 0.075, "拖尾撞 KV-AG (13.2×)", 2, 3, badge_top=False),
            OverlapBand(0.64, 0.09, "Dense vs KV-AG", 1, 2, badge_top=False),
        ],
        blocks=[
            Block(0, 0.01, 0.06, "compute", "Q/KV"),
            Block(0, 0.23, 0.09, "compute", "SparseMLA", "仅 3.3ms"),
            Block(0, 0.40, 0.05, "compute", "GMM"),
            Block(0, 0.57, 0.05, "compute", "Q/KV"),
            Block(0, 0.72, 0.06, "compute", "MLA", "0.5~3.2ms"),
            Block(0, 0.87, 0.06, "compute", "GMM"),
            # Dense
            Block(1, 0.01, 0.21, "dense", "预取 L+1 Dense AG (280MB)", "被 3× KV-AG 拖至 4.7~10.3ms"),
            Block(1, 0.57, 0.15, "dense", "预取 L+2 Dense AG", "撞 Reuse KV-AG"),
            # CP
            Block(2, 0.07, 0.055, "cp", "raw_kv"),
            Block(2, 0.128, 0.042, "cp", "idx_k"),
            Block(2, 0.173, 0.055, "cp", "cmp_kv"),
            Block(2, 0.62, 0.08, "cp", "raw_kv 1×"),
            # eFSDP
            Block(3, 0.23, 0.39, "efsdp", "预取 L+1 eFSDP AG (S2 810MB / S3 1620MB)", "穿破短稀疏窗 → 双撞 EP 并拖尾入 L+1 KV-AG"),
            Block(3, 0.72, 0.27, "efsdp", "预取 L+2 eFSDP AG", "撞 EP Dispatch & Combine"),
            # EP
            Block(4, 0.32, 0.08, "ep", "EP Disp"),
            Block(4, 0.45, 0.08, "ep", "EP Comb"),
            Block(4, 0.79, 0.08, "ep", "EP Disp"),
            Block(4, 0.93, 0.06, "ep", "EP Comb"),
        ],
        arrows=[],
    )

    p_bot = Panel(
        title="② 错峰优化后（M1 CP 门控 + M4 eFSDP 拆锚）：Dense 吃稀疏窗、eFSDP 吃 MoE GEMM 窗，零重叠",
        note="expected_fwd_cp_calls: Source=3, Reuse=1",
        lanes=lanes,
        headers=[
            LayerHeader(0.00, 0.54, "Layer L · Source 层 (3× KV-AG)", divider_left=False),
            LayerHeader(0.54, 0.46, "Layer L+1 · Reuse/Sliding 层 (1× KV-AG)", divider_left=True),
        ],
        overlaps=[],
        blocks=[
            Block(0, 0.01, 0.055, "compute", "Q/KV"),
            Block(0, 0.19, 0.09, "compute", "SparseMLA", "放 Dense"),
            Block(0, 0.35, 0.125, "compute", "MoE_L GMM", "窗口2: 放 eFSDP"),
            Block(0, 0.55, 0.05, "compute", "Q/KV"),
            Block(0, 0.66, 0.075, "compute", "SparseMLA", "放 Dense"),
            Block(0, 0.81, 0.125, "compute", "MoE_{L+1} GMM", "放 eFSDP"),
            # Dense
            Block(1, 0.01, 0.175, "wait", "wait(ev_cp_last) 挂起"),
            Block(1, 0.19, 0.082, "dense", "Dense L+1", "~0.95ms"),
            Block(1, 0.55, 0.105, "wait", "wait(ev_cp_last)"),
            Block(1, 0.66, 0.08, "dense", "Dense L+2"),
            # CP
            Block(2, 0.068, 0.04, "cp", "raw_kv"),
            Block(2, 0.11, 0.035, "cp", "idx_k"),
            Block(2, 0.148, 0.04, "cp", "cmp_kv"),
            Block(2, 0.605, 0.05, "cp", "raw_kv"),
            # eFSDP
            Block(3, 0.01, 0.335, "wait", "M4 拆锚: wait(ev_ep_disp) 挂起至 MoE 窗口"),
            Block(3, 0.35, 0.135, "efsdp", "eFSDP AG (MoE_{L+1})", "独占139GB/s · 零撞EP"),
            Block(3, 0.55, 0.255, "wait", "wait(ev_ep_disp)"),
            Block(3, 0.81, 0.135, "efsdp", "eFSDP AG (MoE_{L+2})"),
            # EP
            Block(4, 0.282, 0.065, "ep", "EP Disp"),
            Block(4, 0.488, 0.055, "ep", "EP Comb"),
            Block(4, 0.74, 0.065, "ep", "EP Disp"),
            Block(4, 0.946, 0.05, "ep", "EP Comb"),
        ],
        arrows=[
            EventArrow(0.188, 2, 1, "第3次 KV-AG 记 ev_cp_last 放行 Dense", label_dx=6, label_dy=-4),
            EventArrow(0.348, 4, 3, "ev_ep_disp 放行 eFSDP", label_dx=6, label_dy=4),
            EventArrow(0.656, 2, 1, "Reuse 第1次放行", label_dx=6, label_dy=-4),
            EventArrow(0.806, 4, 3, "ev_ep_disp 放行 eFSDP", label_dx=6, label_dy=4),
        ],
    )

    svg.draw_panel(p_top, top_y=114, panel_h=258)
    svg.draw_panel(p_bot, top_y=392, panel_h=268)
    svg.legend([
        ("compute", "计算流 (AI Core)", False),
        ("dense", "Dense FSDP", False),
        ("efsdp", "eFSDP (MoE)", False),
        ("cp", "CP 高优 (KV-AG)", False),
        ("ep", "EP 高优 (A2A)", False),
        ("danger_zone", "实测并发冲突区", True),
        ("wait", "wait_event 硬件挂起", True),
    ])
    return svg.build()


def build_fig2_fwd_ulysses() -> str:
    """Fig 2: Qwen3Moe Forward Ulysses CP (M1)."""
    svg = SvgBuilder()
    svg.header_chrome(
        "前向 Ulysses CP（Qwen3Moe Exp 2/3）：3× A2A 计数门控 + EP Combine 避让",
        "前向 · Ulysses",
        [
            "• 基线冲突（Exp 2/3）：Dense AG 撞入 Ulysses Q A2A（1.79×）；eFSDP AG 撞上 EP（S2 5 次、S3 10 次），且 S3 2GB 长 eFSDP AG 拖尾撞入下层 Ulysses Q/K/V A2A（2.04×~3.36×）。",
            "• 错峰机制（M1）：等第 3 次（V）A2A 完成触发 ev_cp_fwd3（同时参考 ev_ep_comb），按「Dense → eFSDP」先小后大有序放行，完整吃满 11~18 ms FlashAttn 黄金计算窗。",
        ],
    )
    lanes = ["compute", "Dense FSDP", "CP (Ulysses)", "eFSDP", "EP"]

    p_top = Panel(
        title="① 默认并发（Exp 2/3 基线）：Dense/eFSDP 入口抢跑撞 EP 与 Ulysses Q/K/V",
        note="实测：Q A2A 1.79×~2.04× · K/V A2A 2.86×~3.36×",
        lanes=lanes,
        headers=[
            LayerHeader(0.00, 0.56, "Layer L 前向 (QKV 3× A2A → FlashAttn → Out A2A → MoE)", divider_left=False),
            LayerHeader(0.56, 0.44, "Layer L+1 前向", divider_left=True),
        ],
        overlaps=[
            OverlapBand(0.07, 0.08, "撞 Q A2A (1.79×)", 1, 2, badge_top=False),
            OverlapBand(0.39, 0.07, "撞 EP Disp", 3, 4, badge_top=False),
            OverlapBand(0.50, 0.06, "撞 EP Comb", 3, 4, badge_top=False),
            OverlapBand(0.61, 0.09, "S3拖尾撞 Q/K/V (3.36×)", 2, 3, badge_top=False),
        ],
        blocks=[
            Block(0, 0.01, 0.06, "compute", "QKV"),
            Block(0, 0.18, 0.14, "compute", "FlashAttn_L Fwd", "11~18ms"),
            Block(0, 0.36, 0.03, "compute", "O+G"),
            Block(0, 0.46, 0.04, "compute", "GMM"),
            Block(0, 0.57, 0.04, "compute", "QKV"),
            Block(0, 0.72, 0.14, "compute", "FlashAttn_{L+1}"),
            Block(0, 0.90, 0.04, "compute", "GMM"),
            # Dense
            Block(1, 0.01, 0.13, "dense", "预取 L+1 Dense AG"),
            Block(1, 0.57, 0.12, "dense", "预取 L+2 Dense"),
            # CP
            Block(2, 0.07, 0.04, "cp", "Q A2A"),
            Block(2, 0.112, 0.03, "cp", "K"),
            Block(2, 0.144, 0.03, "cp", "V"),
            Block(2, 0.322, 0.036, "cp", "Out"),
            Block(2, 0.612, 0.04, "cp", "Q A2A"),
            Block(2, 0.654, 0.025, "cp", "K"),
            Block(2, 0.681, 0.025, "cp", "V"),
            Block(2, 0.862, 0.036, "cp", "Out"),
            # eFSDP
            Block(3, 0.18, 0.52, "efsdp", "预取 L+1 eFSDP AG (S2 720MB / S3 1440MB 拖尾撞入 L+1 Q/K/V)", "S3 实测拉长至 12.0~16.3ms"),
            Block(3, 0.72, 0.27, "efsdp", "预取 L+2 eFSDP AG"),
            # EP
            Block(4, 0.39, 0.07, "ep", "EP Disp"),
            Block(4, 0.50, 0.06, "ep", "EP Comb"),
            Block(4, 0.94, 0.05, "ep", "EP Disp"),
        ],
        arrows=[],
    )

    p_bot = Panel(
        title="② 错峰优化后（M1 计数门控）：第 3 次（V）A2A 后「先 Dense 后 eFSDP」吃满 FlashAttn 空窗",
        note="expected_fwd_cp_calls = 3 (避开 Q/K/V 三连 A2A)",
        lanes=lanes,
        headers=[
            LayerHeader(0.00, 0.56, "Layer L 前向 (Q/K/V 独占带宽 → FlashAttn 黄金掩盖窗)", divider_left=False),
            LayerHeader(0.56, 0.44, "Layer L+1 前向", divider_left=True),
        ],
        overlaps=[],
        blocks=[
            Block(0, 0.01, 0.055, "compute", "QKV"),
            Block(0, 0.16, 0.16, "compute", "FlashAttn_L (11~18ms 黄金窗)"),
            Block(0, 0.36, 0.035, "compute", "O+G"),
            Block(0, 0.455, 0.045, "compute", "GMM"),
            Block(0, 0.565, 0.045, "compute", "QKV"),
            Block(0, 0.705, 0.16, "compute", "FlashAttn_{L+1} (黄金窗)"),
            Block(0, 0.905, 0.04, "compute", "GMM"),
            # CP
            Block(2, 0.068, 0.035, "cp", "Q A2A"),
            Block(2, 0.105, 0.024, "cp", "K"),
            Block(2, 0.131, 0.024, "cp", "V"),
            Block(2, 0.322, 0.035, "cp", "Out"),
            Block(2, 0.612, 0.035, "cp", "Q A2A"),
            Block(2, 0.649, 0.024, "cp", "K"),
            Block(2, 0.675, 0.024, "cp", "V"),
            Block(2, 0.867, 0.035, "cp", "Out"),
            # Dense
            Block(1, 0.01, 0.145, "wait", "wait(ev_cp_fwd3)"),
            Block(1, 0.16, 0.055, "dense", "Dense L+1"),
            Block(1, 0.565, 0.135, "wait", "wait(ev_cp_fwd3)"),
            Block(1, 0.705, 0.055, "dense", "Dense L+2"),
            # eFSDP
            Block(3, 0.01, 0.205, "wait", "同流排在 Dense 之后"),
            Block(3, 0.218, 0.102, "efsdp", "eFSDP MoE_{L+1}", "S2 5.5ms 落袋"),
            Block(3, 0.565, 0.195, "wait", "同流排在 Dense 之后"),
            Block(3, 0.763, 0.102, "efsdp", "eFSDP MoE_{L+2}"),
            # EP
            Block(4, 0.398, 0.055, "ep", "EP Disp"),
            Block(4, 0.502, 0.055, "ep", "EP Comb"),
            Block(4, 0.948, 0.048, "ep", "Disp"),
        ],
        arrows=[
            EventArrow(0.157, 2, 1, "第3次(V)完成 → ev_cp_fwd3 放行 Dense→eFSDP", label_dx=6, label_dy=-3),
            EventArrow(0.701, 2, 1, "第3次(V)放行", label_dx=6, label_dy=-3),
        ],
    )

    svg.draw_panel(p_top, top_y=114, panel_h=258)
    svg.draw_panel(p_bot, top_y=392, panel_h=268)
    svg.legend([
        ("compute", "计算流", False),
        ("dense", "Dense FSDP", False),
        ("efsdp", "eFSDP (MoE)", False),
        ("cp", "CP 高优 (Ulysses A2A)", False),
        ("ep", "EP 高优 (A2A)", False),
        ("danger_zone", "实测并发冲突区", True),
        ("wait", "wait_event 硬件挂起", True),
    ])
    return svg.build()


def build_fig3_bwd_dual_stream() -> str:
    """Fig 3: Backward AG / RS Stagger in unified HCCL lanes with matched timescale (M2 + M3)."""
    svg = SvgBuilder()
    svg.header_chrome(
        "反向 AG / RS 错峰（同刻度 HCCL 域视角 · Exp 2/3 & D2/D3）：同域错窗 + 跨域 ev_dense_rs 接力",
        "反向 · HCCL 域视角",
        [
            "• 同刻度实测机理：PyTorch 拆流 AG(58)/RS(57)，HCCL 按域分流 Dense(26)/eFSDP(25)，导致 Dense RS 与 eFSDP AG 跨域真并发（L5 1.90×）；6/6 层 AG/RS 撞 EP/dOut 拖至 x=0.990。",
            "• 错峰机制（M2+M3，等宽计算窗）：eFSDP AG 吃窗1、MoE RS 吃窗2，窗1先放 Dense RS 再接力 AG，两层整体左移至 x=0.870 净省 EP/dOut 撞车耗时。",
        ],
    )
    lanes = ["compute", "Dense FSDP", "CP Bwd", "eFSDP", "EP Bwd"]

    p_top = Panel(
        title="① 默认并发（基线同刻度）：AG/RS 围堵 EP Comb，eFSDP RS 撞 dOut，且 Dense RS 跨域撞 AG",
        note="实测：6/6 层撞 EP/dOut · L5 Dense RS vs eFSDP AG 1.90×",
        lanes=lanes,
        headers=[
            LayerHeader(0.00, 0.608, "Layer L Backward (计算块等宽: MoE GMM=0.130 · Attn=0.175)", divider_left=False),
            LayerHeader(0.608, 0.392, "Layer L-1 Backward (跑至 x=0.990)", divider_left=True),
        ],
        overlaps=[
            OverlapBand(0.010, 0.072, "AG 撞 EP Comb (1.85×)", 1, 4, badge_top=False),
            OverlapBand(0.308, 0.074, "RS 撞 dOut (2.49×~2.85×)", 2, 3, badge_top=False),
            OverlapBand(0.608, 0.072, "Dense RS 跨域撞 AG(1.90×)&EP", 1, 4, badge_top=False),
        ],
        blocks=[
            # compute
            Block(0, 0.085, 0.130, "compute", "MoE_L GMM Bwd"),
            Block(0, 0.277, 0.028, "compute", "Gate"),
            Block(0, 0.385, 0.175, "compute", "Attn_L Bwd (2.5×)"),
            Block(0, 0.563, 0.042, "compute", "QKV"),
            Block(0, 0.683, 0.130, "compute", "MoE_{L-1} GMM"),
            Block(0, 0.875, 0.115, "compute", "Attn_{L-1} Bwd"),
            # Dense FSDP (HCCL Stream 26: AG + RS)
            Block(1, 0.010, 0.052, "dense", "AG L-1"),
            Block(1, 0.570, 0.076, "dense", "Dense_L RS", "撞EP&AG"),
            # CP Bwd
            Block(2, 0.308, 0.074, "cp", "dOut A2A", "Ulysses #1"),
            Block(2, 0.563, 0.042, "cp", "dQKV"),
            # eFSDP (HCCL Stream 25: AG + RS)
            Block(3, 0.010, 0.100, "efsdp", "AG MoE_{L-1}"),
            Block(3, 0.218, 0.215, "efsdp", "MoE_L RS (23ms 贯穿 dOut!)"),
            Block(3, 0.608, 0.100, "efsdp", "AG MoE_{L-2}"),
            Block(3, 0.816, 0.165, "efsdp", "MoE_{L-1} RS"),
            # EP Bwd
            Block(4, 0.010, 0.072, "ep", "EP Comb"),
            Block(4, 0.218, 0.056, "ep", "EP Disp"),
            Block(4, 0.608, 0.072, "ep", "EP Comb"),
            Block(4, 0.816, 0.056, "ep", "EP Disp"),
        ],
        arrows=[],
    )

    p_bot = Panel(
        title="② 错峰优化后（同刻度 M2+M3+ev_dense_rs）：同域错窗 + 跨域接力，全轴零重叠左移至 x=0.870",
        note="共享 Stream 58 保 AG 序 · ev_dense_rs 防 RS/AG 跨域互抢",
        lanes=lanes,
        headers=[
            LayerHeader(0.00, 0.528, "Layer L Backward (窗口1=0.130 跑 AG · 窗口2=0.175 跑 MoE_L RS)", divider_left=False),
            LayerHeader(0.528, 0.344, "Layer L-1 Backward (Dense RS→AG 接力)", divider_left=True),
            LayerHeader(0.872, 0.128, "净省撞车耗时", divider_left=True),
        ],
        overlaps=[],
        blocks=[
            # compute
            Block(0, 0.055, 0.130, "compute", "MoE_L GMM Bwd (窗口1)"),
            Block(0, 0.233, 0.028, "compute", "Gate"),
            Block(0, 0.305, 0.175, "compute", "Attn_L Bwd (2.5× 窗口2)"),
            Block(0, 0.483, 0.042, "compute", "QKV"),
            Block(0, 0.573, 0.130, "compute", "MoE_{L-1} GMM (窗口1)"),
            Block(0, 0.755, 0.115, "compute", "Attn_{L-1} Bwd"),
            # Dense FSDP (HCCL Stream 26: AG + RS)
            Block(1, 0.010, 0.042, "wait", "wait"),
            Block(1, 0.122, 0.028, "dense", "AG"),
            Block(1, 0.528, 0.042, "wait", "wait"),
            Block(1, 0.573, 0.036, "dense", "RS L"),
            Block(1, 0.679, 0.028, "dense", "AG"),
            # CP Bwd
            Block(2, 0.264, 0.038, "cp", "dOut"),
            Block(2, 0.483, 0.042, "cp", "dQKV"),
            Block(2, 0.876, 0.116, "wait", "净省 EP/dOut", "撞车关键耗时"),
            # eFSDP (HCCL Stream 25: AG + RS)
            Block(3, 0.010, 0.042, "wait", "wait"),
            Block(3, 0.055, 0.064, "efsdp", "AG L-1"),
            Block(3, 0.188, 0.114, "wait", "reshard+暂存"),
            Block(3, 0.305, 0.165, "efsdp", "MoE_L RS (双Event)", "零撞dOut (1.30×)"),
            Block(3, 0.528, 0.081, "wait", "wait(ev_dense_rs)"),
            Block(3, 0.612, 0.064, "efsdp", "AG L-2"),
            Block(3, 0.710, 0.042, "wait", "暂存"),
            Block(3, 0.755, 0.115, "efsdp", "MoE_{L-1} RS"),
            # EP Bwd
            Block(4, 0.010, 0.042, "ep", "EP Comb"),
            Block(4, 0.188, 0.042, "ep", "EP Disp"),
            Block(4, 0.528, 0.042, "ep", "EP Comb"),
            Block(4, 0.710, 0.042, "ep", "EP Disp"),
        ],
        arrows=[
            EventArrow(0.054, 4, 3, "ev_ep_comb 放 AG", label_dx=5, label_dy=-3),
            EventArrow(0.303, 2, 3, "ev_cp_bwd1 放 MoE_L RS", label_dx=5, label_dy=-5),
            EventArrow(0.571, 4, 1, "先放 Dense RS", label_dx=4, label_dy=-3),
            EventArrow(0.610, 1, 3, "ev_dense_rs 接力 AG", label_dx=5, label_dy=4),
        ],
    )

    svg.draw_panel(p_top, top_y=114, panel_h=258)
    svg.draw_panel(p_bot, top_y=392, panel_h=268)
    svg.legend([
        ("compute", "计算流", False),
        ("dense", "Dense FSDP (HCCL域)", False),
        ("efsdp", "eFSDP (HCCL域)", False),
        ("cp", "CP Bwd (dOut / dQKV)", False),
        ("ep", "EP Bwd (Comb / Disp)", False),
        ("danger_zone", "实测并发冲突区", True),
        ("wait", "挂起 / 省时", True),
    ])
    return svg.build()


def build_fig4_bwd_recompute() -> str:
    """Fig 4: Activation Recompute Backward Stagger with matched compute widths (Exp D4 64K, M5)."""
    svg = SvgBuilder()
    svg.header_chrome(
        "Recompute=true 重算协同（同刻度 HCCL 域视角 · Exp D4 64K）：堵倒灌 + Dense RS 吃重算窗",
        "重算协同 · M5",
        [
            "• 固有冲突（Exp D4，等宽计算窗）：重算复用本层权重，但 Bwd AG(L-1) 异步倒灌撞死 Recomp EP Disp（EP 12.2ms, Dense AG 17.8ms）；Dense RS 紧邻下层重算 KV-AG。",
            "• 错峰机制（M5）：将 Bwd AG(L-1) 锁在 ev_ep_comb 后落入 MoE Bwd 窗1；MoE_L RS 落入 Attn Bwd 窗2；Dense_L RS 挂 ev_recomp(L-1) 吃 L-1 38ms 重算窗，时间轴左移。",
        ],
    )
    lanes = ["compute", "Dense FSDP", "CP", "eFSDP", "EP"]

    p_top = Panel(
        title="① 默认重算并发（基线同刻度）：Bwd AG(L-1) 倒灌撞 Recomp EP · Dense RS 紧邻下层 KV-AG",
        note="实测：Bwd AG 倒灌撞 Recomp EP (12.23ms / Dense AG 17.75ms)",
        lanes=lanes,
        headers=[
            LayerHeader(0.00, 0.442, "Layer L Recompute Forward (SparseMLA=0.100 · GMM=0.050)", divider_left=False),
            LayerHeader(0.442, 0.404, "Layer L True Backward (MoE=0.105 · Attn=0.105)", divider_left=True),
            LayerHeader(0.846, 0.154, "Layer L-1 Recomp", divider_left=True),
        ],
        overlaps=[
            OverlapBand(0.222, 0.143, "Bwd AG(L-1) 倒灌撞 Recomp EP (17.75ms)", 1, 4, badge_top=False),
        ],
        blocks=[
            # compute
            Block(0, 0.005, 0.035, "compute", "QKV"),
            Block(0, 0.118, 0.100, "compute", "SparseMLA"),
            Block(0, 0.324, 0.050, "compute", "GMM"),
            Block(0, 0.508, 0.105, "compute", "MoE_L GMM Bwd"),
            Block(0, 0.682, 0.105, "compute", "Attn_L Bwd"),
            Block(0, 0.848, 0.035, "compute", "QKV"),
            # Dense FSDP (HCCL Stream 26: AG + RS)
            Block(1, 0.005, 0.038, "dense", "RS L+1"),
            Block(1, 0.222, 0.052, "dense", "AG L-1"),
            Block(1, 0.790, 0.055, "dense", "Dense_L RS"),
            # CP
            Block(2, 0.045, 0.070, "cp", "重算 KV-AG", "64K 3×"),
            Block(2, 0.790, 0.050, "cp", "dKV RS"),
            Block(2, 0.888, 0.080, "cp", "L-1 KV-AG"),
            # eFSDP (HCCL Stream 25: AG + RS)
            Block(3, 0.278, 0.087, "efsdp", "eFSDP AG L-1", "倒灌撞 EP!"),
            Block(3, 0.682, 0.105, "efsdp", "MoE_L RS (17.7ms)"),
            # EP
            Block(4, 0.222, 0.098, "ep", "Recomp Disp"),
            Block(4, 0.378, 0.062, "ep", "Recomp Comb"),
            Block(4, 0.445, 0.060, "ep", "Bwd Comb"),
            Block(4, 0.616, 0.062, "ep", "Bwd Disp"),
        ],
        arrows=[],
    )

    p_bot = Panel(
        title="② M5 重算协同错峰（同刻度）：Bwd AG 锁在 Bwd Comb 后 · Dense RS 吃下层 38ms 重算窗，整体左移",
        note="堵死 Bwd AG 倒灌 · 等宽计算窗 · ev_recomp 放行上层 Dense RS",
        lanes=lanes,
        headers=[
            LayerHeader(0.00, 0.402, "Layer L Recompute (MLA=0.100 放 RS_{L+1})", divider_left=False),
            LayerHeader(0.402, 0.382, "Layer L True Bwd (MoE=0.105 · Attn=0.105)", divider_left=True),
            LayerHeader(0.784, 0.216, "Layer L-1 Recomp (省时左移)", divider_left=True),
        ],
        overlaps=[],
        blocks=[
            # compute
            Block(0, 0.005, 0.035, "compute", "QKV"),
            Block(0, 0.118, 0.100, "compute", "SparseMLA (38ms 窗)"),
            Block(0, 0.290, 0.050, "compute", "GMM"),
            Block(0, 0.462, 0.105, "compute", "MoE_L GMM (窗1)"),
            Block(0, 0.628, 0.105, "compute", "Attn_L Bwd (窗2)"),
            Block(0, 0.787, 0.035, "compute", "QKV"),
            Block(0, 0.896, 0.096, "compute", "L-1 SparseMLA"),
            # Dense FSDP
            Block(1, 0.005, 0.109, "wait", "wait(ev_recomp L)"),
            Block(1, 0.118, 0.050, "dense", "RS L+1", "~3.5ms"),
            Block(1, 0.530, 0.034, "dense", "AG"),
            Block(1, 0.787, 0.105, "wait", "RS 等 ev_recomp"),
            Block(1, 0.896, 0.050, "dense", "Dense_L RS"),
            # CP
            Block(2, 0.044, 0.070, "cp", "重算 KV-AG", "记 ev_recomp"),
            Block(2, 0.736, 0.048, "cp", "dKV RS"),
            Block(2, 0.826, 0.066, "cp", "L-1 KV-AG"),
            # eFSDP
            Block(3, 0.005, 0.453, "wait", "堵死倒灌: wait(ev_ep_comb) 锁住 Bwd AG(L-1) 直到 True Backward"),
            Block(3, 0.462, 0.064, "efsdp", "AG L-1"),
            Block(3, 0.570, 0.055, "wait", "reshard+暂存"),
            Block(3, 0.628, 0.100, "efsdp", "MoE_L RS (窗2)"),
            # EP
            Block(4, 0.222, 0.065, "ep", "Recomp Disp"),
            Block(4, 0.343, 0.057, "ep", "Recomp Comb"),
            Block(4, 0.405, 0.053, "ep", "Bwd Comb"),
            Block(4, 0.570, 0.055, "ep", "Bwd Disp"),
        ],
        arrows=[
            EventArrow(0.116, 2, 1, "ev_recomp(L) 放 RS L+1", label_dx=5, label_dy=-3),
            EventArrow(0.460, 4, 3, "ev_ep_comb 放 Bwd AG(L-1)", label_dx=5, label_dy=-3),
            EventArrow(0.626, 4, 3, "ev_disp(+ev_recomp) 放 MoE_L RS", label_dx=5, label_dy=-3),
            EventArrow(0.894, 2, 1, "ev_recomp(L-1) 放", label_dx=-4, label_dy=-3, anchor="end"),
        ],
    )

    svg.draw_panel(p_top, top_y=114, panel_h=258)
    svg.draw_panel(p_bot, top_y=392, panel_h=268)
    svg.legend([
        ("compute", "计算流", False),
        ("dense", "Dense FSDP (HCCL域)", False),
        ("efsdp", "eFSDP (HCCL域)", False),
        ("cp", "CP (重算KV-AG / dKV)", False),
        ("ep", "EP (重算 / 反向)", False),
        ("danger_zone", "实测倒灌冲突区", True),
        ("wait", "wait_event 挂起 / 堵倒灌", True),
    ])
    return svg.build()


def build_fig5_megamoe_fused() -> str:
    """Fig 5: Fused MoE (MegaMoE / MC2 / Domino) Backward Stagger with matched timescale (Sec 11.8)."""
    svg = SvgBuilder()
    svg.header_chrome(
        "通算融合 MegaMoE / MC2 反向错峰（同刻度 HCCL 域视角 · 第 11.8 节）：moe_input 避让 + Attn Bwd 窗内接力",
        "融合 MoE · 反向",
        [
            "• 同刻度实测机理：融合算子无纯 GMM 窗1，Bwd AG(L-1) 与 Dense RS 全程撞融合 EP 且两层 MoE RS 均撞 dOut A2A，整轴拉至 x=0.995。",
            "• 错峰机制（等宽 Attn=0.180）：切 bwd_ag_anchor_policy=moe_input 挂 BWD_MEGAMOE_DONE，跳过融合带后在 Attn 窗内单 Event 接力；L 窗内零碰撞左移至 x=0.866。",
        ],
    )
    lanes = ["compute", "Dense FSDP", "CP Bwd", "eFSDP", "EP (MegaMoE)"]

    p_top = Panel(
        title="① 默认并发（基线同刻度）：整段融合 EP 无窗1，AG/Dense RS 撞融合 EP，两层 MoE RS 均撞 dOut",
        note="Attn=0.180 等宽对照 · 通信膨胀跑满至 x=0.995",
        lanes=lanes,
        headers=[
            LayerHeader(0.00, 0.502, "Layer L Backward (MegaMoE=0.170 → Gate → dOut → Attn=0.180 → QKV)", divider_left=False),
            LayerHeader(0.502, 0.498, "Layer L-1 Backward (Dense RS 撞融合EP · MoE RS 撞 dOut)", divider_left=True),
        ],
        overlaps=[
            OverlapBand(0.010, 0.105, "Bwd AG 撞 MegaMoE 融合 EP", 1, 4, badge_top=False),
            OverlapBand(0.216, 0.058, "RS 撞 dOut", 2, 3, badge_top=False),
            OverlapBand(0.505, 0.105, "Dense RS + AG 撞 MegaMoE_{L-1}", 1, 4, badge_top=False),
            OverlapBand(0.711, 0.058, "RS 撞 dOut", 2, 3, badge_top=False),
        ],
        blocks=[
            # compute
            Block(0, 0.010, 0.170, "compute", "MegaMoE_L Bwd", "融合无窗1"),
            Block(0, 0.183, 0.030, "compute", "Gate"),
            Block(0, 0.277, 0.180, "compute", "Attn_L Bwd (2.5× 黄金窗)"),
            Block(0, 0.460, 0.040, "compute", "QKV"),
            Block(0, 0.505, 0.170, "compute", "MegaMoE_{L-1} Bwd", "连续EP带"),
            Block(0, 0.678, 0.030, "compute", "Gate"),
            Block(0, 0.772, 0.180, "compute", "Attn_{L-1} Bwd (2.5×)"),
            Block(0, 0.955, 0.040, "compute", "QKV"),
            # Dense FSDP (HCCL Stream 26: AG + RS)
            Block(1, 0.010, 0.052, "dense", "AG L-1"),
            Block(1, 0.502, 0.072, "dense", "Dense_L RS", "撞EP&AG"),
            # CP Bwd
            Block(2, 0.216, 0.058, "cp", "dOut A2A"),
            Block(2, 0.460, 0.040, "cp", "dQKV"),
            Block(2, 0.711, 0.058, "cp", "dOut A2A"),
            Block(2, 0.955, 0.040, "cp", "dQKV"),
            # eFSDP (HCCL Stream 25: AG + RS)
            Block(3, 0.010, 0.105, "efsdp", "AG MoE_{L-1}", "撞融合EP"),
            Block(3, 0.183, 0.125, "efsdp", "MoE_L RS (撞dOut)"),
            Block(3, 0.505, 0.105, "efsdp", "AG MoE_{L-2}", "撞EP+RS"),
            Block(3, 0.678, 0.125, "efsdp", "MoE_{L-1} RS (撞dOut)"),
            # EP (MegaMoE continuous fused band)
            Block(4, 0.010, 0.170, "ep", "MegaMoE_L 融合 EP (Disp+Comb)"),
            Block(4, 0.505, 0.170, "ep", "MegaMoE_{L-1} 融合 EP (连续带)"),
        ],
        arrows=[],
    )

    p_bot = Panel(
        title="② 错峰优化后（同刻度 moe_input）：等宽 Attn=0.180 窗内单 Event 接力，左移至 x=0.866",
        note="bwd_ag_anchor_policy: moe_input · L-1 4段串行仅微超尾段 0.037",
        lanes=lanes,
        headers=[
            LayerHeader(0.00, 0.438, "Layer L Backward (Attn=0.180 完美容纳 AG→RS)", divider_left=False),
            LayerHeader(0.438, 0.454, "Layer L-1 Backward (Dense RS→AG→MoE RS 接力)", divider_left=True),
            LayerHeader(0.892, 0.108, "净省撞车耗时", divider_left=True),
        ],
        overlaps=[],
        blocks=[
            # compute
            Block(0, 0.010, 0.130, "compute", "MegaMoE_L Bwd", "1.31×复原"),
            Block(0, 0.143, 0.030, "compute", "Gate"),
            Block(0, 0.213, 0.180, "compute", "Attn_L Bwd (2.5× 等宽窗)"),
            Block(0, 0.396, 0.040, "compute", "QKV"),
            Block(0, 0.440, 0.130, "compute", "MegaMoE_{L-1} Bwd"),
            Block(0, 0.573, 0.030, "compute", "Gate"),
            Block(0, 0.643, 0.180, "compute", "Attn_{L-1} Bwd (2.5× 等宽窗)"),
            Block(0, 0.826, 0.040, "compute", "QKV"),
            # Dense FSDP (HCCL Stream 26: AG + RS)
            Block(1, 0.010, 0.200, "wait", "wait(ev_megamoe + dOut)"),
            Block(1, 0.276, 0.030, "dense", "AG"),
            Block(1, 0.440, 0.200, "wait", "Dense_L RS 等 ev_megamoe(L-1)"),
            Block(1, 0.643, 0.036, "dense", "RS L"),
            Block(1, 0.745, 0.030, "dense", "AG"),
            # CP Bwd
            Block(2, 0.176, 0.034, "cp", "dOut"),
            Block(2, 0.396, 0.040, "cp", "dQKV"),
            Block(2, 0.606, 0.034, "cp", "dOut"),
            Block(2, 0.864, 0.032, "cp", "dQKV"),
            Block(2, 0.900, 0.094, "wait", "净省 EP/dOut", "撞车耗时"),
            # eFSDP (HCCL Stream 25: AG + RS)
            Block(3, 0.010, 0.200, "wait", "wait(ev_megamoe_L)"),
            Block(3, 0.213, 0.060, "efsdp", "AG L-1"),
            Block(3, 0.309, 0.084, "efsdp", "MoE_L RS", "1.43×零抢"),
            Block(3, 0.440, 0.239, "wait", "wait(ev_dense_rs)"),
            Block(3, 0.682, 0.060, "efsdp", "AG L-2"),
            Block(3, 0.778, 0.084, "efsdp", "MoE_{L-1} RS", "微超Attn 0.037"),
            # EP (MegaMoE continuous fused band)
            Block(4, 0.010, 0.130, "ep", "MegaMoE_L 融合 EP", "独占UB · 零FSDP干扰"),
            Block(4, 0.440, 0.130, "ep", "MegaMoE_{L-1} 融合 EP"),
        ],
        arrows=[
            EventArrow(0.140, 4, 3, "BWD_MEGAMOE_DONE", label_dx=-4, label_dy=4, anchor="end"),
            EventArrow(0.211, 2, 3, "+dOut 放行 AG", label_dx=5, label_dy=-2),
            EventArrow(0.307, 1, 3, "ev_bwd_ag 接力", label_dx=5, label_dy=-2),
            EventArrow(0.570, 4, 1, "ev_megamoe(L-1)", label_dx=-4, label_dy=0, anchor="end"),
            EventArrow(0.641, 2, 1, "先放 RS", label_dx=-4, label_dy=-3, anchor="end"),
            EventArrow(0.680, 1, 3, "ev_dense_rs 接力", label_dx=5, label_dy=-4),
            EventArrow(0.776, 1, 3, "ev_bwd_ag", label_dx=4, label_dy=8),
        ],
    )

    svg.draw_panel(p_top, top_y=114, panel_h=258)
    svg.draw_panel(p_bot, top_y=392, panel_h=268)
    svg.legend([
        ("compute", "计算流", False),
        ("dense", "Dense FSDP (HCCL域)", False),
        ("efsdp", "eFSDP (HCCL域)", False),
        ("cp", "CP Bwd", False),
        ("ep", "EP 融合带 (MegaMoE)", False),
        ("danger_zone", "并发冲突区", True),
        ("wait", "wait_event 挂起/省时", True),
    ])
    return svg.build()


def build_fig5a_megamoe_fwd() -> str:
    """Fig 5a: Fused MoE (MegaMoE / MC2 / Domino) Forward Stagger with faithful time scale (Sec 11.8)."""
    svg = SvgBuilder()
    svg.header_chrome(
        "通算融合 MegaMoE / MC2 前向错峰（同刻度对比 · 第 11.8 节）：救回 KV-AG 关键路径，eFSDP 残余重叠需系统根治",
        "融合 MoE · 前向",
        [
            "• 真实时序对比：优化前 Dense 撞 3× KV-AG 将 CP 拉长 2×~8× 推迟整层；优化后 KV-AG 恢复 1.0× 裸耗时使时间轴整体左移（eFSDP 绝对起点更早 0.160<0.245，但相对 Attn 晚 ~0.95ms）。",
            "• 边界说明：S3 短窗下同等通信量 eFSDP AG 耗时不变，进入 MegaMoE 后仍有近似重叠且绝不可后移过 MegaMoE（距下层 KV-AG 仅 ~2ms）；根治该残余重叠需叠加 FP8 AG / RoCE 隔离 / QoS。",
        ],
    )
    lanes = ["compute", "Dense FSDP", "CP (KV-AG)", "eFSDP", "EP (MegaMoE)"]

    p_top = Panel(
        title="① 默认并发（基线同刻度）：Dense 撞 KV-AG 拖长关键路径至 x=0.990，且 eFSDP 撞 MegaMoE 融合 EP",
        note="M4 拆锚点已消失 · 3× KV-AG 被拖长 · 两层总耗时 0.990",
        lanes=lanes,
        headers=[
            LayerHeader(0.00, 0.558, "Layer L Source (Dense 撞 3× KV-AG 拖长 → eFSDP 从 MLA 起跑仍撞 MegaMoE)", divider_left=False),
            LayerHeader(0.558, 0.442, "Layer L+1 Reuse (1× KV-AG 被拖长 · 跑至 x=0.990)", divider_left=True),
        ],
        overlaps=[
            OverlapBand(0.06, 0.180, "Dense 撞 3× KV-AG (拉长关键路径)", 1, 2, badge_top=False),
            OverlapBand(0.335, 0.200, "eFSDP 撞 MegaMoE_L 融合 EP", 3, 4, badge_top=False),
            OverlapBand(0.594, 0.081, "Dense 撞 KV-AG", 1, 2, badge_top=False),
            OverlapBand(0.785, 0.200, "eFSDP 撞 MegaMoE_{L+1}", 3, 4, badge_top=False),
        ],
        blocks=[
            # compute
            Block(0, 0.01, 0.04, "compute", "QKV"),
            Block(0, 0.245, 0.050, "compute", "MLA"),
            Block(0, 0.298, 0.032, "compute", "O+G"),
            Block(0, 0.335, 0.200, "compute", "MegaMoE_L 融合算子", "无纯GMM计算窗"),
            Block(0, 0.538, 0.018, "compute", "隙"),
            Block(0, 0.558, 0.032, "compute", "QKV"),
            Block(0, 0.700, 0.045, "compute", "MLA"),
            Block(0, 0.748, 0.032, "compute", "O+G"),
            Block(0, 0.785, 0.200, "compute", "MegaMoE_{L+1} 融合算子"),
            # Dense FSDP
            Block(1, 0.01, 0.210, "dense", "预取 L+1 Dense AG", "撞 3× KV-AG 拉长"),
            Block(1, 0.558, 0.117, "dense", "预取 L+2 Dense", "撞 KV-AG"),
            # CP
            Block(2, 0.060, 0.058, "cp", "raw_kv"),
            Block(2, 0.122, 0.056, "cp", "idx_k"),
            Block(2, 0.182, 0.058, "cp", "cmp_kv"),
            Block(2, 0.594, 0.101, "cp", "raw_kv 1× (被拖长)"),
            # eFSDP
            Block(3, 0.245, 0.295, "efsdp", "预取 L+1 eFSDP AG (S3)", "Attn 起点起跑 · 撞融合EP"),
            Block(3, 0.700, 0.290, "efsdp", "预取 L+2 eFSDP AG", "撞 MegaMoE_{L+1} 融合 EP"),
            # EP (MegaMoE)
            Block(4, 0.335, 0.200, "ep", "MegaMoE_L 融合 EP (Disp+Comb)"),
            Block(4, 0.785, 0.200, "ep", "MegaMoE_{L+1} 融合 EP (连续带)"),
        ],
        arrows=[],
    )

    p_bot = Panel(
        title="② 错峰优化后（关 M4 · 沿用 M1 串行 · 同刻度）：救回 KV-AG 左移至 x=0.880，eFSDP 耗时本身不缩水",
        note="split_fwd_efsdp_to_moe_window: false · 绝不后移过 MegaMoE",
        lanes=lanes,
        headers=[
            LayerHeader(0.00, 0.466, "Layer L Source (KV-AG 复原 1.0× → Dense 吃窗 → eFSDP 0.160 起跑)", divider_left=False),
            LayerHeader(0.466, 0.420, "Layer L+1 Reuse (MegaMoE 后距下层仅 ~2ms，绝不后移!)", divider_left=True),
            LayerHeader(0.886, 0.114, "净省关键耗时", divider_left=True),
        ],
        overlaps=[
            OverlapBand(0.234, 0.210, "纯M1仍重叠(需FP8/RoCE/QoS根治)", 3, 4, badge_top=False),
            OverlapBand(0.634, 0.210, "S3仍重叠(需系统消尾)", 3, 4, badge_top=False),
        ],
        blocks=[
            # compute
            Block(0, 0.01, 0.032, "compute", "QKV"),
            Block(0, 0.122, 0.046, "compute", "MLA"),
            Block(0, 0.171, 0.059, "compute", "O/G+SE"),
            Block(0, 0.234, 0.200, "compute", "MegaMoE_L 融合"),
            Block(0, 0.437, 0.026, "compute", "~2ms"),
            Block(0, 0.466, 0.032, "compute", "QKV"),
            Block(0, 0.550, 0.044, "compute", "MLA"),
            Block(0, 0.597, 0.033, "compute", "O+G"),
            Block(0, 0.634, 0.200, "compute", "MegaMoE_{L+1} 融合"),
            # Dense FSDP
            Block(1, 0.01, 0.108, "wait", "wait(ev_cp+ev_ep)"),
            Block(1, 0.122, 0.034, "dense", "Dense"),
            Block(1, 0.466, 0.080, "wait", "wait(ev_cp)"),
            Block(1, 0.550, 0.034, "dense", "Dense"),
            # CP
            Block(2, 0.044, 0.024, "cp", "raw"),
            Block(2, 0.070, 0.022, "cp", "idx"),
            Block(2, 0.094, 0.024, "cp", "cmp"),
            Block(2, 0.502, 0.044, "cp", "raw 1×"),
            Block(2, 0.892, 0.102, "wait", "省出 KV-AG", "关键路径耗时"),
            # eFSDP
            Block(3, 0.01, 0.146, "wait", "排Dense后(相对晚0.95ms)"),
            Block(3, 0.160, 0.305, "efsdp", "eFSDP AG (MoE_{L+1}) w=0.305", "绝对更早(0.160<0.245) · 总长未缩"),
            Block(3, 0.466, 0.118, "wait", "排Dense后"),
            Block(3, 0.588, 0.292, "efsdp", "eFSDP AG (MoE_{L+2})", "进入MegaMoE仍撞融合EP"),
            # EP (MegaMoE)
            Block(4, 0.234, 0.200, "ep", "MegaMoE_L 融合 EP (记 ev_megamoe)"),
            Block(4, 0.634, 0.200, "ep", "MegaMoE_{L+1} 融合 EP (不后移过此)"),
        ],
        arrows=[
            EventArrow(0.120, 2, 1, "第3次 KV-AG 放行 Dense→eFSDP", label_dx=6, label_dy=-3),
            EventArrow(0.434, 4, 1, "ev_megamoe_end", label_dx=-4, label_dy=0, anchor="end"),
            EventArrow(0.548, 2, 1, "Reuse 放行", label_dx=6, label_dy=-3),
        ],
    )

    svg.draw_panel(p_top, top_y=114, panel_h=258)
    svg.draw_panel(p_bot, top_y=392, panel_h=268)
    svg.legend([
        ("compute", "计算流", False),
        ("dense", "Dense FSDP (HCCL域)", False),
        ("efsdp", "eFSDP (HCCL域)", False),
        ("cp", "CP 高优 (KV-AG)", False),
        ("ep", "EP 融合带 (MegaMoE)", False),
        ("danger_zone", "并发冲突/S3残余重叠", True),
        ("wait", "wait_event 挂起/省时", True),
    ])
    return svg.build()


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    outputs = {
        "fig1_fwd_kvag_stagger.svg": build_fig1_fwd_kvag(),
        "fig2_fwd_ulysses_stagger.svg": build_fig2_fwd_ulysses(),
        "fig3_bwd_dual_stream_stagger.svg": build_fig3_bwd_dual_stream(),
        "fig4_bwd_recompute_stagger.svg": build_fig4_bwd_recompute(),
        "fig5a_megamoe_fwd_stagger.svg": build_fig5a_megamoe_fwd(),
        "fig5_megamoe_fused_stagger.svg": build_fig5_megamoe_fused(),
    }
    for fname, content in outputs.items():
        p = out_dir / fname
        p.write_text(content, encoding="utf-8")
        ET.fromstring(content)
        print(f"Generated and validated XML: {p}")


if __name__ == "__main__":
    main()
