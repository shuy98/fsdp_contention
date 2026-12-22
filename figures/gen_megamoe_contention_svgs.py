#!/usr/bin/env python3
"""Generate MegaMoE + FSDP default-schedule and stagger-optimized swimlane SVG diagrams."""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
from pathlib import Path
import xml.etree.ElementTree as ET


PALETTE = {
    "compute": ("#DCE6F0", "#6D8AA8", "#1F3A56"),
    "dense": ("#EBEEF0", "#8E99A2", "#2D3640"),
    "efsdp": ("#DCEBE3", "#5E8E76", "#1D4934"),
    "ep": ("#F6ECD8", "#B88D48", "#6B4D17"),
    "wait": ("#FFFFFF", "#8C8C8C", "#595959"),
    "ghost": ("#F8F9FA", "#A8B0B8", "#7A828C"),
    "danger_zone": ("#FBF2F2", "#CFA0A2", "#A81C24"),
    "savings": ("#EDF7F1", "#4D8B68", "#2B6B46"),
}

W = 1280
LANE_X0 = 152
LANE_X1 = 1252
LANE_W = LANE_X1 - LANE_X0  # 1100
OUT_DIR = Path(__file__).resolve().parent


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
    lane_end: int = 3
    badge_top: bool = False


@dataclass
class SavingsBand:
    x: float
    w: float
    label: str = ""


@dataclass
class ShiftArrow:
    lane: int
    x0: float
    x1: float
    label: str = ""
    y_offset: float = 0.0


@dataclass
class EventArrow:
    x: float
    from_lane: int
    to_lane: int
    label: str
    label_dx: float = 6.0
    label_dy: float = 0.0
    anchor: str = "start"


@dataclass
class LayerHeader:
    x: float
    w: float
    label: str
    divider_left: bool = False


@dataclass
class GhostFrame:
    lane: int
    x: float
    w: float
    label: str = ""


@dataclass
class Panel:
    title: str
    lanes: list[str]
    headers: list[LayerHeader]
    blocks: list[Block]
    overlaps: list[OverlapBand] = field(default_factory=list)
    savings: list[SavingsBand] = field(default_factory=list)
    shifts: list[ShiftArrow] = field(default_factory=list)
    events: list[EventArrow] = field(default_factory=list)
    ghost_frames: list[GhostFrame] = field(default_factory=list)
    note: str = ""


class SvgBuilder:
    def __init__(self, width: int = W, height: int = 390) -> None:
        self.width = width
        self.height = height
        self.parts: list[str] = []

    def add(self, s: str) -> None:
        self.parts.append(s)

    def defs(self) -> None:
        self.add(
            "<defs>"
            '<marker id="arrow-red" viewBox="0 0 10 10" refX="7" refY="5" '
            'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
            '<path d="M 0 1 L 8 5 L 0 9 z" fill="#A81C24"/></marker>'
            '<marker id="arrow-gray" viewBox="0 0 10 10" refX="7" refY="5" '
            'markerWidth="5.5" markerHeight="5.5" orient="auto">'
            '<path d="M 0 1 L 8 5 L 0 9 z" fill="#8C959F"/></marker>'
            "</defs>"
        )

    def header_chrome(self, title: str, badge: str, bullets: list[str]) -> None:
        self.add(f'<rect x="0" y="0" width="{self.width}" height="{self.height}" fill="#FFFFFF"/>')
        self.add(
            f'<text x="26" y="34" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
            f'font-size="19.5" font-weight="700" fill="#1F2328">{escape(title)}</text>'
        )
        self.add('<line x1="26" y1="48" x2="1254" y2="48" stroke="#D9D9D9" stroke-width="1.2"/>')
        self.add('<rect x="1126" y="0" width="154" height="32" rx="0" fill="#A81C24"/>')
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

    def draw_panel(self, panel: Panel, top_y: int = 114, panel_h: int = 250) -> None:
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
        bottom_y = grid_y0 + n_lanes * lane_h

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
                    f'<line x1="{hx:.1f}" y1="{grid_y0 - 12:.1f}" x2="{hx:.1f}" y2="{bottom_y:.1f}" '
                    f'stroke="#C8CDD4" stroke-width="1.2" stroke-dasharray="4,3"/>'
                )

        # Savings highlight bands under grid lines
        for sv in panel.savings:
            sx = LANE_X0 + sv.x * LANE_W
            sw = sv.w * LANE_W
            fill, stroke, text_c = PALETTE["savings"]
            self.add(
                f'<rect x="{sx:.1f}" y="{grid_y0 + 1:.1f}" width="{sw:.1f}" height="{bottom_y - grid_y0 - 2:.1f}" '
                f'rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.2" stroke-dasharray="4,3"/>'
            )
            self.add(
                f'<line x1="{sx + sw:.1f}" y1="{grid_y0 - 12:.1f}" x2="{sx + sw:.1f}" y2="{bottom_y:.1f}" '
                f'stroke="{stroke}" stroke-width="1.3" stroke-dasharray="4,3"/>'
            )
            if sv.label:
                lfs = 11.0
                while lfs > 8.5 and est_text_width(sv.label, lfs) > sw - 6:
                    lfs -= 0.5
                self.add(
                    f'<text x="{sx + sw / 2:.1f}" y="{(grid_y0 + bottom_y) / 2 + 4:.1f}" text-anchor="middle" '
                    f'font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
                    f'font-size="{lfs:.1f}" font-weight="700" fill="{text_c}">{escape(sv.label)}</text>'
                )

        # Overlap highlight bands under blocks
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
            self.add(
                f'<line x1="{LANE_X0}" y1="{ly:.1f}" x2="{LANE_X1}" y2="{ly:.1f}" '
                f'stroke="{stroke_c}" stroke-width="{stroke_w}"/>'
            )
            self.add(
                f'<text x="{LANE_X0 - 10}" y="{ly + lane_h / 2 + 4:.1f}" text-anchor="end" '
                f'font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
                f'font-size="12" font-weight="600" fill="#2D333B">{escape(lname)}</text>'
            )
        self.add(
            f'<line x1="{LANE_X0}" y1="{bottom_y:.1f}" x2="{LANE_X1}" y2="{bottom_y:.1f}" '
            f'stroke="#D9D9D9" stroke-width="1.0"/>'
        )

        # Ghost frames drawn under solid blocks (e.g. original unchunked envelope)
        for gf in panel.ghost_frames:
            gx = LANE_X0 + gf.x * LANE_W
            gw = gf.w * LANE_W
            gy = grid_y0 + gf.lane * lane_h + 1
            gh = lane_h - 2
            fill, stroke, _ = PALETTE["ghost"]
            self.add(
                f'<rect x="{gx:.1f}" y="{gy:.1f}" width="{gw:.1f}" height="{gh:.1f}" '
                f'rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.25" stroke-dasharray="4,3" fill-opacity="0.65"/>'
            )

        # Blocks
        for blk in panel.blocks:
            bx = LANE_X0 + blk.x * LANE_W
            bw = blk.w * LANE_W
            by = grid_y0 + blk.lane * lane_h + 4
            bh = lane_h - 8
            fill, stroke, text_c = PALETTE[blk.kind]
            is_ghost = blk.kind == "ghost"
            dash_attr = ' stroke-dasharray="4,3"' if (blk.dashed or blk.kind in ("wait", "ghost")) else ""
            op_attr = ' fill-opacity="0.72"' if is_ghost else ""
            self.add(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                f'rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.25"{dash_attr}{op_attr}/>'
            )
            cx = bx + bw / 2
            fs = float(blk.font_size)
            while fs > 8.0 and est_text_width(blk.label, fs) > bw - 6:
                fs -= 0.5
            weight = "500" if is_ghost else "600"
            if blk.sub:
                sfs = min(10.0, fs - 0.5)
                while sfs > 7.5 and est_text_width(blk.sub, sfs) > bw - 6:
                    sfs -= 0.5
                self.add(
                    f'<text x="{cx:.1f}" y="{by + bh / 2 - 1:.1f}" text-anchor="middle" '
                    f'font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
                    f'font-size="{fs:.1f}" font-weight="{weight}" fill="{text_c}">{escape(blk.label)}</text>'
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
                    f'font-size="{fs:.1f}" font-weight="{weight}" fill="{text_c}">{escape(blk.label)}</text>'
                )

        # Horizontal shift arrows (ghost -> solid)
        for sh in panel.shifts:
            sx0 = LANE_X0 + sh.x0 * LANE_W + 2
            sx1 = LANE_X0 + sh.x1 * LANE_W - 2
            sy = grid_y0 + (sh.lane + 0.5) * lane_h + sh.y_offset
            self.add(
                f'<line x1="{sx0:.1f}" y1="{sy:.1f}" x2="{sx1:.1f}" y2="{sy:.1f}" '
                f'stroke="#8C959F" stroke-width="1.4" stroke-dasharray="3,2" marker-end="url(#arrow-gray)"/>'
            )
            if sh.label:
                lx = (sx0 + sx1) / 2
                lw = est_text_width(sh.label, 9.5) + 8
                self.add(
                    f'<rect x="{lx - lw / 2:.1f}" y="{sy - 15.5:.1f}" width="{lw:.1f}" height="13" '
                    f'rx="2" fill="#FFFFFF" fill-opacity="0.92"/>'
                )
                self.add(
                    f'<text x="{lx:.1f}" y="{sy - 5.5:.1f}" text-anchor="middle" '
                    f'font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
                    f'font-size="9.5" font-weight="600" fill="#59636E">{escape(sh.label)}</text>'
                )

        # Overlap badges drawn above blocks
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

        # Event signal arrows (red dashed)
        for arr in panel.events:
            ax = LANE_X0 + arr.x * LANE_W
            if arr.from_lane <= arr.to_lane:
                ay0 = grid_y0 + (arr.from_lane + 0.88) * lane_h
                ay1 = grid_y0 + (arr.to_lane + 0.14) * lane_h
            else:
                ay0 = grid_y0 + (arr.from_lane + 0.10) * lane_h
                ay1 = grid_y0 + (arr.to_lane + 0.90) * lane_h
            self.add(
                f'<line x1="{ax:.1f}" y1="{ay0:.1f}" x2="{ax:.1f}" y2="{ay1:.1f}" '
                f'stroke="#A81C24" stroke-width="1.6" stroke-dasharray="4,3" marker-end="url(#arrow-red)"/>'
            )
            ly = (ay0 + ay1) / 2 + arr.label_dy
            lw = est_text_width(arr.label, 10.0) + 10
            lx = ax + arr.label_dx
            if arr.anchor == "start":
                box_x = lx - 4
            elif arr.anchor == "end":
                box_x = lx - lw + 4
            else:
                box_x = lx - lw / 2
            self.add(
                f'<rect x="{box_x:.1f}" y="{ly - 10.5:.1f}" width="{lw:.1f}" height="14" '
                f'rx="3" fill="#FFFFFF" fill-opacity="0.94"/>'
            )
            self.add(
                f'<text x="{lx:.1f}" y="{ly + 0.2:.1f}" text-anchor="{arr.anchor}" '
                f'font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
                f'font-size="10.0" font-weight="700" fill="#A81C24">{escape(arr.label)}</text>'
            )

    def legend_bar(self, y: int = 388, items: list[tuple[str, str, bool]] | None = None) -> None:
        if items is None:
            items = [
                ("ghost", "虚线框：原始默认调度", True),
                ("efsdp", "实线块：多流错峰优化", False),
                ("event", "红线箭头：event 同步", False),
            ]
        x = LANE_X0
        for kind, text, dashed in items:
            if kind == "event":
                self.add(
                    f'<line x1="{x}" y1="{y}" x2="{x + 24}" y2="{y}" '
                    f'stroke="#A81C24" stroke-width="1.8" stroke-dasharray="4,3" marker-end="url(#arrow-red)"/>'
                )
            else:
                fill, stroke, _ = PALETTE[kind]
                dash_attr = ' stroke-dasharray="3,2"' if dashed else ""
                self.add(
                    f'<rect x="{x}" y="{y - 6}" width="22" height="12" rx="2" '
                    f'fill="{fill}" stroke="{stroke}" stroke-width="1.2"{dash_attr}/>'
                )
            self.add(
                f'<text x="{x + 30}" y="{y + 4}" '
                f'font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
                f'font-size="11.5" fill="#4A5058">{escape(text)}</text>'
            )
            x += 235 if items and len(items) == 3 and kind != "event" else 210

    def render(self) -> str:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
            f'width="{self.width}" height="{self.height}">\n'
            + "\n".join(self.parts)
            + "\n</svg>\n"
        )


def check_no_overlap(name: str, panel: Panel) -> None:
    by_lane: dict[int, list[Block]] = {}
    for b in panel.blocks:
        by_lane.setdefault(b.lane, []).append(b)
    for lane, blocks in by_lane.items():
        ordered = sorted(blocks, key=lambda b: b.x)
        for prev, curr in zip(ordered, ordered[1:]):
            if prev.x + prev.w > curr.x + 1e-6:
                raise ValueError(
                    f"{name}: lane {lane} overlap between '{prev.label}' "
                    f"[{prev.x:.3f}, {prev.x + prev.w:.3f}] and '{curr.label}' [{curr.x:.3f}, {curr.x + curr.w:.3f}]"
                )


def write_svg(
    filename: str,
    title: str,
    badge: str,
    bullets: list[str],
    panel: Panel,
    *,
    height: int = 390,
    show_legend: bool = False,
    legend_items: list[tuple[str, str, bool]] | None = None,
) -> None:
    check_no_overlap(filename, panel)
    sb = SvgBuilder(height=height)
    sb.defs()
    sb.header_chrome(title, badge, bullets)
    sb.draw_panel(panel, top_y=114, panel_h=250)
    if show_legend:
        sb.legend_bar(y=386, items=legend_items)
    content = sb.render()
    ET.fromstring(content)
    out = OUT_DIR / filename
    out.write_text(content, encoding="utf-8")
    print(f"WROTE {out} ({len(content.encode('utf-8'))} bytes)")


LANES = ["compute", "Dense FSDP", "eFSDP", "MegaMoE EP"]


def build_all() -> None:
    # 1. Forward default contention
    fwd_panel = Panel(
        title="前向稳态两层默认并发时序",
        note="同流串行预取 · 稀疏短计算窗",
        lanes=LANES,
        headers=[
            LayerHeader(0.010, 0.475, "Layer L 前向"),
            LayerHeader(0.502, 0.475, "Layer L+1 前向", divider_left=True),
        ],
        blocks=[
            Block(0, 0.010, 0.046, "compute", "QKV"),
            Block(0, 0.059, 0.086, "compute", "Attn"),
            Block(0, 0.148, 0.066, "compute", "O + SE"),
            Block(0, 0.217, 0.268, "compute", "MegaMoE_L", "无纯计算空窗"),
            Block(1, 0.010, 0.058, "dense", "L+1 Dense AG"),
            Block(2, 0.072, 0.312, "efsdp", "L+1 eFSDP AG", "超出 Attn 窗撞上 MegaMoE"),
            Block(3, 0.217, 0.268, "ep", "MegaMoE_L 融合 EP", "核内持续占用互联带宽"),
            Block(0, 0.502, 0.046, "compute", "QKV"),
            Block(0, 0.551, 0.086, "compute", "Attn"),
            Block(0, 0.640, 0.066, "compute", "O + SE"),
            Block(0, 0.709, 0.268, "compute", "MegaMoE_{L+1}", "无纯计算空窗"),
            Block(1, 0.502, 0.058, "dense", "L+2 Dense AG"),
            Block(2, 0.564, 0.312, "efsdp", "L+2 eFSDP AG", "超出 Attn 窗撞上 MegaMoE"),
            Block(3, 0.709, 0.268, "ep", "MegaMoE_{L+1} 融合 EP", "核内持续占用互联带宽"),
        ],
        overlaps=[
            OverlapBand(0.217, 0.167, "eFSDP AG 撞 MegaMoE_L", lane_start=2, lane_end=3),
            OverlapBand(0.709, 0.167, "eFSDP AG 撞 MegaMoE_{L+1}", lane_start=2, lane_end=3),
        ],
    )
    write_svg(
        "fig_megamoe_fwd_default.svg",
        "前向默认调度：eFSDP prefetch 超出短 Attention 窗口，撞击 MegaMoE 算子",
        "默认调度 · 前向",
        [
            "• 层入口立即发起下一层权重 prefetch，Dense FSDP 体积较小，通常在 Attention 前段即可完成。",
            "• 大体积 eFSDP AllGather 紧随其后启动，稀疏 Attention 窗口较短，通信耗时超出窗口直接撞上 MegaMoE。",
        ],
        fwd_panel,
    )

    # 2. Backward default contention
    bwd_panel = Panel(
        title="反向稳态两层默认并发时序",
        note="无重计算 · AG 与 RS 跨流并发",
        lanes=LANES,
        headers=[
            LayerHeader(0.010, 0.480, "Layer L 反向"),
            LayerHeader(0.498, 0.488, "Layer L-1 反向", divider_left=True),
        ],
        blocks=[
            Block(0, 0.010, 0.245, "compute", "MegaMoE_L 反向", "通算融合 · 无纯计算窗"),
            Block(0, 0.258, 0.058, "compute", "O + SE 反向"),
            Block(0, 0.319, 0.125, "compute", "Attn_L 反向", "较宽纯计算窗"),
            Block(0, 0.447, 0.043, "compute", "QKV 反向"),
            Block(1, 0.010, 0.056, "dense", "L+1 Dense RS", "跨层撞入"),
            Block(1, 0.188, 0.042, "dense", "L-1 Dense AG"),
            Block(1, 0.493, 0.056, "dense", "L Dense RS", "跨层撞入"),
            Block(2, 0.010, 0.174, "efsdp", "L-1 eFSDP AG", "入口直撞 MegaMoE"),
            Block(2, 0.258, 0.228, "efsdp", "L eFSDP RS", "随梯度就绪发射"),
            Block(3, 0.010, 0.245, "ep", "MegaMoE_L 反向融合 EP"),
            Block(0, 0.498, 0.252, "compute", "MegaMoE_{L-1} 反向", "多流并发拉长"),
            Block(0, 0.753, 0.058, "compute", "O + SE 反向"),
            Block(0, 0.814, 0.125, "compute", "Attn_{L-1} 反向", "较宽纯计算窗"),
            Block(0, 0.942, 0.043, "compute", "QKV 反向"),
            Block(1, 0.678, 0.042, "dense", "L-2 Dense AG"),
            Block(2, 0.498, 0.176, "efsdp", "L-2 eFSDP AG", "与 Dense RS 及 EP 并发"),
            Block(2, 0.753, 0.228, "efsdp", "L-1 eFSDP RS", "大专家易延续至下层"),
            Block(3, 0.498, 0.252, "ep", "MegaMoE_{L-1} 反向融合 EP"),
        ],
        overlaps=[
            OverlapBand(0.010, 0.220, "Dense RS + Bwd AG 撞 MegaMoE_L", lane_start=1, lane_end=3),
            OverlapBand(0.498, 0.222, "Dense RS + Bwd AG 撞 MegaMoE_{L-1}", lane_start=1, lane_end=3),
        ],
    )
    write_svg(
        "fig_megamoe_bwd_default.svg",
        "反向默认调度：Bwd prefetch 与跨层 Dense ReduceScatter 撞击 MegaMoE",
        "默认调度 · 反向",
        [
            "• 进入当前层反向后，下一层的 eFSDP 与 Dense prefetch 立即启动，直接贯穿 MegaMoE 反向。",
            "• 上一层末尾发起的 Dense ReduceScatter 跨入当前层入口，与 Bwd prefetch 和 MegaMoE 反向并发抢占带宽。",
        ],
        bwd_panel,
    )

    # 3. Recompute default contention
    recomp_panel = Panel(
        title="整层重计算下 Layer L 反向及进入 Layer L-1 重计算时序",
        note="单层双段融合 EP · prefetch 提前抢跑",
        lanes=LANES,
        headers=[
            LayerHeader(0.010, 0.285, "Layer L 重计算前向"),
            LayerHeader(0.300, 0.418, "Layer L 正式反向", divider_left=True),
            LayerHeader(0.724, 0.264, "Layer L-1 重计算前向", divider_left=True),
        ],
        blocks=[
            Block(0, 0.010, 0.028, "compute", "QKV"),
            Block(0, 0.041, 0.052, "compute", "Attn"),
            Block(0, 0.096, 0.038, "compute", "O+SE"),
            Block(0, 0.137, 0.158, "compute", "重计算 MegaMoE_L", "重放前向 MegaMoE"),
            Block(1, 0.010, 0.046, "dense", "L+1 Dense RS"),
            Block(1, 0.253, 0.038, "dense", "L-1 Dense AG"),
            Block(2, 0.078, 0.171, "efsdp", "L-1 eFSDP AG 抢跑", "提前执行撞重计算"),
            Block(3, 0.137, 0.158, "ep", "重计算 MegaMoE_L 融合 EP"),
            Block(0, 0.300, 0.218, "compute", "MegaMoE_L 反向", "紧接重计算第二段融合"),
            Block(0, 0.521, 0.052, "compute", "O+SE 反向"),
            Block(0, 0.576, 0.104, "compute", "Attn_L 反向", "反向纯计算窗"),
            Block(0, 0.683, 0.035, "compute", "QKV 反向"),
            Block(2, 0.521, 0.194, "efsdp", "L eFSDP RS", "随反向梯度就绪发射"),
            Block(3, 0.300, 0.218, "ep", "MegaMoE_L 反向融合 EP"),
            Block(0, 0.724, 0.028, "compute", "QKV"),
            Block(0, 0.755, 0.052, "compute", "Attn"),
            Block(0, 0.810, 0.038, "compute", "O+SE"),
            Block(0, 0.851, 0.137, "compute", "重计算 MegaMoE_{L-1}"),
            Block(1, 0.724, 0.048, "dense", "L Dense RS", "跨层进入重计算"),
            Block(2, 0.784, 0.168, "efsdp", "L-2 eFSDP AG 抢跑", "再次抢跑撞重计算"),
            Block(3, 0.851, 0.137, "ep", "重计算 MegaMoE_{L-1} EP"),
        ],
        overlaps=[
            OverlapBand(0.137, 0.154, "Bwd AG 抢跑撞重计算 MegaMoE_L", lane_start=1, lane_end=3),
            OverlapBand(0.851, 0.101, "Bwd AG 抢跑撞重计算 MegaMoE_{L-1}", lane_start=2, lane_end=3),
        ],
    )
    write_svg(
        "fig_megamoe_recomp_default.svg",
        "整层重计算默认调度：单层连续两段 MegaMoE，Bwd prefetch 提前抢跑撞车",
        "默认调度 · 重计算",
        [
            "• 开启整层重计算后，每层反向须先重放前向计算与通信，使重计算 MegaMoE 与反向 MegaMoE 连续衔接。",
            "• CPU 异步提前下发导致下一层 Bwd prefetch 提前抢跑进入重计算阶段，叠加上一层 Dense ReduceScatter 撞击 MegaMoE 算子。",
        ],
        recomp_panel,
    )

    # 4. Backward stagger optimization comparison (symmetric L & L-1 including L+1 Dense RS)
    bwd_opt_panel = Panel(
        title="反向稳态两层同刻度对比：虚线原始位置 vs 实线错峰结果",
        note="同刻度对比 · 消除 MegaMoE 并发膨胀",
        lanes=LANES,
        headers=[
            LayerHeader(0.010, 0.434, "Layer L 反向"),
            LayerHeader(0.448, 0.436, "Layer L-1 反向", divider_left=True),
            LayerHeader(0.888, 0.097, "净省耗时", divider_left=True),
        ],
        blocks=[
            # Layer L
            Block(0, 0.010, 0.180, "compute", "MegaMoE_L 反向", "独占带宽 · 无干扰"),
            Block(0, 0.193, 0.056, "compute", "O + SE 反向"),
            Block(0, 0.252, 0.148, "compute", "Attn_L 反向", "纯计算窗口"),
            Block(0, 0.403, 0.040, "compute", "QKV 反向"),
            Block(1, 0.010, 0.046, "ghost", "原 L+1 RS"),
            Block(1, 0.136, 0.040, "ghost", "原 L-1 AG"),
            Block(1, 0.193, 0.036, "dense", "L+1 RS"),
            Block(1, 0.312, 0.030, "dense", "L-1 AG"),
            Block(2, 0.010, 0.155, "ghost", "原 L-1 eFSDP AG"),
            Block(2, 0.233, 0.075, "efsdp", "L-1 eFSDP AG"),
            Block(2, 0.346, 0.098, "efsdp", "L eFSDP RS", "串行执行"),
            Block(3, 0.010, 0.180, "ep", "MegaMoE_L 反向 EP", "期间无 FSDP 流量"),
            # Layer L-1
            Block(0, 0.448, 0.180, "compute", "MegaMoE_{L-1} 反向", "独占带宽 · 无干扰"),
            Block(0, 0.631, 0.056, "compute", "O + SE 反向"),
            Block(0, 0.690, 0.148, "compute", "Attn_{L-1} 反向", "纯计算窗口"),
            Block(0, 0.841, 0.040, "compute", "QKV 反向"),
            Block(1, 0.448, 0.046, "ghost", "原 L RS"),
            Block(1, 0.574, 0.040, "ghost", "原 L-2 AG"),
            Block(1, 0.631, 0.036, "dense", "L RS"),
            Block(1, 0.750, 0.030, "dense", "L-2 AG"),
            Block(2, 0.448, 0.155, "ghost", "原 L-2 eFSDP AG"),
            Block(2, 0.671, 0.075, "efsdp", "L-2 eFSDP AG"),
            Block(2, 0.784, 0.098, "efsdp", "L-1 eFSDP RS", "串行执行"),
            Block(3, 0.448, 0.180, "ep", "MegaMoE_{L-1} 反向 EP", "期间无 FSDP 流量"),
        ],
        shifts=[
            ShiftArrow(2, 0.165, 0.233, "延后串行"),
            ShiftArrow(2, 0.603, 0.671, "延后串行"),
        ],
        events=[
            EventArrow(0.190, 3, 1, "record / wait", label_dx=-6, label_dy=2, anchor="end"),
            EventArrow(0.628, 3, 1, "record / wait", label_dx=-6, label_dy=2, anchor="end"),
        ],
        savings=[SavingsBand(0.888, 0.097, "净省撞车耗时")],
    )
    write_svg(
        "fig_megamoe_bwd_stagger_opt.svg",
        "反向多流错峰优化对比：避开 MegaMoE 执行期间，在 Attn 反向窗内串行执行",
        "多流错峰 · 反向",
        [
            "• 虚线框为原始默认调度位置，实线块为优化后执行位置，箭头标示通信向纯计算窗口的延后方向。",
            "• 跨层 Dense ReduceScatter 与 Bwd prefetch 等 MegaMoE 结束后再通过 event 依次串行执行，减少两层总耗时。",
        ],
        bwd_opt_panel,
        height=410,
        show_legend=True,
    )

    # 5. Recompute stagger optimization comparison
    recomp_opt_panel = Panel(
        title="整层重计算下同刻度对比：虚线原抢跑位置 vs 实线错峰结果",
        note="同刻度对比 · 两段 MegaMoE 无撞车",
        lanes=LANES,
        headers=[
            LayerHeader(0.010, 0.242, "Layer L 重计算前向"),
            LayerHeader(0.256, 0.378, "Layer L 正式反向", divider_left=True),
            LayerHeader(0.638, 0.237, "Layer L-1 重计算前向", divider_left=True),
            LayerHeader(0.882, 0.106, "净省耗时", divider_left=True),
        ],
        blocks=[
            # Layer L recompute forward
            Block(0, 0.010, 0.028, "compute", "QKV"),
            Block(0, 0.041, 0.052, "compute", "Attn"),
            Block(0, 0.096, 0.038, "compute", "O+SE"),
            Block(0, 0.137, 0.115, "compute", "重计算 MegaMoE_L", "无抢跑复原"),
            Block(1, 0.010, 0.042, "dense", "L+1 RS"),
            Block(1, 0.214, 0.038, "ghost", "原 AG"),
            Block(2, 0.078, 0.158, "ghost", "原 L-1 eFSDP AG 抢跑"),
            Block(3, 0.137, 0.115, "ep", "重计算 MegaMoE_L EP"),
            # Layer L true backward
            Block(0, 0.256, 0.175, "compute", "MegaMoE_L 反向", "紧接重计算 · 零干扰"),
            Block(0, 0.434, 0.052, "compute", "O+SE 反向"),
            Block(0, 0.489, 0.104, "compute", "Attn_L 反向", "纯计算黄金窗"),
            Block(0, 0.596, 0.034, "compute", "QKV 反向"),
            Block(1, 0.514, 0.028, "dense", "AG"),
            Block(2, 0.434, 0.076, "efsdp", "L-1 eFSDP AG"),
            Block(2, 0.546, 0.088, "efsdp", "L eFSDP RS", "串行执行"),
            Block(3, 0.256, 0.175, "ep", "MegaMoE_L 反向 EP"),
            # Layer L-1 recompute forward
            Block(0, 0.638, 0.028, "compute", "QKV"),
            Block(0, 0.669, 0.052, "compute", "Attn"),
            Block(0, 0.724, 0.038, "compute", "O+SE"),
            Block(0, 0.765, 0.110, "compute", "重计算 MegaMoE_{L-1}", "无抢跑复原"),
            Block(1, 0.638, 0.042, "dense", "L RS"),
            Block(2, 0.700, 0.152, "ghost", "原 L-2 eFSDP AG 抢跑"),
            Block(3, 0.765, 0.110, "ep", "重计算 MegaMoE_{L-1} EP"),
        ],
        shifts=[
            ShiftArrow(2, 0.236, 0.434, "消除抢跑 · 后移至正式反向窗"),
            ShiftArrow(2, 0.852, 0.879),
        ],
        events=[
            EventArrow(0.431, 3, 2, "record / wait", label_dx=-6, label_dy=0, anchor="end"),
        ],
        savings=[SavingsBand(0.882, 0.106, "净省重计算撞车耗时")],
    )
    write_svg(
        "fig_megamoe_recomp_stagger_opt.svg",
        "整层重计算多流错峰优化对比：消除重计算期 prefetch 抢跑，两段 MegaMoE 无干扰",
        "多流错峰 · 重计算",
        [
            "• 虚线框为原始调度中提前抢跑撞击重计算 MegaMoE 的位置，实线块为延后至正式反向窗的新位置。",
            "• 跨层 Dense RS 落入重计算前段纯计算窗，两段连续 MegaMoE 执行期间无 FSDP 抢占，显著压缩重计算耗时。",
        ],
        recomp_opt_panel,
        height=410,
        show_legend=True,
    )


    # 6. Forward fine-grained chunking optimization comparison
    fwd_chunk_panel = Panel(
        title="前向稳态两层同刻度对比：虚线原始整包并发 vs 实线小包切分结果",
        note="同刻度对比 · 压低 MegaMoE 重叠膨胀",
        lanes=LANES,
        headers=[
            LayerHeader(0.010, 0.410, "Layer L 前向"),
            LayerHeader(0.428, 0.410, "Layer L+1 前向", divider_left=True),
            LayerHeader(0.846, 0.131, "净省耗时", divider_left=True),
        ],
        ghost_frames=[
            GhostFrame(2, 0.070, 0.314),
            GhostFrame(2, 0.488, 0.314),
        ],
        blocks=[
            # Layer L
            Block(0, 0.010, 0.046, "compute", "QKV"),
            Block(0, 0.059, 0.086, "compute", "Attn"),
            Block(0, 0.148, 0.066, "compute", "O + SE"),
            Block(0, 0.217, 0.202, "compute", "MegaMoE_L", "小包并发 · 耗时明显回落"),
            Block(1, 0.010, 0.058, "dense", "L+1 Dense AG"),
            Block(2, 0.072, 0.050, "efsdp", "c1"),
            Block(2, 0.126, 0.050, "efsdp", "c2"),
            Block(2, 0.180, 0.050, "efsdp", "c3"),
            Block(2, 0.234, 0.052, "efsdp", "c4"),
            Block(2, 0.290, 0.052, "efsdp", "c5"),
            Block(2, 0.346, 0.052, "efsdp", "c6"),
            Block(3, 0.217, 0.202, "ep", "MegaMoE_L 融合 EP", "链路竞争大幅缓解"),
            # Layer L+1
            Block(0, 0.428, 0.046, "compute", "QKV"),
            Block(0, 0.477, 0.086, "compute", "Attn"),
            Block(0, 0.566, 0.066, "compute", "O + SE"),
            Block(0, 0.635, 0.202, "compute", "MegaMoE_{L+1}", "小包并发 · 耗时明显回落"),
            Block(1, 0.428, 0.058, "dense", "L+2 Dense AG"),
            Block(2, 0.490, 0.050, "efsdp", "c1"),
            Block(2, 0.544, 0.050, "efsdp", "c2"),
            Block(2, 0.598, 0.050, "efsdp", "c3"),
            Block(2, 0.652, 0.052, "efsdp", "c4"),
            Block(2, 0.708, 0.052, "efsdp", "c5"),
            Block(2, 0.764, 0.052, "efsdp", "c6"),
            Block(3, 0.635, 0.202, "ep", "MegaMoE_{L+1} 融合 EP", "链路竞争大幅缓解"),
        ],
        savings=[SavingsBand(0.846, 0.131, "净省并发膨胀耗时")],
    )
    write_svg(
        "fig_megamoe_fwd_chunking_opt.svg",
        "前向细粒度切分优化对比：FSDP 拆分为多 chunk 小包，压低 MegaMoE 耗时膨胀",
        "细粒度切分 · 前向",
        [
            "• 虚线外框为原始整包 eFSDP AllGather 位置，实线小块为切分后的多 chunk 通信，避免持续占满互联链路。",
            "• 前向重叠无法完全靠错峰避开，小包切分让 MegaMoE 及时抢到带宽，显著缩短两层总耗时。",
        ],
        fwd_chunk_panel,
        height=410,
        show_legend=True,
        legend_items=[
            ("ghost", "虚线外框：原始整包大通信", True),
            ("efsdp", "实线小块：切分后多 chunk 小包", False),
            ("savings", "绿色区域：节省的并发耗时", False),
        ],
    )


def write_dual_plane_arch_svg() -> None:
    sb = SvgBuilder(width=W, height=430)
    sb.add(
        "<defs>"
        '<marker id="arrow-green" viewBox="0 0 10 10" refX="7" refY="5" '
        'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        '<path d="M 0 1 L 8 5 L 0 9 z" fill="#4D8B68"/></marker>'
        "</defs>"
    )
    sb.header_chrome(
        "950DT 超节点 SO / SU 双平面物理隔离与调度协同架构",
        "SO / SU 双平面",
        [
            "• 将时延敏感的 MegaMoE EP 收敛在单超节点 SU 平面内，大体积 eFSDP 推向跨超节点 SO 平面，物理隔离两类主流量。",
            "• 平面感知自动分类：纯 SO 平面通信全速提前掩盖，共享 SU 平面通信叠加多流错峰与小包切分。",
        ],
    )
    font = 'font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif"'

    def draw_superpod(x0: int, title: str) -> None:
        w = 404
        sb.add(f'<rect x="{x0}" y="116" width="{w}" height="202" rx="6" fill="#F7F9FC" stroke="#7B93AC" stroke-width="1.5"/>')
        sb.add(f'<text x="{x0 + 18}" y="142" {font} font-size="14" font-weight="700" fill="#1F3A56">{escape(title)}</text>')
        sb.add(f'<text x="{x0 + w - 18}" y="142" text-anchor="end" {font} font-size="11.5" font-weight="600" fill="#5B6B7C">超节点内高速 UB 互联</text>')
        sb.add(f'<line x1="{x0 + 16}" y1="152" x2="{x0 + w - 16}" y2="152" stroke="#D2DCE6" stroke-width="1.0"/>')
        # MegaMoE EP block
        sb.add(f'<rect x="{x0 + 18}" y="166" width="{w - 36}" height="48" rx="4" fill="#F6ECD8" stroke="#B88D48" stroke-width="1.3"/>')
        sb.add(f'<text x="{x0 + w / 2:.1f}" y="187" text-anchor="middle" {font} font-size="13" font-weight="700" fill="#6B4D17">MegaMoE EP</text>')
        sb.add(f'<text x="{x0 + w / 2:.1f}" y="204" text-anchor="middle" {font} font-size="11" fill="#6B4D17">收敛在单超节点 UB 内 · 低时延独享</text>')
        # Dense FSDP / layered eFSDP block
        sb.add(f'<rect x="{x0 + 18}" y="224" width="{w - 36}" height="46" rx="4" fill="#EBEEF0" stroke="#8E99A2" stroke-width="1.3"/>')
        sb.add(f'<text x="{x0 + w / 2:.1f}" y="244" text-anchor="middle" {font} font-size="12.5" font-weight="700" fill="#2D3640">Dense FSDP / 分层 eFSDP</text>')
        sb.add(f'<text x="{x0 + w / 2:.1f}" y="261" text-anchor="middle" {font} font-size="11" fill="#4A545E">与 MegaMoE 共享 SU 链路</text>')
        # Shared SU mitigation bar
        sb.add(f'<rect x="{x0 + 18}" y="280" width="{w - 36}" height="26" rx="4" fill="#FBF2F2" stroke="#CFA0A2" stroke-width="1.15" stroke-dasharray="4,3"/>')
        sb.add(f'<text x="{x0 + w / 2:.1f}" y="297" text-anchor="middle" {font} font-size="11" font-weight="600" fill="#A81C24">启用多流错峰 + 小包切分</text>')

    draw_superpod(36, "SuperPoD 0 · SU 平面")
    draw_superpod(840, "SuperPoD 1 · SU 平面")

    # Center SO plane bridge
    sb.add('<line x1="444" y1="217" x2="494" y2="217" stroke="#4D8B68" stroke-width="2.2" marker-start="url(#arrow-green)" marker-end="url(#arrow-green)"/>')
    sb.add('<line x1="786" y1="217" x2="836" y2="217" stroke="#4D8B68" stroke-width="2.2" marker-start="url(#arrow-green)" marker-end="url(#arrow-green)"/>')
    sb.add('<rect x="498" y="150" width="284" height="134" rx="6" fill="#DCEBE3" stroke="#5E8E76" stroke-width="1.5"/>')
    sb.add(f'<text x="640" y="182" text-anchor="middle" {font} font-size="14" font-weight="700" fill="#1D4934">SO 平面 · RoCE / UBoE</text>')
    sb.add('<line x1="520" y1="194" x2="760" y2="194" stroke="#9FC2AE" stroke-width="1.0"/>')
    sb.add(f'<text x="640" y="218" text-anchor="middle" {font} font-size="12.5" font-weight="600" fill="#1D4934">跨超节点 eFSDP</text>')
    sb.add(f'<text x="640" y="236" text-anchor="middle" {font} font-size="11.5" fill="#1D4934">AllGather / ReduceScatter</text>')
    sb.add('<rect x="520" y="250" width="240" height="22" rx="11" fill="#4D8B68"/>')
    sb.add(f'<text x="640" y="265" text-anchor="middle" {font} font-size="10.5" font-weight="700" fill="#FFFFFF">与 SU 物理隔离 · 自动放行全速掩盖</text>')

    # Bottom 2 coordination cards
    cards = [
        (36, 596, "efsdp", "1. 纯 SO 平面自动放行", "跨超节点 eFSDP 与机内 SU 物理无冲突，关闭错峰与小包切分，最大化掩盖跨节点耗时"),
        (648, 596, "ep", "2. 共享 SU 平面软件协同", "与 MegaMoE 共享机内 UB 的 FSDP 流量，反向与重计算走多流错峰，前向重叠段走小包切分"),
    ]
    for cx, cw, kind, ctitle, cdesc in cards:
        fill, stroke, text_c = PALETTE[kind]
        sb.add(f'<rect x="{cx}" y="338" width="{cw}" height="68" rx="5" fill="{fill}" stroke="{stroke}" stroke-width="1.25"/>')
        sb.add(f'<text x="{cx + 16}" y="363" {font} font-size="12.5" font-weight="700" fill="{text_c}">{escape(ctitle)}</text>')
        sb.add(f'<text x="{cx + 16}" y="386" {font} font-size="11" fill="{text_c}">{escape(cdesc)}</text>')

    content = sb.render()
    ET.fromstring(content)
    out = OUT_DIR / "fig_megamoe_dual_plane_arch.svg"
    out.write_text(content, encoding="utf-8")
    print(f"WROTE {out} ({len(content.encode('utf-8'))} bytes)")


if __name__ == "__main__":
    build_all()
    write_dual_plane_arch_svg()
