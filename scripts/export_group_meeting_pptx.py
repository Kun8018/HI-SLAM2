import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE


OUT_PPTX = "GROUP_MEETING_REPORT_HI-SLAM2.pptx"
FIG_DIR = "outputs/report_figs"
os.makedirs(FIG_DIR, exist_ok=True)

# Theme palette (Academic Navy + Teal)
NAVY = RGBColor(0x1B, 0x2A, 0x4A)
TEAL = RGBColor(0x0D, 0x94, 0x88)
TEAL_LIGHT = RGBColor(0xE6, 0xF7, 0xF5)
BLUE_ACCENT = RGBColor(0x25, 0x63, 0xEB)
BLUE_LIGHT = RGBColor(0xEF, 0xF6, 0xFF)
CORAL = RGBColor(0xDC, 0x26, 0x26)
CORAL_LIGHT = RGBColor(0xFE, 0xF2, 0xF2)
AMBER = RGBColor(0xD9, 0x77, 0x06)
AMBER_LIGHT = RGBColor(0xFF, 0xFB, 0xEB)
SLATE_DARK = RGBColor(0x1E, 0x29, 0x3B)
SLATE_MID = RGBColor(0x47, 0x55, 0x69)
SLATE_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
BORDER_GRAY = RGBColor(0xCB, 0xD5, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ROW_ALT = RGBColor(0xF1, 0xF5, 0xF9)

FONT_CN = "Noto Sans CJK SC"
TOTAL_SLIDES = 11


def generate_charts():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    # Fig 1: Phase 2 Attribution + E7a on room0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.5), dpi=220)
    labels = ["B0\nBaseline", "B1a\nGT Pose", "E7a\nOurs (Mono)", "B1b\nGT Pose+Depth"]
    acc_vals = [1.60, 1.56, 1.41, 0.99]
    f1_vals = [91.14, 91.06, 92.23, 93.41]
    colors = ["#64748B", "#3B82F6", "#0D9488", "#1E293B"]

    b1 = ax1.bar(labels, acc_vals, color=colors, width=0.55)
    ax1.set_title("Accuracy (cm) ↓", fontsize=11, fontweight="bold", color="#1B2A4A")
    ax1.set_ylim(0, 1.95)
    ax1.tick_params(axis="x", labelsize=8.5)
    for bar, v in zip(b1, acc_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.04, f"{v:.2f}",
                 ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1E293B")

    b2 = ax2.bar(labels, f1_vals, color=colors, width=0.55)
    ax2.set_title("F-score (%) ↑", fontsize=11, fontweight="bold", color="#1B2A4A")
    ax2.set_ylim(89.5, 94.5)
    ax2.tick_params(axis="x", labelsize=8.5)
    for bar, v in zip(b2, f1_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.12, f"{v:.2f}%",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E293B")

    plt.tight_layout()
    fig1_path = os.path.join(FIG_DIR, "fig1_attribution.png")
    plt.savefig(fig1_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Fig 2: Single-view DA2 vs 4-view DA3 Fusion Weight Sweep
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.45), dpi=220)
    ws = [0.0, 0.5, 0.8]
    da2_acc = [1.56, 1.65, 1.77]
    da3_acc = [1.55, 1.44, 1.41]
    da2_f1 = [91.49, 91.48, 91.67]
    da3_f1 = [91.50, 91.95, 92.23]

    ax1.plot(ws, da2_acc, marker="o", linewidth=2.4, markersize=7, color="#DC2626", label="Single-view DA2 (E4b/E5)")
    ax1.plot(ws, da3_acc, marker="s", linewidth=2.4, markersize=7, color="#0D9488", label="4-view DA3 (E6/E7a)")
    ax1.axhline(1.60, color="#94A3B8", linestyle=":", linewidth=1.4, label="B0 Baseline (1.60)")
    ax1.set_title("Accuracy vs Fusion Weight (cm ↓)", fontsize=10.5, fontweight="bold", color="#1B2A4A")
    ax1.set_xlabel("Prior Fusion Weight w", fontsize=9)
    ax1.set_xticks(ws)
    ax1.set_ylim(1.32, 1.88)
    for x, y in zip(ws, da2_acc):
        ax1.text(x, y + 0.025, f"{y:.2f}", ha="center", fontsize=8.5, color="#DC2626", fontweight="bold")
    for x, y in zip(ws, da3_acc):
        ax1.text(x, y - 0.05, f"{y:.2f}", ha="center", fontsize=8.5, color="#0D9488", fontweight="bold")
    ax1.legend(fontsize=7.8, loc="upper left", frameon=True)

    ax2.plot(ws, da2_f1, marker="o", linewidth=2.4, markersize=7, color="#DC2626", label="Single-view DA2")
    ax2.plot(ws, da3_f1, marker="s", linewidth=2.4, markersize=7, color="#0D9488", label="4-view DA3")
    ax2.axhline(91.14, color="#94A3B8", linestyle=":", linewidth=1.4, label="B0 Baseline (91.14%)")
    ax2.set_title("F-score vs Fusion Weight (% ↑)", fontsize=10.5, fontweight="bold", color="#1B2A4A")
    ax2.set_xlabel("Prior Fusion Weight w", fontsize=9)
    ax2.set_xticks(ws)
    ax2.set_ylim(90.8, 92.65)
    for x, y in zip(ws, da2_f1):
        ax2.text(x, y - 0.14, f"{y:.2f}", ha="center", fontsize=8.5, color="#DC2626", fontweight="bold")
    for x, y in zip(ws, da3_f1):
        ax2.text(x, y + 0.08, f"{y:.2f}", ha="center", fontsize=8.5, color="#0D9488", fontweight="bold")
    ax2.legend(fontsize=7.8, loc="lower right", frameon=True)

    plt.tight_layout()
    fig2_path = os.path.join(FIG_DIR, "fig2_da2_vs_da3.png")
    plt.savefig(fig2_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Fig 3: Replica All 8 Scenes (B0 vs E7a)
    scenes = ["room0", "room1", "room2", "office0", "office1", "office2", "office3", "office4", "Mean"]
    b0_acc = [1.60, 1.38, 1.90, 1.50, 1.16, 2.11, 1.93, 1.96, 1.69]
    e7_acc = [1.41, 1.28, 1.56, 1.33, 0.98, 1.71, 1.79, 1.72, 1.47]
    b0_f1 = [91.14, 91.44, 89.87, 91.66, 91.37, 86.47, 87.00, 87.68, 89.58]
    e7_f1 = [92.23, 92.30, 91.24, 93.58, 93.09, 89.09, 88.13, 88.85, 91.06]

    x = np.arange(len(scenes))
    w = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 2.75), dpi=220)

    ax1.bar(x - w / 2, b0_acc, w, label="B0 (HI-SLAM2)", color="#94A3B8")
    ax1.bar(x + w / 2, e7_acc, w, label="E7a (Ours)", color="#0D9488")
    ax1.axvline(7.5, color="#CBD5E1", linestyle="--", linewidth=1)
    ax1.set_title("Replica 8 Scenes: Accuracy (cm ↓, lower is better)", fontsize=10.5, fontweight="bold", color="#1B2A4A")
    ax1.set_xticks(x)
    ax1.set_xticklabels(scenes, fontsize=8.5)
    ax1.set_ylim(0, 2.45)
    ax1.legend(fontsize=8.5, loc="upper left", ncol=2)

    ax2.bar(x - w / 2, b0_f1, w, label="B0 (HI-SLAM2)", color="#94A3B8")
    ax2.bar(x + w / 2, e7_f1, w, label="E7a (Ours)", color="#0D9488")
    ax2.axvline(7.5, color="#CBD5E1", linestyle="--", linewidth=1)
    ax2.set_title("Replica 8 Scenes: F-score (% ↑, higher is better)", fontsize=10.5, fontweight="bold", color="#1B2A4A")
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenes, fontsize=8.5)
    ax2.set_ylim(84, 95.5)
    ax2.legend(fontsize=8.5, loc="lower left", ncol=2)

    plt.tight_layout()
    fig3_path = os.path.join(FIG_DIR, "fig3_replica8.png")
    plt.savefig(fig3_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Fig 4: E2 Confidence Weighting Consistency across 3 Backbones
    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=220)
    groups = ["Omnidata\n(B0 → E2a)", "GT Pose\n(B1a → E2b)", "DA2 Prior\n(E4a → E4b)"]
    before = [91.14, 91.06, 91.04]
    after = [91.38, 91.15, 91.49]
    gx = np.arange(len(groups))
    gw = 0.32
    r1 = ax.bar(gx - gw / 2, before, gw, label="Default Unweighted Loss", color="#94A3B8")
    r2 = ax.bar(gx + gw / 2, after, gw, label="+ E2 Confidence Weighting", color="#2563EB")
    ax.set_title("E2 Consistency Across 3 Backbones (F-score % ↑)", fontsize=10.5, fontweight="bold", color="#1B2A4A")
    ax.set_xticks(gx)
    ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylim(90.5, 91.85)
    for bar, v in zip(r1, before):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", fontsize=8.5, color="#475569")
    for bar, v in zip(r2, after):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", fontsize=8.5, color="#2563EB", fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper left")
    plt.tight_layout()
    fig4_path = os.path.join(FIG_DIR, "fig4_e2_consistency.png")
    plt.savefig(fig4_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return fig1_path, fig2_path, fig3_path, fig4_path


def set_font(run, size=14, bold=False, color=SLATE_DARK, name=FONT_CN):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def add_header(slide, title, subtitle=None, page_num=None):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.95), Inches(13.333), Inches(0.06))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = TEAL
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.14), Inches(12.0), Inches(0.45))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    set_font(r, size=21.5, bold=True, color=WHITE)

    if subtitle:
        tb2 = slide.shapes.add_textbox(Inches(0.55), Inches(0.58), Inches(12.0), Inches(0.32))
        tf2 = tb2.text_frame
        tf2.margin_left = tf2.margin_top = tf2.margin_right = tf2.margin_bottom = 0
        p2 = tf2.paragraphs[0]
        r2 = p2.add_run()
        r2.text = subtitle
        set_font(r2, size=11.5, bold=False, color=RGBColor(0xCB, 0xD5, 0xE1))

    if page_num is not None:
        tb3 = slide.shapes.add_textbox(Inches(12.1), Inches(7.12), Inches(0.9), Inches(0.28))
        tf3 = tb3.text_frame
        p3 = tf3.paragraphs[0]
        p3.alignment = PP_ALIGN.RIGHT
        r3 = p3.add_run()
        r3.text = f"{page_num} / {TOTAL_SLIDES}"
        set_font(r3, size=10, color=SLATE_MID)


def add_card(slide, left, top, width, height, title=None, bullets=None, bg=SLATE_LIGHT, border=BORDER_GRAY, title_color=NAVY, font_size=12.0):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.04
    box.fill.solid()
    box.fill.fore_color.rgb = bg
    box.line.color.rgb = border
    box.line.width = Pt(1.0)

    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.18)
    tf.margin_right = Inches(0.18)
    tf.margin_top = Inches(0.12)
    tf.margin_bottom = Inches(0.10)

    first = True
    if title:
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = title
        set_font(r, size=font_size + 1.5, bold=True, color=title_color)
        p.space_after = Pt(5)
        first = False

    if bullets:
        for b in bullets:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.space_after = Pt(4.5)
            if isinstance(b, tuple):
                lead, rest = b
                r1 = p.add_run()
                r1.text = "• " + lead
                set_font(r1, size=font_size, bold=True, color=SLATE_DARK)
                r2 = p.add_run()
                r2.text = rest
                set_font(r2, size=font_size, bold=False, color=SLATE_DARK)
            else:
                r = p.add_run()
                r.text = "• " + b
                set_font(r, size=font_size, bold=False, color=SLATE_DARK)
    return box


def add_styled_table(slide, left, top, width, height, headers, rows, col_widths=None, font_size=10.0, highlight_rows=None, warn_rows=None):
    highlight_rows = highlight_rows or set()
    warn_rows = warn_rows or set()
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table

    if col_widths:
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Inches(cw)

    for c, h in enumerate(headers):
        cell = table.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c <= 1 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h
        set_font(r, size=font_size, bold=True, color=WHITE)

    for r_idx, row in enumerate(rows):
        is_hl = r_idx in highlight_rows
        is_warn = r_idx in warn_rows
        bg = TEAL_LIGHT if is_hl else (CORAL_LIGHT if is_warn else (ROW_ALT if r_idx % 2 == 1 else WHITE))
        for c, val in enumerate(row):
            cell = table.cell(r_idx + 1, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c <= 1 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            txt_color = TEAL if (is_hl and c == 0) else (CORAL if (is_warn and c == 0) else SLATE_DARK)
            set_font(r, size=font_size, bold=(is_hl or c == 0), color=txt_color)
    return table


def build_pptx():
    fig1, fig2, fig3, fig4 = generate_charts()

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # ==================== SLIDE 1: COVER ====================
    s1 = prs.slides.add_slide(blank_layout)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.15), Inches(1.1), Inches(0.1))
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.8), Inches(1.45), Inches(11.7), Inches(1.85))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "面向室内高斯重建的 HI-SLAM2\n原理拆解、瓶颈归因与全链路改进汇报"
    set_font(r, size=34, bold=True, color=WHITE)

    p2 = tf.add_paragraph()
    p2.space_before = Pt(14)
    r2 = p2.add_run()
    r2.text = "Phase 1 源码剖析与基线复现  →  Phase 2 误差归因  →  Phase 3 渐进改进 (E1–E7)  →  Phase 4 Replica 全 8 场景验证"
    set_font(r2, size=14, color=RGBColor(0x94, 0xA3, 0xB8))

    kpis = [
        ("Acc 误差降低", "-13.0%", "1.69 → 1.47 cm (8 场景均值)"),
        ("Comp 误差降低", "-10.8%", "3.53 → 3.16 cm (8 场景均值)"),
        ("F-score / 覆盖率", "+1.48%", "89.58% → 91.06% (CR +1.84%)"),
        ("Replica 全 8 场景", "8 / 8 全胜", "几何与 PSNR (+0.17 dB) 零折衷"),
    ]
    for i, (k_title, k_val, k_sub) in enumerate(kpis):
        x = 0.8 + i * 3.0
        card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(4.5), Inches(2.75), Inches(1.95))
        card.adjustments[0] = 0.08
        card.fill.solid()
        card.fill.fore_color.rgb = RGBColor(0x24, 0x38, 0x5E)
        card.line.color.rgb = TEAL
        card.line.width = Pt(1.5)
        ctf = card.text_frame
        ctf.word_wrap = True
        ctf.margin_left = ctf.margin_right = Inches(0.18)
        ctf.margin_top = Inches(0.22)
        cp1 = ctf.paragraphs[0]
        cr1 = cp1.add_run()
        cr1.text = k_title
        set_font(cr1, size=12, color=RGBColor(0xCB, 0xD5, 0xE1))
        cp2 = ctf.add_paragraph()
        cp2.space_before = Pt(6)
        cr2 = cp2.add_run()
        cr2.text = k_val
        set_font(cr2, size=26, bold=True, color=RGBColor(0x2D, 0xD4, 0xBF))
        cp3 = ctf.add_paragraph()
        cp3.space_before = Pt(6)
        cr3 = cp3.add_run()
        cr3.text = k_sub
        set_font(cr3, size=10.5, color=RGBColor(0xE2, 0xE8, 0xF0))

    # ==================== SLIDE 2: OVERVIEW ROADMAP ====================
    s2 = prs.slides.add_slide(blank_layout)
    add_header(s2, "研究主线与整体推进路线（Phase 1 → Phase 4）",
               "聚焦陌生室内场景下的几何可靠单目在线高斯重建，解决“视觉好看 ≠ 几何可靠”核心痛点", 2)

    phases = [
        ("Phase 1", "原理拆解与基线闭环", NAVY, [
            "系统梳理 HI-SLAM2 解耦架构与源码数据流",
            "定位 4 类代码级几何病灶（各向同性球、未启用 depth_reg、无差别先验信任、1/8 低分深度）",
            "跑通 Replica 基线 B0 与 TSDF/3D 几何评测（修复 10GB 显存 TSDF OOM）",
        ]),
        ("Phase 2", "控制变量误差归因", BLUE_ACCENT, [
            "工程实现 --gt_pose 与 --use_gt_depth 开关（含尺度对齐与固定位姿精修）",
            "B0 → B1a → B1b 证明：位姿误差极小 (0.20cm)，前端 1/8 深度噪声才是 36.5% 几何误差主因",
            "明确改进靶点：去噪加权 + 升级高分多视角几何先验",
        ]),
        ("Phase 3", "渐进式方法探索 (E1–E7)", TEAL, [
            "E1 负样本：强扁平化+depth_reg 伤渲染",
            "E2 深度/法线置信度加权：全指标无损提分",
            "E3 跨视角一致过滤：揭示 DROID 低频偏置天花板",
            "E4–E5 升级 DA2 + 高分融合：暴露单帧跨帧抖动",
            "E6–E7 接入 4-view DA3 融合：打破 1.5cm 天花板！",
        ]),
        ("Phase 4", "全场景泛化验证", RGBColor(0x0F, 0x76, 0x6E), [
            "完成 Replica 全部 8 个室内场景 B0 vs E7a 主实验",
            "8/8 场景 100% 胜率，Acc -13.0%、Comp -10.8%、F-score +1.48%、PSNR +0.17 dB",
            "沉淀完整可复现配置、自动化评测脚本与误差热力图",
        ]),
    ]
    for i, (tag, ptitle, col, blts) in enumerate(phases):
        x = 0.45 + i * 3.15
        hdr = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.25), Inches(2.98), Inches(0.72))
        hdr.adjustments[0] = 0.12
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = col
        hdr.line.fill.background()
        tf = hdr.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = f"{tag}：{ptitle}"
        set_font(r, size=12.5, bold=True, color=WHITE)

        add_card(s2, x, 2.08, 2.98, 4.9, bullets=blts, bg=SLATE_LIGHT, border=col, font_size=11.0)

    # ==================== SLIDE 3: PHASE 1 ARCHITECTURE & CODE DIAGNOSIS ====================
    s3 = prs.slides.add_slide(blank_layout)
    add_header(s3, "Phase 1：HI-SLAM2 源码架构拆解与几何病灶定位",
               "解耦式双腿架构：DROID-SLAM 提供位姿与深度，3DGS 后端增量建图并经 TSDF 提取表面", 3)

    # HI-SLAM2 original pipeline flow
    orig_steps = [
        ("单目 RGB 流\ndemo.py", 0.5, 1.35, 1.75, 0.9, NAVY),
        ("MotionFilter\nOmnidata 深度/法线", 2.6, 1.35, 2.1, 0.9, SLATE_MID),
        ("TrackFrontend\nDROID 1/8 光流 BA", 5.05, 1.35, 2.1, 0.9, SLATE_MID),
        ("GSBackEnd\n滑窗 map + 精修", 7.5, 1.35, 2.1, 0.9, BLUE_ACCENT),
        ("TSDF 融合\n3D Mesh 评测", 9.95, 1.35, 2.85, 0.9, NAVY),
    ]
    for txt, x, y, w_s, h_s, col in orig_steps:
        sh = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w_s), Inches(h_s))
        sh.adjustments[0] = 0.12
        sh.fill.solid()
        sh.fill.fore_color.rgb = col
        sh.line.fill.background()
        p = sh.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = txt
        set_font(r, size=11, bold=True, color=WHITE)

    for ax in [2.3, 4.75, 7.2, 9.65]:
        arr = s3.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(ax), Inches(1.66), Inches(0.25), Inches(0.25))
        arr.fill.solid()
        arr.fill.fore_color.rgb = SLATE_MID
        arr.line.fill.background()

    add_card(
        s3, 0.5, 2.55, 6.05, 4.45,
        title="从源码直接定位的 4 个几何病灶",
        bullets=[
            ("1. 1/8 低分辨率深度上采样（hi2.py / depth_video.py）：", "DROID-SLAM 仅在 42×80 分辨率求解深度并凸上采样 8 倍，物体边缘产生大量飞点，弱纹理墙面存在系统性偏置。"),
            ("2. 对先验与噪声“全图无差别信任”（slam_utils.py）：", "get_loss_mapping_rgbd 使用普通 L1 逆深度损失，get_loss_normal 对 2021 年 Omnidata 法线仅过滤 norm<0.2，边缘/冲突区错误梯度直接污染表面。"),
            ("3. 各向同性球正则与室内大平面矛盾（gs_backend.py）：", "在线 map() 中 10·mean(|s-s̄|) 强迫高斯变正球，而 color_refinement() 中无尺度正则，两阶段目标不一致。"),
            ("4. 闲置的正则与极弱的先验权重：", "slam_utils.py 中写好了 depth_reg() 但从未调用；前端 mono_depth_alpha=0.001，高分深度先验几乎未发挥作用。"),
        ],
        bg=SLATE_LIGHT, border=NAVY, font_size=11.0,
    )

    add_card(
        s3, 6.78, 2.55, 6.02, 4.45,
        title="Phase 1 基线复现与工程打通",
        bullets=[
            ("基线环境与评测闭环：", "在 RTX 3080 (10GB) 上复现 HI-SLAM2（room0, steps=4000），打通 evo_ape (ATE) + NVS (PSNR/SSIM/LPIPS) + TSDF Mesh + eval_recon.py (Acc/Comp/CR/F-score)。"),
            ("解决 10GB 显存 TSDF OOM / CPU 段错误：", "原版 tsdf_integrate.py 在 voxel=0.006、block_count=100000 下于 10GB 显存触发 Open3D Marching Cubes OOM；调整 block_count=40000 并统一 voxel_size=0.01（单场景 3.8 秒稳定出网格）。"),
            ("room0 基线 B0 基准指标：", "ATE = 0.201 cm，Acc = 1.60 cm，Comp = 3.45 cm，Comp Ratio (<5cm) = 87.20%，F-score = 91.14%，PSNR = 35.916。"),
        ],
        bg=TEAL_LIGHT, border=TEAL, font_size=11.2,
    )

    # ==================== SLIDE 4: PHASE 2 ATTRIBUTION ====================
    s4 = prs.slides.add_slide(blank_layout)
    add_header(s4, "Phase 2：控制变量误差归因（B0 → B1a → B1b）",
               "工程实现 --gt_pose 与 --use_gt_depth（含中值尺度对齐、关闭回环刚体同步与位姿微调），精准定量归因", 4)

    add_styled_table(
        s4, 0.55, 1.25, 5.75, 1.85,
        headers=["实验", "控制变量设置", "Acc↓", "Comp↓", "F-score↑", "PSNR↑"],
        rows=[
            ["B0", "HI-SLAM2 基线 (ATE 0.20cm)", "1.60", "3.45", "91.14%", "35.92"],
            ["B1a", "GT Pose + 尺度对齐 SLAM 深度", "1.56", "3.34", "91.06%", "36.46"],
            ["B1b", "GT Pose + GT 深度 (建图上限)", "0.99", "2.74", "93.41%", "36.81"],
            ["E7a", "最终改进 Ours (纯单目)", "1.41", "3.20", "92.23%", "36.06"],
        ],
        col_widths=[0.7, 2.25, 0.65, 0.7, 0.75, 0.7],
        font_size=10,
        highlight_rows={3},
    )

    add_card(
        s4, 0.55, 3.3, 5.75, 3.7,
        title="Phase 2 关键归因发现",
        bullets=[
            ("为什么要做中值尺度对齐？", "单目 SLAM 深度尺度任意；直接替换 GT Pose 而不对齐深度会导致反投影错位。我们在 hi2.py 中实现逐帧中值比例对齐，干净拆出“纯位姿误差”与“深度噪声”两层贡献。"),
            ("位姿不是主要几何瓶颈（B0 → B1a）：", "消除位姿误差后 PSNR 涨 +0.54 dB，但 Acc 仅降 0.04 cm（1.60→1.56），F-score 反略降 0.08%。"),
            ("SLAM 深度噪声贡献了 36.5% 几何误差（B1a → B1b）：", "仅将对齐 SLAM 深度换为全分辨率 GT 深度，Acc 从 1.56 cm 骤降至 0.99 cm，F-score 跃升 +2.35% —— 明确了后续所有 Phase 3 改进的主攻方向！"),
        ],
        font_size=11.2,
    )

    s4.shapes.add_picture(fig1, Inches(6.5), Inches(1.5), width=Inches(6.35))

    # ==================== SLIDE 5: PHASE 3 STEP 1 & 2 (E1, E2, E3) ====================
    s5 = prs.slides.add_slide(blank_layout)
    add_header(s5, "Phase 3（上）：Loss 探索（E1 负样本）→ 置信度加权（E2）→ 跨视角过滤（E3）",
               "由易到难逐步推进：从单帧正则试错，到跨底座 100% 稳健的置信度加权，再揭示前端低频偏置天花板", 5)

    add_card(
        s5, 0.5, 1.22, 6.25, 1.72,
        title="E1 负样本教训：Flat Scale 正则 (w=10, 含精修) + depth_reg (0.05)",
        bullets=[
            ("结果：", "Acc 1.60 → 1.70 cm、F-score 91.14% → 90.38%、PSNR 暴跌 -2.06 dB (35.92 → 33.86)、ATE 恶化 (0.201 → 0.251 cm)。"),
            ("原因：", "无方向约束的强扁平化在 4000 步全局精修中压垮细小结构与边缘高斯，破坏渲染并带偏位姿微调。"),
        ],
        bg=CORAL_LIGHT, border=CORAL, title_color=CORAL, font_size=10.8,
    )

    add_card(
        s5, 0.5, 3.1, 6.25, 2.25,
        title="E2 像素级深度/法线置信度加权（核心稳健模块）",
        bullets=[
            ("深度置信度：", "① 逆深度梯度 exp(-5||∇d⁻¹||) 抑制 1/8 上采样边缘飞点；② 尺度不变 IRLS Cauchy 权重 1/(1+(r/τ)²)（τ=max(2·median(r), 0.02)）自动压低外点。"),
            ("法线置信度：", "图像梯度边缘降权 exp(-15||∇I||²) + 渲染深度跳变掩码 + 多视角冲突门控 exp(-e_n²/2σ_n²)。"),
            ("效果（E2a vs B0）：", "全部 8 项指标无损同步变好（Acc 1.56cm, Comp 3.37cm, F1 91.38%, PSNR 36.042, ATE 0.194cm）。"),
        ],
        bg=BLUE_LIGHT, border=BLUE_ACCENT, title_color=NAVY, font_size=10.8,
    )

    add_card(
        s5, 0.5, 5.5, 6.25, 1.52,
        title="E3 滑窗跨视角一致性估计 & 初始化脏点过滤",
        bullets=[
            ("做法与结果：", "GPU 重投影计算邻帧相对深度一致率，初始化 add_next_kf 前滤除脏点 → 单目 Acc 进一步降至 1.54 cm，但仍卡在 ~1.5 cm。"),
            ("深层洞察：", "DROID 前端 BA 后的深度在弱纹理区“邻帧自洽但整体偏置”，仅靠后端筛选无法突破 ~1.5 cm，必须从源头升级先验并直接送入 3DGS！"),
        ],
        bg=SLATE_LIGHT, border=SLATE_MID, title_color=NAVY, font_size=10.6,
    )

    s5.shapes.add_picture(fig4, Inches(7.0), Inches(1.35), width=Inches(5.85))

    add_styled_table(
        s5, 7.0, 4.95, 5.85, 2.05,
        headers=["实验", "设置", "Acc↓", "Comp↓", "F-score↑", "PSNR↑"],
        rows=[
            ["B0", "基线", "1.60", "3.45", "91.14%", "35.92"],
            ["E1", "Flat+depth_reg", "1.70", "3.70", "90.38%", "33.86"],
            ["E2a", "+E2 置信度(单目)", "1.56", "3.37", "91.38%", "36.04"],
            ["E2b", "+E2 置信度(GT Pose)", "1.51", "3.30", "91.15%", "36.69"],
            ["E3a", "E2a+跨视角过滤", "1.54", "3.37", "91.30%", "35.97"],
        ],
        col_widths=[0.7, 1.95, 0.72, 0.75, 0.88, 0.85],
        font_size=9.5,
        highlight_rows={2, 3, 4},
        warn_rows={1},
    )

    # ==================== SLIDE 6: PHASE 3 STEP 3 (E4 & E5: DA2 + HIGH-RES FUSION) ====================
    s6 = prs.slides.add_slide(blank_layout)
    add_header(s6, "Phase 3（中）：先验升级（DA2）与高分辨率对齐融合（E4 → E5）",
               "将 2021 Omnidata 升级为 Depth Anything V2 Metric Indoor，并打通高分辨率深度直达 3DGS 的融合链路", 6)

    add_card(
        s6, 0.55, 1.25, 5.95, 2.65,
        title="E4：仅在前端 motion_filter.py 替换为 DA2 Metric Indoor Base",
        bullets=[
            ("E4a（仅换 DA2，默认 Loss）：", "Acc 1.61 cm、Comp 3.53 cm、F-score 91.04% —— 单纯换更强单目深度模型几乎没有收益甚至略降！"),
            ("E4b（DA2 + E2 置信度加权）：", "Acc 1.56 cm、Comp Ratio 87.65%、F-score 91.49%（再次印证 E2 稳健性）。"),
            ("关键发现：", "因前端 mono_depth_alpha = 0.001，且 gs_backend 只吃 DROID 的 1/8 分辨率 disps_up，3DGS 后端根本没直接用到高分 DA2 深度！"),
        ],
        bg=SLATE_LIGHT, border=NAVY, font_size=11.0,
    )

    add_card(
        s6, 0.55, 4.1, 5.95, 2.9,
        title="E5：打通高分辨率先验对齐融合（_fuse_slam_and_prior_depth）",
        bullets=[
            ("实现机制（hi2.py）：", "在 call_gs() 中对全分辨率先验逆深度与 DROID disps_up 做 Median+MAD 鲁棒仿射对齐，再按纹理平坦度（弱纹理墙面高权）+ 跨源一致性门控融合，同时喂给高斯初始化与深度监督。"),
            ("E5a (w=0.5) → E5b (w=0.8) 现象：", "Comp Ratio 升至 87.94% (+0.74%)、F-score 升至 91.67% (+0.53%)，但 Mean Acc 恶化至 1.65 → 1.77 cm，PSNR 降至 35.79。"),
            ("物理根因：", "单帧 DA2 缺乏跨帧多视角一致性，存在 1–2 cm 帧间非线性形变 → 引出 E6/E7 接入多视角基础模型 DA3！"),
        ],
        bg=AMBER_LIGHT, border=AMBER, font_size=11.0,
    )

    add_styled_table(
        s6, 6.75, 1.25, 6.05, 2.5,
        headers=["实验", "先验 / 融合设置", "Acc↓", "Comp↓", "CR<5cm↑", "F-score↑", "PSNR↑"],
        rows=[
            ["B0", "Omnidata (基线)", "1.60", "3.45", "87.20%", "91.14%", "35.92"],
            ["E4a", "DA2 仅前端 (默认Loss)", "1.61", "3.53", "86.97%", "91.04%", "35.90"],
            ["E4b", "DA2 仅前端 + E2", "1.56", "3.39", "87.65%", "91.49%", "36.01"],
            ["E5a", "DA2 高分融合 w=0.5", "1.65", "3.49", "87.68%", "91.48%", "35.85"],
            ["E5b", "DA2 高分融合 w=0.8", "1.77", "3.56", "87.94%", "91.67%", "35.79"],
        ],
        col_widths=[0.65, 2.0, 0.65, 0.68, 0.72, 0.72, 0.63],
        font_size=9.5,
        highlight_rows={2},
        warn_rows={3, 4},
    )

    add_card(
        s6, 6.75, 4.0, 6.05, 3.0,
        title="从 E4/E5 到 E6/E7 的逻辑跃迁（为什么一定要用多视角 DA3？）",
        bullets=[
            ("E4 证明了“通路问题”：", "只把先验放在 DROID 前端 (alpha=0.001) 是不够的，必须把对齐后的高分辨率先验直接融合进 3DGS 后端。"),
            ("E5 证明了“单帧瓶颈”：", "直接融合单帧 DA2 虽然大幅补齐了弱纹理大墙面空洞（CR 87.94%），但帧间不一致的形变会拉坏细粒度 Acc 与渲染 PSNR。"),
            ("自然导出最终方案（E6/E7）：", "用具备原生多视角一致性的 Depth Anything 3（4-view DA3-Base）替换单帧 DA2，再配合同一套高分对齐融合 + E2 置信度加权！"),
        ],
        bg=TEAL_LIGHT, border=TEAL, font_size=11.2,
    )

    # ==================== SLIDE 7: FINAL METHOD ARCHITECTURE (E7a) ====================
    s7 = prs.slides.add_slide(blank_layout)
    add_header(s7, "Phase 3（下）：最终方法架构（E7a：4-view DA3 融合 + 置信度加权 3DGS）",
               "零显存膨胀（DA3-Base bf16 峰值 1.38 GB < Omnidata 深度 1.95 GB），单张 10GB RTX 3080 流畅运行", 7)

    steps = [
        ("单目 RGB\n视频流", 0.55, 1.4, 1.5, 1.15, NAVY),
        ("DROID-SLAM\n1/8 深度 + 位姿", 2.45, 1.18, 2.05, 0.78, SLATE_MID),
        ("4-view DA3-Base\n多视角一致高分深度", 2.45, 2.15, 2.05, 0.78, TEAL),
        ("鲁棒仿射对齐\nMedian + MAD 内点", 4.9, 1.55, 2.15, 1.05, BLUE_ACCENT),
        ("纹理感知 +\n一致性门控融合", 7.45, 1.55, 2.15, 1.05, TEAL),
        ("置信度加权 3DGS\n+ TSDF Mesh", 10.0, 1.55, 2.75, 1.05, NAVY),
    ]
    for txt, x, y, w_s, h_s, col in steps:
        sh = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w_s), Inches(h_s))
        sh.adjustments[0] = 0.12
        sh.fill.solid()
        sh.fill.fore_color.rgb = col
        sh.line.fill.background()
        p = sh.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = txt
        set_font(r, size=11.5, bold=True, color=WHITE)

    for ax in [2.1, 4.55, 7.1, 9.65]:
        arr = s7.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(ax), Inches(1.92), Inches(0.3), Inches(0.28))
        arr.fill.solid()
        arr.fill.fore_color.rgb = SLATE_MID
        arr.line.fill.background()

    add_card(
        s7, 0.55, 3.25, 6.0, 3.75,
        title="核心模块一：4-view DA3-Base 高分辨率对齐融合",
        bullets=[
            ("4-view 滑窗多视角推理（motion_filter.py）：", "缓存最近 4 个关键帧拼为 (1, 4, 3, 280, 504) 输入 DA3-Base，输出多视角几何一致的高分深度，彻底消除单帧深度跨帧抖动。"),
            ("逐关键帧鲁棒仿射对齐（hi2.py）：", "用中值比例 + 2.5×MAD 内点拟合 (s, b)，避免边缘飞点拉偏尺度，严丝合缝对齐 SLAM 轨迹。"),
            ("纹理感知 + 一致性门控（w=0.8）：", "弱纹理区域高权信任 DA3，强冲突区域经 exp(-e²/2σ²) 安全退回 SLAM，同时服务于高斯初始化与深度监督。"),
        ],
        bg=TEAL_LIGHT, border=TEAL, font_size=11.3,
    )

    add_card(
        s7, 6.8, 3.25, 5.95, 3.75,
        title="核心模块二：像素级深度 / 法线置信度加权（E2）",
        bullets=[
            ("深度不连续 + IRLS Cauchy 鲁棒权重：", "同时在边缘深度跳变处降权，并对大残差外点用 1/(1+(r/τ)²) 平滑抑制，保护已收敛的多视角高斯表面。"),
            ("法线边缘降权 + 多视角冲突门控：", "弱纹理平面保持高法线约束，物体边缘与深度跳变处降权，并抑制与多视角几何严重矛盾的单目法线。"),
            ("在线位姿条件化对比（E7b/E7c）：", "也实现了将 DROID BA 位姿传入 DA3 相机编码器，实验证明无位姿条件 E7a 更快更稳（避免前端未全局 BA 的位姿抖动干扰 DA3）。"),
        ],
        bg=SLATE_LIGHT, border=BLUE_ACCENT, font_size=11.3,
    )

    # ==================== SLIDE 8: DA2 vs DA3 + E7 2x2 ABLATION ====================
    s8 = prs.slides.add_slide(blank_layout)
    add_header(s8, "Phase 3 突破性验证：单帧 DA2 vs 4-view DA3 与 2×2 因子消融",
               "相同融合框架下，仅将单帧 DA2 换为 4-view DA3，Acc 骤降 0.36 cm (1.77 → 1.41 cm)，纯单目反超 GT Pose 基线", 8)

    s8.shapes.add_picture(fig2, Inches(5.85), Inches(1.25), width=Inches(7.0))

    add_card(
        s8, 0.55, 1.25, 5.05, 5.7,
        title="2×2 消融核心结论（w=0.5/0.8 × 无/有位姿条件）",
        bullets=[
            ("单帧 DA2 vs 4-view DA3 走势完全相反：", "权重从 0.0→0.5→0.8，单帧 DA2 的 Acc 持续变差（1.56→1.65→1.77 cm）；而 4-view DA3 的 Acc 持续下降（1.55→1.44→1.41 cm），F-score 飙升至 92.23%！"),
            ("纯单目反超 GT Pose 基线：", "E7a（Acc 1.41 cm / Comp 3.20 cm / F1 92.23%）全面超越使用 GT Pose 的基线 B1a（1.56 cm / 3.34 cm / 91.06%），收回与 GT 深度上限 B1b 之间约 50% 的差距。"),
            ("无位姿条件 E7a > 在线位姿条件 E7c：", "E7a（1.41 cm / 92.23% / ATE 0.193 cm）优于 E7c（1.42 cm / 92.10% / ATE 0.196 cm），且无需二次前向推理，速度更快、架构更简洁。"),
        ],
        font_size=11.2,
    )

    # ==================== SLIDE 9: COMPLETE ROOM0 ABLATION TABLE ====================
    s9 = prs.slides.add_slide(blank_layout)
    add_header(s9, "Replica room0 全量消融汇总表（Phase 1–3 共 14 组对照）",
               "统一评测设置：steps=4000, voxel_size=0.01, weight=2.0, dist_threshold=0.05m", 9)

    add_styled_table(
        s9, 0.45, 1.18, 12.43, 5.82,
        headers=["实验", "方法设置", "ATE↓", "Acc↓", "Comp↓", "CR<5cm↑", "F-score↑", "PSNR↑", "SSIM↑", "阶段结论"],
        rows=[
            ["B0", "HI-SLAM2 基线 (Omnidata)", "0.201", "1.60", "3.45", "87.20%", "91.14%", "35.916", "0.9644", "Phase 1 基准"],
            ["B1a", "GT Pose + 对齐 SLAM 深度", "—", "1.56", "3.34", "87.28%", "91.06%", "36.455", "0.9678", "Phase 2：位姿非瓶颈"],
            ["B1b", "GT Pose + GT 深度 (上限)", "—", "0.99", "2.74", "89.48%", "93.41%", "36.814", "0.9693", "Phase 2：后端上限"],
            ["E1", "Mono + flat=10 + depth_reg=0.05", "0.251", "1.70", "3.70", "86.30%", "90.38%", "33.860", "0.9497", "负样本：强压扁损渲染"],
            ["E2a", "Mono + E2 深度/法线置信度", "0.194", "1.56", "3.37", "87.63%", "91.38%", "36.042", "0.9650", "8 项指标全部无损提升"],
            ["E2b", "GT Pose + SLAM 深度 + E2", "—", "1.51", "3.30", "87.47%", "91.15%", "36.690", "0.9686", "无位姿干扰下仍全面提分"],
            ["E3a", "E2a + 跨视角一致过滤", "0.196", "1.54", "3.37", "87.48%", "91.30%", "35.967", "0.9650", "遇 DROID 低频偏置瓶颈"],
            ["E4a", "Mono + DA2 (仅前端, 默认Loss)", "0.197", "1.61", "3.53", "86.97%", "91.04%", "35.901", "0.9640", "单换模型无增益"],
            ["E4b", "Mono + DA2 (仅前端) + E2", "0.197", "1.56", "3.39", "87.65%", "91.49%", "36.012", "0.9646", "3DGS 未直用高分深度"],
            ["E5a", "Mono + DA2 高分融合 w=0.5 + E2", "0.197", "1.65", "3.49", "87.68%", "91.48%", "35.853", "0.9632", "单帧跨帧形变伤 Acc"],
            ["E5b", "Mono + DA2 高分融合 w=0.8 + E2", "0.200", "1.77", "3.56", "87.94%", "91.67%", "35.793", "0.9619", "覆盖升但 Acc 恶化"],
            ["E6b", "Mono + 4-view DA3 融合 w=0.5 + E2", "0.196", "1.44", "3.26", "88.11%", "91.95%", "36.094", "0.9653", "突破 1.5cm，PSNR 最高"],
            ["E7a", "Mono + 4-view DA3 融合 w=0.8 + E2", "0.193", "1.41", "3.20", "88.38%", "92.23%", "36.064", "0.9651", "★ 单目综合最优"],
            ["E7c", "Mono + 位姿条件 DA3 w=0.8 + E2", "0.196", "1.42", "3.20", "88.32%", "92.10%", "36.053", "0.9648", "在线位姿略扰 DA3"],
        ],
        col_widths=[0.62, 3.45, 0.70, 0.66, 0.70, 0.86, 0.86, 0.82, 0.78, 2.98],
        font_size=8.8,
        highlight_rows={11, 12},
        warn_rows={3, 10},
    )

    # ==================== SLIDE 10: PHASE 4 REPLICA ALL 8 SCENES ====================
    s10 = prs.slides.add_slide(blank_layout)
    add_header(s10, "Phase 4：Replica 全 8 场景泛化评测主表（B0 vs E7a）",
               "8 / 8 场景 100% 胜率：Acc 平均降 13.0%，Comp 降 10.8%，Comp Ratio +1.84%，F-score +1.48%，PSNR +0.17 dB", 10)

    s10.shapes.add_picture(fig3, Inches(0.45), Inches(1.12), width=Inches(12.43))

    add_styled_table(
        s10, 0.45, 4.02, 12.43, 3.05,
        headers=["场景", "ATE (B0→E7a)↓", "Acc (cm)↓", "Comp (cm)↓", "Comp Ratio↑", "F-score↑", "PSNR↑", "LPIPS↓"],
        rows=[
            ["room0", "0.201 → 0.193", "1.60 → 1.41", "3.45 → 3.20", "87.20 → 88.38%", "91.14 → 92.23%", "35.92 → 36.06", "0.0328 → 0.0334"],
            ["room1", "0.205 → 0.200", "1.38 → 1.28", "3.06 → 2.74", "87.25 → 88.71%", "91.44 → 92.30%", "37.63 → 37.70", "0.0374 → 0.0348"],
            ["room2", "0.164 → 0.157", "1.90 → 1.56", "3.64 → 3.28", "86.45 → 87.93%", "89.87 → 91.24%", "39.20 → 39.44", "0.0290 → 0.0271"],
            ["office0", "0.205 → 0.204", "1.50 → 1.33", "2.12 → 1.80", "89.30 → 91.64%", "91.66 → 93.58%", "43.17 → 43.59", "0.0169 → 0.0146"],
            ["office1", "0.258 → 0.262", "1.16 → 0.98", "3.19 → 2.88", "86.12 → 88.17%", "91.37 → 93.09%", "44.20 → 44.29", "0.0176 → 0.0167"],
            ["office2", "0.245 → 0.246", "2.11 → 1.71", "4.32 → 3.81", "81.30 → 84.35%", "86.47 → 89.09%", "37.51 → 37.63", "0.0319 → 0.0308"],
            ["office3", "0.287 → 0.260", "1.93 → 1.79", "4.01 → 3.58", "81.77 → 83.49%", "87.00 → 88.13%", "37.36 → 37.55", "0.0298 → 0.0281"],
            ["office4", "0.313 → 0.302", "1.96 → 1.72", "4.47 → 3.95", "82.95 → 84.41%", "87.68 → 88.85%", "39.59 → 39.69", "0.0334 → 0.0317"],
            ["8 场景均值 (Δ)", "0.235 → 0.228 (-0.007)", "1.69 → 1.47 (-0.22)", "3.53 → 3.16 (-0.38)", "85.29 → 87.14% (+1.84%)", "89.58 → 91.06% (+1.48%)", "39.32 → 39.49 (+0.17)", "0.0286 → 0.0272 (-0.0015)"],
        ],
        col_widths=[1.45, 1.55, 1.48, 1.48, 1.85, 1.75, 1.42, 1.45],
        font_size=8.8,
        highlight_rows={8},
    )

    # ==================== SLIDE 11: DELIVERABLES, NEXT STEPS & Q&A ====================
    s11 = prs.slides.add_slide(blank_layout)
    add_header(s11, "工程沉淀、下一步研究计划 & 组会 Q&A 预案",
               "全部代码与配置均保持向后兼容、一键复现；下一步迈向真实复杂场景（ScanNet / ScanNet++）", 11)

    add_card(
        s11, 0.55, 1.25, 5.85, 5.75,
        title="工程沉淀 & 下一步计划",
        bullets=[
            ("已沉淀的可复现资产：", "全套可配置开关（demo.py / hi2.py / motion_filter.py / gs_backend.py / slam_utils.py）、最佳配置 replica_exp7a_da3_fuse08.yaml、自动化消融脚本与全部 8 场景误差热力图网格（.precision.ply / .recall.ply）。"),
            ("1. 真实复杂室内场景验证（ScanNet / ScanNet++）：", "验证大位姿漂移、真实弱纹理白墙、反光面与运动模糊下 E7a 的泛化能力，并定位真实场景新 Failure Case。"),
            ("2. 表面表征与抗漂移对齐：", "在 E7a 底座上探索 2DGS / 中值深度与回环非刚性面片对齐，解决薄面片在位姿漂移时的双层重影墙问题。"),
            ("3. 统一轻量先验（替换 Omnidata 法线）：", "探索从 4-view DA3 深度导出法线或接入 DSINE，彻底移除 1.95GB 旧版 Omnidata 模型。"),
        ],
        bg=SLATE_LIGHT, border=TEAL, font_size=11.2,
    )

    add_card(
        s11, 6.65, 1.25, 6.13, 5.75,
        title="组会 Q&A 预案",
        bullets=[
            ("Q1：这只是“换了个更强的预训练模型”吗？", "不是。E4a 已证明单换更强单目模型（DA2）甚至略掉点（1.60→1.61cm）；真正起效的是机制创新：① 打通多视角一致高分先验与低分 SLAM 深度的对齐门控融合；② 跨底座 100% 稳健的 E2 深度/法线置信度加权。"),
            ("Q2：引入 DA3 会不会显存爆炸或拖慢速度？", "不会。DA3-Base 在 bf16 下峰值显存仅 1.38 GB（比原 Omnidata 深度 1.95 GB 更省），单张 10GB RTX 3080 流畅跑完 2000 帧，耗时与基线持平（~5 分钟/场景）。"),
            ("Q3：为什么在线位姿条件 DA3（E7c）略逊于无位姿条件（E7a）？", "在线未做全局 BA 的局部估计位姿含轻微抖动，输入相机编码器反而引入噪声；无条件 4-view DA3 只需推理一次，更快更稳。"),
            ("Q4：为什么 E1（扁平化正则）反而大幅掉点？", "无方向约束的高权重扁平化在精修阶段压垮细小结构（PSNR 降 2 dB）；后续需配合 2DGS 法线对齐与不确定性权重。"),
        ],
        bg=TEAL_LIGHT, border=NAVY, font_size=11.0,
    )

    prs.save(OUT_PPTX)
    print(f"Saved {OUT_PPTX} with {len(prs.slides)} slides.")


if __name__ == "__main__":
    build_pptx()
