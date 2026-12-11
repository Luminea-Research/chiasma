"""Data-Driven Vector SVG Publication Figure Generator for Project Chiasma (V4).

Reads exact empirical metrics, 3,000-generation trajectories, and 95% bootstrap confidence intervals from:
  - `v4/results/holdout_v4/preregistered_truth_table_verdict.json`
  - `v4/results/holdout_v4/A01_E0_clonal.summary.json` .. `A17_E2_hebb_recomb.summary.json`

Generates nine localized (EN / DE / ZH) academic SVG figures audited for zero text collisions or card overflows:
  1. `v4/publication/figures/fig0_chiasma_design_{en,de,zh}.svg`
  2. `v4/publication/figures/fig1_deep_trajectories_{en,de,zh}.svg`
  3. `v4/publication/figures/fig2_contrasts_and_demography_{en,de,zh}.svg`
"""

from __future__ import annotations

import html
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

V4_ROOT = Path(__file__).resolve().parent.parent
HOLDOUT_DIR = V4_ROOT / "results" / "holdout_v4"
FIG_DIR = V4_ROOT / "publication" / "figures"

FONT_STACK = "Segoe UI, Microsoft YaHei, PingFang SC, Noto Sans SC, Helvetica, Arial, sans-serif"


def _estimate_text_px(text: str, font_size: float, bold: bool = False) -> float:
    w = 0.0
    for ch in text:
        if ord(ch) >= 0x2E80:
            w += font_size * 1.02
        elif ch.isupper() or ch in ("M", "W", "@", "%", "Ø", "Δ", "±", "⊗", "♀", "♂"):
            w += font_size * 0.65
        elif ch in ("i", "l", "I", "1", ".", ",", ":", ";", "·", " ", "!", "|", "(", ")", "[", "]", "/", "-", "+"):
            w += font_size * 0.33
        else:
            w += font_size * 0.54
    if bold:
        w *= 1.06
    return w


def audit_svg_no_overlaps(svg_name: str, svg_xml: str) -> None:
    root = ET.fromstring(svg_xml)
    vb = [float(v) for v in root.attrib["viewBox"].split()]
    vb_w = vb[2]

    cards = []
    for el in root.iter():
        if el.tag.endswith("rect") and el.attrib.get("data-card") == "1":
            cards.append(
                (
                    float(el.attrib["x"]),
                    float(el.attrib["y"]),
                    float(el.attrib["width"]),
                    float(el.attrib["height"]),
                )
            )

    row_spans: list[tuple[float, float, float, str]] = []
    for el in root.iter():
        if not el.tag.endswith("text"):
            continue
        txt = "".join(el.itertext()).strip()
        if not txt:
            continue
        x = float(el.attrib["x"])
        y = float(el.attrib["y"])
        fs = float(el.attrib.get("font-size", "12"))
        bold = el.attrib.get("font-weight", "") in ("600", "700", "bold")
        anchor = el.attrib.get("text-anchor", "start")
        est_w = _estimate_text_px(txt, fs, bold=bold)

        if anchor == "middle":
            x0, x1 = x - est_w / 2.0, x + est_w / 2.0
        elif anchor == "end":
            x0, x1 = x - est_w, x
        else:
            x0, x1 = x, x + est_w

        if x0 < 5 or x1 > vb_w - 5:
            raise AssertionError(f"[{svg_name}] Text '{txt}' ({x0:.1f}..{x1:.1f}) overflows viewBox width {vb_w}")

        enclosing = [
            (rx, ry, rw, rh)
            for (rx, ry, rw, rh) in cards
            if (rx - 2 <= x <= rx + rw + 2) and (ry + 4 <= y <= ry + rh + 2)
        ]
        if enclosing:
            rx, ry, rw, rh = min(enclosing, key=lambda r: r[2] * r[3])
            if x0 < rx + 4 or x1 > rx + rw - 4:
                raise AssertionError(
                    f"[{svg_name}] Text '{txt}' ({x0:.1f}..{x1:.1f}) overflows card ({rx}..{rx+rw})"
                )

        for py, px0, px1, ptxt in row_spans:
            if abs(y - py) < fs * 0.72:
                if not (x1 + 4 <= px0 or px1 + 4 <= x0):
                    raise AssertionError(
                        f"[{svg_name}] Collision at y={y}: '{ptxt}' ({px0:.1f}..{px1:.1f}) vs '{txt}' ({x0:.1f}..{x1:.1f})"
                    )
        row_spans.append((y, x0, x1, txt))


def _map_lin(val: float, vmin: float, vmax: float, p0: float, p1: float) -> float:
    return p0 + (val - vmin) / (vmax - vmin) * (p1 - p0)


def _load_arm_traj(arm_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    obj = json.loads((HOLDOUT_DIR / f"{arm_name}.summary.json").read_text(encoding="utf-8"))
    keys = [k for k in obj.keys() if isinstance(obj[k], list) and obj[k] and isinstance(obj[k][0], dict)]
    traj = sorted(obj[keys[0]], key=lambda r: int(r["generation"]))
    gens = np.array([float(r["generation"]) for r in traj], dtype=np.float64)
    means = np.array([float(r["mean_y_cg"]) for r in traj], dtype=np.float64)
    sems = np.array([float(r["sd_y_cg"]) / np.sqrt(50.0) for r in traj], dtype=np.float64)
    return gens, means, sems


def build_fig0_design(lang: str) -> str:
    T = {
        "en": {
            "title": "Figure 1 · Project Chiasma (V4): Variable-Topology Neural Substrate, Recombination Operators & Preregistered Design",
            "sub": "Executable Preregistration DOI 10.5281/zenodo.25025145 · 17 Arms × 50 Holdout Worlds (90,001–90,050) × 3,000 Generations",
            "c1_h": "A. Recurrent Neural Substrate (N_hid ≤ 64)",
            "c1_l1": "• Undistorted inputs: obs_dim = 14 egocentric channels",
            "c1_l2": "• Motor output: act_dim = 2 (forward speed, turn rate)",
            "c1_l3": "• Sparse active graph |V| ∈ [2, 64], |w| ≤ 2.50",
            "c1_l4": "• Exact duplication invariance: max Δy < 10⁻⁶ (32 steps)",
            "c1_l5": "• L = 64 Mendelian I/O subunits (μ_back ≡ 0 under pruning)",
            "c1_l6": "• Optional 3-factor fast Hebbian trace (γ_w = 0.92)",
            "c2_h": "B. Isolated Recombination & Control Operators",
            "c2_l1": "• Clonal (A01, A03, A06, A08, A16): 1-parent + mutation",
            "c2_l2": "• Aligned Fiedler Cut (A02, A04, A07, A09, A14, A17):",
            "c2_l3": "  1-parent spectral cut ψ₂ + 1-to-1 functional map π",
            "c2_l4": "• Headless-Chicken (A05): matched random donor graph",
            "c2_l5": "• Unaligned Cut (A10): index cut without map π",
            "c2_l6": "• Homologous Blend (A11): 50:50 matched weight mean",
            "c3_h": "C. Demography, Common Garden & Truth Table",
            "c3_l1": "• Dynamic Beverton–Holt pop. N_w ∈ [0, 128] (4 cells × 32)",
            "c3_l2": "• Equal k_tour = 3, cap ≤ 6 offspring, migration m = 0.06",
            "c3_l3": "• Common Garden Y_CG: single-focal assay (12 episodes,",
            "c3_l4": "  480 ticks, ΔW_fast = 0, explicit node/edge cost)",
            "c3_l5": "• Gatekeepers P1 (Fisher–Muller) & P2 (Irrev. Load):",
            "c3_l6": "  Composite IUT Wilcoxon + ordered 6-row Truth Table",
            "b_h": "Causal Isolation Across Three Preregistered Habitats (Clonal Pilot Calibration on Seeds 10,001–10,012)",
            "e0": "E0 Smooth Single-Task Control (A01–A02): Unimodal chemotaxis, DiD baseline & TOST (±0.0212)",
            "e1": "E1 Sympatric Multi-Task & Load (A03–A05, A08–A09): Nominal Γ_DF = 35.82 & L = 64 irreversible load",
            "e2": "E2 Four-Biome Structured Habitat (A06–A07, A10–A17): Operators (H3a), Mate Choice (H3b), 2× Cost (H3c), Hebb (H4)",
        },
        "de": {
            "title": "Abbildung 1 · Project Chiasma (V4): Variables rekurrentes Substrat, Rekombinationsoperatoren & Versuchsplan",
            "sub": "Ausführbare Präregistrierung DOI 10.5281/zenodo.25025145 · 17 Arme × 50 Holdout-Welten (90.001–90.050) × 3.000 Generationen",
            "c1_h": "A. Rekurrentes neuronales Substrat (N_hid ≤ 64)",
            "c1_l1": "• Unverzerrte Sensorik: obs_dim = 14 egozentrische Kanäle",
            "c1_l2": "• Motorik: act_dim = 2 (Vortrieb, Drehgeschwindigkeit)",
            "c1_l3": "• Aktiver Teilgraph |V| ∈ [2, 64], Gewichtsgrenze |w| ≤ 2,50",
            "c1_l4": "• Exakte Duplikationsinvarianz: max Δy < 10⁻⁶ (32 Schritte)",
            "c1_l5": "• L = 64 Mendelsche I/O-Untereinheiten (μ_back ≡ 0)",
            "c1_l6": "• Optionale 3-Faktor-Hebb-Plastizität (Zerfall γ_w = 0,92)",
            "c2_h": "B. Isolierte Rekombinations- & Kontrolloperatoren",
            "c2_l1": "• Klonal (A01, A03, A06, A08, A16): 1 Elternteil + Mutation",
            "c2_l2": "• Fiedler-Teilgraphenschnitt (A02, A04, A07, A09, A14, A17):",
            "c2_l3": "  Spektralschnitt ψ₂ + 1:1-Funktionszuordnung π",
            "c2_l4": "• Headless-Chicken (A05): dichte-/skalengleiches Zufallsnetz",
            "c2_l5": "• Unzugeordneter Schnitt (A10): Indexschnitt ohne π",
            "c2_l6": "• Homologe Mittelung (A11): 50:50-Gewichtsinterpolation",
            "c3_h": "C. Demografie, Common-Garden-Test & Entscheidung",
            "c3_l1": "• Variable Beverton–Holt-Dichte N_w ∈ [0, 128] (4 × 32)",
            "c3_l2": "• Einheitlich k_tour = 3, max. 6 Kinder, Migration m = 0,06",
            "c3_l3": "• Primärendpunkt Y_CG: Einzelagenten-Test (12 Episoden,",
            "c3_l4": "  480 Ticks, ΔW_fast = 0, inkl. Knoten-/Kantenkosten)",
            "c3_l5": "• Gatekeeper P1 (Fisher–Muller) & P2 (Irrev. Last):",
            "c3_l6": "  Intersection-Union-Wilcoxon + 6-Zeilen-Wahrheitstabelle",
            "b_h": "Kausale Faktorzerlegung über drei präregistrierte Habitate (Klonale Pilotkalibrierung auf 10.001–10.012)",
            "e0": "E0 Glatte Kontrollwelt (A01–A02): Unimodale Futtersuche, DiD-Referenz & TOST-Äquivalenztest (±0,0212)",
            "e1": "E1 Sympatrische Mehr-Aufgaben & Last (A03–A05, A08–A09): Nominelles Γ_DF = 35,82 & L = 64 Defektlast",
            "e2": "E2 Vier-Biom-Habitat (A06–A07, A10–A17): Operatoren (H3a), Partnerwahl (H3b), 2× Männchenkosten (H3c), Hebb (H4)",
        },
        "zh": {
            "title": "图 1 · Project Chiasma (V4)：可变拓扑循环神经网络基质、重组算子与预注册实验设计",
            "sub": "可执行预注册 DOI 10.5281/zenodo.25025145 · 17 个实验组 × 50 个保留测试世界 (90,001–90,050) × 3,000 代演化",
            "c1_h": "A. 可变拓扑循环神经网络基质 (N_hid ≤ 64)",
            "c1_l1": "• 无畸变标准感觉输入：obs_dim = 14 个自我中心通道",
            "c1_l2": "• 运动输出：act_dim = 2（前进推力与转向角速度）",
            "c1_l3": "• 稀疏激活子图 |V| ∈ [2, 64]，突触电导上限 |w| ≤ 2.50",
            "c1_l4": "• 节点复制严格功能不变性：32 步内 max Δy < 10⁻⁶",
            "c1_l5": "• L = 64 个孟德尔输入/输出转导亚基（剪枝下 μ_back ≡ 0）",
            "c1_l6": "• 可选三因子局部赫布快速权重可塑性（衰减率 γ_w = 0.92）",
            "c2_h": "B. 因果解耦的遗传重组与对照算子",
            "c2_l1": "• 克隆演化 (A01, A03, A06, A08, A16)：单亲遗传 + 同分布突变",
            "c2_l2": "• 功能匹配 Fiedler 子图交换 (A02, A04, A07, A09, A14, A17)：",
            "c2_l3": "  单亲谱分割 ψ₂ + 一对一功能特征映射 π",
            "c2_l4": "• Headless-Chicken 对照 (A05)：同拓扑同尺度随机供体图",
            "c2_l5": "• 未对齐子图交换 (A10)：无功能映射 π 的索引切割",
            "c2_l6": "• 同源权重插值 (A11)：功能匹配后的 50:50 权重均值",
            "c3_h": "C. 动态人口统计、同园测定与六行判定表",
            "c3_l1": "• 动态 Beverton–Holt 种群容量 N_w ∈ [0, 128]（4 区 × 32）",
            "c3_l2": "• 统一锦标赛 k_tour = 3、单亲上限 ≤ 6 子代、迁移率 m = 0.06",
            "c3_l3": "• 主终点 Y_CG：单焦点隔离同园测定（12 场景共 480 步，",
            "c3_l4": "  冻结快速权重 ΔW_fast = 0，计入节点与突触维持能耗）",
            "c3_l5": "• 主门控检验 P1（Fisher–Muller）与 P2（不可逆负荷）：",
            "c3_l6": "  交并集复合 Wilcoxon 检验 + 严格有序六行真值表",
            "b_h": "跨三个预注册生境的因果机制分解（基于试点世界 10,001–10,012 的盲态纯克隆校准）",
            "e0": "E0 平滑单任务对照生境 (A01–A02)：单峰趋化觅食、双重差分基准与描述性 TOST 等效检验 (±0.0212)",
            "e1": "E1 同域多任务与不可逆负荷 (A03–A05, A08–A09)：名义 Γ_DF = 35.82 与 L = 64 永久亚基不可逆负荷",
            "e2": "E2 四生物群落结构化生境 (A06–A07, A10–A17)：算子分解 (H3a)、择偶 (H3b)、雄性双倍代价 (H3c)、赫布同化 (H4)",
        },
    }[lang]

    e = html.escape
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 410" width="100%" font-family="{FONT_STACK}">',
        '  <rect x="0" y="0" width="1060" height="410" fill="#ffffff"/>',
        f'  <text x="530" y="26" text-anchor="middle" font-size="14.2" font-weight="700" fill="#0f172a">{e(T["title"])}</text>',
        f'  <text x="530" y="46" text-anchor="middle" font-size="11.4" fill="#475569">{e(T["sub"])}</text>',
    ]

    cards = [
        (16, 62, 334, 196, "#f0fdfa", "#0f766e", "c1"),
        (363, 62, 334, 196, "#eff6ff", "#1d4ed8", "c2"),
        (710, 62, 334, 196, "#fefce8", "#a16207", "c3"),
    ]
    for x, y, w, h, bg, stroke, prefix in cards:
        lines.append(f'  <rect data-card="1" x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{bg}" stroke="{stroke}" stroke-width="1.4"/>')
        lines.append(f'  <text x="{x+12}" y="{y+23}" font-size="12.0" font-weight="700" fill="{stroke}">{e(T[prefix+"_h"])}</text>')
        for idx in range(1, 7):
            ly = y + 48 + (idx - 1) * 24
            lines.append(f'  <text x="{x+12}" y="{ly}" font-size="10.2" fill="#1e293b">{e(T[f"{prefix}_l{idx}"])}</text>')

    lines.append('  <rect data-card="1" x="16" y="274" width="1028" height="122" rx="8" fill="#f8fafc" stroke="#64748b" stroke-width="1.3"/>')
    lines.append(f'  <text x="30" y="297" font-size="12.2" font-weight="700" fill="#0f172a">{e(T["b_h"])}</text>')
    badges = [
        (30, 323, "#334155", T["e0"]),
        (30, 350, "#0f766e", T["e1"]),
        (30, 377, "#1d4ed8", T["e2"]),
    ]
    for bx, by, col, txt in badges:
        lines.append(f'  <circle cx="{bx+5}" cy="{by-4}" r="4" fill="{col}"/>')
        lines.append(f'  <text x="{bx+16}" y="{by}" font-size="11.0" fill="#1e293b">{e(txt)}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def build_fig1_trajectories(lang: str) -> str:
    T = {
        "en": {
            "title": "Figure 2 · Evolutionary Trajectories Across 3,000 Generations (k = 50 Holdout Worlds, Mean ± SEM)",
            "sub": "Identical G = 0 founder checkpoints per habitat; isolated Common-Garden net energy Y_CG evaluated every 100 generations",
            "p1": "A. Sympatric Multi-Task (E1, Gatekeeper P1)",
            "p2": "B. Nearly Neutral Irreversible Load (E1-Load, P2)",
            "p3": "C. Four-Biome Operator Trajectories (E2, H3a & H4)",
            "xlab": "Generation G",
            "ylab": "Common-Garden Net Energy Y_CG",
            "l_a03": "A03 Clonal (-0.078)",
            "l_a04": "A04 Fiedler Cut (-0.319)",
            "l_a05": "A05 Headless-Chicken (-0.506)",
            "l_a08": "A08 Load Clonal (-0.462, 5/50 ext.)",
            "l_a09": "A09 Load Recomb (-0.463, 0/50 ext.)",
            "l_a16": "A16 Clonal + Hebb (-0.105)",
            "l_a06": "A06 Clonal (-0.186)",
            "l_a11": "A11 50:50 Blend (-0.246, >A07 after G=1000)",
            "l_a07": "A07 Fiedler Cut (-0.385)",
        },
        "de": {
            "title": "Abbildung 2 · Evolutionstrajektorien über 3.000 Generationen (k = 50 Holdout-Welten, Mittelwert ± SEM)",
            "sub": "Identische Gründerpopulationen bei G = 0 je Habitat; Common-Garden-Nettoenergie Y_CG alle 100 Generationen gemessen",
            "p1": "A. Sympatrische Epistase (E1, Gatekeeper P1)",
            "p2": "B. Nahezu neutrale Defektlast (E1-Last, P2)",
            "p3": "C. Rangumkehr der Operatoren in E2 (H3a & H4)",
            "xlab": "Generation G",
            "ylab": "Common-Garden-Nettoenergie Y_CG",
            "l_a03": "A03 Klonal (-0,078)",
            "l_a04": "A04 Fiedler-Schnitt (-0,319)",
            "l_a05": "A05 Headless-Chicken (-0,506)",
            "l_a08": "A08 Last klonal (-0,462; 5/50 ausgest.)",
            "l_a09": "A09 Last Schnitt (-0,463; 0/50 ausgest.)",
            "l_a16": "A16 Klonal + Hebb (-0,105)",
            "l_a06": "A06 Klonal (-0,186)",
            "l_a11": "A11 50:50-Mittelung (-0,246; >A07 ab G=1000)",
            "l_a07": "A07 Fiedler-Schnitt (-0,385)",
        },
        "zh": {
            "title": "图 2 · 跨 3,000 代演化轨迹（k = 50 个保留测试世界，均值 ± 标准误 SEM）",
            "sub": "同一生境在 G = 0 具有相同的创始种群；每 100 代进行一次隔离同园净代谢能量 Y_CG 测定",
            "p1": "A. 同域多任务生境 (E1，门控检验 P1)",
            "p2": "B. 近中性不可逆负荷 (E1-负荷，门控检验 P2)",
            "p3": "C. 四生物群落算子轨迹比较 (E2，H3a 与 H4)",
            "xlab": "演化代数 G",
            "ylab": "同园净代谢能量 Y_CG",
            "l_a03": "A03 克隆演化 (-0.078)",
            "l_a04": "A04 Fiedler 子图交换 (-0.319)",
            "l_a05": "A05 随机供体对照 (-0.506)",
            "l_a08": "A08 负荷克隆 (-0.462，5/50 灭绝)",
            "l_a09": "A09 负荷重组 (-0.463，0/50 灭绝)",
            "l_a16": "A16 克隆 + 赫布可塑性 (-0.105)",
            "l_a06": "A06 克隆演化 (-0.186)",
            "l_a11": "A11 同源权重插值 (-0.246，G>1000 反超 A07)",
            "l_a07": "A07 Fiedler 子图交换 (-0.385)",
        },
    }[lang]

    e = html.escape
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 435" width="100%" font-family="{FONT_STACK}">',
        '  <rect x="0" y="0" width="1020" height="435" fill="#ffffff"/>',
        f'  <text x="510" y="25" text-anchor="middle" font-size="14.2" font-weight="700" fill="#0f172a">{e(T["title"])}</text>',
        f'  <text x="510" y="44" text-anchor="middle" font-size="11.2" fill="#475569">{e(T["sub"])}</text>',
    ]

    panels = [
        (54, 78, 272, 230, T["p1"], [
            ("A03_E1_clonal", "#0f766e", "0", T["l_a03"]),
            ("A04_E1_recomb", "#dc2626", "0", T["l_a04"]),
            ("A05_E1_headless", "#64748b", "4,3", T["l_a05"]),
        ]),
        (372, 78, 272, 230, T["p2"], [
            ("A08_E1_rat_clonal", "#0f766e", "0", T["l_a08"]),
            ("A09_E1_rat_recomb", "#dc2626", "0", T["l_a09"]),
        ]),
        (690, 78, 272, 230, T["p3"], [
            ("A16_E2_hebb_clonal", "#059669", "4,2", T["l_a16"]),
            ("A06_E2_clonal", "#0f766e", "0", T["l_a06"]),
            ("A11_E2_blend", "#2563eb", "0", T["l_a11"]),
            ("A07_E2_recomb", "#dc2626", "0", T["l_a07"]),
        ]),
    ]

    ymin, ymax = -0.56, 0.00
    yticks = [-0.50, -0.40, -0.30, -0.20, -0.10, 0.00]
    xticks = [0, 1000, 2000, 3000]

    for px, py, pw, ph, ptitle, series in panels:
        lines.append(f'  <text x="{px + pw/2:.1f}" y="{py - 10}" text-anchor="middle" font-size="11.8" font-weight="700" fill="#0f172a">{e(ptitle)}</text>')
        lines.append(f'  <rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#cbd5e1" stroke-width="1.1"/>')

        for yt in yticks:
            yy = _map_lin(yt, ymin, ymax, py + ph, py)
            lines.append(f'  <line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
            lines.append(f'  <text x="{px-5}" y="{yy+3.5:.1f}" text-anchor="end" font-size="9.5" fill="#475569">{yt:+.2f}</text>')

        for xt in xticks:
            xx = _map_lin(float(xt), 0.0, 3000.0, px, px + pw)
            lines.append(f'  <line x1="{xx:.1f}" y1="{py+ph}" x2="{xx:.1f}" y2="{py+ph+4}" stroke="#64748b" stroke-width="1"/>')
            anchor = "start" if xt == 0 else ("end" if xt == 3000 else "middle")
            lines.append(f'  <text x="{xx:.1f}" y="{py+ph+16}" text-anchor="{anchor}" font-size="9.5" fill="#475569">{xt}</text>')

        lines.append(f'  <text x="{px + pw/2:.1f}" y="{py+ph+31}" text-anchor="middle" font-size="10.2" font-weight="600" fill="#334155">{e(T["xlab"])}</text>')

        for idx, (arm_id, color, dash, label) in enumerate(series):
            gens, means, sems = _load_arm_traj(arm_id)
            upper_pts = []
            lower_pts = []
            mid_pts = []
            for g, m, s in zip(gens, means, sems):
                xx = _map_lin(float(g), 0.0, 3000.0, px, px + pw)
                y_mid = _map_lin(float(np.clip(m, ymin, ymax)), ymin, ymax, py + ph, py)
                y_hi = _map_lin(float(np.clip(m + s, ymin, ymax)), ymin, ymax, py + ph, py)
                y_lo = _map_lin(float(np.clip(m - s, ymin, ymax)), ymin, ymax, py + ph, py)
                mid_pts.append(f"{xx:.1f},{y_mid:.1f}")
                upper_pts.append(f"{xx:.1f},{y_hi:.1f}")
                lower_pts.append(f"{xx:.1f},{y_lo:.1f}")

            poly = " ".join(upper_pts + list(reversed(lower_pts)))
            lines.append(f'  <polygon points="{poly}" fill="{color}" fill-opacity="0.13"/>')
            dash_attr = f' stroke-dasharray="{dash}"' if dash != "0" else ""
            lines.append(f'  <polyline points="{" ".join(mid_pts)}" fill="none" stroke="{color}" stroke-width="2.1"{dash_attr}/>')

            leg_y = py + ph + 50 + idx * 18
            lines.append(f'  <line x1="{px+2}" y1="{leg_y-4}" x2="{px+18}" y2="{leg_y-4}" stroke="{color}" stroke-width="2.3"{dash_attr}/>')
            lines.append(f'  <text x="{px+24}" y="{leg_y}" font-size="10.1" fill="#1e293b">{e(label)}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def build_fig2_contrasts_and_demography(lang: str) -> str:
    verdict = json.loads((HOLDOUT_DIR / "preregistered_truth_table_verdict.json").read_text(encoding="utf-8"))
    p1 = verdict["primary_gatekeepers"]["P1_sympatric_fisher_muller"]["subcontrasts"]
    p2 = verdict["primary_gatekeepers"]["P2_mullers_ratchet_net_energy"]["subcontrasts"]
    m3 = verdict["primary_gatekeepers"]["two_sided_main_contrasts_holm_m3"]
    h3a = verdict["secondary_families"]["H3a_operator_decomposition_m2"]
    h3b = verdict["secondary_families"]["H3b_anisogamy_and_mate_choice_m2"]
    h4 = verdict["secondary_families"]["H4_hebbian_baldwin_assimilation_m3"]
    arms = verdict["arm_summary_table"]

    # Note: for A11 - A07 we invert A07_vs_A11 so positive = Blend > Cut
    c_blend_gt_cut = h3a["discrete_subgraph_vs_blend_A07_vs_A11"]
    blend_diff = -float(c_blend_gt_cut["mean_diff"])
    blend_lo = -float(c_blend_gt_cut["ci95_high"])
    blend_hi = -float(c_blend_gt_cut["ci95_low"])

    T = {
        "en": {
            "title": "Figure 3 · Preregistered Paired Contrasts (95% Bootstrap CI), World Extinctions & Active Network Size (k = 50 Worlds)",
            "sub": "Truth-Table Verdict: Row 5 (Fiedler Subgraph Crossover Reduces Net Energy Below Clonal Evolution Across E0, E1, and E2)",
            "pa": "A. Paired Holdout Contrasts ΔY_CG at G_end = 3,000",
            "pb": "B. World Extinctions (/50) & Mean Active Network Nodes |V|",
            "r1": "E1 Cut − Clonal (A04−A03)",
            "r2": "E2 Cut − Clonal (A07−A06)",
            "r3": "E0 Cut − Clonal (A02−A01)",
            "r4": "Load Cut − Clonal (A09−A08)",
            "r5": "Clonal Hebb − No-Hebb (A16−A06)",
            "r6": "50:50 Blend − Cut (A11−A07)",
            "r7": "Choice A14 − A13 (confounded)",
            "r8": "E1 Cut − Headless-Chicken (A04−A05)",
            "r9": "DiD Load − E1 (floor effect)",
            "x_a": "Mean Paired Difference ΔY_CG (95% Bootstrap CI)",
            "col_arm": "Experimental Arm",
            "col_ext": "Extinct Worlds",
            "col_nodes": "Active Nodes |V| (Edges |E|)",
            "b1": "A03 E1 Clonal",
            "b2": "A04 E1 Fiedler Cut",
            "b3": "A06 E2 Clonal",
            "b4": "A07 E2 Fiedler Cut",
            "b5": "A11 E2 50:50 Blend",
            "b6": "A16 E2 Clonal + Hebb",
            "b7": "A08 Load Clonal",
            "b8": "A09 Load Recomb",
            "b9": "A13 Choice (No Recomb)",
            "b10": "A14 Choice + Recomb (1×)",
            "b11": "A15 Choice + Recomb (2× Male Cost)",
        },
        "de": {
            "title": "Abbildung 3 · Präregistrierte Kontraste (95-%-Bootstrap-CI), Weltaussterben & aktive Netzwerkgröße (k = 50 Welten)",
            "sub": "Wahrheitstabellen-Urteil: Zeile 5 (Fiedler-Teilgraphenschnitt senkt Nettoenergie gegenüber klonaler Evolution in E0, E1 und E2)",
            "pa": "A. Gepaarte Holdout-Kontraste ΔY_CG bei G_end = 3.000",
            "pb": "B. Weltaussterben (/50) & aktive Netzwerkgröße |V|",
            "r1": "E1 Schnitt − Klonal (A04−A03)",
            "r2": "E2 Schnitt − Klonal (A07−A06)",
            "r3": "E0 Schnitt − Klonal (A02−A01)",
            "r4": "Last Schnitt − Klonal (A09−A08)",
            "r5": "Klonal Hebb − ohne Hebb (A16−A06)",
            "r6": "50:50-Mittelung − Schnitt (A11−A07)",
            "r7": "Wahl A14 − A13 (konfundiert)",
            "r8": "E1 Schnitt − Headless-Chicken (A04−A05)",
            "r9": "DiD Last − E1 (Bodeneffekt)",
            "x_a": "Mittlere gepaarte Differenz ΔY_CG (95-%-CI)",
            "col_arm": "Versuchsarm",
            "col_ext": "Ausgestorben",
            "col_nodes": "Aktive Knoten |V| (Kanten |E|)",
            "b1": "A03 E1 Klonal",
            "b2": "A04 E1 Fiedler-Schnitt",
            "b3": "A06 E2 Klonal",
            "b4": "A07 E2 Fiedler-Schnitt",
            "b5": "A11 E2 50:50-Mittelung",
            "b6": "A16 E2 Klonal + Hebb",
            "b7": "A08 Last klonal",
            "b8": "A09 Last Schnitt",
            "b9": "A13 Wahl ohne Rekomb.",
            "b10": "A14 Wahl + Rekomb. (1×)",
            "b11": "A15 Wahl + Rekomb. (2× Kosten)",
        },
        "zh": {
            "title": "图 3 · 预注册配对检验效应量（95% 自举置信区间）、世界灭绝数与平均激活网络规模（k = 50 个测试世界）",
            "sub": "真值表裁决：第 5 行（Fiedler 离散子图交叉在 E0、E1 与 E2 中的同园净能量均显著低于单亲克隆演化）",
            "pa": "A. G_end = 3,000 时配对效应差值 ΔY_CG",
            "pb": "B. 世界灭绝数 (/50) 与平均激活节点数 |V|",
            "r1": "E1 子图切割 − 克隆 (A04−A03)",
            "r2": "E2 子图切割 − 克隆 (A07−A06)",
            "r3": "E0 子图切割 − 克隆 (A02−A01)",
            "r4": "负荷切割 − 克隆 (A09−A08)",
            "r5": "克隆赫布 − 无赫布 (A16−A06)",
            "r6": "同源权重插值 − 切割 (A11−A07)",
            "r7": "择偶 A14 − A13（存在计数混杂）",
            "r8": "E1 切割 − 随机供体 (A04−A05)",
            "r9": "双重差分 负荷 − E1（底线压缩）",
            "x_a": "配对均值差 ΔY_CG（95% 置信区间）",
            "col_arm": "实验组",
            "col_ext": "灭绝世界数",
            "col_nodes": "激活节点 |V|（突触 |E|）",
            "b1": "A03 E1 克隆演化",
            "b2": "A04 E1 Fiedler 切割",
            "b3": "A06 E2 克隆演化",
            "b4": "A07 E2 Fiedler 切割",
            "b5": "A11 E2 同源权重插值",
            "b6": "A16 E2 克隆 + 赫布",
            "b7": "A08 负荷克隆",
            "b8": "A09 负荷重组",
            "b9": "A13 择偶无重组",
            "b10": "A14 择偶 + 重组 (1×)",
            "b11": "A15 择偶 + 重组 (2× 代价)",
        },
    }[lang]

    e = html.escape
    e0_c = verdict["e0_smooth_control_diagnostics"]["two_sided_A02_vs_A01"]
    rows_a = [
        (T["r1"], m3["Delta_E1_A04_vs_A03"]["mean_diff"], m3["Delta_E1_A04_vs_A03"]["ci95_low"], m3["Delta_E1_A04_vs_A03"]["ci95_high"], "#dc2626", "p=3.0e-5"),
        (T["r2"], m3["Delta_E2_A07_vs_A06"]["mean_diff"], m3["Delta_E2_A07_vs_A06"]["ci95_low"], m3["Delta_E2_A07_vs_A06"]["ci95_high"], "#dc2626", "p=3.0e-5"),
        (T["r3"], e0_c["mean_diff"], e0_c["ci95_low"], e0_c["ci95_high"], "#dc2626", "p=9.8e-9"),
        (T["r4"], m3["Delta_Ratchet_A09_vs_A08"]["mean_diff"], m3["Delta_Ratchet_A09_vs_A08"]["ci95_low"], m3["Delta_Ratchet_A09_vs_A08"]["ci95_high"], "#64748b", "n.s."),
        (T["r5"], h4["clonal_hebb_vs_nohebb_A16_vs_A06"]["mean_diff"], h4["clonal_hebb_vs_nohebb_A16_vs_A06"]["ci95_low"], h4["clonal_hebb_vs_nohebb_A16_vs_A06"]["ci95_high"], "#64748b", "p_H=0.36"),
        (T["r6"], blend_diff, blend_lo, blend_hi, "#2563eb", "p_H=0.0027"),
        (T["r7"], h3b["recombination_under_choice_A14_vs_A13"]["mean_diff"], h3b["recombination_under_choice_A14_vs_A13"]["ci95_low"], h3b["recombination_under_choice_A14_vs_A13"]["ci95_high"], "#64748b", "p_H=0.0498*"),
        (T["r8"], p1["A04_gt_A05_HeadlessChicken"]["mean_diff"], p1["A04_gt_A05_HeadlessChicken"]["ci95_low"], p1["A04_gt_A05_HeadlessChicken"]["ci95_high"], "#0f766e", "50/50 wins"),
        (T["r9"], p2["DiD_Ratchet_minus_E1_gt_0"]["mean_diff"], p2["DiD_Ratchet_minus_E1_gt_0"]["ci95_low"], p2["DiD_Ratchet_minus_E1_gt_0"]["ci95_high"], "#64748b", "floor eff."),
    ]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 415" width="100%" font-family="{FONT_STACK}">',
        '  <rect x="0" y="0" width="1060" height="415" fill="#ffffff"/>',
        f'  <text x="530" y="25" text-anchor="middle" font-size="13.8" font-weight="700" fill="#0f172a">{e(T["title"])}</text>',
        f'  <text x="530" y="44" text-anchor="middle" font-size="10.8" fill="#475569">{e(T["sub"])}</text>',
    ]

    # Panel A: Forest plot
    ax0, ax1, ay0, ay1 = 272.0, 488.0, 82.0, 355.0
    vmin, vmax = -0.40, 0.40
    lines.append(f'  <text x="295" y="69" text-anchor="middle" font-size="11.8" font-weight="700" fill="#0f172a">{e(T["pa"])}</text>')
    lines.append(f'  <rect x="{ax0}" y="{ay0}" width="{ax1-ax0}" height="{ay1-ay0}" fill="#fafafa" stroke="#cbd5e1" stroke-width="1.1"/>')
    x_zero = _map_lin(0.0, vmin, vmax, ax0, ax1)
    lines.append(f'  <line x1="{x_zero:.1f}" y1="{ay0}" x2="{x_zero:.1f}" y2="{ay1}" stroke="#334155" stroke-width="1.3" stroke-dasharray="4,3"/>')

    for xt in (-0.4, -0.2, 0.0, 0.2, 0.4):
        xx = _map_lin(xt, vmin, vmax, ax0, ax1)
        lines.append(f'  <line x1="{xx:.1f}" y1="{ay1}" x2="{xx:.1f}" y2="{ay1+4}" stroke="#64748b" stroke-width="1"/>')
        lines.append(f'  <text x="{xx:.1f}" y="{ay1+17}" text-anchor="middle" font-size="9.5" fill="#475569">{xt:+.1f}</text>')
    lines.append(f'  <text x="{(ax0+ax1)/2:.1f}" y="{ay1+35}" text-anchor="middle" font-size="10.3" font-weight="600" fill="#334155">{e(T["x_a"])}</text>')

    for idx, (rlab, md, lo, hi, col, ptxt) in enumerate(rows_a):
        ry = ay0 + 19 + idx * 29.0
        lines.append(f'  <text x="{ax0-7}" y="{ry+3.5:.1f}" text-anchor="end" font-size="10.0" fill="#1e293b">{e(rlab)}</text>')
        x_lo = _map_lin(float(np.clip(lo, vmin, vmax)), vmin, vmax, ax0, ax1)
        x_hi = _map_lin(float(np.clip(hi, vmin, vmax)), vmin, vmax, ax0, ax1)
        x_md = _map_lin(float(np.clip(md, vmin, vmax)), vmin, vmax, ax0, ax1)
        lines.append(f'  <line x1="{x_lo:.1f}" y1="{ry:.1f}" x2="{x_hi:.1f}" y2="{ry:.1f}" stroke="{col}" stroke-width="2.2"/>')
        lines.append(f'  <circle cx="{x_md:.1f}" cy="{ry:.1f}" r="4.0" fill="{col}"/>')
        lines.append(f'  <text x="{ax1+6}" y="{ry+3.5:.1f}" font-size="9.6" font-weight="600" fill="{col}">{e(ptxt)}</text>')

    # Panel B: Structured Demographic & Topology Summary Table/Bars
    bx0, by0, bw, bh = 576.0, 82.0, 468.0, 298.0
    lines.append(f'  <text x="{bx0 + bw/2:.1f}" y="69" text-anchor="middle" font-size="12.0" font-weight="700" fill="#0f172a">{e(T["pb"])}</text>')
    lines.append(f'  <rect data-card="1" x="{bx0}" y="{by0}" width="{bw}" height="{bh}" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.1"/>')
    lines.append(f'  <text x="{bx0+12}" y="{by0+20}" font-size="10.2" font-weight="700" fill="#0f172a">{e(T["col_arm"])}</text>')
    lines.append(f'  <text x="{bx0+222}" y="{by0+20}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#0f172a">{e(T["col_ext"])}</text>')
    lines.append(f'  <text x="{bx0+354}" y="{by0+20}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#0f172a">{e(T["col_nodes"])}</text>')
    lines.append(f'  <line x1="{bx0+8}" y1="{by0+27}" x2="{bx0+bw-8}" y2="{by0+27}" stroke="#cbd5e1" stroke-width="1"/>')

    b_rows = [
        ("A03_E1_clonal", T["b1"], "#0f766e"),
        ("A04_E1_recomb", T["b2"], "#dc2626"),
        ("A06_E2_clonal", T["b3"], "#0f766e"),
        ("A07_E2_recomb", T["b4"], "#dc2626"),
        ("A11_E2_blend", T["b5"], "#2563eb"),
        ("A16_E2_hebb_clonal", T["b6"], "#059669"),
        ("A08_E1_rat_clonal", T["b7"], "#b45309"),
        ("A09_E1_rat_recomb", T["b8"], "#0f766e"),
        ("A13_E2_mate_nosex", T["b9"], "#b91c1c"),
        ("A14_E2_mate_1x", T["b10"], "#0f766e"),
        ("A15_E2_mate_2x", T["b11"], "#7f1d1d"),
    ]
    for idx, (aid, alab, col) in enumerate(b_rows):
        ry = by0 + 46 + idx * 23.0
        st = arms[aid]
        ext = int(st["extinct_worlds_end"])
        nodes = float(st["mean_active_nodes_end"])
        edges = float(st["mean_active_edges_end"])
        ext_col = "#b91c1c" if ext >= 5 else "#1e293b"
        ext_fw = "700" if ext >= 5 else "400"
        lines.append(f'  <text x="{bx0+12}" y="{ry:.1f}" font-size="10.0" font-weight="600" fill="{col}">{e(alab)}</text>')
        lines.append(f'  <text x="{bx0+222}" y="{ry:.1f}" text-anchor="middle" font-size="10.0" font-weight="{ext_fw}" fill="{ext_col}">{ext} / 50</text>')
        lines.append(f'  <text x="{bx0+354}" y="{ry:.1f}" text-anchor="middle" font-size="10.0" fill="#1e293b">{nodes:.1f} ({edges:.1f})</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    builders = [
        ("fig0_chiasma_design", build_fig0_design),
        ("fig1_deep_trajectories", build_fig1_trajectories),
        ("fig2_contrasts_and_demography", build_fig2_contrasts_and_demography),
    ]
    for stem, fn in builders:
        for lang in ("en", "de", "zh"):
            fname = f"{stem}_{lang}.svg"
            svg_xml = fn(lang)
            audit_svg_no_overlaps(fname, svg_xml)
            (FIG_DIR / fname).write_text(svg_xml, encoding="utf-8")
            print(f"[PASS] Generated & collision-audited -> {FIG_DIR / fname}")


if __name__ == "__main__":
    main()
