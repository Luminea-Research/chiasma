"""Standalone Academic Markdown-to-HTML & Print-PDF Compiler for Project Chiasma (V4).

Compiles `v4/publication/PAPER_EN.md`, `v4/publication/PAPER_DE.md`, and `v4/publication/PAPER_ZH.md`
into self-contained, zero-CDN HTML documents with inline vector SVGs, runs strict post-conversion
auditing (verifying zero unrendered LaTeX commands or Markdown leaks), and exports print-ready PDFs
via headless Chromium/Edge.
"""

from __future__ import annotations

import html
import re
import subprocess
from pathlib import Path

V4_ROOT = Path(__file__).resolve().parent.parent
PUB_DIR = V4_ROOT / "publication"

CSS = """
  :root {
    --ink: #111827;
    --muted: #4b5563;
    --accent: #0f766e;
    --border: #d1d5db;
    --bg-code: #f8fafc;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 36px 24px 64px;
    background: #f3f4f6;
    color: var(--ink);
    font-family: Georgia, "Times New Roman", "Noto Serif SC", "Source Han Serif SC", "Microsoft YaHei", "PingFang SC", serif;
    line-height: 1.64;
    font-size: 15.5px;
  }
  .paper {
    max-width: 1040px;
    margin: 0 auto;
    background: #ffffff;
    padding: 48px 56px;
    border: 1px solid #e5e7eb;
    box-shadow: 0 8px 28px rgba(15, 23, 42, 0.06);
  }
  h1 {
    font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", "Noto Sans SC", Helvetica, Arial, sans-serif;
    font-size: 22.5px;
    line-height: 1.30;
    margin: 0 0 12px;
    color: #0f172a;
  }
  h2 {
    font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", "Noto Sans SC", Helvetica, Arial, sans-serif;
    font-size: 18px;
    margin: 28px 0 10px;
    padding-bottom: 4px;
    border-bottom: 1.5px solid #e2e8f0;
    color: #0f172a;
  }
  h3 {
    font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", "Noto Sans SC", Helvetica, Arial, sans-serif;
    font-size: 15.5px;
    margin: 20px 0 8px;
    color: #1e293b;
  }
  h4 {
    font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", "Noto Sans SC", Helvetica, Arial, sans-serif;
    font-size: 14px;
    margin: 15px 0 6px;
    color: #334155;
  }
  p { margin: 9px 0; text-align: justify; }
  ul, ol { margin: 9px 0 13px 24px; padding: 0; }
  li { margin: 5px 0; }
  hr { border: none; border-top: 1px solid var(--border); margin: 22px 0; }
  code {
    font-family: Consolas, "Cascadia Mono", Menlo, monospace;
    font-size: 0.87em;
    background: #f1f5f9;
    padding: 1px 5px;
    border-radius: 4px;
  }
  pre {
    background: var(--bg-code);
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 12px 15px;
    overflow-x: auto;
    font-size: 13px;
    line-height: 1.48;
  }
  pre code { background: transparent; padding: 0; }
  table {
    width: 100%;
    border-collapse: collapse;
    margin: 15px 0;
    font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", "Noto Sans SC", Helvetica, Arial, sans-serif;
    font-size: 12.2px;
    line-height: 1.42;
  }
  thead { display: table-header-group; }
  tr { page-break-inside: avoid; break-inside: avoid; }
  th, td {
    border: 1px solid #cbd5e1;
    padding: 6px 8px;
    vertical-align: top;
  }
  th {
    background: #f1f5f9;
    font-weight: 700;
    color: #0f172a;
  }
  tr:nth-child(even) td { background: #fafafa; }
  .math-display {
    text-align: center;
    margin: 13px 0;
    font-size: 15px;
    page-break-inside: avoid;
    break-inside: avoid;
  }
  .figure-box {
    margin: 20px 0;
    text-align: center;
    page-break-inside: avoid;
    break-inside: avoid;
  }
  .figure-box svg {
    width: 100%;
    max-width: 100%;
    height: auto;
    display: block;
    border-radius: 8px;
  }
  .figure-caption {
    font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", "Noto Sans SC", Helvetica, Arial, sans-serif;
    font-size: 12px;
    color: var(--muted);
    margin-top: 6px;
    text-align: left;
    line-height: 1.45;
  }
  .print-banner {
    max-width: 1040px;
    margin: 0 auto 12px;
    font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", "Noto Sans SC", Helvetica, Arial, sans-serif;
    font-size: 12.5px;
    color: #475569;
    display: flex;
    justify-content: space-between;
  }
  @media print {
    @page { size: A4; margin: 14mm 13mm; }
    body { background: #ffffff; padding: 0; font-size: 9.8pt; line-height: 1.52; }
    .paper { box-shadow: none; border: none; padding: 0; max-width: 100%; }
    .print-banner { display: none; }
    h1, h2, h3, h4 { page-break-after: avoid; break-after: avoid; }
    pre, .figure-box, .math-display { page-break-inside: avoid; break-inside: avoid; }
    table { page-break-inside: auto; break-inside: auto; font-size: 8.3pt; }
  }
"""

LATEX_COMMANDS: dict[str, str] = {
    "times": "×",
    "otimes": "⊗",
    "oplus": "⊕",
    "odot": "⊙",
    "propto": "∝",
    "approx": "≈",
    "sim": "∼",
    "simeq": "≃",
    "equiv": "≡",
    "cong": "≅",
    "le": "≤",
    "leq": "≤",
    "ge": "≥",
    "geq": "≥",
    "neq": "≠",
    "ne": "≠",
    "ll": "≪",
    "gg": "≫",
    "pm": "±",
    "mp": "∓",
    "to": "→",
    "rightarrow": "→",
    "leftarrow": "←",
    "leftrightarrow": "↔",
    "Rightarrow": "⇒",
    "Leftrightarrow": "⇔",
    "iff": "⟺",
    "implies": "⟹",
    "uparrow": "↑",
    "downarrow": "↓",
    "mapsto": "↦",
    "dots": "…",
    "ldots": "…",
    "cdots": "⋯",
    "cdot": "·",
    "bullet": "•",
    "circ": "∘",
    "star": "⋆",
    "ast": "∗",
    "land": "∧",
    "lor": "∨",
    "lnot": "¬",
    "neg": "¬",
    "sum": "∑",
    "prod": "∏",
    "int": "∫",
    "in": "∈",
    "notin": "∉",
    "subset": "⊂",
    "subseteq": "⊆",
    "cup": "∪",
    "cap": "∩",
    "emptyset": "∅",
    "forall": "∀",
    "exists": "∃",
    "nabla": "∇",
    "partial": "∂",
    "infty": "∞",
    "top": "⊤",
    "bot": "⊥",
    "perp": "⊥",
    "langle": "⟨",
    "rangle": "⟩",
    "lfloor": "⌊",
    "rfloor": "⌋",
    "lceil": "⌈",
    "rceil": "⌉",
    "mid": "|",
    "lvert": "|",
    "rvert": "|",
    "lVert": "‖",
    "rVert": "‖",
    "Vert": "‖",
    "ell": "ℓ",
    "left": "",
    "right": "",
    "bigl": "",
    "bigr": "",
    "Bigl": "",
    "Bigr": "",
    "biggl": "",
    "biggr": "",
    "big": "",
    "Big": "",
    "quad": "  ",
    "qquad": "    ",
    "max": '<span style="font-style:normal">max</span>',
    "min": '<span style="font-style:normal">min</span>',
    "arg": '<span style="font-style:normal">arg</span>',
    "sup": '<span style="font-style:normal">sup</span>',
    "inf": '<span style="font-style:normal">inf</span>',
    "cos": '<span style="font-style:normal">cos</span>',
    "sin": '<span style="font-style:normal">sin</span>',
    "tan": '<span style="font-style:normal">tan</span>',
    "tanh": '<span style="font-style:normal">tanh</span>',
    "exp": '<span style="font-style:normal">exp</span>',
    "log": '<span style="font-style:normal">log</span>',
    "ln": '<span style="font-style:normal">ln</span>',
    "det": '<span style="font-style:normal">det</span>',
    "diag": '<span style="font-style:normal">diag</span>',
    "sign": '<span style="font-style:normal">sign</span>',
    "std": '<span style="font-style:normal">std</span>',
    "Var": '<span style="font-style:normal">Var</span>',
    "Cov": '<span style="font-style:normal">Cov</span>',
    "Delta": "Δ",
    "Sigma": "Σ",
    "Gamma": "Γ",
    "Lambda": "Λ",
    "Theta": "Θ",
    "Pi": "Π",
    "Xi": "Ξ",
    "Upsilon": "Υ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "vartheta": "ϑ",
    "iota": "ι",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "pi": "π",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "upsilon": "υ",
    "phi": "φ",
    "varphi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
}


def _apply_braced_macros(expr: str) -> str:
    atom = r"(?:[^{}]|\{[^{}]*\})*"
    for _ in range(5):
        prev = expr
        expr = re.sub(rf"\\hat\{{({atom})\}}", r"<span>\1&#770;</span>", expr)
        expr = re.sub(rf"\\tilde\{{({atom})\}}", r"<span>\1&#771;</span>", expr)
        expr = re.sub(rf"\\bar\{{({atom})\}}", r"<span>\1&#772;</span>", expr)
        expr = re.sub(rf"\\overline\{{({atom})\}}", r'<span style="text-decoration:overline">\1</span>', expr)
        expr = re.sub(rf"\\vec\{{({atom})\}}", r"<span>\1&#8407;</span>", expr)
        expr = re.sub(rf"\\dot\{{({atom})\}}", r"<span>\1&#775;</span>", expr)
        expr = re.sub(rf"\\mathbf\{{({atom})\}}", r"<b>\1</b>", expr)
        expr = re.sub(rf"\\boldsymbol\{{({atom})\}}", r"<b>\1</b>", expr)
        expr = re.sub(rf"\\mathcal\{{({atom})\}}", r"<i><b>\1</b></i>", expr)
        expr = re.sub(rf"\\mathbb\{{({atom})\}}", r"<b>\1</b>", expr)
        expr = re.sub(rf"\\mathrm\{{({atom})\}}", r'<span style="font-style:normal">\1</span>', expr)
        expr = re.sub(rf"\\operatorname\{{({atom})\}}", r'<span style="font-style:normal">\1</span>', expr)
        expr = re.sub(rf"\\text\{{({atom})\}}", r'<span style="font-style:normal">\1</span>', expr)
        expr = re.sub(rf"\\textit\{{({atom})\}}", r"<i>\1</i>", expr)
        expr = re.sub(rf"\\textbf\{{({atom})\}}", r"<b>\1</b>", expr)
        expr = re.sub(rf"\\sqrt\{{({atom})\}}", r"√(\1)", expr)
        expr = re.sub(rf"\\frac\{{({atom})\}}\{{({atom})\}}", r"(\1)/(\2)", expr)
        if expr == prev:
            break
    return expr


def _format_inline(txt: str) -> str:
    codes: list[str] = []

    def _save_code(m: re.Match) -> str:
        codes.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{len(codes) - 1}\x00"

    txt = re.sub(r"`([^`]+)`", _save_code, txt)
    txt = txt.replace(r"\$", "\x00DOLLAR\x00")
    txt = txt.replace("<br>", "\x00BR\x00")
    txt = html.escape(txt)
    txt = txt.replace("\x00BR\x00", "<br>")

    def _fmt_math(m: re.Match) -> str:
        expr = m.group(1)
        expr = expr.replace(r"\_", "\x00USC\x00")
        expr = expr.replace(r"\|", "‖")
        expr = expr.replace(r"\%", "%")
        expr = expr.replace(r"\{", "\x00LBRACE\x00")
        expr = expr.replace(r"\}", "\x00RBRACE\x00")
        expr = expr.replace(r"\;", " ")
        expr = expr.replace(r"\,", " ")
        expr = expr.replace(r"\:", " ")
        expr = expr.replace(r"\!", "")

        expr = _apply_braced_macros(expr)

        def _replace_cmd(cm: re.Match) -> str:
            cmd = cm.group(1)
            if cmd not in LATEX_COMMANDS:
                raise ValueError(f"Unsupported LaTeX command '\\{cmd}' in math expression: {m.group(0)}")
            return LATEX_COMMANDS[cmd]

        expr = re.sub(r"\\([A-Za-z]+)", _replace_cmd, expr)

        atom = r"[^{}]*"
        for _ in range(3):
            prev_e = expr
            expr = re.sub(rf"_\{{({atom})\}}", r"<sub>\1</sub>", expr)
            expr = re.sub(r"_([A-Za-z0-9α-ωΑ-Ω])", r"<sub>\1</sub>", expr)
            expr = re.sub(rf"\^\{{({atom})\}}", r"<sup>\1</sup>", expr)
            expr = re.sub(r"\^([A-Za-z0-9\-\+⊤⊥∗′∘⋆])", r"<sup>\1</sup>", expr)
            if expr == prev_e:
                break

        expr = expr.replace("\x00LBRACE\x00", "{")
        expr = expr.replace("\x00RBRACE\x00", "}")
        expr = expr.replace("\x00USC\x00", "_")
        return f"<i>{expr}</i>"

    txt = re.sub(r"\$([^$]+)\$", _fmt_math, txt)
    txt = re.sub(r"\[([^\]]+)\]\((https?://[^\)]+)\)", r'<a href="\2">\1</a>', txt)
    txt = re.sub(r"\*\*\*([^*]+)\*\*\*", r"<strong><em>\1</em></strong>", txt)
    txt = re.sub(r"\*\*((?:(?!\*\*).)+?)\*\*", r"<strong>\1</strong>", txt)
    txt = re.sub(r"(?<![A-Za-z0-9_*])\*([^*\s][^*]*?)\*(?![*])", r"<em>\1</em>", txt)
    txt = txt.replace("\x00DOLLAR\x00", "$")

    for idx, c_html in enumerate(codes):
        txt = txt.replace(f"\x00CODE{idx}\x00", c_html)
    return txt


def _audit_rendered_html(body_html: str, lang_code: str) -> None:
    assert "![" not in body_html, f"Unrendered Markdown image in {lang_code}"
    assert "**" not in body_html, f"Unrendered bold Markdown in {lang_code}"

    stripped = re.sub(r"<pre>.*?</pre>", "", body_html, flags=re.DOTALL)
    stripped = re.sub(r"<code>.*?</code>", "", stripped, flags=re.DOTALL)
    stripped = re.sub(r"<svg.*?</svg>", "", stripped, flags=re.DOTALL)

    leaked_tex = re.findall(r"\\[A-Za-z]+", stripped)
    assert not leaked_tex, f"Unrendered LaTeX command(s) in {lang_code}: {leaked_tex[:5]}"
    leaked_ital = re.findall(r"\*[^*\n]{1,60}\*", stripped)
    assert not leaked_ital, f"Unrendered Markdown emphasis in {lang_code}: {leaked_ital[:5]}"
    assert "##" not in stripped, f"Unrendered Markdown heading '##' in {lang_code}"
    assert "$$" not in stripped, f"Unrendered display math '$$' in {lang_code}"


def convert_md_to_html(md_text: str, lang_code: str, title_hint: str) -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        ln = lines[i]
        stripped = ln.strip()

        if not stripped:
            i += 1
            continue
        if stripped == "---":
            out.append("<hr>")
            i += 1
            continue
        if stripped.startswith("```"):
            i += 1
            code_lines = []
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            out.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")
            continue
        if stripped.startswith("$$"):
            math_lines = []
            if stripped != "$$" and stripped.endswith("$$") and len(stripped) > 4:
                math_lines.append(stripped[2:-2])
                i += 1
            else:
                i += 1
                while i < n and not lines[i].strip().startswith("$$"):
                    math_lines.append(lines[i].strip())
                    i += 1
                i += 1
            rendered = _format_inline("$" + " ".join(math_lines) + "$")
            out.append(f'<div class="math-display">{rendered}</div>')
            continue

        m_img = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
        if m_img:
            alt, rel_path = m_img.group(1), m_img.group(2)
            svg_path = PUB_DIR / rel_path
            if not svg_path.exists():
                raise FileNotFoundError(f"Referenced SVG figure missing: {svg_path}")
            svg_raw = svg_path.read_text(encoding="utf-8")
            out.append(f'<div class="figure-box">{svg_raw}<div class="figure-caption">{html.escape(alt)}</div></div>')
            i += 1
            continue

        if stripped.startswith("##### "):
            out.append(f"<h4>{_format_inline(stripped[6:])}</h4>")
            i += 1
            continue
        if stripped.startswith("#### "):
            out.append(f"<h4>{_format_inline(stripped[5:])}</h4>")
            i += 1
            continue
        if stripped.startswith("### "):
            out.append(f"<h3>{_format_inline(stripped[4:])}</h3>")
            i += 1
            continue
        if stripped.startswith("## "):
            out.append(f"<h2>{_format_inline(stripped[3:])}</h2>")
            i += 1
            continue
        if stripped.startswith("# "):
            out.append(f"<h1>{_format_inline(stripped[2:])}</h1>")
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|\s*[:\-]", lines[i + 1].strip()):
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            th_html = "".join(f"<th>{_format_inline(h)}</th>" for h in headers)
            trs_html = []
            for r in rows:
                tds = "".join(f"<td>{_format_inline(c)}</td>" for c in r)
                trs_html.append(f"<tr>{tds}</tr>")
            out.append(f"<table><thead><tr>{th_html}</tr></thead><tbody>{''.join(trs_html)}</tbody></table>")
            continue

        if re.match(r"^[-*]\s+", stripped):
            items = []
            while i < n and re.match(r"^\s*[-*]\s+", lines[i]):
                item_txt = re.sub(r"^\s*[-*]\s+", "", lines[i]).strip()
                i += 1
                while i < n and lines[i].startswith("  ") and not re.match(r"^\s*[-*]\s+", lines[i]):
                    item_txt += " " + lines[i].strip()
                    i += 1
                items.append(f"<li>{_format_inline(item_txt)}</li>")
            out.append(f"<ul>{''.join(items)}</ul>")
            continue

        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                item_txt = re.sub(r"^\s*\d+\.\s+", "", lines[i]).strip()
                i += 1
                while i < n and lines[i].startswith("   ") and not re.match(r"^\s*\d+\.\s+", lines[i]):
                    item_txt += " " + lines[i].strip()
                    i += 1
                items.append(f"<li>{_format_inline(item_txt)}</li>")
            out.append(f"<ol>{''.join(items)}</ol>")
            continue

        para = [stripped + ("<br>" if ln.endswith("  ") else "")]
        i += 1
        while i < n:
            raw_nxt = lines[i]
            nxt = raw_nxt.strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith(("#", "```", "$$", "|", "!["))
                or re.match(r"^[-*]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            para.append(nxt + ("<br>" if raw_nxt.endswith("  ") else ""))
            i += 1
        out.append(f"<p>{_format_inline(' '.join(para))}</p>")

    body_html = "\n".join(out)
    _audit_rendered_html(body_html, lang_code)

    banner_left = "Luminea Research · Project Chiasma (V4) Preregistered Holdout Report (k = 50 Worlds, G = 3,000)"
    banner_right = "Print / Save as PDF ready (Zero external CDN)"
    return f"""<!DOCTYPE html>
<html lang="{lang_code}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title_hint)}</title>
  <style>{CSS}</style>
</head>
<body>
  <div class="print-banner"><span>{html.escape(banner_left)}</span><span>{html.escape(banner_right)}</span></div>
  <article class="paper">
{body_html}
  </article>
</body>
</html>
"""


def _find_browser_exe() -> Path | None:
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def render_pdf(html_path: Path, pdf_path: Path) -> None:
    exe = _find_browser_exe()
    if exe is None:
        raise RuntimeError("Neither Microsoft Edge nor Google Chrome found for headless PDF rendering.")
    file_uri = html_path.resolve().as_uri()
    cmd = [
        str(exe),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        file_uri,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    raw = pdf_path.read_bytes()
    assert raw.startswith(b"%PDF-") and len(raw) > 25_000, f"Invalid or suspiciously small PDF: {pdf_path}"


def main() -> None:
    specs = [
        (
            "PAPER_EN.md",
            "PAPER_EN.html",
            "PAPER_EN.pdf",
            "en",
            "Project Chiasma (V4) — Subgraph Recombination, Clonal Interference, and Irreversible Mutational Load",
        ),
        (
            "PAPER_DE.md",
            "PAPER_DE.html",
            "PAPER_DE.pdf",
            "de",
            "Project Chiasma (V4) — Teilgraphen-Rekombination, klonale Konkurrenz und irreversible Mutationslast",
        ),
        (
            "PAPER_ZH.md",
            "PAPER_ZH.html",
            "PAPER_ZH.pdf",
            "zh-CN",
            "Project Chiasma (V4) — 可变拓扑循环神经网络智能体中的子图遗传重组、克隆干扰与不可逆突变负荷",
        ),
    ]
    for md_name, html_name, pdf_name, lang, title in specs:
        md_path = PUB_DIR / md_name
        html_out = convert_md_to_html(md_path.read_text(encoding="utf-8"), lang, title)
        html_path = PUB_DIR / html_name
        html_path.write_text(html_out, encoding="utf-8")
        print(f"[PASS] Built & audited standalone HTML -> {html_path}")
        pdf_path = PUB_DIR / pdf_name
        render_pdf(html_path, pdf_path)
        print(f"[PASS] Rendered print-ready PDF ({pdf_path.stat().st_size // 1024} KiB) -> {pdf_path}")


if __name__ == "__main__":
    main()
