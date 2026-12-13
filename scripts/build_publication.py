"""Build a manuscript, figures and static site solely from completed study evidence."""

import argparse
import hashlib
import html
import json
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import markdown
import matplotlib
import numpy as np
import pandas as pd
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"
SITE = ROOT / "site"
REPO = "https://github.com/Abhi190702/animal-behavior-intelligence-lab"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paragraph_markup(text):
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"`(.+?)`", r'<font name="Courier" size="8">\1</font>', text)


def make_pdf(text, output):
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            "PaperBody",
            fontName="Helvetica",
            fontSize=10,
            leading=14.5,
            spaceAfter=8,
            textColor=colors.HexColor("#243348"),
        )
    )
    styles["Title"].fontSize = 23
    styles["Title"].leading = 28
    styles["Title"].textColor = colors.HexColor("#123c48")
    styles["Heading1"].fontSize = 15
    styles["Heading1"].spaceBefore = 15
    styles["Heading1"].textColor = colors.HexColor("#0c6b70")
    styles["Heading2"].fontSize = 11.5
    story = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        if block.startswith("!["):
            path = re.search(r"\]\((.+?)\)", block).group(1)
            im = Image(str(RESEARCH / path))
            scale = min(6.5 * inch / im.imageWidth, 4.7 * inch / im.imageHeight)
            im.drawWidth, im.drawHeight = im.imageWidth * scale, im.imageHeight * scale
            im.keepWithNext = True
            after = Spacer(1, 8)
            after.keepWithNext = True
            story.extend([Spacer(1, 8), im, after])
        elif block.startswith("|"):
            rows = [
                line.strip().strip("|").split("|")
                for line in block.splitlines()
                if not re.match(r"^\|[\s:|\-]+\|$", line)
            ]
            cells = [
                [Paragraph(paragraph_markup(c.strip()), styles["PaperBody"]) for c in row]
                for row in rows
            ]
            table = Table(
                cells,
                colWidths=[1.05 * inch, 0.8 * inch, 0.8 * inch, 1.1 * inch, 1.1 * inch, 1.1 * inch],
                repeatRows=1,
                splitByRow=0,
            )
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3efee")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#0c6b70")),
                        (
                            "ROWBACKGROUNDS",
                            (0, 1),
                            (-1, -1),
                            [colors.white, colors.HexColor("#f4f7f9")],
                        ),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            if story and getattr(getattr(story[-1], "style", None), "name", None) == "Heading2":
                heading = story.pop()
                story.extend([KeepTogether([heading, table]), Spacer(1, 10)])
            else:
                story.extend([table, Spacer(1, 10)])
        else:
            style = "PaperBody"
            for prefix, candidate in [("### ", "Heading2"), ("## ", "Heading1"), ("# ", "Title")]:
                if block.startswith(prefix):
                    block, style = block[len(prefix) :], candidate
                    break
            story.append(Paragraph(paragraph_markup(block.replace("\n", " ")), styles[style]))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#cad7db"))
        canvas.line(54, 42, 558, 42)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#536679"))
        canvas.drawString(
            54, 29, "ABIL | Synthetic methods study | Technical manuscript, not peer reviewed"
        )
        canvas.drawRightString(558, 29, str(doc.page))
        canvas.restoreState()

    SimpleDocTemplate(
        str(output),
        pagesize=(612, 792),
        rightMargin=54,
        leftMargin=54,
        topMargin=48,
        bottomMargin=55,
        title="ABIL: coverage-aware movement analysis and synthetic sensitivity study",
        author="ABIL project / Abhi190702",
    ).build(story, onFirstPage=footer, onLaterPages=footer)
    reader = PdfReader(output)
    extracted = "\n".join(p.extract_text() for p in reader.pages)
    if "{{" in extracted or "References" not in extracted or len(reader.pages) < 5:
        raise ValueError("Incomplete PDF content")
    return len(reader.pages)


def build(study):
    summary = json.loads((study / "study_summary.json").read_text())
    if summary["status"] != "complete" or summary["replicates"] != 100:
        raise ValueError("Publication requires the complete 100-replicate study")
    raw = pd.read_csv(study / "all_results.csv")
    agg = pd.read_csv(study / "aggregate_results.csv")
    if len(raw) != 1800 or raw.seed.nunique() != 100 or not (agg.n == 100).all():
        raise ValueError("Incomplete study table")
    for seed in range(10000, 10100):
        entry = json.loads((study / "replicates" / f"seed-{seed}.json").read_text())
        for name, digest in entry["files"].items():
            if sha256(study / name) != digest:
                raise ValueError(f"Checkpoint integrity failure: {name}")
    if sha256(study / "synthetic-dataset.zip") != summary["dataset_zip_sha256"]:
        raise ValueError("Dataset ZIP checksum mismatch")
    figures = RESEARCH / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#243348",
            "text.color": "#243348",
        }
    )
    fig, grid = plt.subplots(2, 2, figsize=(8, 6))
    axes = grid.flatten()[:3]
    for ax, metric, label in zip(
        axes,
        ["coordinate_rmse_px", "path_bias_percent", "coverage_fraction"],
        ["Coordinate RMSE (px)", "Matched path bias (%)", "Processed coverage (%)"],
    ):
        for ti, threshold in enumerate([0.5, 0.8, 0.95]):
            for gap in [None, 0.2]:
                part = agg[(agg.metric == metric) & (agg.confidence_threshold == threshold)]
                part = part[
                    part.interpolation_gap_s.isna()
                    if gap is None
                    else part.interpolation_gap_s.eq(gap)
                ]
                part = part.sort_values("median_window_s")
                factor = 100 if metric == "coverage_fraction" else 1
                ax.errorbar(
                    part.median_window_s + (ti - 1) * 0.003,
                    part["mean"] * factor,
                    yerr=np.vstack([part["mean"] - part.ci_low, part.ci_high - part["mean"]])
                    * factor,
                    marker="o" if gap is None else "s",
                    linestyle="-" if gap is None else "--",
                    capsize=3,
                    color=["#305fbd", "#d97621", "#087f83"][ti],
                    label=f"score {threshold}; gap {'off' if gap is None else '0.2 s'}",
                )
        ax.set(xlabel="Median window (s; 0 = off)", ylabel=label)
        ax.grid(alpha=0.15)
    handles, labels = axes[0].get_legend_handles_labels()
    grid[1, 1].axis("off")
    grid[1, 1].legend(handles, labels, fontsize=10, loc="center", frameon=False)
    fig.suptitle("100 noise realizations of one fixed synthetic trajectory", fontsize=13)
    fig.tight_layout()
    fig.savefig(figures / "preprocessing.png", dpi=180)
    fig.savefig(figures / "preprocessing.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.7))
    for threshold, color in [(0.5, "#305fbd"), (0.8, "#d97621"), (0.95, "#087f83")]:
        part = raw[raw.confidence_threshold == threshold]
        ax.scatter(
            part.coverage_fraction * 100,
            part.coordinate_rmse_px,
            s=12,
            alpha=0.35,
            color=color,
            label=f"Score threshold {threshold}",
        )
    ax.set(
        xlabel="Processed coverage (%)",
        ylabel="Coordinate RMSE (px)",
        title="Error and retained time must be read together",
    )
    ax.legend(fontsize=9)
    ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(figures / "coverage_error.png", dpi=180)
    fig.savefig(figures / "coverage_error.pdf")
    plt.close(fig)

    def mean(metric, threshold=0.8, gap=None, window=0.0):
        part = agg[
            (agg.metric == metric)
            & (agg.confidence_threshold == threshold)
            & (agg.median_window_s == window)
        ]
        part = part[
            part.interpolation_gap_s.isna() if gap is None else part.interpolation_gap_s.eq(gap)
        ]
        if len(part) != 1:
            raise ValueError("Ambiguous aggregate lookup")
        return float(part.iloc[0]["mean"])

    values = {
        k: f"{summary[k]:,}"
        for k in ["replicates", "observation_rows", "truth_rows", "configurations_executed"]
    }
    values.update(
        {
            "raw_rmse": f"{mean('coordinate_rmse_px'):.3f}",
            "median_rmse": f"{mean('coordinate_rmse_px', window=0.1):.3f}",
            "raw_bias": f"{mean('path_bias_percent'):.2f}",
            "median_bias": f"{mean('path_bias_percent', window=0.1):.2f}",
            "base_coverage": f"{100 * mean('coverage_fraction'):.2f}",
            "strict_coverage": f"{100 * mean('coverage_fraction', threshold=0.95):.2f}",
            "shared_time": f"{mean('shared_intersection_time_s'):.2f}",
        }
    )
    for key, metric in [
        ("rmse", "coordinate_rmse_px"),
        ("bias", "path_bias_percent"),
        ("shared", "shared_bias_percent"),
    ]:
        item = summary["paired_median_0_1_minus_none"][metric]
        values[f"paired_{key}"] = f"{item['mean']:.3f}"
        values[f"paired_{key}_ci"] = f"{item['ci_low']:.3f} to {item['ci_high']:.3f}"
    rows = [
        "| Score | Gap (s) | Median (s) | RMSE (px) | Path bias (%) | Coverage (%) |",
        "|---|---|---|---|---|---|",
    ]
    for threshold, gap, window in [
        (0.8, None, 0),
        (0.8, None, 0.1),
        (0.8, None, 0.3),
        (0.8, 0.2, 0.1),
        (0.95, None, 0),
        (0.95, 0.2, 0.1),
    ]:
        rows.append(
            f"| {threshold} | {'off' if gap is None else gap} | {window} | "
            f"{mean('coordinate_rmse_px', threshold, gap, window):.3f} | "
            f"{mean('path_bias_percent', threshold, gap, window):.2f} | "
            f"{100 * mean('coverage_fraction', threshold, gap, window):.2f} |"
        )
    values["results_table"] = "\n".join(rows)
    test_xml = ROOT / "outputs/pytest-publication.xml"
    suites = ET.parse(test_xml).getroot().findall("testsuite")
    counts = {
        key: sum(int(s.get(key, "0")) for s in suites)
        for key in ["tests", "failures", "errors", "skipped"]
    }
    if counts["failures"] or counts["errors"] or counts["skipped"]:
        raise ValueError("Publication requires all-extras suite with no failures or skips")
    values["verification_text"] = (
        f"The final local all-extras suite executed {counts['tests']} tests with zero failures, "
        "errors or skips on Windows with Python 3.13.2. A prior isolated core-only wheel "
        "verification passed 99 tests with 12 expected optional-dependency skips. CLI demo, "
        "analysis, sensitivity, reports, synthetic ML and local video overlay workflows were "
        "executed. Hosted CI and Pages status are recorded separately in PUBLICATION_STATUS.md. "
        "The local Docker engine was unavailable; a separate hosted Docker build, CLI doctor "
        "and running dashboard health check subsequently passed. A browser report "
        "download was denied by its permission gate; no workaround was attempted."
    )
    text = (RESEARCH / "paper.template.md").read_text(encoding="utf-8")
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    if re.search(r"\{\{.+?\}\}", text):
        raise ValueError("Unresolved manuscript values")
    (RESEARCH / "paper.md").write_text(text, encoding="utf-8")
    pages = make_pdf(text, RESEARCH / "paper.pdf")
    for name in ["aggregate_results.csv", "study_summary.json", "execution_protocol.json"]:
        shutil.copy2(study / name, RESEARCH / name)
    raw.drop(columns="config_resolved").to_csv(RESEARCH / "replicate_results.csv", index=False)
    configs = raw[raw.seed == 10000][["analysis_id", "config_resolved"]]
    (RESEARCH / "example_resolved_configs.json").write_text(
        json.dumps([json.loads(c) for c in configs.config_resolved], indent=2), encoding="utf-8"
    )
    sample = ROOT / "examples/synthetic-recording"
    sample.mkdir(parents=True, exist_ok=True)
    for file in (study / "dataset/seed-10000").iterdir():
        shutil.copy2(file, sample / file.name)
    SITE.mkdir(exist_ok=True)
    (SITE / "figures").mkdir(exist_ok=True)
    for file in figures.glob("*.png"):
        shutil.copy2(file, SITE / "figures" / file.name)
    for name in [
        "paper.pdf",
        "paper.md",
        "aggregate_results.csv",
        "replicate_results.csv",
        "study_summary.json",
        "execution_protocol.json",
        "PROTOCOL.md",
        "UNDERSTANDING_THE_PAPER.md",
    ]:
        shutil.copy2(RESEARCH / name, SITE / name)
    shutil.copy2(ROOT / "outputs/verified-demo/report.html", SITE / "example-report.html")
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    css = """*{box-sizing:border-box}body{margin:0;background:#f3f6f7;color:#203341;font:17px/1.65 system-ui,sans-serif}a{color:#006f74}header{background:#123c48;color:white;padding:64px max(6vw,24px)}header p{max-width:780px;color:#d7e8e9}h1{font-size:clamp(30px,4vw,54px);line-height:1.13;max-width:950px}h2{color:#125965;margin-top:2em}main{max-width:1100px;margin:auto;padding:32px 24px}article{max-width:850px;margin:auto;background:white;padding:40px}article h1{font-size:32px}img{max-width:100%;height:auto}nav{display:flex;flex-wrap:wrap;gap:12px}nav a{background:white;color:#125965;padding:10px 16px;border-radius:6px;text-decoration:none;font-weight:600}.badge{font-size:13px;letter-spacing:.1em;text-transform:uppercase}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin:24px 0}.card{background:white;border:1px solid #d7e1e5;border-radius:10px;padding:22px}.card strong{display:block;font-size:30px;color:#006f74}.note{border-left:4px solid #e1a349;padding:16px 22px;background:#fff6e6}.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px;text-align:left;border-bottom:1px solid #dae3e7}th{background:#e6eff0}footer{padding:32px 24px;text-align:center;font-size:14px;color:#536679}code{overflow-wrap:anywhere;font-size:.85em} @media(max-width:700px){.stats{grid-template-columns:repeat(2,1fr)}article{padding:20px}main{padding:22px 14px}} @media print{nav,header,footer{display:none}article{padding:0}body{background:white}}"""
    (SITE / "style.css").write_text(css, encoding="utf-8")
    head = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="stylesheet" href="style.css">'
    (SITE / "paper.html").write_text(
        head
        + '<title>ABIL technical manuscript</title></head><body><main><nav><a href="index.html">Results home</a><a href="paper.pdf">PDF paper</a></nav><article>'
        + body
        + "</article></main></body></html>",
        encoding="utf-8",
    )
    # Keep off interpolation visible: use a display copy rather than pivot's NaN index dropping.
    table = (
        raw.groupby(
            ["confidence_threshold", "interpolation_gap_s", "median_window_s"], dropna=False
        )[
            [
                "coordinate_rmse_px",
                "path_bias_percent",
                "coverage_fraction",
                "shared_intersection_time_s",
            ]
        ]
        .mean()
        .reset_index()
    )
    table["interpolation_gap_s"] = table.interpolation_gap_s.fillna("off")
    index = f"""{head}<title>ABIL | Synthetic research results</title><meta name="description" content="Reproducible movement analysis: 100 synthetic noise realizations, 1800 preprocessing analyses, open data and technical manuscript."></head><body>
<header><div class="badge">Animal Behavior Intelligence Lab · v0.1.0</div><h1>Movement measurements.<br>With their uncertainty visible.</h1><p>A reproducible synthetic study of tracking quality, preprocessing and retained observation time. Built on one scientific pipeline shared by the CLI, dashboard and reports.</p><nav><a href="paper.html">Read the paper</a><a href="paper.pdf">Download PDF</a><a href="{REPO}">Source on GitHub</a><a href="{REPO}/releases/tag/v0.1.0">Dataset & release</a></nav></header>
<main><div class="stats"><div class="card"><strong>100</strong>noise realizations</div><div class="card"><strong>540,000</strong>observation rows</div><div class="card"><strong>1,800</strong>pipeline analyses</div><div class="card"><strong>18</strong>prespecified settings</div></div>
<p class="note"><b>Synthetic evidence only.</b> All recordings share one fixed geometric trajectory. Seeds change measurement noise and scores. These are not 100 animals. The accompanying 540,000 truth rows are separate evaluation references. This technical manuscript has not been peer reviewed.</p>
<h2>What the experiment measured</h2><p>At score 0.8 with interpolation off, a 0.1 s median window changed mean coordinate RMSE from <b>{values["raw_rmse"]} to {values["median_rmse"]} px</b>, and matched-support path bias from <b>{values["raw_bias"]}% to {values["median_bias"]}%</b>. Coverage was {values["base_coverage"]}%. These results apply to the disclosed simulator, not to all animal recordings.</p>
<div class="card"><img src="figures/preprocessing.png" alt="Three panels compare coordinate error, path bias and coverage across smoothing windows; error bars show bootstrap intervals."></div>
<h2>Coverage belongs beside error</h2><div class="card"><img src="figures/coverage_error.png" alt="Replicate-level plot of coordinate RMSE against processed coverage, colored by score threshold."></div>
<h2>All settings, with no selected winner</h2><p>Table values are means over 100 noise realizations. Coverage is a fraction; times are seconds. Full intervals and per-replicate values are downloadable.</p><div class="card table-wrap">{table.to_html(index=False, float_format=lambda x: f"{x:.4f}", border=0)}</div>
<h2>Explore and reproduce</h2><nav><a href="example-report.html">Interactive demo report</a><a href="aggregate_results.csv">Means & intervals CSV</a><a href="replicate_results.csv">All 1,800 results CSV</a><a href="PROTOCOL.md">Fixed protocol</a><a href="UNDERSTANDING_THE_PAPER.md">Plain-language guide</a><a href="study_summary.json">Execution summary</a></nav>
<p>Run the interactive application locally with <code>python -m streamlit run app.py</code>. This public site hosts static results and an interactive Plotly report; it does not accept private data uploads or host the Python dashboard.</p></main><footer>MIT-licensed project-generated data and software · Prepared 13 December 2026 · <a href="{REPO}/blob/codex/publication/PUBLICATION_STATUS.md">Verification and publication status</a></footer></body></html>"""
    (SITE / "index.html").write_text(index, encoding="utf-8")
    (SITE / ".nojekyll").write_text("", encoding="utf-8")
    # Match the repository's LF contract so hashes survive Windows/Linux checkouts.
    for folder in [RESEARCH, SITE]:
        for path in folder.rglob("*"):
            if path.is_file() and path.suffix in {".md", ".txt", ".csv", ".json", ".html", ".css"}:
                path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    manifest = {
        "paper_pages": pages,
        "tests": counts,
        "dataset_sha256": summary["dataset_zip_sha256"],
        "files": {
            p.relative_to(RESEARCH).as_posix(): sha256(p)
            for p in sorted(RESEARCH.rglob("*"))
            if p.is_file()
            and p.suffix in {".pdf", ".csv", ".json", ".png", ".md", ".txt"}
            and p.name != "publication_manifest.json"
            and "pdf-review" not in p.parts
        },
    }
    (RESEARCH / "publication_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    with zipfile.ZipFile(
        RESEARCH / "publication-artifacts.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for name in manifest["files"]:
            archive.write(RESEARCH / name, name)
        archive.write(RESEARCH / "publication_manifest.json", "publication_manifest.json")
    print(
        json.dumps({"paper_pages": pages, "analyses": len(raw), "tests": counts, "status": "built"})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("outputs/publication-study-full"))
    build(parser.parse_args().study)
