"""Render measured conditional-tail ECDFs as vector PDFs and 300 DPI previews."""

from argparse import ArgumentParser
import json
from pathlib import Path

from pypdfium2 import PdfDocument
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


LABELS = {
    "sequence_sum": ("Sequence likelihood", "#29363e", ()),
    "mean_per_token": ("Mean token likelihood", "#b95320", (4, 2)),
    "global_temperature": ("Global temperature", "#5956a2", (4, 2, 1, 2)),
    "process_reward": ("Process reward model", "#007762", (1, 1.8)),
}
MODEL_ORDER = ("Qwen2.5-Math-1.5B-Instruct", "Qwen2.5-7B-Instruct", "Mistral-7B-Instruct-v0.3")
MODEL_LABELS = ("Qwen2.5-Math 1.5B", "Qwen2.5 7B", "Mistral 7B")
NAMES = {"gsm8k": "GSM8K", "math500": "MATH500"}


def line_style(graph, color, dash=(), width=.65):
    graph.setStrokeColor(HexColor(color))
    graph.setLineWidth(width)
    graph.setDash(dash)


def panel(graph, values, x, y, w, h):
    graph.setFont("Helvetica", 6.2)
    graph.setFillColor(HexColor("#393e43"))
    line_style(graph, "#e7e9ea", width=.45)
    for tick in (0, .5, 1):
        graph.line(x, y + h*tick, x+w, y+h*tick)
        graph.drawCentredString(x+w*tick, y-9, f"{tick:g}")
    line_style(graph, "#afb5b9", (2, 2), .45)
    graph.line(x+.10*w, y, x+.10*w, y+h)
    line_style(graph, "#4e565d", width=.6)
    graph.line(x, y, x+w, y)
    graph.line(x, y, x, y+h)
    count = 0
    for method, (_, color, dash) in LABELS.items():
        entry = values[method]
        data = entry["conditional_TV_ecdf_values"]
        if sorted(data) != data or len(data) != entry["ecdf_count"] or any(not 0 <= point <= 1 for point in data):
            raise ValueError("CDF source does not agree with the measurable denominator")
        if not data:
            continue
        count += len(data)
        line_style(graph, color, dash, 1.0)
        path = graph.beginPath()
        path.moveTo(x, y)
        previous = y
        for i, tv in enumerate(data, 1):
            a, b = x+w*tv, y+h*i/len(data)
            path.lineTo(a, previous)
            path.lineTo(a, b)
            previous = b
        path.lineTo(x+w, y+h)
        graph.drawPath(path)
    if not count:
        graph.setFillColor(HexColor("#68717a"))
        graph.drawCentredString(x+w/2, y+h/2, "No matched windows")
    graph.setDash(())


def plot(folder, models, benchmark):
    target = folder / f"census-ecdf-{benchmark}.pdf"
    graph = Canvas(str(target), pagesize=(540, 410))
    graph.setTitle(f"Conditional tail total variation on {NAMES[benchmark]}")
    graph.setFont("Helvetica-Bold", 10)
    graph.drawString(55, 389, NAMES[benchmark])
    graph.setFont("Helvetica", 7.4)
    for c, n in enumerate((4, 8, 16, 32)):
        graph.drawCentredString(71+c*116+50, 375, f"N = {n}")
    for r, (model, label) in enumerate(zip(MODEL_ORDER, MODEL_LABELS, strict=True)):
        y = 285-r*100
        graph.setFillColor(HexColor("#393e43"))
        graph.setFont("Helvetica-Bold", 6.7)
        graph.drawString(71, y+73, label)
        graph.setFont("Helvetica", 6.3)
        for tick in (0, .5, 1):
            graph.drawRightString(66, y+68*tick-2.3, f"{tick:g}")
        for c, n in enumerate((4, 8, 16, 32)):
            view = {method: models[model]["summary"][benchmark][f"{method}:{n}"] for method in LABELS}
            panel(graph, view, 71+c*116, y, 100, 68)
    graph.setFont("Helvetica", 8)
    graph.setFillColor(HexColor("#202830"))
    graph.drawCentredString(289, 55, "Conditional tail total variation")
    graph.saveState()
    graph.translate(25, 218)
    graph.rotate(90)
    graph.drawCentredString(0, 0, "Empirical cumulative probability")
    graph.restoreState()
    graph.setFont("Helvetica", 7.3)
    for num, (name, color, dash) in enumerate(LABELS.values()):
        i, j = divmod(num, 2)
        x, y = 97+j*202, 35-i*14
        line_style(graph, color, dash, 1.25)
        graph.line(x, y+2, x+19, y+2)
        graph.drawString(x+24, y, name)
    graph.showPage()
    graph.save()
    pdf = PdfDocument(str(target))
    pdf[0].render(scale=300/72).to_pil().save(folder / f"census-ecdf-{benchmark}.png")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("figure_folder", type=Path)
    args = cli.parse_args()
    result = json.loads(args.source.read_bytes())
    models = result["model_results"]
    if set(models) != set(MODEL_ORDER) or result.get("sensitivity_analysis_only", False):
        raise SystemExit("The complete fixed-window scoring comparison is required")
    args.figure_folder.mkdir(exist_ok=True)
    for key in NAMES:
        plot(args.figure_folder, models, key)
