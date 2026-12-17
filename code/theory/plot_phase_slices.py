"""Draw the connected score graph, finite-budget slice, and visibility slice."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pypdfium2
from reportlab.lib.colors import HexColor, white
from reportlab.pdfgen.canvas import Canvas


INK = HexColor("#172637")
MUTED = HexColor("#526274")
GRID = HexColor("#d9e3ec")
COLORS = {"SGD": "#245986", "SignGD": "#148174", "regularized_normalization": "#c65e37"}


def label(canvas, x, y, value, size=9, *, bold=False, color=INK, align="left"):
    canvas.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    canvas.setFillColor(color)
    fn = {"left": canvas.drawString, "right": canvas.drawRightString, "center": canvas.drawCentredString}[align]
    fn(x, y, str(value))


def line(canvas, x1, y1, x2, y2, *, col=GRID, width=1, dashes=()):
    canvas.setStrokeColor(col)
    canvas.setLineWidth(width)
    canvas.setDash(list(dashes))
    canvas.line(x1, y1, x2, y2)
    canvas.setDash([])


def log_plot(canvas, x0, x1, ymin, ymax, labels):
    bottom, top = 93, 250

    def y(value):
        return bottom + (top - bottom) * ((math.log10(value) - ymin) / (ymax - ymin))

    for k in labels:
        line(canvas, x0, y(10**k), x1, y(10**k))
        label(canvas, x0 - 8, y(10**k) - 2.5, f"10^{k}", 8, color=MUTED, align="right")
    line(canvas, x0, bottom, x1, bottom, col=MUTED)
    return y


def plot_budget(canvas, rows):
    x0, x1 = 346, 592
    label(canvas, 306, 300, "B  Fixed-target fitting", 13, bold=True)
    label(canvas, 306, 282, "CPU first passage; S0 = 0.2, eta = 0.5", 8.5, color=MUTED)
    yy = log_plot(canvas, x0, x1, 0, 6, range(0, 7, 2))
    xs = [x0 + (x1 - x0) * (n - 2) / 6 for n in range(2, 9)]
    for i, key in enumerate(COLORS):
        col = HexColor(COLORS[key])
        vals = [row["first_passage_steps"][key] for row in rows]
        for x, next_x, a, b in zip(xs, xs[1:], vals, vals[1:]):
            line(canvas, x, yy(a), next_x, yy(b), col=col, width=1.6)
        for x, v in zip(xs, vals, strict=True):
            canvas.setFillColor(col)
            canvas.circle(x, yy(v), 2.7, stroke=0, fill=1)
        names = ("SGD", "SignGD", "No-memory norm. (eps = .01)")
        line(canvas, 306, 60 - i * 11, 321, 60 - i * 11, col=col, width=1.6)
        label(canvas, 327, 57.5 - i * 11, names[i], 8)
    line(canvas, x0, yy(16), x1, yy(16), col=MUTED, dashes=(3, 3), width=.7)
    label(canvas, x1, yy(16) + 4, "16 steps", 7.5, align="right", color=MUTED)
    for x, row in zip(xs, rows, strict=True):
        label(canvas, x, 79, row["N"], 8, align="center")
    label(canvas, (x0+x1)/2, 68, "Pool size N; hard cut Q = S0^N", 8, align="center", color=MUTED)


def plot_visibility(canvas, rows):
    x0, x1 = 668, 914
    label(canvas, 628, 300, "C  Statistical visibility", 13, bold=True)
    label(canvas, 628, 282, "Bayes error at most 0.10  |  conditional TV = 0.50", 8.5, color=MUTED)
    yy = log_plot(canvas, x0, x1, 1, 7, range(1, 8, 2))
    affinity = math.sqrt(.8 * .3) + math.sqrt(.2 * .7)
    necessity = [math.ceil(math.log(.2) / math.log1p(-row["Q"])) for row in rows]
    sufficiency = [math.ceil(math.log(.2) / math.log1p(row["Q"] * (affinity - 1))) for row in rows]
    xs = [x0 + (x1 - x0) * i / 6 for i in range(7)]
    fill = canvas.beginPath()
    fill.moveTo(xs[0], yy(necessity[0]))
    for x, n in zip(xs[1:], necessity[1:], strict=True):
        fill.lineTo(x, yy(n))
    for x, n in reversed(list(zip(xs, sufficiency, strict=True))):
        fill.lineTo(x, yy(n))
    fill.close()
    canvas.setFillColor(HexColor("#e0f0ef"))
    canvas.drawPath(fill, stroke=0, fill=1)
    for name, values, color, legend in (("Necessary labels", necessity, COLORS["SGD"], 58),
                                        ("Sufficient labels", sufficiency, COLORS["SignGD"], 47)):
        col = HexColor(color)
        for x, next_x, a, b in zip(xs, xs[1:], values, values[1:]):
            line(canvas, x, yy(a), next_x, yy(b), col=col, width=1.7)
        line(canvas, 630, legend, 647, legend, col=col, width=1.7)
        label(canvas, 653, legend-2.5, name, 8)
    for x, row in zip(xs, rows, strict=True):
        label(canvas, x, 79, row["N"], 8, align="center")
    label(canvas, (x0+x1)/2, 68, "Pool size N; same Q as panel B", 8, align="center", color=MUTED)


def plot_gaps(canvas):
    label(canvas, 28, 300, "A  Score-window topology", 13, bold=True)
    label(canvas, 28, 282, "Adjacent links for a fixed five-response score vector", 8.5, color=MUTED)
    x0, x1 = 81, 272
    colors = (HexColor("#ced9e2"), HexColor("#148174"))
    for i, gap in enumerate((.15, .30, .20, .35)):
        y = 235 - 34 * i
        edge = x0 + (x1 - x0) * gap / .40
        label(canvas, x0 - 10, y + 4, f"{i+1} to {i+2}", 8, color=MUTED, align="right")
        canvas.setFillColor(colors[0])
        canvas.rect(x0, y, edge - x0, 14, stroke=0, fill=1)
        canvas.setFillColor(colors[1])
        canvas.rect(edge, y, x1 - edge, 14, stroke=0, fill=1)
        label(canvas, edge-2, y + 17, f"{gap:.2f}", 7.5, color=MUTED, align="right")
    for i in range(5):
        x = x0 + (x1 - x0) * i / 4
        label(canvas, x, 106, f"{i / 10:.1f}", 8, align="center", color=MUTED)
    label(canvas, (x0+x1)/2, 90, "Relative score window", 8, align="center", color=MUTED)
    for text, x, col in (("Hard gap", 30, colors[0]), ("Co-selection link", 105, colors[1])):
        canvas.setFillColor(col)
        canvas.rect(x, 51, 10, 8, stroke=0, fill=1)
        label(canvas, x+15, 50, text, 8)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cpu_json", type=Path)
    cli.add_argument("output_pdf", type=Path)
    args = cli.parse_args()
    rows = json.loads(args.cpu_json.read_bytes())["binary_frozen_target"]
    assert [r["N"] for r in rows] == list(range(2, 9))
    args.output_pdf.parent.mkdir(parents=True, exist_ok=True)
    canvas = Canvas(str(args.output_pdf), pagesize=(942, 344))
    canvas.setTitle("Score path, fitting and label exposure: analytical slices")
    canvas.setFillColor(white)
    canvas.rect(0, 0, 942, 344, fill=1, stroke=0)
    plot_gaps(canvas)
    plot_budget(canvas, rows)
    plot_visibility(canvas, rows)
    label(canvas, 28, 17, "The slices may overlap. Normalization in panel B is memoryless; the AdamW comparison requires a measured trajectory.", 8, color=MUTED)
    canvas.save()
    pdf = pypdfium2.PdfDocument(str(args.output_pdf))
    pdf[0].render(scale=4).to_pil().save(args.output_pdf.with_suffix(".png"), dpi=(288, 288))
