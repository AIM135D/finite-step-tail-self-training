"""Draw exact binary first-passage and label-identification boundaries on common axes."""

from argparse import ArgumentParser
import json
from math import expm1, log, log2, sqrt
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas
from pypdfium2 import PdfDocument

from plot_phase_slices import INK, MUTED, label, line, plot_gaps
from verify_theorem4 import binary_first_passage


ETA, BETA1, BETA2, EPSILON, DECAY = .5, .9, .999, .01, .02
SAMPLING_RISK, LABELS = .10, 256
CONDITIONAL_AFFINITY = sqrt(.8 * .3) + sqrt(.2 * .7)
SCHEMES = {
    "neither": ("#e9edf2", "Neither reaches"),
    "adamw_only": ("#beded3", "AdamW reaches"),
    "sgd_only": ("#ead3af", "SGD reaches"),
    "both": ("#9abbd3", "Both reach"),
}


def tested(s0, n, k):
    goal = s0**n
    if s0 <= 4 * goal:
        return True, True
    sgd = binary_first_passage(s0, goal, ETA, "SGD", max_updates=k) is not None
    adam = binary_first_passage(s0, goal, ETA, "Adam", epsilon=EPSILON, beta1=BETA1, beta2=BETA2,
                                decay=DECAY, max_updates=k) is not None
    return sgd, adam


def state_plot(canvas, offset, k):
    x0, y0, width, height = offset + 45, 96, 258, 152
    low, high, resolution = .08, .61, 151

    def x(n):
        return x0 + width * (log2(n) - log2(1.5)) / (log2(32.5) - log2(1.5))

    def y(s):
        return y0 + height * (s - low) / (high - low)

    tiles = []
    for n in range(2, 33):
        count = dict.fromkeys(SCHEMES, 0)
        for j in range(resolution):
            lower = low + j * (high - low) / resolution
            upper = low + (j + 1) * (high - low) / resolution
            center = (lower + upper) / 2
            sgd, adam = tested(center, n, k)
            channel = {(False, False): "neither", (False, True): "adamw_only",
                       (True, False): "sgd_only", (True, True): "both"}[(sgd, adam)]
            count[channel] += 1
            canvas.setFillColor(HexColor(SCHEMES[channel][0]))
            canvas.rect(x(n - .5), y(lower), x(n + .5) - x(n - .5) + .1, y(upper) - y(lower) + .1, fill=1, stroke=0)
        tiles.append({"N": n, "exact_recurrence_grid_counts": count})

    chart = canvas.beginPath()
    chart.rect(x0, y0, width, height)
    canvas.saveState()
    canvas.clipPath(chart, stroke=0, fill=0)
    necessary_q = -expm1(log(2 * SAMPLING_RISK) / LABELS)
    sufficient_q = necessary_q / (1 - CONDITIONAL_AFFINITY)
    boundaries = [(necessary_q, "#69435d", (3, 2)), (sufficient_q, "#69435d", ())]
    for q, col, pattern in boundaries:
        for n in range(2, 32):
            line(canvas, x(n), y(q ** (1/n)), x(n + 1), y(q ** (1/(n+1))), col=HexColor(col), width=1.2, dashes=pattern)
    canvas.restoreState()
    for value in (.1, .2, .3, .4, .5, .6):
        line(canvas, x0-4, y(value), x0, y(value), col=MUTED, width=.8)
        label(canvas, x0-8, y(value)-3, f"{value:.1f}", 9.5, align="right", color=MUTED)
    for value in (2, 4, 8, 16, 32):
        line(canvas, x(value), y0, x(value), y0-4, col=MUTED, width=.8)
        label(canvas, x(value), y0-17, value, 9.5, align="center", color=MUTED)
    line(canvas, x0, y0, x0+width, y0, col=MUTED, width=.8)
    line(canvas, x0, y0, x0, y0+height, col=MUTED, width=.8)
    label(canvas, offset+26, 300, f"{'B' if k == 16 else 'C'}  Fitting and visibility at {k} steps", 15, bold=True)
    label(canvas, offset+26, 281, "Hard-gap regime, one label per pool", 10, color=MUTED)
    label(canvas, x0, 257, "Initial tail mass S0", 10, color=MUTED)
    label(canvas, x0+width/2, 62, "Candidate pool size N", 10, align="center", color=MUTED)
    return tiles


def make(path):
    canvas = Canvas(str(path), pagesize=(654, 587))
    canvas.setTitle("Linked score-gap, fitting budget and label-identification phases")
    canvas.saveState()
    canvas.translate(0, 274)
    plot_gaps(canvas)
    canvas.restoreState()
    results = {str(k): state_plot(canvas, x, k) for x,k in ((0, 16), (323,128))}
    label(canvas, 350, 573, "First passage", 13, bold=True)
    for i, (color, title) in enumerate(SCHEMES.values()):
        column, row = divmod(i, 2)
        x, y = 350+147*column, 531-20*row
        canvas.setFillColor(HexColor(color))
        canvas.rect(x, y, 14, 10, fill=1, stroke=0)
        label(canvas, x+20, y+.5, title, 10)
    label(canvas, 350, 480, "Label identification", 13, bold=True)
    line(canvas, 350, 457, 375, 457, col=HexColor("#69435d"), dashes=(3,2), width=1.25)
    label(canvas, 382, 454, "Necessary tail mass", 10)
    line(canvas, 350, 437, 375, 437, col=HexColor("#69435d"), width=1.25)
    label(canvas, 382, 434, "Sufficient tail mass", 10)
    label(canvas, 350, 410, "256 frozen-target labels, Bayes error at most 0.10", 9.5, color=MUTED)
    canvas.save()
    pdf = PdfDocument(path)
    pdf[0].render(scale=300/72).to_pil().save(path.with_suffix(".png"), dpi=(300,300))
    return {"tail_mass": "Q=S0**N below the top gap", "initial_mass_grid": [.08,.61,151],
            "fixed_schedule": {"eta": ETA, "AdamW": {"beta1": BETA1, "beta2": BETA2, "epsilon": EPSILON, "decay": DECAY}},
            "labels": LABELS, "statistical_error_target": SAMPLING_RISK, "conditional_affinity": CONDITIONAL_AFFINITY,
            "result": results}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path)
    path = cli.parse_args().pdf
    output = make(path)
    path.with_suffix(".json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
