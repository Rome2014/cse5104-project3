"""Typeset the Part C experiment card from the benchmark and diagnostic results."""
import csv
import json
from datetime import date, timedelta
from pathlib import Path
from statistics import mean

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DEST = ROOT / "output/pdf/experiment_card.pdf"


def records(name):
    with (RESULTS / name).open(newline="") as f:
        return list(csv.DictReader(f))


def prose(text, size=11.5, leading=15, **kwargs):
    style = ParagraphStyle("paper", fontName="Times-Roman", fontSize=size, leading=leading, **kwargs)
    return Paragraph(text, style)


def table(rows, widths, emphasized=()):
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 11),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.45, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
    ]
    for cell in emphasized:
        style.append(("FONTNAME", cell, cell, "Times-Bold"))
    return Table(rows, colWidths=widths, style=TableStyle(style), hAlign="CENTER")


def test_slices():
    """Describe held-out conditions using the dataset's own holiday calendar."""
    with (ROOT / "data/hour.csv").open(newline="") as source:
        calendar = {date.fromisoformat(r["dteday"]): int(r["holiday"]) for r in csv.DictReader(source)}
    regular, midday, adjacent = [], [], []
    for row in records("test_predictions.csv"):
        day = date.fromisoformat(row["timestamp"][:10])
        hour = int(row["hr"])
        if row["workingday"] == "0" and 11 <= hour <= 14:
            midday.append(row)
        if row["workingday"] == "1" and 7 <= hour <= 9:
            neighbors = [calendar.get(day + timedelta(days=k)) for k in (-1, 1)]
            if None not in neighbors:
                (adjacent if any(neighbors) else regular).append(row)
    return regular, midday, adjacent


def mae(rows, model):
    return mean(abs(float(r[model]) - int(r["cnt"])) for r in rows)


def main():
    setup = json.loads((RESULTS / "setup.json").read_text())
    benchmark = records("benchmark.csv")
    metrics = [("rmse", 2), ("mae", 2), ("fit_seconds", 3), ("batch_ms", 2)]
    minima = {k: min(float(r[k]) for r in benchmark) for k, _ in metrics}
    rows = [["Model", "RMSE", "MAE", "Fit (s)", "Predict (ms)"]]
    bold = []
    for i, row in enumerate(benchmark, start=1):
        rows.append([row["model"]] + [f"{float(row[k]):.{places}f}" for k, places in metrics])
        bold.extend((j, i) for j, (k, _) in enumerate(metrics, start=1) if float(row[k]) == minima[k])

    regular, midday, adjacent = test_slices()
    holiday_mornings = len({r["timestamp"][:10] for r in adjacent})
    baseline = min((r for r in benchmark if r["model"] != "XGBoost"), key=lambda r: float(r["rmse"]))["model"]
    design = [
        ["Sample count", f"<b>{setup['retained_rows']:,} samples.</b> Each row represents one recorded hour "
                         "across the Capital Bikeshare system in Washington, DC."],
        ["Feature count", f"<b>{len(setup['inputs'])} predictors</b> describe the hour, calendar and weather. "
                          f"Encoding categories as separate columns gives {len(setup['encoded_features'])} "
                          "model input columns in the final fit."],
        ["Train/test split", f"<b>Train:</b> {setup['development_rows']:,} hours "
                             f"({setup['development_rows'] / setup['retained_rows']:.1%}), Jan 2011-Sep 2012.<br/>"
                             f"<b>Test:</b> {setup['test_rows']:,} hours "
                             f"({setup['test_rows'] / setup['retained_rows']:.1%}), Oct-Dec 2012."],
        ["Target definition", "<b>count</b> is the total number of bike rentals across the system during "
                              "that hour, counting both casual and registered users."]
    ]
    design_table = Table([[prose(f"<b>{name}</b>", 11.5, 14), prose(detail, 11.5, 14)]
                          for name, detail in design], colWidths=[135, 345], style=TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
    ]))
    story = [
        prose("<b>Estimating Hourly Capital Bikeshare Demand</b>", 21, 26, alignment=TA_CENTER),
        Spacer(1, 4), prose("CSE 5104  &middot;  Project 3  &middot;  Experiment card", 10.5, 13, alignment=TA_CENTER),
        Spacer(1, 16), prose("When does XGBoost estimate hourly rental demand more accurately than the course baselines?",
                              12, 16),
        Spacer(1, 11), prose("<b>Dataset &amp; setup</b>", 14, 17), Spacer(1, 4), design_table,
        Spacer(1, 13), prose("<b>Benchmark comparison</b>", 14, 17),
        Spacer(1, 4), table(rows, [172, 68, 66, 74, 100], bold),
        Spacer(1, 5), prose("Held-out quarter. Bold marks the lowest measured value in each column. "
                            "Errors are in rentals per hour. Single-thread timings include preprocessing. "
                            "Prediction time is the median of five passes over the test quarter.", 10, 12.5),
        Spacer(1, 14), prose("<b>Key analytical takeaways</b>", 14, 17),
        Spacer(1, 3), prose(f"These test-set comparisons use MAE in rentals per hour. {baseline} had the "
                            "lowest overall test RMSE among the three course baselines.", 10.5, 13.5),
        Spacer(1, 7),
    ]
    findings = [
        f"<b>Working-day mornings away from holidays.</b> Across {len(regular)} hours from 07:00 to 09:00 on "
        f"working days with no holiday on either side, XGBoost cut MAE from {mae(regular, baseline):.1f} "
        f"for {baseline.lower()} to {mae(regular, 'XGBoost'):.1f}.",
        f"<b>Midday on days off.</b> XGBoost also helped from 11:00 to 14:00 on weekends and holidays. "
        f"Across {len(midday)} test hours, its MAE was {mae(midday, 'XGBoost'):.1f}, compared with "
        f"{mae(midday, baseline):.1f} for {baseline.lower()}.",
        f"<b>Working-day mornings next to a holiday.</b> On the {holiday_mornings} mornings immediately before "
        f"or after a marked holiday ({len(adjacent)} hours, 07:00-09:00), XGBoost overestimated demand by "
        f"{mean(float(r['XGBoost']) - int(r['cnt']) for r in adjacent):.0f} rentals per hour on average. "
        f"Its MAE rose to {mae(adjacent, 'XGBoost'):.1f}, above {baseline.lower()}'s {mae(adjacent, baseline):.1f}."
    ]
    for finding in findings:
        story.extend([prose(finding, 12, 16, leftIndent=13, bulletText="•", bulletIndent=0, bulletFontSize=9),
                      Spacer(1, 6)])
    story.extend([prose("Holiday proximity uses the dataset’s calendar flags for both neighboring dates. "
                        "The December 31 morning is excluded because January 1, 2013 falls outside the series.", 9.5, 12),
                  Spacer(1, 7), prose("Data source: Fanaee-T and Gama, UCI Bike Sharing Dataset, hourly series. "
                                      '<link href="https://doi.org/10.24432/C5W894">doi:10.24432/C5W894</link>.', 10, 13)])
    DEST.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(DEST), pagesize=letter, leftMargin=60, rightMargin=60, topMargin=44,
                            bottomMargin=26, title="Estimating Hourly Capital Bikeshare Demand")
    def require_single_page(canvas, document):
        if document.page > 1:
            raise ValueError("The experiment card exceeds one page")
    doc.build(story, onLaterPages=require_single_page)
    print(DEST)


if __name__ == "__main__":
    main()
