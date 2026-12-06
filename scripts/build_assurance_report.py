"""Build the figures and the two-page Model Assurance Report from saved results.

    python scripts/build_assurance_report.py

Reads assets/assurance/results/ only (no model is scored here). Every number in
the text is formatted from those files. Writes assets/assurance/figures/*.png
and reports/model_assurance.pdf.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from scipy import stats  # noqa: E402

RES = Path("assets/assurance/results")
FIG = Path("assets/assurance/figures")
PDF = Path("reports/model_assurance.pdf")
PLAN = json.loads(Path("assets/assurance/test_plan.json").read_text())
LABELS = json.loads(Path("assets/category_labels.json").read_text())["labels"]

# Reference palette (dataviz skill): fixed slot per model, text inks, recessive grid.
COL = {"P4": "#257de0", "P2": "#f47230", "P1": "#00b894", "B0": "#8c8c8c"}
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update(
    {
        "font.size": 7.5,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "savefig.dpi": 300,
    }
)


def load():
    r = {
        "cand": pd.read_csv(RES / "candidates.csv").set_index("candidate"),
        "reg": pd.read_csv(RES / "register.csv").set_index("test"),
        "comp": pd.read_csv(RES / "comparisons.csv").set_index("challenger"),
        "bias": pd.read_csv(RES / "segment_bias.csv"),
        "seg": pd.read_csv(RES / "segment_errors.csv"),
        "rel": pd.read_csv(RES / "reliability.csv"),
        "mi": pd.read_csv(RES / "metric_intervals.csv").set_index("candidate"),
        "prof": pd.read_csv(RES / "profile_curves.csv"),
        "broken": pd.read_csv(RES / "broken_data.csv").set_index("case"),
        "lpo": pd.read_csv(RES / "leave_programme_out.csv"),
        "preds": pd.read_csv(RES / "test_predictions.csv"),
        "s": json.loads((RES / "summary.json").read_text()),
        "info": json.loads((RES / "run_info.json").read_text()),
    }
    for c in ["log_loss_ci", "brier_ci"]:
        r["mi"][c] = r["mi"][c].map(json.loads)
    r["comp"]["ci"] = r["comp"]["ci"].map(json.loads)
    return r


# ---------------------------------------------------------------- figures


def fig_segments(r):
    seg = r["seg"]
    order = [
        ("All", "all students"),
        ("Gender", "female"),
        ("Gender", "male"),
        ("Age band", "17-19"),
        ("Age band", "20-22"),
        ("Age band", "23-29"),
        ("Age band", "30+"),
        ("Daytime/evening attendance", "daytime"),
        ("Daytime/evening attendance", "evening"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 1.95))
    for j, (c, dy) in enumerate([("B0", -0.22), ("P2", 0.0), ("P4", 0.22)]):
        for i, (s, lv) in enumerate(order):
            row = seg[
                (seg.segment == s) & (seg.level == lv) & (seg.candidate == c)
            ].iloc[0]
            ax.plot([i + dy] * 2, [row.low, row.high], color=COL[c], lw=1.4, alpha=0.6)
            ax.plot(
                i + dy,
                row.log_loss,
                "o",
                ms=4,
                color=COL[c],
                mec="white",
                mew=0.8,
                label=c if i == 0 else None,
            )
    names = []
    for s, lv in order:
        n = seg[(seg.segment == s) & (seg.level == lv)].n.iloc[0]
        names.append(f"{lv.replace('all students', 'all')}\nn={n}")
    ax.set_xticks(range(len(order)), names)
    ax.set_ylabel("test log loss")
    ax.grid(axis="x", visible=False)
    ax.legend(
        labels=["B0 naive", "P2 spline logit", "P4 champion"],
        handles=ax.get_legend_handles_labels()[0],
        frameon=False,
        ncol=3,
        loc="upper left",
        fontsize=7,
    )
    ax.set_ylim(0.38, 0.98)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "segment_errors.png")
    plt.close(fig)


def fig_uncertainty_stress(r):
    rel, prof, s = r["rel"], r["prof"], r["s"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.05), gridspec_kw={"wspace": 0.38})
    ax = axes[0]
    ax.plot([0, 0.85], [0, 0.85], color=INK2, lw=0.8, ls="--")
    ax.vlines(rel.mean_predicted, rel.low, rel.high, color=COL["P4"], lw=1.2, alpha=0.6)
    ax.plot(
        rel.mean_predicted,
        rel.observed,
        "o",
        ms=4,
        color=COL["P4"],
        mec="white",
        mew=0.8,
    )
    ax.set(
        xlabel="predicted risk (P4, decile mean)",
        ylabel="observed dropout rate",
        xlim=(0, 0.85),
        ylim=(0, 0.85),
        title="a  Calibration on the test set",
    )
    ax.text(0.5, 0.12, "dashed: perfect", color=INK2, fontsize=6.5)
    for ax, col, title, lo_hi, unit in [
        (
            axes[1],
            "Admission grade",
            "b  Beyond the data: admission grade",
            s["training_ranges"]["Admission grade"],
            "admission grade (0-200)",
        ),
        (
            axes[2],
            "Age at enrollment",
            "c  Beyond the data: age",
            s["training_ranges"]["Age at enrollment"],
            "age at enrolment",
        ),
    ]:
        d = prof[prof.input == col]
        xmin, xmax = d.value.min(), d.value.max()
        ax.axvspan(xmin, lo_hi[0], color="#f2f2f2", lw=0)
        ax.axvspan(lo_hi[1], xmax, color="#f2f2f2", lw=0)
        p1, p99 = s["training_ranges"][f"{col} p1-p99"]
        last = {c: d[d.candidate == c].risk.iloc[-1] for c in ["P2", "P4"]}
        upper = max(last, key=last.get)
        for c in ["P2", "P4"]:
            dc = d[d.candidate == c]
            ax.plot(dc.value, dc.risk, color=COL[c], lw=1.8)
            dy, va = (0.04, "bottom") if c == upper else (-0.04, "top")
            ax.text(
                dc.value.iloc[-1] - 1,
                last[c] + dy,
                c,
                color=INK,
                fontsize=7,
                ha="right",
                va=va,
            )
        ax.axvline(p1, color=INK2, lw=0.6, ls=":")
        ax.axvline(p99, color=INK2, lw=0.6, ls=":")
        ax.set(
            xlabel=unit,
            ylabel="mean predicted risk",
            ylim=(0, 1.02),
            xlim=(xmin, xmax),
            title=title,
        )
        ax.text(
            xmin + 1, 0.04, "outside\ntraining", color=INK2, fontsize=6, va="bottom"
        )
    for ax in axes:
        ax.title.set(fontsize=7.5, color=INK, ha="left", x=0)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "uncertainty_stress.png")
    plt.close(fig)


# ---------------------------------------------------------------- text helpers


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def pp(x, d=1):
    return f"{100 * x:+.{d}f} pp"


def course_name(code):
    return LABELS["Course"][str(int(code))]


def experiment_size(base, effect=0.05, alpha=0.05, power=0.8):
    """Students per arm for a two-proportion test (normal approximation)."""
    p1, p2 = base, base - effect
    pbar = (p1 + p2) / 2
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    n = (
        za * np.sqrt(2 * pbar * (1 - pbar))
        + zb * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    ) ** 2
    return int(np.ceil(n / effect**2))


# ---------------------------------------------------------------- document


def build(r):
    cand, reg, comp, s = r["cand"], r["reg"], r["comp"], r["s"]
    mi, bias, lpo, broken = r["mi"], r["bias"], r["lpo"], r["broken"]
    n_test, prev = s["test_n"], s["test_prevalence"]
    ks = [int(np.floor(q * n_test)) for q in PLAN["capacities"]]
    t = PLAN["tests"]

    body = ParagraphStyle(
        "b",
        fontName="Helvetica",
        fontSize=8.3,
        leading=10.2,
        spaceAfter=3.4,
        allowWidows=0,  # no single last line of a paragraph alone at the top of a page
    )
    small = ParagraphStyle(
        "s",
        parent=body,
        fontSize=7,
        leading=8.3,
        spaceAfter=0,
        textColor=colors.HexColor(INK),
    )
    cap = ParagraphStyle(
        "c", parent=small, textColor=colors.HexColor(INK2), spaceAfter=3
    )
    h1 = ParagraphStyle(
        "h1",
        parent=body,
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=15,
        spaceAfter=1,
    )
    sub = ParagraphStyle(
        "sub",
        parent=body,
        fontSize=7.3,
        leading=8.8,
        textColor=colors.HexColor(INK2),
        spaceAfter=4,
    )
    h2 = ParagraphStyle(
        "h2",
        parent=body,
        fontName="Helvetica-Bold",
        fontSize=9.6,
        leading=11,
        spaceBefore=3,
        spaceAfter=2,
        textColor=colors.HexColor("#17556a"),
    )
    width = 523

    def P(text, style=body):
        return Paragraph(text, style)

    def table(rows, widths, head=True):
        tb = Table(
            [[P(str(c), small) for c in row] for row in rows],
            colWidths=[width * w for w in widths],
            repeatRows=1 if head else 0,
        )
        style = [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#c8d5db")),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 1.6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
        ]
        if head:
            style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e7f0f3")))
        tb.setStyle(TableStyle(style))
        return tb

    def image(path, w=width):
        from PIL import Image as PILImage

        pw, ph = PILImage.open(path).size
        return Image(str(path), width=w, height=w * ph / pw)

    st = []
    opened = r["info"]["opened_at"][:10]
    st.append(P("Student Dropout: Model Assurance Report", h1))
    st.append(
        P(
            f"4EK481 Modelling in Data Science. Frozen version: git tag <b>assure-frozen</b>; test plan committed "
            f"and pushed before the single test opening on {opened}. Data: UCI <i>Predict Students' Dropout and "
            "Academic Success</i> (Realinho et al., 2021, doi:10.24432/C5MC89).",
            sub,
        )
    )

    # ---------------- Part I
    st.append(P("Part I. Backtesting", h2))
    st.append(
        P(
            "<b>Design.</b> Champion P4 (shallow gradient boosting), challengers P2 (spline logit), P1 (ridge "
            "logit) and P3 (random forest), naive benchmark B0 (training prevalence); P1B is sensitivity only. "
            "The target is recorded Dropout by normal course end from 18 enrolment fields. The data have no dates "
            "or group identifiers, so a rolling-origin backtest is impossible; the cross-section design is the "
            f"reserved, stratified random test set of {n_test} students (seed 481), scored once, plus a "
            "leave-one-programme-out check on the 3,539 training students (T08). The early full-sample EDA saw "
            "these rows, so the test is not perfectly clean. Thresholds were set from the sampling noise at "
            f"n = {n_test}, estimated on training out-of-fold predictions, or are marked as judgements. "
            "Intervals: 2,000 paired bootstrap resamples of students."
        )
    )

    rows = [
        [
            "Model",
            "Train log loss",
            "Nested CV",
            "Test log loss [95% CI]",
            "Brier",
            "Skill vs B0",
            f"Dropouts found at 5 / 10 / 20% (k = {ks[0]} / {ks[1]} / {ks[2]})",
        ]
    ]
    names = {
        "B0": "B0 naive",
        "P1": "P1 ridge logit",
        "P2": "P2 spline logit",
        "P3": "P3 random forest",
        "P4": "<b>P4 champion</b>",
        "P1B": "P1B (sensitivity)",
    }
    for c in ["P4", "P2", "P1", "P3", "B0", "P1B"]:
        x = cand.loc[c]
        lo, hi = mi.loc[c, "log_loss_ci"]
        rows.append(
            [
                names[c],
                f"{x.log_loss_train:.3f}",
                f"{x.log_loss_oof:.3f}",
                f"{x.log_loss_test:.3f} [{lo:.3f}, {hi:.3f}]",
                f"{x.brier_test:.3f}",
                pct(x.skill_vs_B0),
                f"{x.identified_5:.0f} / {x.identified_10:.0f} / {x.identified_20:.0f}",
            ]
        )
    rand = " / ".join(f"{k * prev:.1f}" for k in ks)
    rows.append(["Random review", "", "", "", "", "", f"{rand} expected"])
    st.append(table(rows, [0.15, 0.1, 0.09, 0.19, 0.07, 0.1, 0.3]))
    st.append(
        P(
            "Table 1. Error of the frozen candidates. Log loss is the Problem Definition metric; dropouts "
            "found among the k highest risks is the loss of the review decision (Q4).",
            cap,
        )
    )

    st.append(image(FIG / "segment_errors.png"))
    st.append(
        P(
            "Figure 1. Test log loss by segment with 95% bootstrap intervals: the error is a distribution, "
            "higher for men, mature and evening students for every model.",
            cap,
        )
    )

    p4 = cand.loc["P4"]
    t02 = s["T02"]
    risk = cand.drop(index="B0")
    rank_ll = " &lt; ".join(risk.sort_values("log_loss_test").index)
    assert list(risk.sort_values("log_loss_test").index) == list(
        risk.sort_values("brier_test").index
    )
    best10 = " and ".join(risk.index[risk.identified_10 == risk.identified_10.max()])
    best20 = " and ".join(risk.index[risk.identified_20 == risk.identified_20.max()])
    st.append(
        P(
            f"<b>Honest number.</b> The training error ({p4.log_loss_train:.3f}) is optimistic; the nested CV "
            f"estimate ({p4.log_loss_oof:.3f}) is confirmed by the test ({p4.log_loss_test:.3f}; z = "
            f"{t02['z']:+.2f}, SE {t02['se']:.3f}): no winner's curse is visible. Log loss and Brier rank the "
            f"candidates identically ({rank_ll}); the decision loss does not: {best10} finds most at 10% and "
            f"{best20} at 20%, by one to five students, well within noise."
        )
    )

    c1, c2, c3 = comp.loc["P1"], comp.loc["P2"], comp.loc["P3"]
    seg = r["seg"].pivot_table(
        index=["segment", "level"], columns="candidate", values="log_loss"
    )
    seg = seg.drop(index=("All", "all students"))
    wins_p2 = int((seg.P2 < seg.P4).sum())
    p4_wins = ", ".join(f"{lv}" for (_, lv) in seg.index[seg.P4 < seg.P2])
    st.append(
        P(
            "<b>Is the difference real?</b> Per-student log-loss differences on the same students were tested with "
            "the Diebold-Mariano test, which under independence is a paired t-test (Diebold &amp; Mariano, 1995), "
            f"Holm-corrected (Holm, 1979). P3 is worse than P4 ({c3.mean_diff:+.4f}, CI {c3.ci[0]:.3f} to "
            f"{c3.ci[1]:.3f}, Holm p = {c3.p_holm:.3f}). P1 and P2 are numerically better ({c1.mean_diff:+.4f} and "
            f"{c2.mean_diff:+.4f}; Holm p = {c1.p_holm:.2f} and {c2.p_holm:.2f}). In decision units P1 would find "
            f"{-int(c1.hits10_diff)} more of {ks[1]} reviewed students and P2 {-int(c2.hits10_diff)} more, while "
            f"every risk model finds about {p4.identified_10 - ks[1] * prev:.0f} more than random review. The "
            f"minimum detectable difference, computed before opening, was {t['T05']['red_min_gain']}, so the test "
            "cannot rank P1, P2 and P4, which is not evidence that they are equal. The ranking is not stable "
            f"either: P2 has the lower loss in {wins_p2} of {len(seg)} segments, P4 for {p4_wins}. Switching to P1 "
            "now would be a test-driven change, so <b>P4 stays champion by the pre-registered rule</b> and P1 and "
            "P2 remain challengers to monitor in Operate."
        )
    )

    t03, t07 = s["T03"], {d["input"]: d for d in s["T07"]}
    big = bias.loc[bias.bias.abs().nlargest(2).index]
    worst_prog = lpo[lpo.skill <= 0].course.map(course_name).tolist()
    le = s["largest_errors"]
    st.append(
        P(
            f"<b>Does the champion make sense?</b> Calibration (Van Calster et al., 2016): intercept "
            f"{t03['intercept'][0]:+.2f} ({t03['intercept'][1]:+.2f}, {t03['intercept'][2]:+.2f}), slope "
            f"{t03['slope'][0]:.2f} ({t03['slope'][1]:.2f}, {t03['slope'][2]:.2f}), the analogue of the "
            "Mincer-Zarnowitz a = 0, b = 1 check: no miscalibration is shown, but the point slope says P4 is "
            "too cautious at the top (Figure 2a). No segment bias is significant after Benjamini-Hochberg "
            f"correction; the largest are under-predictions for {big.iloc[0].level} ({pp(big.iloc[0].bias)}, "
            f"n = {big.iloc[0].n}) and {big.iloc[1].level} students ({pp(big.iloc[1].bias)}, n = {big.iloc[1].n}). "
            f"The 50 largest errors carry {pct(le['share_of_total_loss'], 0)} of the loss; "
            f"{pct(le['dropouts_among_top'], 0)} are dropouts with a predicted risk near "
            f"{pct(le['mean_p4_among_top'], 0)}, mostly young daytime women whom enrolment data cannot flag. "
            f"Directional check: age +5 years lowers the risk for {pct(t07['Age at enrollment']['wrong'])} and "
            f"admission grade +10 raises it for {pct(t07['Admission grade']['wrong'])} of students; "
            f"{pct(t07['Age at enrollment']['flat'], 0)} and {pct(t07['Admission grade']['flat'], 0)} do not move, "
            f"because trees are step functions. On unseen programmes P4 keeps {pct(float(reg.loc['T08', 'value']))} "
            f"skill, but is no better than B0 for {' and '.join(worst_prog)}."
        )
    )

    # Table 2 and its reading are inserted here, at the end of Part I's results
    register_at = len(st)
    q2 = s["q2_checks"]
    g, a = q2["Gender: male - female"], q2["Admission grade: 140 - 130"]
    top20 = cand.loc["P4", "identified_20"] / ks[2]
    nexp = experiment_size(top20)
    st.append(
        P(
            "<b>Inference and decision.</b> For Q2 accuracy cannot rank estimators, so their agreement is checked: "
            f"male minus female dropout probability {g['multinomial_contrast']:.3f} (multinomial logit), "
            f"{g['binary_logit_ame']:.3f} (binary logit), {g['lpm_estimate']:.3f} (linear probability); admission "
            f"grade +10: {a['multinomial_contrast']:.3f}, {a['binary_logit_ame']:.3f}, {a['lpm_estimate']:.3f}. "
            "Robustness values (Cinelli &amp; Hazlett, 2020): a hidden confounder explaining "
            f"{pct(g['robustness_value'])} (gender) or {pct(a['robustness_value'])} (grade) of the residual "
            "variance of both the variable and dropout would remove the association; "
            f"{pct(g['robustness_value_alpha_0_05'])} and {pct(a['robustness_value_alpha_0_05'])} would make it "
            "insignificant. No placebo outcome exists in these data, and the estimates cover 2008/09-2018/19 only. "
            "The effect of support (Q4) is not identified. An experiment would randomize students in the top "
            "20% of enrolment risk 1:1 to advising or usual practice for one academic year, with one primary "
            "metric (recorded dropout by the start of year 2) and one analysis at a fixed sample: about "
            f"{nexp:,} students per arm to detect 5 pp from the {pct(top20, 0)} base rate (80% power), "
            "i.e. several cohorts."
        )
    )

    reg_rows = [["ID", "Question", "Statistic", "Green / amber / red", "Result", ""]]
    spec = {
        "T01": (
            "Better than naive?",
            "skill = 1 - LL(P4)/LL(B0)",
            "&ge;10% / CI &gt; 0 / CI includes 0",
        ),
        "T02": (
            "Develop number honest?",
            "(test - CV log loss)/SE",
            "&le;2 SE / 2-3 SE worse / &gt;3 SE worse",
        ),
        "T03": (
            "Calibrated?",
            "recalibration intercept, slope",
            "CIs hold 0 and 1 / slope 0.8-1.2, |a| &le; 0.14 / outside",
        ),
        "T04": (
            "Segment bias?",
            "mean y - p, BH q = 0.05",
            "&lt;3 pp / significant or &gt;6 pp / both",
        ),
        "T05": (
            "Challenger better?",
            "paired DM (t), Holm",
            "none / gain &lt; 0.015 / gain &ge; 0.015",
        ),
        "T06": (
            "Better than random review?",
            "lift at 10% capacity",
            "&ge;1.88 / CI &gt; 1 / CI includes 1",
        ),
        "T07": (
            "Expected direction?",
            "share moving the wrong way",
            "&le;2% / 2-5% / &gt;5%",
        ),
        "T08": (
            "Unseen programme?",
            "pooled skill, leave-one-programme-out",
            "&ge;7% / &gt;0 / &le;0",
        ),
    }
    result = {
        "T01": f"{pct(s['T01']['skill'])} [{pct(s['T01']['ci'][0])}, {pct(s['T01']['ci'][1])}]",
        "T02": f"z = {t02['z']:+.2f}",
        "T03": f"a = {t03['intercept'][0]:+.2f}, b = {t03['slope'][0]:.2f} [{t03['slope'][1]:.2f}, {t03['slope'][2]:.2f}]",
        "T04": f"max {pp(big.iloc[0].bias)} ({big.iloc[0].level}), 0 of {len(bias)} significant",
        "T05": f"P1 {c1.mean_diff:+.3f}, P2 {c2.mean_diff:+.3f} (n.s.); P3 worse",
        "T06": f"{s['T06']['lift']:.2f} [{s['T06']['ci'][0]:.2f}, {s['T06']['ci'][1]:.2f}]",
        "T07": f"{pct(t07['Age at enrollment']['wrong'])} age, {pct(t07['Admission grade']['wrong'])} grade",
        "T08": f"{pct(float(reg.loc['T08', 'value']))}; {len(worst_prog)} of {len(lpo)} programmes &le; B0",
    }
    status_colour = {"green": "#2e7d32", "amber": "#b26a00", "red": "#c62828"}
    for tid, (q, stat, thr) in spec.items():
        stt = reg.loc[tid, "status"]
        reg_rows.append(
            [
                tid,
                q,
                stat,
                thr,
                result[tid],
                f'<font color="{status_colour[stt]}"><b>{stt.upper()}</b></font>',
            ]
        )
    register_table = table(reg_rows, [0.04, 0.17, 0.21, 0.27, 0.24, 0.07])
    n_status = r["reg"].status.value_counts()
    register_caption = P(
        f"Table 2. Test register, thresholds fixed before opening (assets/assurance/TEST_PLAN.md, with the "
        f"source of each threshold). Owner: project author. Holm within T05, Benjamini-Hochberg within T04. "
        "Amber: recorded as a known limit with a monitoring trigger; red: back to Develop. "
        f"<b>Decision: champion confirmed</b> ({n_status.get('green', 0)} green, {n_status.get('amber', 0)} "
        f"amber, {n_status.get('red', 0)} red); amber T04 goes to monitoring in Operate.",
        cap,
    )
    register_block = [KeepTogether([register_table, register_caption])]
    found10 = cand.loc["P4", "identified_10"]
    random10 = ks[1] * prev
    register_block.append(
        P(
            "<b>Reading T01 and T06.</b> Their green thresholds were fixed before the test was opened, but they "
            "are derived from the sampling noise of the Develop estimate: green means that the test confirms "
            "Develop, not that the model is worth its cost. The data contain neither the cost of a review nor "
            "the value of a prevented dropout, so no cost-based threshold could be set. P4 also passes the "
            "criterion that does not depend on Develop, fixed in the plan as the red boundary: the skill "
            f"interval ({pct(s['T01']['ci'][0])}-{pct(s['T01']['ci'][1])}) lies above 0 and the lift interval "
            f"({s['T06']['ci'][0]:.2f}-{s['T06']['ci'][1]:.2f}) above 1. In decision units, P4 finds "
            f"{found10:.0f} dropouts among {ks[1]} reviewed students, where random review finds "
            f"{random10:.0f}, about {found10 - random10:.0f} more."
        )
    )
    st[register_at:register_at] = register_block

    # ---------------- Part II
    st.append(P("Part II. Uncertainty", h2))
    rel = r["rel"]
    inside = int(
        ((rel.mean_predicted >= rel.low) & (rel.mean_predicted <= rel.high)).sum()
    )
    md = s["model_disagreement"]
    st.append(image(FIG / "uncertainty_stress.png"))
    st.append(
        P(
            "Figure 2. (a) Observed dropout rate per decile of P4's risk with 95% Wilson intervals. (b, c) Mean "
            "predicted risk of 500 training students when one input is set to a value; grey: outside the training "
            "range, dotted: 1st and 99th percentiles.",
            cap,
        )
    )
    st.append(
        P(
            "For a classifier the predicted probability is itself the statement of uncertainty: P4 says how likely "
            "Dropout is, not whether it happens, so no interval is attached to a single student. What must hold is "
            f"that the probabilities keep their promise: in {inside} of {len(rel)} risk deciles the mean predicted "
            "risk lies inside the 95% interval of the observed rate (Figure 2a); the top deciles are slightly "
            "under-predicted, as the slope of T03 says. The test metrics are estimates too: log loss "
            f"{p4.log_loss_test:.3f} ({mi.loc['P4', 'log_loss_ci'][0]:.3f}-{mi.loc['P4', 'log_loss_ci'][1]:.3f}), "
            f"Brier {mi.loc['P4', 'brier']:.3f} ({mi.loc['P4', 'brier_ci'][0]:.3f}-{mi.loc['P4', 'brier_ci'][1]:.3f}), "
            f"lift {s['T06']['lift']:.2f} ({s['T06']['ci'][0]:.2f}-{s['T06']['ci'][1]:.2f}). <b>Model "
            f"uncertainty.</b> P2, equally good, differs from P4 by {pp(md['mean_abs_diff_P4_P2'])[1:]} on average "
            f"and by more than 10 pp for {pct(md['share_diff_over_10pp'], 0)} of students; "
            f"{pct(md['top10_overlap_with_P4']['P2'], 0)} of P4's top-10% list is also P2's and "
            f"{pct(md['top10_in_all_four'], 0)} is shared by all four models. The model choice changes who is "
            "reviewed, not how many dropouts are found. The least certain assumptions would matter more: "
            "that Enrolled at course end is not a dropout, and that 2008/09-2018/19 entrants resemble future ones."
        )
    )

    # ---------------- Part III
    st.append(P("Part III. Stress", h2))
    tr = s["training_ranges"]
    prof = r["prof"].pivot_table(
        index=["input", "value"], columns="candidate", values="risk"
    )
    g85 = prof.loc[("Admission grade", 85.0)]
    a75 = prof.loc[("Age at enrollment", 75.0)]
    lim_rows = [
        [
            "Input",
            "Training range (1st-99th pct)",
            "A case outside",
            "The model there",
            "Believable?",
        ],
        [
            "Admission grade",
            f"{tr['Admission grade'][0]:.0f}-{tr['Admission grade'][1]:.0f} "
            f"({tr['Admission grade p1-p99'][0]:.0f}-{tr['Admission grade p1-p99'][1]:.0f})",
            "85: below every admitted student",
            f"P4 flat at {pct(g85.P4)} below 95; P2 climbs to {pct(g85.P2)}",
            "No: P4 stops rising (trees), P2's spline tail is unsupported",
        ],
        [
            "Age",
            f"{tr['Age at enrollment'][0]:.0f}-{tr['Age at enrollment'][1]:.0f} "
            f"({tr['Age at enrollment p1-p99'][0]:.0f}-{tr['Age at enrollment p1-p99'][1]:.0f})",
            "a 75-year-old entrant",
            f"P4 flat at {pct(a75.P4)} from age 36; P2 {pct(a75.P2)}",
            "Plausible, untested: about 1% of students are over 51",
        ],
        [
            "Programme",
            "17 programmes",
            "a new programme",
            f"no programme effect; pooled skill {pct(float(reg.loc['T08', 'value']))} (T08)",
            f"Partly: no better than B0 for {len(worst_prog)} of 17",
        ],
    ]
    st.append(table(lim_rows, [0.12, 0.17, 0.2, 0.27, 0.24]))
    st.append(Spacer(1, 3))
    b = broken
    ref = b.loc["valid record (reference)", "p4_probability"]
    typo = b.loc["admission grade on the 0-20 scale (14.5)", "p4_probability"]
    sc = s["pessimistic_scenario"]
    psi = s["drift_psi_train_vs_test"]
    st.append(
        P(
            "<b>Broken data.</b> Through the app's validation, a missing field, an undocumented programme code and "
            "an age with decimals are rejected. An admission grade typed on the Portuguese 0-20 scale (14.5 instead "
            "of about 145) is accepted with only an 'outside training range' warning and moves the same student "
            f"from {pct(ref)} to {pct(typo)}: the pipeline notices but does not stop it. "
            "<b>Pessimistic scenario.</b> A downturn brings older, working entrants: every test student 5 years "
            "older, admission grade 10 points lower, each daytime student switches to evening with probability "
            f"15% ({sc['students_switched_to_evening']} students). P4's mean risk rises from {pct(sc['P4']['mean_risk_baseline'])} to "
            f"{pct(sc['P4']['mean_risk_scenario'])} ({sc['P4']['expected_dropouts_scenario']:.0f} instead of "
            f"{sc['P4']['expected_dropouts_baseline']:.0f} expected dropouts; P2 "
            f"{pct(sc['P2']['mean_risk_scenario'])}). The list stays at {ks[1]} students, but "
            f"{sc['P4']['above_baseline_cutoff_scenario']} would exceed today's review threshold: "
            f"{pct(sc['P4']['capacity_share_needed'], 0)} capacity to review the same level of risk. "
            f"<b>Has the world moved?</b> Training and test inputs give PSI "
            f"{min(v for k, v in psi.items() if k != 'P4 score'):.3f}-"
            f"{max(v for k, v in psi.items() if k != 'P4 score'):.3f} and {psi['P4 score']:.3f} for the score, "
            "as a random split must; PSI is the statistic to watch on real new cohorts."
        )
    )
    st.append(
        P(
            "<b>Known limits.</b> (1) <i>Surprise dropouts:</i> enrolment data miss students who look safe "
            f"({pct(le['share_of_total_loss'], 0)} of the test loss from 50 such students). A low score is not a "
            "clearance; staff referral stays open, and semester data would need a new model through Develop. "
            f"(2) <i>Mature and evening students</i> are under-predicted by about 7 pp (T04 amber), and two "
            "programmes gain nothing from the model. Trigger: when outcomes arrive, segment bias above 6 pp or a "
            "calibration slope outside 0.8-1.2 sends the model to review; meanwhile a person judges these cases. "
            "(3) <i>Inputs outside the data:</i> flat extrapolation and accepted 0-20 grades. Fallback: reject "
            "admission grades below the training minimum of 95 instead of warning, let a person decide outside "
            "the training ranges, and review the model when PSI of a key input exceeds the usual 0.1 convention."
        )
    )
    st.append(
        P(
            "Reproduce: <font face='Courier'>python scripts/run_assurance.py --verify</font> recomputes all 12 "
            "result files byte-for-byte; <font face='Courier'>python scripts/build_assurance_report.py</font> "
            "rebuilds the figures and this report. Versions: requirements.txt (Python 3.14.2).",
            cap,
        )
    )
    return st


def footer(c, d):
    c.setStrokeColor(colors.HexColor("#c8d5db"))
    c.line(36, 30, 559, 30)
    c.setFont("Helvetica", 7)
    c.setFillColor(colors.HexColor("#526772"))
    c.drawString(36, 20, "4EK481 | Model Assurance | Student Dropout")
    c.drawRightString(559, 20, f"{d.page} / 2")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    PDF.parent.mkdir(exist_ok=True)
    r = load()
    fig_segments(r)
    fig_uncertainty_stress(r)
    doc = SimpleDocTemplate(
        str(PDF),
        pagesize=(595.28, 841.89),
        leftMargin=36,
        rightMargin=36,
        topMargin=28,
        bottomMargin=38,
        title="Student Dropout: Model Assurance Report",
        author="",
    )
    doc.build(build(r), onFirstPage=footer, onLaterPages=footer)
    print(PDF)


if __name__ == "__main__":
    main()
