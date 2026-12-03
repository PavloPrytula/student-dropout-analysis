"""Model Assurance: one-time evaluation of the frozen candidates on the reserved test set.

Every threshold comes from assets/assurance/test_plan.json, committed before the
test rows were scored. Nothing here refits, recalibrates or reselects a model on
test rows. T08, the Q2 checks and the stress inputs use training rows only.
"""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix
from scipy import stats
from scipy.special import logit
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from .data import FEATURES, load_data
from .decision import tie_key
from .inference import FORMULA, variables

ASSURE = Path("assets/assurance")
PLAN = json.loads((ASSURE / "test_plan.json").read_text())
FROZEN = json.loads((ASSURE / "frozen_models.json").read_text())
CANDIDATES = ["B0", "P1", "P2", "P3", "P4", "P1B"]
EPS = 1e-15


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_frozen() -> None:
    """Refuse to run unless data, split and every model match the frozen hashes."""
    assert sha256("data/data.csv") == FROZEN["data_sha256"], "data changed"
    assert sha256("assets/results/split.json") == FROZEN["split_sha256"], (
        "split changed"
    )
    for name, entry in FROZEN["models"].items():
        assert sha256(entry["file"]) == entry["sha256"], f"{name} changed"


def load_split(dry_run: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return training and test rows with row_id (0-based CSV position) and binary y.

    dry_run replaces the test rows with 885 training rows so that the code can be
    exercised without opening the test set; its numbers are meaningless.
    """
    raw = load_data()
    split = json.loads(Path("assets/results/split.json").read_text())
    frame = raw.assign(
        row_id=np.arange(len(raw)), y=raw.Target.eq("Dropout").astype(int)
    )
    train = frame.iloc[split["train"]].copy()
    if dry_run:
        return train, train.sample(len(split["test"]), random_state=0)
    return train, frame.iloc[split["test"]].copy()


def unit_log_loss(y, p) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def top_k_hits(y, p, row_id, k: int) -> int:
    """Dropouts among the k highest risks; ties by the Develop hash, then row_id."""
    tie = np.array([tie_key(r) for r in row_id])
    order = np.lexsort((row_id, tie, -p))
    return int(y[order[:k]].sum())


def bootstrap_index(n: int) -> np.ndarray:
    cfg = PLAN["bootstrap"]
    rng = np.random.default_rng(cfg["seed"])
    return rng.integers(0, n, size=(cfg["resamples"], n))


def ci(values) -> list[float]:
    return np.quantile(values, [0.025, 0.975]).tolist()


def colour(test_id: str, status: str, value, detail: str) -> dict:
    return {"test": test_id, "status": status, "value": value, "detail": detail}


# ---------------------------------------------------------------- Part I


def candidate_table(test, preds, train, train_preds, oof) -> pd.DataFrame:
    """Error of every candidate on test, next to training error and nested OOF."""
    rows = []
    y = test.y.to_numpy()
    n = len(y)
    prev = y.mean()
    for c in CANDIDATES:
        p = preds[c]
        row = {
            "candidate": c,
            "log_loss_train": log_loss(train.y, train_preds[c]),
            "log_loss_oof": log_loss(oof.y, oof[c]),
            "log_loss_test": log_loss(y, p),
            "brier_test": brier_score_loss(y, p),
            "average_precision_test": average_precision_score(y, p),
        }
        for q in PLAN["capacities"]:
            k = int(np.floor(q * n))
            h = top_k_hits(y, p, test.row_id.to_numpy(), k)
            row[f"identified_{int(q * 100)}"] = h
            row[f"lift_{int(q * 100)}"] = h / (k * prev)
        rows.append(row)
    table = pd.DataFrame(rows)
    b0 = table.set_index("candidate").loc["B0", "log_loss_test"]
    table["skill_vs_B0"] = 1 - table.log_loss_test / b0
    return table


def run_tests(test, preds, oof, boot) -> tuple[list[dict], dict]:
    """T01-T07 on the test rows, thresholds from the committed plan."""
    t = PLAN["tests"]
    y = test.y.to_numpy()
    rid = test.row_id.to_numpy()
    n = len(y)
    loss = {c: unit_log_loss(y, preds[c]) for c in CANDIDATES}
    detail: dict = {}
    out = []

    # T01 skill over the naive benchmark
    skill = 1 - loss["P4"].mean() / loss["B0"].mean()
    boot_skill = 1 - loss["P4"][boot].mean(1) / loss["B0"][boot].mean(1)
    lo, hi = ci(boot_skill)
    s = "red" if lo <= 0 else "green" if skill >= t["T01"]["green_min"] else "amber"
    out.append(
        colour("T01", s, skill, f"skill {skill:.3f}, 95% CI {lo:.3f} to {hi:.3f}")
    )
    detail["T01"] = {"skill": skill, "ci": [lo, hi]}

    # T02 winner's curse: test log loss against the Develop OOF number
    ll = loss["P4"].mean()
    se = loss["P4"][boot].mean(1).std(ddof=1)
    z = (ll - PLAN["develop_oof_log_loss_P4"]) / se
    s = (
        "green"
        if abs(z) <= t["T02"]["green_abs_max_se"]
        else "red"
        if z > t["T02"]["red_worse_than_se"]
        else "amber"
    )
    out.append(
        colour("T02", s, z, f"test {ll:.4f} vs OOF 0.5395, SE {se:.4f}, z {z:+.2f}")
    )
    detail["T02"] = {"test_log_loss": ll, "se": se, "z": z}

    # T03 calibration intercept (offset) and slope
    lp = logit(np.clip(preds["P4"], EPS, 1 - EPS))
    fam = sm.families.Binomial()
    intercept = sm.GLM(y, np.ones(n), family=fam, offset=lp).fit()
    slope = sm.GLM(y, sm.add_constant(lp), family=fam).fit()
    a, (a_lo, a_hi) = intercept.params[0], intercept.conf_int()[0]
    b, (b_lo, b_hi) = slope.params[1], slope.conf_int()[1]
    lo_s, hi_s = t["T03"]["slope_amber_range"]
    if a_lo <= 0 <= a_hi and b_lo <= 1 <= b_hi:
        s = "green"
    elif lo_s <= b <= hi_s and abs(a) <= t["T03"]["intercept_amber_abs_max"]:
        s = "amber"
    else:
        s = "red"
    out.append(
        colour(
            "T03",
            s,
            [a, b],
            f"intercept {a:+.3f} ({a_lo:+.3f}, {a_hi:+.3f}); slope {b:.3f} ({b_lo:.3f}, {b_hi:.3f})",
        )
    )
    detail["T03"] = {"intercept": [a, a_lo, a_hi], "slope": [b, b_lo, b_hi]}

    # T04 bias by segment, test rows and (programmes) training OOF
    seg = segment_bias(test, preds["P4"], boot, oof)
    worst = seg.loc[seg.bias.abs().idxmax()]
    sig = seg.bh_significant
    big = seg.bias.abs() > t["T04"]["red_abs_min"]
    if (sig & big).any():
        s = "red"
    elif sig.any() or big.any():
        s = "amber"
    elif (seg.bias.abs() < t["T04"]["green_abs_max"]).all():
        s = "green"
    else:
        s = "amber"
    out.append(
        colour(
            "T04",
            s,
            float(worst.bias),
            f"largest |bias| {worst.bias:+.3f} in {worst.segment}={worst.level} ({worst.source}); "
            f"{int(sig.sum())} BH-significant of {len(seg)}",
        )
    )
    detail["T04"] = seg

    # T05 paired comparisons, Diebold-Mariano under independence = paired t
    rows = []
    for c in PLAN["challengers"]:
        d = loss[c] - loss["P4"]  # positive: P4 better
        res = stats.ttest_1samp(d, 0.0)
        rows.append(
            {
                "challenger": c,
                "mean_diff": d.mean(),
                "ci": ci(d[boot].mean(1)),
                "p": res.pvalue,
                "hits10_diff": top_k_hits(y, preds["P4"], rid, int(0.1 * n))
                - top_k_hits(y, preds[c], rid, int(0.1 * n)),
            }
        )
    comp = pd.DataFrame(rows)
    comp["p_holm"] = holm(comp.p.to_numpy())
    better = (comp.p_holm < t["T05"]["alpha"]) & (comp.mean_diff < 0)
    if not better.any():
        s = "green"
    elif (-comp.mean_diff[better] >= t["T05"]["red_min_gain"]).any():
        s = "red"
    else:
        s = "amber"
    out.append(
        colour(
            "T05",
            s,
            comp.mean_diff.tolist(),
            "; ".join(
                f"{r.challenger}-P4 {r.mean_diff:+.4f} (Holm p {r.p_holm:.3f})"
                for r in comp.itertuples()
            ),
        )
    )
    detail["T05"] = comp

    # T06 lift at the primary capacity
    k = int(np.floor(PLAN["primary_capacity"] * n))
    lift = top_k_hits(y, preds["P4"], rid, k) / (k * y.mean())
    boot_lift = [
        top_k_hits(y[i], preds["P4"][i], rid[i], k) / (k * y[i].mean()) for i in boot
    ]
    lo, hi = ci(boot_lift)
    s = "red" if lo <= 1 else "green" if lift >= t["T06"]["green_min"] else "amber"
    out.append(
        colour("T06", s, lift, f"lift {lift:.2f}, 95% CI {lo:.2f} to {hi:.2f}, k {k}")
    )
    detail["T06"] = {"lift": lift, "ci": [lo, hi], "k": k}

    # T07 directional checks on test inputs (no outcomes used)
    dirs = directional(test[FEATURES], load_model("P4"))
    worst_share = max(r["wrong"] for r in dirs)
    wrong_mean = any(np.sign(r["mean_change"]) != r["expected_sign"] for r in dirs)
    if worst_share > t["T07"]["red_min"] or wrong_mean:
        s = "red"
    elif worst_share > t["T07"]["green_max"]:
        s = "amber"
    else:
        s = "green"
    out.append(
        colour(
            "T07",
            s,
            worst_share,
            "; ".join(
                f"{r['input']}: wrong {r['wrong']:.1%}, flat {r['flat']:.1%}"
                for r in dirs
            ),
        )
    )
    detail["T07"] = dirs
    return out, detail


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def benjamini_hochberg(p: np.ndarray, q: float) -> np.ndarray:
    """Boolean rejections at false discovery rate q."""
    m = len(p)
    order = np.argsort(p)
    passed = p[order] <= q * np.arange(1, m + 1) / m
    k = np.max(np.nonzero(passed)[0]) + 1 if passed.any() else 0
    reject = np.zeros(m, bool)
    reject[order[:k]] = True
    return reject


def segments(frame: pd.DataFrame) -> pd.DataFrame:
    spec = PLAN["tests"]["T04"]["test_segments"]["Age band"]
    return pd.DataFrame(
        {
            "Gender": frame["Gender"].map({0: "female", 1: "male"}),
            "Age band": pd.cut(
                frame["Age at enrollment"], spec["bins"], labels=spec["labels"]
            ).astype(str),
            "Daytime/evening attendance": frame["Daytime/evening attendance"].map(
                {1: "daytime", 0: "evening"}
            ),
        },
        index=frame.index,
    )


def segment_bias(test, p, boot, oof) -> pd.DataFrame:
    """Mean residual y - p per pre-registered segment with bootstrap SE and BH."""
    rows = []
    y = test.y.to_numpy()
    resid = y - p
    seg = segments(test)
    for col in seg:
        for level in sorted(seg[col].unique()):
            mask = (seg[col] == level).to_numpy()
            b = resid[mask].mean()
            se = np.array([resid[i][mask[i]].mean() for i in boot]).std(ddof=1)
            rows.append(
                dict(
                    source="test",
                    segment=col,
                    level=level,
                    n=int(mask.sum()),
                    bias=b,
                    se=se,
                )
            )
    # Programmes: training out-of-fold predictions, programmes with >= 100 students
    resid_oof = oof.y - oof.P4
    for course, r in resid_oof.groupby(oof.Course):
        if len(r) >= 100:
            rows.append(
                dict(
                    source="training OOF",
                    segment="Course",
                    level=str(course),
                    n=len(r),
                    bias=r.mean(),
                    se=r.std(ddof=1) / np.sqrt(len(r)),
                )
            )
    table = pd.DataFrame(rows)
    table["p"] = 2 * stats.norm.sf(np.abs(table.bias / table.se))
    table["bh_significant"] = benjamini_hochberg(
        table.p.to_numpy(), PLAN["tests"]["T04"]["q"]
    )
    return table


def load_model(name: str):
    return joblib.load(FROZEN["models"][name]["file"])


def directional(X: pd.DataFrame, model, ranges=None) -> list[dict]:
    """Share of students whose risk moves the wrong way when one input is raised."""
    cfg = PLAN["tests"]["T07"]
    base = model.predict_proba(X)[:, 1]
    out = []
    for check in cfg["checks"]:
        col = check["input"]
        cap = (ranges or TRAIN_RANGES)[col][1]
        Z = X.copy()
        Z[col] = np.minimum(Z[col] + check["delta"], cap)
        d = (model.predict_proba(Z)[:, 1] - base) * check["expected_sign"]
        tol = cfg["tolerance"]
        out.append(
            {
                "input": col,
                "delta": check["delta"],
                "expected_sign": check["expected_sign"],
                "right": float((d > tol).mean()),
                "flat": float((np.abs(d) <= tol).mean()),
                "wrong": float((d < -tol).mean()),
                "mean_change": float(d.mean() * check["expected_sign"]),
            }
        )
    return out


def leave_programme_out(train) -> dict:
    """T08 on training rows only: refit frozen P4 and B0 without one programme."""
    p4, b0 = load_model("P4"), load_model("B0")
    y_all, p4_all, b0_all, per = [], [], [], []
    for course in sorted(train.Course.unique()):
        held = train.Course == course
        fit_X, fit_y = train.loc[~held, FEATURES], train.y[~held]
        m4 = clone(p4).fit(fit_X, fit_y)
        m0 = clone(b0).fit(fit_X, fit_y)
        p_4 = m4.predict_proba(train.loc[held, FEATURES])[:, 1]
        p_0 = m0.predict_proba(train.loc[held, FEATURES])[:, 1]
        yy = train.y[held].to_numpy()
        y_all.append(yy)
        p4_all.append(p_4)
        b0_all.append(p_0)
        per.append(
            {
                "course": int(course),
                "n": int(held.sum()),
                "log_loss_P4": unit_log_loss(yy, p_4).mean(),
                "log_loss_B0": unit_log_loss(yy, p_0).mean(),
            }
        )
    y, p4p, b0p = map(np.concatenate, (y_all, p4_all, b0_all))
    skill = 1 - unit_log_loss(y, p4p).mean() / unit_log_loss(y, b0p).mean()
    t = PLAN["tests"]["T08"]
    s = (
        "red"
        if skill <= t["red_max"]
        else "green"
        if skill >= t["green_min"]
        else "amber"
    )
    table = pd.DataFrame(per)
    table["skill"] = 1 - table.log_loss_P4 / table.log_loss_B0
    return {
        "result": colour(
            "T08",
            s,
            skill,
            f"pooled skill {skill:.3f} on unseen programmes; "
            f"{int((table.skill <= 0).sum())} of {len(table)} programmes at or below B0",
        ),
        "table": table,
    }


def segment_errors(test, preds, boot) -> pd.DataFrame:
    """Log loss of B0, P2, P4 per segment with bootstrap intervals (error distribution)."""
    rows = []
    y = test.y.to_numpy()
    seg = segments(test).assign(All="all students")
    for col in ["All", *segments(test).columns]:
        for level in sorted(seg[col].unique()):
            mask = (seg[col] == level).to_numpy()
            for c in ["B0", "P2", "P4"]:
                loss = unit_log_loss(y, preds[c])
                vals = np.array([loss[i][mask[i]].mean() for i in boot])
                lo, hi = np.quantile(vals, [0.025, 0.975])
                rows.append(
                    dict(
                        segment=col,
                        level=level,
                        n=int(mask.sum()),
                        candidate=c,
                        log_loss=loss[mask].mean(),
                        low=lo,
                        high=hi,
                    )
                )
    return pd.DataFrame(rows)


def largest_errors(test, p, n_top=50) -> dict:
    """Where the 50 largest log-loss contributions come from, against the test mix."""
    loss = unit_log_loss(test.y.to_numpy(), p)
    top = test.iloc[np.argsort(-loss)[:n_top]]
    seg_top, seg_all = segments(top), segments(test)
    return {
        "share_of_total_loss": float(np.sort(loss)[-n_top:].sum() / loss.sum()),
        "dropouts_among_top": float(top.y.mean()),
        "mean_p4_among_top": float(p[np.argsort(-loss)[:n_top]].mean()),
        "mix_top_vs_all": {
            col: {
                "top": seg_top[col].value_counts(normalize=True).round(3).to_dict(),
                "all": seg_all[col].value_counts(normalize=True).round(3).to_dict(),
            }
            for col in seg_all
        },
    }


# ---------------------------------------------------------------- Part II


def reliability(test, p, bins=10) -> pd.DataFrame:
    """Decile bins of predicted risk: mean prediction, observed rate, Wilson 95 % CI."""
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    rows = []
    for b in sorted(np.unique(q)):
        m = q == b
        n, k = int(m.sum()), int(test.y.to_numpy()[m].sum())
        lo, hi = wilson(k, n)
        rows.append(
            dict(
                bin=int(b),
                n=n,
                mean_predicted=p[m].mean(),
                observed=k / n,
                low=lo,
                high=hi,
            )
        )
    return pd.DataFrame(rows)


def wilson(k, n, z=1.96):
    phat = k / n
    centre = (phat + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def metric_intervals(test, preds, boot) -> pd.DataFrame:
    y = test.y.to_numpy()
    rows = []
    for c in CANDIDATES:
        loss = unit_log_loss(y, preds[c])
        br = (y - preds[c]) ** 2
        rows.append(
            dict(
                candidate=c,
                log_loss=loss.mean(),
                log_loss_ci=ci(loss[boot].mean(1)),
                brier=br.mean(),
                brier_ci=ci(br[boot].mean(1)),
            )
        )
    return pd.DataFrame(rows)


def model_disagreement(test, preds) -> dict:
    """How much equally good models differ for the same students and lists."""
    n = len(test)
    k = int(np.floor(PLAN["primary_capacity"] * n))
    rid = test.row_id.to_numpy()
    lists = {}
    for c in ["P1", "P2", "P3", "P4"]:
        tie = np.array([tie_key(r) for r in rid])
        lists[c] = set(rid[np.lexsort((rid, tie, -preds[c]))[:k]])
    diff = np.abs(preds["P4"] - preds["P2"])
    return {
        "mean_abs_diff_P4_P2": float(diff.mean()),
        "p90_abs_diff_P4_P2": float(np.quantile(diff, 0.9)),
        "max_abs_diff_P4_P2": float(diff.max()),
        "share_diff_over_10pp": float((diff > 0.10).mean()),
        "top10_overlap_with_P4": {
            c: len(lists[c] & lists["P4"]) / k for c in ["P1", "P2", "P3"]
        },
        "top10_in_all_four": len(set.intersection(*lists.values())) / k,
    }


# ---------------------------------------------------------------- Part III


def training_ranges(train) -> dict:
    num = ["Age at enrollment", "Admission grade", "Previous qualification (grade)"]
    return {c: [float(train[c].min()), float(train[c].max())] for c in num} | {
        f"{c} p1-p99": train[c].quantile([0.01, 0.99]).tolist() for c in num
    }


def profile_curves(train) -> pd.DataFrame:
    """Average predicted risk (partial dependence) of P4 and P2 along age and grade,
    inside and beyond the training range. Uses training inputs only."""
    sample = train[FEATURES].sample(500, random_state=PLAN["bootstrap"]["seed"])
    grids = {
        "Age at enrollment": np.arange(17, 86, 1.0),
        "Admission grade": np.arange(60, 201, 2.5),
    }
    rows = []
    for c in ["P2", "P4"]:
        m = load_model(c)
        for col, grid in grids.items():
            for v in grid:
                rows.append(
                    dict(
                        candidate=c,
                        input=col,
                        value=v,
                        risk=m.predict_proba(sample.assign(**{col: v}))[:, 1].mean(),
                    )
                )
    return pd.DataFrame(rows)


def broken_data(train) -> list[dict]:
    """Feed realistic data errors through the app's validation, then the champion."""
    from .production import validate

    base = train[FEATURES].iloc[[0]].reset_index(drop=True)
    cases = {
        "valid record (reference)": base,
        "admission grade on the 0-20 scale (14.5)": base.assign(
            **{"Admission grade": 14.5}
        ),
        "admission grade missing": base.assign(**{"Admission grade": None}),
        "age 75 (outside training range)": base.assign(**{"Age at enrollment": 75}),
        "programme code not in the documentation (9999)": base.assign(Course=9999),
        "age typed with decimals (19.5)": base.assign(**{"Age at enrollment": 19.5}),
    }
    p4 = load_model("P4")
    out = []
    for label, frame in cases.items():
        v = validate(frame.astype(object))
        row = v.rows.iloc[0]
        prob = (
            float(p4.predict_proba(v.inputs[FEATURES])[:, 1][0])
            if row.status == "valid"
            else None
        )
        out.append(
            dict(
                case=label,
                status=row.status,
                errors=row.errors,
                warnings=row.warnings,
                p4_probability=prob,
            )
        )
    # What the champion would say if the 0-20 grade slipped past validation
    out.append(
        dict(
            case="0-20 grade forced into the model (no validation)",
            status="not validated",
            errors="",
            warnings="",
            p4_probability=float(
                p4.predict_proba(base.assign(**{"Admission grade": 14.5}))[:, 1][0]
            ),
        )
    )
    return out


def pessimistic_scenario(test, preds) -> dict:
    """A cohort story turned into consistent inputs (test inputs only, no outcomes).

    Story: a downturn brings older, working entrants. Every student is 5 years
    older (capped at the training maximum), admission grade 10 points lower
    (floored at the training minimum), and 15 % of daytime students switch to
    evening attendance. Compare with the baseline at fixed 10 % capacity.
    """
    rng = np.random.default_rng(PLAN["bootstrap"]["seed"])
    X = test[FEATURES].copy()
    S = X.copy()
    S["Age at enrollment"] = np.minimum(
        S["Age at enrollment"] + 5, TRAIN_RANGES["Age at enrollment"][1]
    )
    S["Admission grade"] = np.maximum(
        S["Admission grade"] - 10, TRAIN_RANGES["Admission grade"][0]
    )
    day = S["Daytime/evening attendance"].eq(1).to_numpy()
    switch = day & (rng.random(len(S)) < 0.15)
    S.loc[switch, "Daytime/evening attendance"] = 0
    k = int(np.floor(PLAN["primary_capacity"] * len(X)))
    out = {}
    for c in ["P2", "P4"]:
        m = load_model(c)
        base, scen = preds[c], m.predict_proba(S)[:, 1]
        cutoff = np.sort(base)[::-1][k - 1]
        out[c] = {
            "mean_risk_baseline": float(base.mean()),
            "mean_risk_scenario": float(scen.mean()),
            "expected_dropouts_baseline": float(base.sum()),
            "expected_dropouts_scenario": float(scen.sum()),
            "above_baseline_cutoff_scenario": int((scen >= cutoff).sum()),
            "capacity_share_needed": float((scen >= cutoff).mean()),
        }
    out["students_switched_to_evening"] = int(switch.sum())
    return out


def psi(expected, actual, bins=10) -> float:
    """Population stability index with training deciles as bins."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift(train, test, preds_train, preds_test) -> dict:
    cols = ["Age at enrollment", "Admission grade", "Previous qualification (grade)"]
    out = {c: psi(train[c], test[c]) for c in cols}
    out["P4 score"] = psi(preds_train, preds_test)
    return out


# ------------------------------------------------- Inference (Q2) checks


def q2_checks(train) -> dict:
    """Estimator agreement and robustness value for Q2, training rows only."""
    v = variables(train)
    X = dmatrix(FORMULA, v, return_type="dataframe")
    y = train.y.to_numpy()
    out = {}
    # Binary logit of Dropout vs not, average marginal effects for the same contrasts
    logit_fit = sm.GLM(y, X, family=sm.families.Binomial()).fit(cov_type="HC0")
    for label, col, lo, hi in [
        ("Gender: male - female", "Gender", 0, 1),
        ("Admission grade: 140 - 130", "admission", 0, 1),
    ]:
        A = dmatrix(X.design_info, v.assign(**{col: lo}), return_type="dataframe")
        B = dmatrix(X.design_info, v.assign(**{col: hi}), return_type="dataframe")
        out[label] = {
            "binary_logit_ame": float(
                (logit_fit.predict(B) - logit_fit.predict(A)).mean()
            )
        }
    # Linear probability model with the same design; robustness value (Cinelli & Hazlett 2020)
    lpm = sm.OLS(y, X).fit()
    lpm_hc = sm.OLS(y, X).fit(cov_type="HC0")
    dof = lpm.df_resid
    for label, term in [
        ("Gender: male - female", "Gender"),
        ("Admission grade: 140 - 130", "admission"),
    ]:
        tval = lpm.tvalues[term]
        f = abs(tval) / np.sqrt(dof)
        f_crit = stats.t.ppf(0.975, dof - 1) / np.sqrt(dof - 1)
        f_alpha = max(f - f_crit, 0)
        out[label] |= {
            "lpm_estimate": float(lpm.params[term]),
            "lpm_hc0_se": float(lpm_hc.bse[term]),
            "robustness_value": float(0.5 * (np.sqrt(f**4 + 4 * f**2) - f**2)),
            "robustness_value_alpha_0_05": float(
                0.5 * (np.sqrt(f_alpha**4 + 4 * f_alpha**2) - f_alpha**2)
            ),
        }
    saved = pd.read_csv("assets/results/Q2_contrasts.csv").set_index("contrast")
    for label in out:
        out[label]["multinomial_contrast"] = float(
            saved.loc[label, "dropout_probability_difference"]
        )
    return out


TRAIN_RANGES: dict = {}


def run(out_dir: Path, dry_run: bool = False) -> dict:
    """The one-time evaluation. Writes every number and table to out_dir."""
    check_frozen()
    train, test = load_split(dry_run)
    TRAIN_RANGES.update(
        {c: [float(train[c].min()), float(train[c].max())] for c in FEATURES[:4]}
    )
    models = {c: load_model(c) for c in CANDIDATES}
    preds = {c: models[c].predict_proba(test[FEATURES])[:, 1] for c in CANDIDATES}
    train_preds = {
        c: models[c].predict_proba(train[FEATURES])[:, 1] for c in CANDIDATES
    }
    oof = pd.read_csv("assets/results/oof.csv")
    oof = oof.merge(train[["row_id", "Course"]], on="row_id", validate="one_to_one")
    assert (
        oof.y.to_numpy() == train.set_index("row_id").loc[oof.row_id, "y"].to_numpy()
    ).all()

    boot = bootstrap_index(len(test))
    table = candidate_table(test, preds, train, train_preds, oof)
    register, detail = run_tests(test, preds, oof, boot)
    t08 = leave_programme_out(train)
    register.append(t08["result"])

    out_dir.mkdir(parents=True)
    pd.DataFrame({"row_id": test.row_id, "y": test.y} | preds).to_csv(
        out_dir / "test_predictions.csv", index=False
    )
    table.to_csv(out_dir / "candidates.csv", index=False)
    pd.DataFrame(register).to_csv(out_dir / "register.csv", index=False)
    detail["T04"].to_csv(out_dir / "segment_bias.csv", index=False)
    detail["T05"].to_csv(out_dir / "comparisons.csv", index=False)
    t08["table"].to_csv(out_dir / "leave_programme_out.csv", index=False)
    segment_errors(test, preds, boot).to_csv(
        out_dir / "segment_errors.csv", index=False
    )
    reliability(test, preds["P4"]).to_csv(out_dir / "reliability.csv", index=False)
    metric_intervals(test, preds, boot).to_csv(
        out_dir / "metric_intervals.csv", index=False
    )
    profile_curves(train).to_csv(out_dir / "profile_curves.csv", index=False)
    pd.DataFrame(broken_data(train)).to_csv(out_dir / "broken_data.csv", index=False)
    summary = {
        "T01": detail["T01"],
        "T02": detail["T02"],
        "T03": detail["T03"],
        "T06": detail["T06"],
        "T07": detail["T07"],
        "largest_errors": largest_errors(test, preds["P4"]),
        "model_disagreement": model_disagreement(test, preds),
        "training_ranges": training_ranges(train),
        "pessimistic_scenario": pessimistic_scenario(test, preds),
        "drift_psi_train_vs_test": drift(train, test, train_preds["P4"], preds["P4"]),
        "q2_checks": q2_checks(train),
        "test_n": len(test),
        "test_prevalence": float(test.y.mean()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return {"register": register, "table": table, "summary": summary}
