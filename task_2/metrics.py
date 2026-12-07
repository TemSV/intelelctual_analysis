"""Numerical functions for the SOC inference dashboard."""

import math

import numpy as np
import pandas as pd


def wilson(k, n):
    if n == 0:
        return None, None
    z = 1.959963984540054
    p = k / n
    den = 1 + z * z / n
    middle = (p + z * z / (2 * n)) / den
    delta = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0, middle - delta), min(1, middle + delta)


def ratio(a, b):
    return a / b if b else None


def counts(d, threshold=0.18):
    v = d.loc[d.valid]
    real = v.label.eq(1)
    selected = v.score.ge(threshold)
    tp = int((real & selected).sum())
    fn = int((real & ~selected).sum())
    fp = int((~real & selected).sum())
    tn = int((~real & ~selected).sum())
    return dict(
        total=len(d),
        n=len(v),
        incidents=tp + fn,
        tp=tp,
        fn=fn,
        fp=fp,
        tn=tn,
        unknown=int(d.label.isna().sum()),
        excluded=int((d.label.notna() & ~d.valid).sum()),
        miss=ratio(fn, tp + fn),
        recall=ratio(tp, tp + fn),
        precision=ratio(tp, tp + fp),
        agreement=ratio(tp + tn, len(v)),
        queue=ratio(tp + fp, len(v)),
        selected_all=int(d.score.ge(threshold).sum()),
        selected_all_share=ratio(int(d.score.ge(threshold).sum()), len(d)),
        coverage=ratio(len(v), len(d)),
        ci=wilson(fn, tp + fn),
    )


def weekly(d, threshold):
    rows = []
    for week, g in d.groupby("week", sort=True):
        c = counts(g, threshold)
        if c["incidents"]:
            lo, hi = c["ci"]
            rows.append(
                dict(
                    week=week,
                    miss=c["miss"],
                    lo=lo,
                    hi=hi,
                    incidents=c["incidents"],
                    fn=c["fn"],
                    coverage=c["coverage"],
                    total=c["total"],
                )
            )
    return pd.DataFrame(
        rows,
        columns=["week", "miss", "lo", "hi", "incidents", "fn", "coverage", "total"],
    )


def gains(d, threshold):
    v = d.loc[d.valid]
    c = counts(d, threshold)
    if v.empty or not c["incidents"]:
        return None
    # Group equal scores before accumulating: a score threshold never splits ties.
    groups = (
        v.groupby("score", sort=True)
        .agg(n=("id", "size"), real=("label", "sum"))
        .iloc[::-1]
    )
    x = np.r_[0, groups.n.cumsum().to_numpy() / len(v)]
    y = np.r_[0, groups.real.cumsum().to_numpy() / c["incidents"]]
    return dict(x=x, y=y, point=(c["queue"], c["recall"]))


def categories(d, threshold, minimum=10):
    rows = []
    for name, g in d.groupby("category", sort=True):
        c = counts(g, threshold)
        if c["incidents"] >= minimum:
            lo, hi = c["ci"]
            rows.append(
                dict(
                    category=name,
                    incidents=c["incidents"],
                    fn=c["fn"],
                    miss=c["miss"],
                    lo=lo,
                    hi=hi,
                )
            )
    return (
        pd.DataFrame(rows, columns=["category", "incidents", "fn", "miss", "lo", "hi"])
        .sort_values(["miss", "incidents"], ascending=[False, False], kind="stable")
        .reset_index(drop=True)
    )


def threshold_sweep(d, selected_threshold=0.18):
    """Evaluate every observed decision boundary, keeping equal scores together.

    searchsorted(side='left') counts scores strictly below tau, so scores exactly
    at the boundary remain in priority, as in counts(). No score bins are used.
    """
    v = d.loc[d.valid].sort_values("score", kind="stable")
    if v.empty:
        return pd.DataFrame(columns=["threshold", "selected", "fn", "queue", "miss"])
    scores = v.score.to_numpy()
    thresholds = np.unique(np.r_[0.0, scores, selected_threshold, 1.0])
    before = np.searchsorted(scores, thresholds, side="left")
    positives = v.label.eq(1).to_numpy()
    cumulative = np.r_[0, positives.cumsum()]
    fn = cumulative[before]
    incidents = int(positives.sum())
    selected = len(v) - before
    return pd.DataFrame(
        {
            "threshold": thresholds,
            "selected": selected,
            "fn": fn,
            "queue": selected / len(v),
            "miss": fn / incidents if incidents else np.full(len(thresholds), np.nan),
        }
    )


def monthly(d, threshold):
    return [
        dict(month=month, **counts(g, threshold))
        for month, g in d.groupby("month", sort=True)
    ]


def severity_outcomes(d, threshold=0.18):
    """Use the source severity levels, without score bins or sampled thresholds."""
    levels = ["Критическая", "Высокая", "Средняя", "Низкая", "Не указано"]
    rows = []
    for level in levels:
        group = d.loc[d.severity.eq(level)]
        if group.empty:
            continue
        c = counts(group, threshold)
        rows.append(
            dict(
                severity=level,
                n=c["n"],
                incidents=c["incidents"],
                tp=c["tp"],
                fn=c["fn"],
                miss=c["miss"],
            )
        )
    return pd.DataFrame(
        rows, columns=["severity", "n", "incidents", "tp", "fn", "miss"]
    )


def ranking_curves(d):
    """ROC and PR evaluated at tied score groups, independently of chosen tau."""
    v = d.loc[d.valid]
    positives = int(v.label.eq(1).sum())
    negatives = len(v) - positives
    if not positives:
        return None
    groups = (
        v.groupby("score").agg(n=("id", "size"), positive=("label", "sum")).iloc[::-1]
    )
    tp = np.r_[0, groups.positive.cumsum().to_numpy()]
    fp = np.r_[0, (groups.n - groups.positive).cumsum().to_numpy()]
    recall = tp / positives
    precision = np.divide(
        tp, tp + fp, out=np.ones(len(tp), dtype=float), where=(tp + fp) > 0
    )
    fpr = fp / negatives if negatives else None
    return dict(
        recall=recall,
        precision=precision,
        fpr=fpr,
        thresholds=np.r_[np.inf, groups.index.to_numpy()],
        prevalence=positives / len(v),
        auc=float(np.trapezoid(recall, fpr)) if negatives else None,
        ap=float(np.sum(np.diff(recall) * precision[1:])),
    )
