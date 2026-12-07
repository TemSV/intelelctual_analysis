"""Calculations and captions for the dashboard."""

from task_2 import charts, metrics
from task_2.loader import Filters, integer, percent, select, month_label


def compute(data, filters=Filters()):
    d = select(data, filters)
    c = metrics.counts(d, filters.threshold)
    categories = metrics.categories(d, filters.threshold)
    levels = metrics.severity_outcomes(d, filters.threshold)
    curves = metrics.ranking_curves(d)
    high = metrics.counts(d.loc[d.severity.eq("Высокая")], filters.threshold)
    t = str(round(filters.threshold, 3)).replace(".", ",")
    selected = c["tp"] + c["fp"]
    result = {
        "miss_value": percent(c["miss"]),
        "miss_note": (
            f"{integer(c['fn'])} из {integer(c['incidents'])} инцидентов"
            if c["incidents"]
            else "Нет размеченных инцидентов"
        ),
        "agreement_value": percent(c["agreement"]),
        "hero_class": "hero-value risk" if c["fn"] else "hero-value",
        "high_note": f"Высокой критичности среди пропусков: {integer(high['fn'])}.",
        "precision_value": percent(c["precision"]),
        "precision_note": f"{integer(c['tp'])} из {integer(selected)}.",
        "threshold_value": f"Порог приоритета: {t}",
        "severity_selector_class": (
            "severity-filter is-empty" if not filters.severities else "severity-filter"
        ),
        "period_label": (
            f"Период: {d.time.min():%d.%m.%Y} — {d.time.max():%d.%m.%Y}, MSK"
            if len(d)
            else "Период: нет карточек в срезе"
        ),
        "weekly_fig": charts.weekly(metrics.weekly(d, filters.threshold), c["miss"]),
        "gains_fig": charts.gains(
            metrics.gains(d, filters.threshold), filters.threshold
        ),
        "categories_fig": charts.categories(categories, c["miss"]),
        "confusion_fig": charts.confusion(c),
        "pr_fig": charts.classification(curves, c, "pr"),
        "roc_fig": charts.classification(curves, c, "roc"),
        "severity_fig": charts.severity(levels),
        "overview_matrix_note": f"Согласие с SOC {percent(c['agreement'])}.",
        "overview_gains_note": (
            f"{percent(c['queue'])} очереди содержит {percent(c['recall'])} известных инцидентов."
            if c["incidents"]
            else "Нет известных инцидентов для оценки ранжирования."
        ),
        "overview_category_note": "Категории от 10 известных инцидентов; черты — 95% интервалы.",
        "overview_week_note": "Недели с понедельника; крайние могут быть неполными. Черты — 95% интервалы.",
        "pr_note": f"Recall {percent(c['recall'])}, Precision {percent(c['precision'])}. "
        + ("AP " + f"{curves['ap']:.3f}".replace(".", ",") + "." if curves else ""),
        "roc_note": (
            "ROC AUC " + f"{curves['auc']:.3f}".replace(".", ",") + "."
            if curves and curves["auc"] is not None
            else "Для ROC нужны оба класса."
        ),
        "severity_note": "Справа: инциденты ниже порога / всего известных инцидентов.",
        "severity_answer": (
            f"Высокая критичность: {integer(high['fn'])} из {integer(high['incidents'])} инцидентов ниже порога ({percent(high['miss'])})."
            if high["incidents"]
            else "В срезе нет известных инцидентов высокой критичности."
        ),
        "coverage_text": f"В выбранном потоке {integer(c['total'])} прогнозов: с меткой 0/1 — {integer(c['n'])} ({percent(c['coverage'])}), без метки — {integer(c['unknown'])}, исключены — {integer(c['excluded'])}.",
        "population_text": f"На всём выбранном потоке в приоритет попадают {integer(c['selected_all'])} карточки ({percent(c['selected_all_share'])}).",
    }
    result["weekly_answer"] = (
        f"Ниже порога {t} осталось {integer(c['fn'])} из {integer(c['incidents'])} инцидентов — {percent(c['miss'])}."
        if c["incidents"]
        else "Доля пропусков не определена: нет известных инцидентов."
    )
    result["gains_answer"] = (
        f"В {percent(c['queue'])} размеченной очереди содержится {percent(c['recall'])} известных инцидентов."
        if c["incidents"]
        else "Без известных инцидентов пользу ранжирования оценить нельзя."
    )
    result["categories_answer"] = (
        f"{categories.iloc[0]['category']}: ниже порога {integer(categories.iloc[0]['fn'])} из {integer(categories.iloc[0]['incidents'])} инцидентов ({percent(categories.iloc[0]['miss'])})."
        if len(categories)
        else "Нет категорий с 10 и более известными инцидентами."
    )
    result["confusion_answer"] = (
        f"Согласованность {percent(c['agreement'])}; доля инцидентов в приоритете {percent(c['precision'])}."
        if c["n"]
        else "Нет пригодных вердиктов для сравнения."
    )
    result["decision_text"] = result["weekly_answer"]
    result["coverage_warning"] = ""
    months = [x for x in metrics.monthly(d, filters.threshold) if x["unknown"]]
    if months:
        worst = max(months, key=lambda x: x["unknown"] / x["total"])
        result["coverage_warning"] = (
            f"{month_label(worst['month'])}: без метки {integer(worst['unknown'])} из {integer(worst['total'])} прогнозов ({percent(worst['unknown']/worst['total'])})."
        )
    return result
