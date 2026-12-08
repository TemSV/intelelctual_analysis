"""Build all visible answers from the same verified data."""

import numpy as np
import pandas as pd

from task_3 import charts, metrics
from task_3.loader import ASSIGNED_TEAM, OUTCOMES, select

CONFIRMED = 519646
DOUBTFUL = 520015
FALSE_ALARM = 526940
FIRST_CARD = FALSE_ALARM
CHART_HEIGHT = 375
CASE_FIELDS = {
    CONFIRMED: ["freq_Наименование", "Команда", "Наименование"],
    DOUBTFUL: ["dst", "Команда", "Hostname атакующего"],
    FALSE_ALARM: ["categoryHigh", "Алерт", "Команда"],
}


def selected_card(data, card_id):
    card_id = int(card_id)
    c = data.cards.loc[card_id]
    decision = "в приоритете" if c.proba >= data.threshold else "ниже порога"
    actual = "инцидент" if c.y_true else "не инцидент"
    missed = c.outcome == "FN"
    shap = data.shap.loc[card_id]
    values = shap[data.features].astype(float)
    positive = values.clip(lower=0).sum()
    negative = values.clip(upper=0).sum()
    required = float(np.log(data.threshold / (1 - data.threshold)) - shap.base)
    if positive < required:
        balance_note = "Даже сумма всех повышающих вкладов не достигает порога."
    elif positive + negative < required:
        balance_note = "Повышающих вкладов хватало для порога, но понижающие опустили итог ниже него."
    else:
        balance_note = (
            "После учёта понижающих вкладов итог остался на уровне порога или выше."
        )
    return {
        "card_title": f"Выбрана карточка № {card_id}",
        "card_value": metrics.probability(c.proba),
        "card_value_class": ("shap-value shap-risk" if missed else "shap-value"),
        "model_decision": decision,
        "soc_decision": actual,
        "waterfall_fig": charts.waterfall(data, card_id, CHART_HEIGHT),
        "balance_fig": charts.contribution_balance(
            positive, negative, required, missed
        ),
        "balance_note": balance_note,
    }


def filtered_cards(data, outcome):
    cards = select(data)
    return cards.loc[cards.outcome.eq(outcome)] if outcome in OUTCOMES else cards


def group_summary(data, outcome):
    cards = filtered_cards(data, outcome)
    values = data.shap.loc[cards.index, data.features]
    ranking = values.abs().mean().sort_values(ascending=False, kind="stable")
    signed = values[ranking.head(6).index].groupby(cards.outcome).mean()
    signed = signed.reindex([o for o in ("TP", "FP", "FN", "TN") if o in signed.index])
    scope = charts.OUTCOME_NAMES.get(outcome, "Все исходы")
    return {
        "group_scope": f"Группа SHAP №{ASSIGNED_TEAM} · {scope}",
        "importance_fig": charts.importance_bars(ranking.head(10), CHART_HEIGHT),
        "signed_fig": charts.outcome_bars(
            signed, cards.outcome.value_counts(), CHART_HEIGHT
        ),
    }


def overview(data):
    rows = []
    for card_id, card in select(data).iterrows():
        gap = (card.reconstructed - data.threshold) * 100
        rows.append(
            {
                "Карточка": str(card_id),
                "Оценка": metrics.probability(card.reconstructed),
                "Решение модели": "В приоритете" if gap >= 0 else "Ниже порога",
                "Вердикт SOC": "Решён" if card.y_true else "False Positive",
                "Исход": card.outcome,
                "От порога, п. п.": metrics.number(gap, 4, signed=True),
            }
        )
    return pd.DataFrame(rows)


def comparison(data):
    cards = select(data)
    rank = data.importance[ASSIGNED_TEAM]
    leader = rank.index[0]
    practice_rank = data.practice_importance.index.get_loc(leader) + 1
    return {
        "importance_fig": charts.importance_comparison(data, ASSIGNED_TEAM),
        "global_note": f"«{metrics.label(leader)}» занимает 1-е место в группе {ASSIGNED_TEAM} и {practice_rank}-е место на учебной выборке. Показаны пять ведущих полей из каждого среза.",
        "scope_count": str(len(cards)),
    }


def signed_view(data, field):
    cards = select(data)
    signed = data.shap.loc[cards.index, field]
    means = signed.groupby(cards.outcome).mean().reindex(OUTCOMES)
    summary = " · ".join(
        f"{outcome} {metrics.number(value, 3, signed=True)}"
        for outcome, value in means.items()
    )
    return {
        "signed_fig": charts.signed_card_bars(cards, signed),
        "signed_note": f"Средние вклады по исходам (по две карточки)\n{summary}",
    }


def cases(data):
    alarm = data.shap.loc[FALSE_ALARM]
    return {
        "confirmed_fig": charts.case_bars(data, CONFIRMED, CASE_FIELDS[CONFIRMED]),
        "doubtful_fig": charts.case_bars(data, DOUBTFUL, CASE_FIELDS[DOUBTFUL]),
        "false_alarm_fig": charts.case_bars(
            data, FALSE_ALARM, CASE_FIELDS[FALSE_ALARM]
        ),
        "confirmed_result": f"Карточка {CONFIRMED} · {metrics.probability(data.cards.loc[CONFIRMED, 'reconstructed'])} · инцидент найден (TP)",
        "doubtful_result": f"Карточка {DOUBTFUL} · {metrics.probability(data.cards.loc[DOUBTFUL, 'reconstructed'])} · пропуск инцидента (FN)",
        "false_alarm_result": f"Карточка {FALSE_ALARM} · {metrics.probability(data.cards.loc[FALSE_ALARM, 'reconstructed'])} · ложная тревога (FP)",
        "confirmed_button": f"Открыть карточку {CONFIRMED}",
        "doubtful_button": f"Открыть карточку {DOUBTFUL}",
        "false_alarm_button": f"Открыть карточку {FALSE_ALARM}",
        "false_alarm_evidence": f"Поле «Команда» пустое, а его вклад {metrics.number(alarm['Команда'], 3, signed=True)}. Вклад категории события {metrics.number(alarm['categoryHigh'], 3, signed=True)}, алерта {metrics.number(alarm['Алерт'], 3, signed=True)}. Итоговая оценка выше порога {metrics.probability(data.threshold)}.",
        "false_alarm_soc": "SOC признал изменения штатной активностью сотрудника. Стоит сверить, почему поле «Команда» пустое. Как заполнение изменит оценку, покажет отдельный прогон модели.",
        "confirmed_evidence": "Команда содержит попытку эксплуатации GPON CVE-2018-10561 и CVE-2018-10562 с IP 123.7.221.71. Вклад текста команды +0,998, правила +0,810, частоты правила в обучении +1,656.",
        "confirmed_soc": "SOC описывает безуспешную попытку эксплуатации тех же CVE с попыткой установки mozi. Вердикт — «Решён», IP на мониторинге. Содержание команды и разбор SOC согласуются с направлением её вклада.",
        "doubtful_evidence": "Команда описывает EternalBlue и CVE-2017-0144, но её вклад отрицательный: −0,696. Поле dst даёт −1,129, Hostname атакующего −0,333. Оценка модели остаётся намного ниже порога.",
        "doubtful_soc": "SOC фиксирует успешную эксплуатацию SMB v1 и эскалацию в карточку 519975. Вердикт — «Решён». Отрицательный вклад команды объясняет поведение модели, но содержательно расходится с описанной атакой; причину ошибки SHAP сам по себе не устанавливает.",
    }
