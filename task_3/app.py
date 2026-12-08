"""Single-page Taipy dashboard for assignment 3."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taipy.gui.builder as tgb
from taipy.gui import Gui

from task_3.charts import CONFIG
from task_3.loader import ASSIGNED_TEAM, DEFAULT_DATA, MODEL, OUTCOMES, load
from task_3.metrics import number, probability
from task_3.views import (
    CHART_HEIGHT,
    FIRST_CARD,
    filtered_cards,
    group_summary,
    selected_card,
)

ALL = "all"
OUTCOME_OPTIONS = [(ALL, "Все исходы"), *OUTCOMES.items()]


def card_choices(cards):
    return [
        (str(i), f"№ {i} · {OUTCOMES[row.outcome]} · {probability(row.reconstructed)}")
        for i, row in cards.iterrows()
    ]


def update(state, values):
    with state:
        for key, value in values.items():
            setattr(state, key, value)


def refresh_card(state, *_):
    update(state, selected_card(DATA, state.card))


def refresh_outcome(state, *_):
    cards = filtered_cards(DATA, state.outcome)
    options = card_choices(cards)
    with state:
        state.card_options = options
        if state.card not in dict(options):
            state.card = options[0][0]
    refresh_card(state)
    update(state, group_summary(DATA, state.outcome))


def reset_filters(state, *_):
    with state:
        state.outcome = ALL
        state.card = str(FIRST_CARD)
    refresh_outcome(state)


def chart(binding, height=CHART_HEIGHT):
    tgb.chart(figure="{" + binding + "}", plot_config=CONFIG, height=f"{height}px")


def text(value, class_name="shap-note"):
    tgb.text(value, mode="raw", class_name=class_name)


def panel_title(title):
    text(title, "shap-panel-title")


def build_page(page):
    with page:
        with tgb.part(class_name="shap-dashboard"):
            with tgb.part(class_name="shap-header"):
                text("Почему модель приняла это решение", "shap-title")
                text("{model_note}", "shap-context")
                with tgb.part(class_name="shap-filters"):
                    tgb.selector(
                        "{outcome}",
                        lov=OUTCOME_OPTIONS,
                        dropdown=True,
                        value_by_id=True,
                        label="Исход",
                        on_change=refresh_outcome,
                    )
                    tgb.selector(
                        "{card}",
                        lov="{card_options}",
                        dropdown=True,
                        value_by_id=True,
                        label="Карточка",
                        on_change=refresh_card,
                    )
                    tgb.button(
                        "Сбросить фильтры",
                        on_action=reset_filters,
                        class_name="shap-reset",
                    )
            with tgb.part(class_name="shap-content"):
                with tgb.part(class_name="shap-decision"):
                    text("{card_title}", "shap-card-title")
                    with tgb.part(class_name="shap-decision-result shap-score"):
                        text("Оценка карточки моделью:", "shap-decision-label")
                        text("{card_value}", "{card_value_class}")
                    with tgb.part(class_name="shap-decision-result"):
                        text("Решение модели:", "shap-decision-label")
                        text("{model_decision}", "shap-decision-value")
                    with tgb.part(class_name="shap-decision-result"):
                        text("Решение аналитика SOC:", "shap-decision-label")
                        text("{soc_decision}", "shap-decision-value")
                with tgb.part(class_name="shap-analysis"):
                    text("Выбранная карточка", "shap-analysis-title")
                    with tgb.part(class_name="shap-section shap-first"):
                        panel_title("1. Вклады SHAP в оценку карточки")
                        chart("waterfall_fig")
                    with tgb.part(class_name="shap-section"):
                        panel_title("2. Суммарные вклады относительно порога")
                        chart("balance_fig", 245)
                        text("{balance_note}")
                    with tgb.part(class_name="shap-group"):
                        text("Групповой анализ", "shap-analysis-title")
                        text("{group_scope}", "shap-context")
                    with tgb.part(class_name="shap-section shap-first"):
                        panel_title("3. Топ-10 признаков по среднему модулю SHAP")
                        chart("importance_fig")
                    with tgb.part(class_name="shap-section"):
                        panel_title("4. Средние вклады SHAP со знаком по исходам")
                        chart("signed_fig")

    return page


def initialize(data_path=DEFAULT_DATA):
    global DATA, outcome, card, card_options, model_note
    DATA = load(data_path or DEFAULT_DATA)
    outcome = ALL
    card = str(FIRST_CARD)
    card_options = card_choices(DATA.cards)
    model_note = (
        f"Группа SHAP №{ASSIGNED_TEAM} · модель {MODEL} · порог {number(DATA.threshold * 100, 2)}%"
        f" · {DATA.cards.time.min():%d.%m.%Y} — {DATA.cards.time.max():%d.%m.%Y}, MSK"
    )
    globals().update(selected_card(DATA, card))
    globals().update(group_summary(DATA, outcome))
    return page


page = build_page(tgb.Page())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Задание 3 — SHAP")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--port", type=int, default=5014)
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    initialize(args.data)
    Gui(page, css_file="styles.css").run(
        host="127.0.0.1",
        port=args.port,
        title="Задание 3 · SHAP",
        dark_mode=False,
        use_reloader=False,
        run_browser=False,
        watermark="",
        margin="0px",
        stylekit=False,
    )
