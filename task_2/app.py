"""SOC decision dashboard: overview first, threshold diagnostics on demand."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taipy.gui.builder as tgb
from taipy.gui import Gui

from task_2.charts import CONFIG
from task_2.loader import THRESHOLD, SEVERITIES, Filters, load, month_label
from task_2.views import compute

OVERVIEW = "Обзор"
QUALITY = "Порог и метрики"


def active_filters(state):
    return Filters(
        period_map[state.period],
        tuple(state.severities or ()),
        round(float(state.threshold), 3),
    )


def refresh(state, var_name=None, value=None):
    with state:
        for key, item in compute(DATA, active_filters(state)).items():
            setattr(state, key, item)


def change_view(state, var_name=None, value=None):
    with state:
        state.show_overview = state.view == OVERVIEW
        state.show_quality = state.view == QUALITY


def reset(state, *_):
    with state:
        state.period = "Все месяцы"
        state.severities = []
        state.threshold = THRESHOLD
    refresh(state)


def reset_threshold(state, *_):
    state.threshold = THRESHOLD
    refresh(state)


def panel(title, figure, note, height=255):
    with tgb.part(class_name="chart-panel"):
        tgb.text(title, class_name="panel-title")
        tgb.chart(figure="{" + figure + "}", plot_config=CONFIG, height=f"{height}px")
        tgb.text("{" + note + "}", class_name="panel-note")


def build_page(page):
    with page:
        with tgb.part(class_name="dashboard"):
            with tgb.layout(columns="1 320px", class_name="dashboard-header"):
                tgb.text("Доверие к модели SOC", class_name="dashboard-title")
                with tgb.part(class_name="dataset-stamp"):
                    tgb.text("{version_label}", class_name="stamp-model")
                    tgb.text("{period_label}", class_name="stamp-period")
            with tgb.layout(columns="235px 1fr", class_name="dashboard-workspace"):
                with tgb.part(class_name="decision-rail"):
                    tgb.text("Инциденты ниже порога", class_name="hero-label")
                    tgb.text("{miss_value}", class_name="{hero_class}")
                    tgb.text("{miss_note}", class_name="hero-denominator")
                    tgb.text("{high_note}", class_name="hero-high")
                    with tgb.part(class_name="support-stat"):
                        tgb.text("{precision_value}", class_name="support-value")
                        tgb.text("тревог подтвердились", class_name="support-label")
                        tgb.text("{precision_note}", class_name="support-note")
                    with tgb.part(class_name="threshold-context"):
                        tgb.text("{threshold_value}", class_name="threshold-label")
                    with tgb.part(
                        render="{show_quality}", class_name="threshold-control"
                    ):
                        tgb.slider(
                            "{threshold}",
                            min=0,
                            max=1,
                            step=0.005,
                            on_change=refresh,
                            continuous=False,
                            width="100%",
                        )
                        tgb.button(
                            "Вернуть 0,18",
                            on_action=reset_threshold,
                            class_name="plain-button",
                        )
                with tgb.part(class_name="analysis-area"):
                    with tgb.layout(
                        columns="1fr 1fr 105px", class_name="context-filters"
                    ):
                        tgb.selector(
                            "{period}",
                            lov="{period_options}",
                            dropdown=True,
                            label="Период прогноза",
                            on_change=refresh,
                        )
                        tgb.selector(
                            "{severities}",
                            lov="{severity_options}",
                            multiple=True,
                            dropdown=True,
                            label="Критичность",
                            class_name="{severity_selector_class}",
                            on_change=refresh,
                        )
                        tgb.button(
                            "Сбросить", on_action=reset, class_name="plain-button"
                        )
                    tgb.toggle(
                        "{view}",
                        lov=[OVERVIEW, QUALITY],
                        on_change=change_view,
                        class_name="view-switch",
                    )
                    with tgb.part(render="{show_overview}"):
                        with tgb.layout(columns="1 1", class_name="chart-row"):
                            panel(
                                "Сколько инцидентов модель находит и пропускает?",
                                "confusion_fig",
                                "overview_matrix_note",
                                270,
                            )
                            panel(
                                "В каких категориях модель чаще пропускает инциденты?",
                                "categories_fig",
                                "overview_category_note",
                                270,
                            )
                        with tgb.layout(
                            columns="1 1", class_name="chart-row second-row"
                        ):
                            panel(
                                "Как менялась доля пропусков по неделям?",
                                "weekly_fig",
                                "overview_week_note",
                                225,
                            )
                            panel(
                                "Сколько инцидентов в начале отсортированной очереди?",
                                "gains_fig",
                                "overview_gains_note",
                                225,
                            )
                        with tgb.part(class_name="second-row"):
                            panel(
                                "Сколько инцидентов ниже порога на каждом уровне критичности?",
                                "severity_fig",
                                "severity_note",
                                250,
                            )
                    with tgb.part(render="{show_quality}"):
                        with tgb.layout(
                            columns="1 1", class_name="chart-row quality-row"
                        ):
                            panel("Точность и полнота (PR)", "pr_fig", "pr_note", 290)
                            panel(
                                "Обнаружение и ложные тревоги (ROC)",
                                "roc_fig",
                                "roc_note",
                                290,
                            )
    return page


def initialize(data_path=None):
    global DATA, period_map, period_options, severity_options, period, severities, threshold, version_label, period_label, view, show_overview, show_quality
    DATA = load(data_path)
    period_map = {"Все месяцы": "Все месяцы"} | {
        month_label(x): x for x in sorted(DATA.month.unique())
    }
    period_options = list(period_map)
    severity_options = [x for x in SEVERITIES if x in set(DATA.severity)]
    period = "Все месяцы"
    severities = []
    threshold = THRESHOLD
    view = OVERVIEW
    show_overview = True
    show_quality = False
    version_label = "Модель " + ", ".join(sorted(DATA.version.dropna().unique()))
    period_label = (
        f"Период: {DATA.time.min():%d.%m.%Y} — {DATA.time.max():%d.%m.%Y}, MSK"
    )
    globals().update(compute(DATA))
    return page


page = build_page(tgb.Page())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Доверие к модели SOC")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--port", type=int, default=5013)
    args = parser.parse_args()
    for stream in [sys.stdout, sys.stderr]:
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    initialize(args.data)
    Gui(page, css_file="styles.css").run(
        host="127.0.0.1",
        port=args.port,
        title="Доверие к модели SOC",
        dark_mode=False,
        use_reloader=False,
        run_browser=False,
        watermark="",
        margin="0px",
        stylekit=False,
    )
