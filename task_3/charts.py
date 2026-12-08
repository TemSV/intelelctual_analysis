"""Neutral encodings: position, length and signed contributions on a common scale."""

import textwrap

import numpy as np
import plotly.graph_objects as go

from task_3.metrics import contributions, label, number

INK = "#36444e"
PALE = "#aeb7bd"
GRID = "#e8ebee"
CONFIG = {"displayModeBar": False, "responsive": True, "scrollZoom": False}
RISK = "#ae3742"
OUTCOME_COLORS = {"TP": "#3e505e", "FP": "#8796a2", "FN": RISK, "TN": "#bcc5cc"}
OUTCOME_NAMES = {
    "TP": "Найденные инциденты",
    "FP": "Ложные тревоги",
    "FN": "Пропуски",
    "TN": "Верно отклонённые",
}


def wrapped(text, width=28):
    return "<br>".join(textwrap.wrap(text, width, break_long_words=True))


def style(fig, height=400, left=180):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=left, r=35, t=22, b=58),
        font=dict(family="Segoe UI, Arial", size=12, color=INK),
        paper_bgcolor="white",
        plot_bgcolor="white",
        hoverlabel=dict(bgcolor="white"),
        separators=", ",
        legend=dict(orientation="h", x=0, y=1.15, font=dict(size=11)),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=PALE, automargin=True)
    fig.update_yaxes(showgrid=False, automargin=True)
    return fig


def waterfall(data, card_id, height=460):
    row = data.shap.loc[int(card_id)]
    threshold_logit = float(np.log(data.threshold / (1 - data.threshold)))
    parts = contributions(data, card_id)
    labels = (
        ["Базовая оценка"]
        + [
            wrapped(label(f), 22) if f in data.features else f"Сумма: {f.lower()}"
            for f in parts.field
        ]
        + ["Итог модели"]
    )
    values = [float(row.base)] + parts.value.tolist() + [0]
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=["absolute"] + ["relative"] * len(parts) + ["total"],
            y=labels,
            x=values,
            customdata=values[:-1] + [float(row.base + parts.value.sum())],
            cliponaxis=False,
            increasing=dict(marker=dict(color=INK)),
            decreasing=dict(marker=dict(color=PALE)),
            totals=dict(marker=dict(color="#65747e")),
            connector=dict(line=dict(color="#c7cdd2", width=1)),
            hovertemplate="%{y}<br>%{customdata:+.6f}<extra></extra>",
        )
    )
    style(fig, height, 138)
    fig.update_layout(margin_r=62)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Логарифм шансов инцидента", title_font_size=12)
    # A separate value column stays readable even when the plot is narrow.
    for row_label, value in zip(
        labels, values[:-1] + [float(row.base + parts.value.sum())]
    ):
        fig.add_annotation(
            x=1.02,
            y=row_label,
            xref="paper",
            yref="y",
            text=number(value, 2, True),
            xanchor="left",
            showarrow=False,
            font=dict(size=11),
        )
    fig.add_vline(x=threshold_logit, line_dash="dot", line_color=INK)
    fig.add_annotation(
        x=threshold_logit,
        y=1,
        yref="paper",
        yanchor="bottom",
        text=f"Порог {number(data.threshold * 100, 2)}%",
        showarrow=False,
        font=dict(size=11),
    )
    # Keep every intermediate point and the threshold visible.
    steps = np.cumsum(values[:-1])
    lo, hi = min(0, steps.min(), threshold_logit), max(0, steps.max(), threshold_logit)
    padding = max((hi - lo) * 0.14, 0.8)
    fig.update_xaxes(range=[lo - padding, hi + padding])
    return fig


def contribution_balance(positive, negative, required, missed):
    net = positive + negative
    values = [positive, negative, net]
    extent = max(positive, abs(negative), abs(required), 0.1)
    fig = go.Figure(
        go.Bar(
            x=values,
            y=["Повышающие", "Понижающие", "Сумма вкладов"],
            orientation="h",
            marker_color=[INK, "#8796a2", RISK if missed else INK],
            text=[number(value, 2, signed=True) for value in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:+.3f}<extra></extra>",
        )
    )
    style(fig, 245, 112)
    fig.update_layout(margin_t=36)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(
        title="Сумма SHAP, логарифм шансов",
        range=[
            min(negative, required, 0) - 0.24 * extent,
            max(positive, required, 0) + 0.24 * extent,
        ],
        zeroline=True,
    )
    fig.add_vline(x=required, line_dash="dot", line_color=INK)
    fig.add_annotation(
        x=required,
        y=1,
        yref="paper",
        yanchor="bottom",
        showarrow=False,
        text=f"Для порога: {number(required, 2, signed=True)}",
    )
    return fig


def importance_bars(ranking, height):
    fig = go.Figure(
        go.Bar(
            orientation="h",
            x=ranking.tolist(),
            y=[wrapped(label(field), 22) for field in ranking.index],
            marker_color="#667783",
            text=[number(value, 2) for value in ranking],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Средний модуль вклада: %{x:.4f}<extra></extra>",
        )
    )
    style(fig, height, 138)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(
        title="Средний |SHAP|, логарифм шансов",
        range=[0, float(ranking.max()) * 1.15 or 1],
    )
    return fig


def outcome_bars(signed, counts, height):
    fig = go.Figure()
    names = [wrapped(label(field), 22) for field in signed]
    for outcome, row in signed.iterrows():
        fig.add_bar(
            orientation="h",
            name=f"{OUTCOME_NAMES[outcome]} · {counts[outcome]}",
            x=row.tolist(),
            y=names,
            marker_color=OUTCOME_COLORS[outcome],
            hovertemplate="%{y}<br>Средний вклад: %{x:+.3f}<extra>%{fullData.name}</extra>",
        )
    style(fig, height, 138)
    fig.update_layout(
        barmode="group",
        margin_t=73,
        legend=dict(x=0, xref="container", y=1, yref="container", yanchor="top"),
    )
    limit = float(signed.abs().to_numpy().max()) or 1
    fig.update_xaxes(
        title="Средний SHAP, логарифм шансов", range=[-limit * 1.1, limit * 1.1]
    )
    fig.update_yaxes(autorange="reversed")
    fig.add_vline(x=0, line_width=1, line_color=PALE, layer="below")
    return fig


def case_bars(data, card_id, fields):
    values = data.shap.loc[int(card_id), fields].astype(float)
    fig = go.Figure(
        go.Bar(
            x=values.tolist(),
            y=[wrapped(label(f), 25) for f in fields],
            orientation="h",
            marker_color=[INK if v >= 0 else PALE for v in values],
            text=[number(v, 3, True) for v in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:+.6f}<extra></extra>",
        )
    )
    style(fig, 245, 180)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(
        title="Вклад, логарифм шансов",
        range=[-2, 2],
        title_font_size=12,
    )
    return fig


def importance_comparison(data, team):
    group = data.importance[team]
    practice = data.practice_importance
    leaders = list(dict.fromkeys([*group.head(5).index, *practice.head(5).index]))
    fields = [wrapped(label(field), 22) for field in leaders]
    fig = go.Figure()
    for name, scores, color in [
        (f"Группа {team} · {len(data.cards)}", group, INK),
        (f"Практика · {data.practice_size}", practice, PALE),
    ]:
        fig.add_bar(
            name=name,
            x=scores.loc[leaders].tolist(),
            y=fields,
            orientation="h",
            marker_color=color,
            hovertemplate="%{y}<br>Средний модуль вклада: %{x:.3f}",
        )
    style(fig, 425, 135)
    fig.update_layout(barmode="group", margin_t=42)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Средний модуль вклада", rangemode="tozero")
    return fig


def signed_card_bars(cards, values):
    fig = go.Figure(
        go.Bar(
            x=values.tolist(),
            y=[
                f"{cards.loc[card_id, 'outcome']} · {card_id}"
                for card_id in values.index
            ],
            orientation="h",
            marker_color=[INK if value >= 0 else PALE for value in values],
            text=[number(value, 3, signed=True) for value in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Вклад: %{x:+.4f}<extra></extra>",
        )
    )
    span = max(float(values.abs().max()) * 1.15, 0.1)
    style(fig, 425, 95)
    fig.update_layout(margin_r=44)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Вклад, логарифм шансов", range=[-span, span])
    fig.add_vline(x=0, line_width=1, line_color=PALE)
    return fig
