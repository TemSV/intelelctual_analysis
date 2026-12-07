"""Question-led charts: neutral comparisons, one signal colour for missed incidents."""

import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from task_2.loader import integer, percent

INK = "#28333B"
MUTED = "#65717B"
RED = "#B7353F"
GRID = "#E5E8EB"
CONFIG = {"displayModeBar": False, "responsive": True, "scrollZoom": False}


def base():
    f = go.Figure()
    f.update_layout(
        template="none",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Arial, sans-serif", size=13, color=INK),
        margin=dict(l=45, r=16, t=12, b=42),
        showlegend=False,
        dragmode=False,
        separators=", ",
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font_size=13),
    )
    f.update_xaxes(
        showgrid=False,
        zeroline=False,
        fixedrange=True,
        automargin=True,
        tickfont_color=MUTED,
    )
    f.update_yaxes(
        showgrid=True,
        gridcolor=GRID,
        zeroline=False,
        fixedrange=True,
        automargin=True,
        tickfont_color=MUTED,
    )
    return f


def empty(message="Нет карточек с пригодным вердиктом для выбранных фильтров"):
    f = base()
    f.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(color=MUTED, size=13),
    )
    f.update_xaxes(visible=False)
    f.update_yaxes(visible=False)
    return f


def percent_axis(f, axis, title="", maximum=1, ticks=None):
    ticks = [0, 0.25, 0.5, 0.75, 1] if ticks is None else ticks
    update = f.update_xaxes if axis == "x" else f.update_yaxes
    update(
        range=[0, maximum],
        tickvals=ticks,
        ticktext=[percent(x, 0) for x in ticks],
        title=dict(text=title, font_size=12),
        tickangle=0,
    )


def weekly(table, overall):
    if table.empty:
        return empty("Нет размеченных инцидентов за выбранный период")
    f = base()
    f.add_scatter(
        x=table.week,
        y=table["miss"],
        mode="markers",
        marker=dict(
            size=7,
            color=MUTED,
        ),
        error_y=dict(
            type="data",
            symmetric=False,
            array=table.hi - table["miss"],
            arrayminus=table["miss"] - table.lo,
            color="#AEB5BC",
            thickness=1,
            width=2,
        ),
        customdata=table[["fn", "incidents", "lo", "hi", "coverage"]].to_numpy(),
        hovertemplate="Неделя с %{x|%d.%m.%Y}<br>Ниже порога: %{customdata[0]} из %{customdata[1]}"
        "<br>Доля: %{y:.1%}<br>95% интервал: %{customdata[2]:.1%} – %{customdata[3]:.1%}"
        "<br>Пригодная разметка: %{customdata[4]:.1%}<extra></extra>",
    )
    if overall is not None:
        f.add_hline(
            y=overall,
            line=dict(color=MUTED, width=1, dash="dot"),
            annotation_text="За период " + percent(overall),
            annotation_position="top left",
            annotation_font=dict(size=11, color=MUTED),
        )
    upper = min(1.05, max(0.3, float(table.hi.max()) + 0.08))
    percent_axis(
        f,
        "y",
        "Пропущено инцидентов",
        upper,
        [v for v in [0, 0.2, 0.4, 0.6, 0.8, 1] if v <= upper],
    )
    step = max(1, int(np.ceil(len(table) / 5)))
    ticks = list(table.week.iloc[::step])
    if table.week.iloc[-1] not in ticks:
        ticks.append(table.week.iloc[-1])
    f.update_xaxes(
        tickvals=ticks,
        ticktext=[pd.Timestamp(x).strftime("%d.%m") for x in ticks],
        range=[
            table.week.min() - pd.Timedelta(days=2),
            table.week.max() + pd.Timedelta(days=2),
        ],
    )
    return f


def gains(curve, threshold):
    if curve is None:
        return empty("Для кривой поиска нужны размеченные инциденты")
    f = base()
    f.add_scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        line=dict(color="#B8BFC5", width=1, dash="dot"),
        name="Случайная сортировка",
        showlegend=True,
        hoverinfo="skip",
    )
    f.add_scatter(
        x=curve["x"],
        y=curve["y"],
        mode="lines",
        line=dict(color=INK, width=2),
        showlegend=False,
        hovertemplate="Разобрано %{x:.1%} очереди<br>Охват инцидентов %{y:.1%}<extra></extra>",
    )
    x, y = curve["point"]
    f.add_scatter(
        x=[x],
        y=[y],
        mode="markers",
        marker=dict(size=9, color=INK, symbol="diamond"),
        showlegend=False,
        hovertemplate="Выбранный порог<br>Очередь %{x:.1%}<br>Охват %{y:.1%}<extra></extra>",
    )
    f.update_layout(
        showlegend=True,
        margin=dict(l=45, r=16, t=35, b=42),
        legend=dict(
            orientation="h",
            x=0,
            y=1.18,
            font=dict(size=11, color=MUTED),
            itemclick=False,
            itemdoubleclick=False,
        ),
    )
    percent_axis(f, "x", "Доля проверенных карточек")
    percent_axis(f, "y", "Охват инцидентов", 1.04)
    return f


def categories(table, overall):
    if table.empty:
        return empty("Нет категорий с 10 и более известными инцидентами")
    f = base()
    aliases = {
        "Управление учётными записями": "Управление УЗ",
        "Подозрительная активность": "Подозрительная<br>активность",
        "Атака на инфраструктуру": "Атака на<br>инфраструктуру",
        "Сетевая безопасность": "Сетевая<br>безопасность",
    }
    labels = [aliases.get(x, "<br>".join(textwrap.wrap(x, 20))) for x in table.category]
    focus = [INK] * len(table)
    f.add_scatter(
        x=table["miss"],
        y=labels,
        mode="markers",
        marker=dict(size=8, color=focus),
        error_x=dict(
            type="data",
            symmetric=False,
            array=table.hi - table["miss"],
            arrayminus=table["miss"] - table.lo,
            color="#AEB5BC",
            thickness=1,
            width=2,
        ),
        customdata=table[["fn", "incidents", "lo", "hi"]].to_numpy(),
        hovertemplate="%{y}<br>Пропущено %{customdata[0]} из %{customdata[1]} (%{x:.1%})"
        "<br>95% интервал %{customdata[2]:.1%} – %{customdata[3]:.1%}<extra></extra>",
    )
    for label, row, color in zip(labels, table.to_dict("records"), focus):
        f.add_annotation(
            x=1.025,
            xref="paper",
            y=label,
            showarrow=False,
            xanchor="left",
            text=f"{percent(row['miss'],0)} · {row['fn']}/{integer(row['incidents'])}",
            font=dict(size=12, color=color),
        )
    if overall is not None:
        f.add_vline(x=overall, line=dict(color="#AEB5BC", width=1, dash="dot"))
    f.update_layout(margin=dict(l=4, r=112, t=8, b=36))
    f.update_yaxes(autorange="reversed", showgrid=False)
    percent_axis(f, "x", "Доля пропусков", 1.03, [0, 0.5, 1])
    return f


def severity(table):
    if table.empty:
        return empty()
    if not table.incidents.sum():
        return empty("В выбранном срезе нет известных инцидентов")
    f = base()
    f.add_bar(
        y=table.severity,
        x=table.tp,
        orientation="h",
        name="В приоритете",
        marker_color="#C9CFD4",
        width=0.5,
        hovertemplate="%{y}<br>В приоритете %{x} инцидентов<extra></extra>",
    )
    f.add_bar(
        y=table.severity,
        x=table.fn,
        orientation="h",
        name="Ниже порога",
        marker_color=INK,
        width=0.5,
        hovertemplate="%{y}<br>Ниже порога %{x} инцидентов<extra></extra>",
    )
    for row in table.to_dict("records"):
        label = (
            f"{integer(row['fn'])} / {integer(row['incidents'])}"
            if row["incidents"]
            else "Нет инцидентов" if row["n"] else "Нет разметки"
        )
        f.add_annotation(
            x=1.02,
            xref="paper",
            y=row["severity"],
            text=label,
            xanchor="left",
            showarrow=False,
            font=dict(size=12, color=INK),
        )
    f.update_layout(
        barmode="stack",
        showlegend=True,
        margin=dict(l=10, r=115, t=35, b=40),
        legend=dict(
            orientation="h",
            x=0,
            y=1.2,
            font=dict(size=12),
            itemclick=False,
            itemdoubleclick=False,
        ),
    )
    f.update_yaxes(autorange="reversed", showgrid=False)
    f.update_xaxes(
        range=[0, float(table.incidents.max()) * 1.03],
        rangemode="tozero",
        nticks=4,
        tickformat=",d",
        title=dict(text="Известные инциденты", font_size=12),
    )
    return f


def confusion(c):
    if not c["n"]:
        return empty()
    f = base()
    rows = [
        [(c["tp"], c["recall"]), (c["fn"], c["miss"])],
        [
            (c["fp"], c["fp"] / (c["fp"] + c["tn"]) if c["fp"] + c["tn"] else None),
            (c["tn"], c["tn"] / (c["fp"] + c["tn"]) if c["fp"] + c["tn"] else None),
        ],
    ]
    f.add_heatmap(
        z=[[value for n, value in row] for row in rows],
        x=[0, 1],
        y=[0, 1],
        zmin=0,
        zmax=1,
        colorscale=[[0, "#F1F3F4"], [1, "#515E68"]],
        showscale=False,
        xgap=5,
        ygap=5,
        hoverinfo="skip",
    )
    for y, row in enumerate(rows):
        for x, (n, share) in enumerate(row):
            color = "white" if share is not None and share > 0.6 else INK
            f.add_annotation(
                x=x,
                y=y,
                text=f"<b>{integer(n)}</b><br>{percent(share)}",
                showarrow=False,
                font=dict(size=18, color=color),
            )
    f.update_xaxes(
        tickvals=[0, 1],
        ticktext=["В приоритете", "Ниже порога"],
        side="top",
        tickangle=0,
    )
    f.update_yaxes(
        tickvals=[0, 1],
        ticktext=["SOC: инцидент", "SOC: ложная<br>тревога"],
        autorange="reversed",
        showgrid=False,
    )
    f.update_layout(margin=dict(l=100, r=8, t=28, b=8))
    return f


def classification(curves, current, kind):
    if curves is None:
        return empty("Нет известных инцидентов для оценки классификатора")
    f = base()
    if kind == "roc":
        if curves["fpr"] is None:
            return empty("Для ROC нужны оба класса: инциденты и ложные тревоги")
        x = curves["fpr"]
        y = curves["recall"]
        point = (current["fp"] / (current["fp"] + current["tn"]), current["recall"])
        f.add_scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(color="#B8BFC5", width=1, dash="dot"),
            hoverinfo="skip",
        )
        xtitle = "Ложные тревоги среди легитимных (FPR)"
        ytitle = "Полнота (Recall)"
    else:
        x = curves["recall"]
        y = curves["precision"]
        point = (current["recall"], current["precision"])
        f.add_hline(
            y=curves["prevalence"],
            line=dict(color="#B8BFC5", width=1, dash="dot"),
            annotation_text="Доля инцидентов " + percent(curves["prevalence"]),
            annotation_position="bottom right",
            annotation_font=dict(size=11, color=MUTED),
        )
        xtitle = "Полнота (Recall)"
        ytitle = "Точность тревог (Precision)"
    f.add_scatter(
        x=x,
        y=y,
        mode="lines",
        line=dict(color=INK, width=2),
        hovertemplate="%{x:.1%}; %{y:.1%}<extra></extra>",
    )
    if None not in point:
        f.add_scatter(
            x=[point[0]],
            y=[point[1]],
            mode="markers",
            marker=dict(size=10, color=INK, symbol="diamond"),
            hovertemplate="Выбранный порог<br>%{x:.1%}; %{y:.1%}<extra></extra>",
        )
    percent_axis(f, "x", xtitle)
    percent_axis(f, "y", ytitle, 1.04)
    return f
