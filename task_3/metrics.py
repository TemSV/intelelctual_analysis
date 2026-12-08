"""Additive decomposition and source provenance in the supplied model's units."""

import json

import numpy as np
import pandas as pd


LABELS = {
    "categoryHigh": "Категория события",
    "create_lag_s": "Задержка создания, с",
    "event_age_days": "Возраст события, дни",
    "event_duration_s": "Длительность события, с",
    "src_is_private": "Доля частных IP источника",
    "dst_is_private": "Доля частных IP цели",
    "freq_Наименование": "Частота правила в обучении",
    "freq_Вендор": "Частота вендора в обучении",
    "len_Значение Инцидента (группировка)": "Элементов в группировке инцидента",
    "cmd_flags": "Флагов в CMDLINE",
    "cmd_chars": "Символов в CMDLINE",
    "cmd_words": "Слов в CMDLINE",
    "cmd_entropy": "Разнообразие символов CMDLINE",
    "cmd_has_url": "URL в CMDLINE",
    "cmd_has_b64": "Маркер Base64 в CMDLINE",
    "cmd_has_pipe": "Разделитель команд в CMDLINE",
    "alert_chars": "Символов в алерте",
    "alert_words": "Слов в алерте",
    "path_depth": "Глубина пути процесса",
    "path_in_temp": "Процесс во временном каталоге",
    "host_depth": "Разделителей в имени узла",
    "host_is_server": "Серверный шаблон имени узла",
    "ip_count_src": "IPv4 в поле источника",
    "ip_count_dst": "IPv4 в поле цели",
    "dst_external_count": "Внешних IPv4 цели",
    "has_suser": "Заполнен пользователь источника",
    "has_duser": "Заполнен пользователь цели",
    "has_malicious": "Есть список вредоносных команд",
    "n_rules": "Число правил корреляции",
    "is_business_hours": "Рабочие часы по UTC",
    "is_night": "Ночное время по UTC",
}


def label(field):
    return LABELS.get(
        field, "Элементов: " + field[4:] if field.startswith("len_") else field
    )


def number(x, digits=3, signed=False):
    return (
        f"{x:+.{digits}f}".replace(".", ",")
        if signed
        else f"{x:.{digits}f}".replace(".", ",")
    )


def probability(x):
    if x < 0.000001:
        return "< 0,0001%"
    return number(x * 100, 4 if x < 0.1 else 2) + "%"


def contributions(data, card_id, top=8):
    row = data.shap.loc[int(card_id)]
    values = row[data.features].astype(float)
    order = values.abs().sort_values(ascending=False, kind="stable").index
    chosen = values.loc[order[:top]]
    result = pd.DataFrame({"field": chosen.index, "value": chosen.values})
    if top < len(values):
        result.loc[len(result)] = [
            f"Остальные {len(values)-top} полей",
            float(values.loc[order[top:]].sum()),
        ]
    return result


def source(data, card_id, field):
    raw, prepared = data.raw.loc[int(card_id)], data.prepared.loc[int(card_id)]
    sources = [field]
    kind, explanation = (
        "Исходное поле",
        "SHAP объединяет все преобразованные признаки этого поля.",
    )
    if field.startswith("len_"):
        sources = [field[4:]]
        explanation = "Число элементов JSON-списка; отсутствие значения даёт 0."
    elif field.startswith("freq_"):
        sources = ["Наименование" if field == "freq_Наименование" else "Вендор из сием"]
        explanation = "Доля этого значения только в обучающей выборке; неизвестное значение даёт 0."
    elif field in ["create_lag_s", "event_age_days", "event_duration_s"]:
        sources = {
            "create_lag_s": ["Создан", "Время последнего события"],
            "event_age_days": ["Создан", "Время первого события"],
            "event_duration_s": ["Время первого события", "Время последнего события"],
        }[field]
        explanation = {
            "create_lag_s": "Создан − время последнего события, в секундах.",
            "event_age_days": "Создан − время первого события, в днях.",
            "event_duration_s": "Последнее − первое событие, в секундах.",
        }[
            field
        ] + " События до 12.04.2024 исключены; пропуски затем заполняет препроцессор модели."
    elif field in [
        "src_is_private",
        "dst_is_private",
        "ip_count_src",
        "ip_count_dst",
        "dst_external_count",
    ]:
        sources = ["src" if "src" in field else "dst"]
        explanation = {
            "src_is_private": "Доля частных IPv4 среди всех IPv4 источника; без адресов значение отсутствует.",
            "dst_is_private": "Доля частных IPv4 среди всех IPv4 цели; без адресов значение отсутствует.",
            "ip_count_src": "Количество IPv4 в поле источника, включая повторы; без адресов 0.",
            "ip_count_dst": "Количество IPv4 в поле цели, включая повторы; без адресов 0.",
            "dst_external_count": "Число IPv4 цели вне частных диапазонов; без адресов 0.",
        }[field] + " Частные диапазоны в модели: 10.*, 127.*, 192.168.*, 172.16–31.*."
    elif field.startswith("cmd_"):
        sources = ["CMDLINE"]
        explanation = {
            "cmd_chars": "Количество символов в CMDLINE; без текста 0.",
            "cmd_words": "Количество фрагментов CMDLINE, разделённых пробелами; без текста 0.",
            "cmd_entropy": "Энтропия символов: −Σ p(c)·log₂ p(c), в битах; без текста 0.",
            "cmd_flags": "Число фрагментов CMDLINE, начинающихся с − или /; без текста 0.",
            "cmd_has_url": "1, если CMDLINE содержит http:// или https://; иначе 0.",
            "cmd_has_b64": "1, если в CMDLINE найден маркер base64, -enc или -encodedcommand; иначе 0. Это поиск маркера, без декодирования.",
            "cmd_has_pipe": "1, если CMDLINE содержит |, && или ;, иначе 0.",
        }[field]
    elif field.startswith("alert_"):
        sources = ["Алерт"]
        explanation = (
            "Число "
            + ("символов" if field == "alert_chars" else "слов")
            + " в тексте алерта; без текста 0."
        )
    elif field.startswith("path_"):
        sources = ["ProcessPath"]
        explanation = (
            "Количество обратных косых черт в ProcessPath."
            if field == "path_depth"
            else "1, если ProcessPath содержит каталог temp, tmp или appdata; иначе 0."
        )
    elif field.startswith("host_"):
        sources = ["Hostname Цели"]
        explanation = (
            "Количество обратных косых черт в Hostname Цели."
            if field == "host_depth"
            else "1, если имя содержит srv или начинается с dc- либо dc и цифры; иначе 0. Это шаблон имени, без проверки роли узла."
        )
    elif field in ["is_business_hours", "is_night"]:
        sources = ["Создан"]
        explanation = (
            "1 в будни с 08:00 до 19:59 UTC; иначе 0."
            if field == "is_business_hours"
            else "1 с 00:00 до 05:59 UTC; иначе 0."
        ) + " Расчёт по UTC, как при обучении; отображаемые даты — MSK."
    elif field == "n_rules":
        sources = ["Правило корреляции SIEM"]
        explanation = "Количество элементов списка правил корреляции; без списка 0."
    elif field.startswith("has_"):
        sources = [
            {
                "has_suser": "suser",
                "has_duser": "duser",
                "has_malicious": "Список вредоносных команд",
            }[field]
        ]
        explanation = (
            "1, если исходное поле не пропущено, иначе 0."
            if field != "has_malicious"
            else "1, если список вредоносных команд не пуст; иначе 0."
        )
    if field not in raw.index:
        kind = "Вычисленный признак · " + field
    value = prepared.get(field, raw.get(field))
    if field == "Создан":
        explanation = "Вклад часа, дня недели и выходного по UTC. Сам календарный месяц исключён из модели."
    lines = []
    for name in sources:
        raw_value = raw.get(name)
        if (
            name in ["Создан", "Время первого события", "Время последнего события"]
            and raw_value is not None
        ):
            raw_value = pd.to_datetime(raw_value, utc=True)
        lines.append(f"{name}: {readable(raw_value)}")
    return {
        "kind": kind,
        "value": readable(value),
        "explanation": explanation,
        "raw": "\n".join(lines),
    }


def readable(value):
    if (
        value is None
        or value is pd.NA
        or value is pd.NaT
        or (isinstance(value, (float, np.floating)) and np.isnan(value))
    ):
        return "Не указано"
    if isinstance(value, pd.Timestamp):
        return value.tz_convert("Europe/Moscow").strftime("%d.%m.%Y %H:%M:%S MSK")
    if isinstance(value, (int, float, np.number)):
        return number(float(value), 6).rstrip("0").rstrip(",")
    text = str(value)
    if text.startswith("["):
        try:
            return "\n".join(str(v) for v in json.loads(text)) or "Не указано"
        except ValueError:
            pass
    return text if text.strip() else "Не указано"


def evidence(data, card_id):
    row = data.raw.loc[int(card_id)]
    return (
        "Комментарий SOC: "
        + readable(row["Комментарий"])
        + "\nРешение SOC: "
        + readable(row["Решение"])
    )
