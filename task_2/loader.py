"""Load only the columns needed by the dashboard; keep unknown outcomes visible."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = 0.18
SEVERITIES = ["Критическая", "Высокая", "Средняя", "Низкая", "Не указано"]
FIELDS = {
    "incident_id": "id",
    "timestamp": "time",
    "y": "label",
    "y_pred": "stored_prediction",
    "y_pred_proba": "score",
    "Критичность": "severity",
    "Пиктограмма IRP": "category",
    "version": "version",
}
MONTHS = [
    "Январь",
    "Февраль",
    "Март",
    "Апрель",
    "Май",
    "Июнь",
    "Июль",
    "Август",
    "Сентябрь",
    "Октябрь",
    "Ноябрь",
    "Декабрь",
]


@dataclass(frozen=True)
class Filters:
    month: str = "Все месяцы"
    severities: tuple[str, ...] = ()
    threshold: float = THRESHOLD


def month_label(value):
    p = pd.Period(value, freq="M")
    return f"{MONTHS[p.month-1]} {p.year}"


def integer(value):
    return f"{int(value):,}".replace(",", " ")


def percent(value, digits=1):
    return (
        "—"
        if value is None or pd.isna(value)
        else f"{100*value:.{digits}f}%".replace(".", ",")
    )


def prepare(raw):
    missing = set(FIELDS) - set(raw)
    if missing:
        raise ValueError("В логе отсутствуют поля: " + ", ".join(sorted(missing)))
    d = raw[list(FIELDS)].rename(columns=FIELDS).copy()
    if d.id.isna().any() or d.id.duplicated().any():
        raise ValueError("incident_id должен быть заполненным и уникальным.")
    for col in ["score", "stored_prediction", "label"]:
        d[col] = pd.to_numeric(d[col], errors="raise")
    if not d.score.between(0, 1).all():
        raise ValueError(
            "Вероятность инцидента должна быть заполнена и лежать в [0, 1]."
        )
    if not d.stored_prediction.eq(d.score.ge(THRESHOLD).astype(int)).all():
        raise ValueError("Исторические ответы модели не соответствуют порогу 0,18.")
    d["time"] = pd.to_datetime(d.time, utc=True, errors="raise").dt.tz_convert(
        "Europe/Moscow"
    )
    if d.time.isna().any():
        raise ValueError("Время прогноза должно быть заполнено.")
    d["month"] = d.time.dt.strftime("%Y-%m")
    day = d.time.dt.tz_localize(None).dt.normalize()
    d["week"] = day - pd.to_timedelta(day.dt.dayofweek, unit="D")
    d["valid"] = d.label.isin([0, 1])
    d["severity"] = d.severity.fillna("Не указано").replace(
        {"Отсутствует": "Не указано"}
    )
    d["category"] = d.category.fillna("Не указано").replace(
        {
            "Атака на инфраструтуру": "Атака на инфраструктуру",
            "Управление УЗ": "Управление учётными записями",
        }
    )
    return d


def find_data(path=None):
    candidates = (
        [Path(path)]
        if path is not None
        else [
            ROOT / "materials/task2/data/MODEL_PREDICTIONS_target.parquet",
            ROOT / "data/MODEL_PREDICTIONS_target.parquet",
            ROOT / "MODEL_PREDICTIONS_target.parquet",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Не найден MODEL_PREDICTIONS_target.parquet. Укажите файл через --data."
    )


def load(path=None):
    return prepare(pd.read_parquet(find_data(path), columns=list(FIELDS)))


def select(d, filters):
    if not 0 <= filters.threshold <= 1:
        raise ValueError("Порог должен лежать в [0, 1].")
    mask = pd.Series(True, index=d.index)
    if filters.month != "Все месяцы":
        mask &= d.month.eq(filters.month)
    if filters.severities:
        mask &= d.severity.isin(filters.severities)
    return d.loc[mask]
