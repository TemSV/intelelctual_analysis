"""Load published explanations; never recompute a model under a different setup."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from task_3.source_features import FREQ_FIELDS, prepare

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "materials/task3/ml"
MODEL = "lgbm_gate1__v001"
ASSIGNED_TEAM = 9
META = {"EntityId", "y_true", "proba", "outcome", "base"}
OUTCOMES = {
    "FN": "Пропуск инцидента (FN)",
    "FP": "Ложная тревога (FP)",
    "TP": "Инцидент найден (TP)",
    "TN": "Ложная карточка отсеяна (TN)",
}


@dataclass
class Dataset:
    cards: pd.DataFrame
    shap: pd.DataFrame
    raw: pd.DataFrame
    prepared: pd.DataFrame
    features: list
    threshold: float
    importance: dict
    max_error: float
    practice_importance: pd.Series
    practice_size: int


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


def load(root=DEFAULT_DATA, team=ASSIGNED_TEAM):
    root = Path(root)
    pack = root / "course_pack"
    registry = root / "models" / MODEL
    run = json.loads((registry / "run.json").read_text(encoding="utf-8"))
    threshold = float(run["metrics"]["tau"])
    cards = pd.read_csv(pack / "cards_practice.csv", sep=";").set_index("EntityId")
    practice_ids = cards.index
    if team is not None:
        cards = cards.loc[cards.team.eq(team)].sort_values("rank_in_team")
        if len(cards) != 8:
            raise ValueError(
                f"В группе {team} ожидалось 8 карточек, найдено {len(cards)}"
            )
    shap = pd.read_csv(pack / "shap_cards.csv", sep=";").set_index("EntityId")
    raw = pd.read_parquet(pack / "cards_raw.parquet")
    raw["EntityId"] = raw.EntityId.astype(int)
    raw = raw.set_index("EntityId")
    if (
        not practice_ids.is_unique
        or not shap.index.is_unique
        or not raw.index.is_unique
    ):
        raise ValueError(
            "Повторяющийся EntityId: объяснение должно относиться к одной карточке"
        )
    features = [f for f in shap if f not in META]
    practice = shap.loc[practice_ids.intersection(shap.index), features]
    shap = shap.loc[cards.index]
    raw = raw.loc[cards.index]
    if len(features) != 73 or practice.isna().any().any():
        raise ValueError("Ожидались полные вклады 73 полей")
    if not np.allclose(cards.proba, shap.proba, atol=1e-12, rtol=0):
        raise ValueError("Вероятности карточек и SHAP относятся к разным данным")
    if not np.array_equal(cards.y_true, shap.y_true):
        raise ValueError("Разметка карточек и SHAP не совпадает")
    probability = sigmoid(shap.base + shap[features].sum(axis=1))
    error = float(np.max(np.abs(probability - cards.proba)))
    if error > 1e-6:
        raise ValueError(f"Не сошлась аддитивность SHAP: {error}")
    predicted = probability >= threshold
    outcome = np.where(
        cards.y_true.eq(1),
        np.where(predicted, "TP", "FN"),
        np.where(predicted, "FP", "TN"),
    )
    if not np.array_equal(outcome, cards.outcome) or not np.array_equal(
        cards.outcome, shap.outcome
    ):
        raise ValueError("Порог, разметка и исходы не согласованы")
    prepared, target, _ = prepare(raw, run["config"])
    if not np.array_equal(target, cards.y_true):
        raise ValueError("Вердикт исходной карточки и y_true не совпадают")
    maps = json.loads((registry / "freq_maps.json").read_text(encoding="utf-8"))
    for field, source in FREQ_FIELDS.items():
        prepared[field] = prepared[source].astype(str).map(maps[source]).fillna(0.0)
    cards["time"] = pd.to_datetime(
        cards.created, utc=True, format="ISO8601"
    ).dt.tz_convert("Europe/Moscow")
    cards["reconstructed"] = probability
    importance = {0: shap[features].abs().mean().sort_values(ascending=False)}
    for team in sorted(cards.team.unique()):
        importance[int(team)] = (
            shap.loc[cards.index[cards.team.eq(team)], features]
            .abs()
            .mean()
            .sort_values(ascending=False)
        )
    return Dataset(
        cards,
        shap,
        raw,
        prepared,
        features,
        threshold,
        importance,
        error,
        practice.abs().mean().sort_values(ascending=False),
        len(practice),
    )


def select(data, team=ASSIGNED_TEAM):
    return data.cards if not team else data.cards.loc[data.cards.team.eq(team)]


def card_options(cards):
    return [(str(i), f"{i} · {OUTCOMES[r.outcome]}") for i, r in cards.iterrows()]
