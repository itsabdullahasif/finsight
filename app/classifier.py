"""TF-IDF + Logistic Regression classifier for transaction descriptions.

The classifier is the second stage in the categorization pipeline. The rule
engine handles confident matches; descriptions the rules don't cover are
predicted by this model. Predictions whose top probability falls below a
configurable threshold are reported as "Other".
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


DEFAULT_MODEL_PATH = os.path.join("data", "model.pkl")
DEFAULT_SEED_PATH = os.path.join("data", "training_seed.csv")
LOW_CONFIDENCE = 0.35


@dataclass
class TrainedModel:
    pipeline: Pipeline
    classes_: List[str]

    def predict(self, descriptions: Sequence[str], threshold: float = LOW_CONFIDENCE
                ) -> Tuple[List[str], List[float]]:
        if len(descriptions) == 0:
            return [], []
        proba = self.pipeline.predict_proba(list(descriptions))
        idx = np.argmax(proba, axis=1)
        confs = proba[np.arange(len(descriptions)), idx]
        labels = []
        for i, c in zip(idx, confs):
            if c < threshold:
                labels.append("Other")
            else:
                labels.append(self.classes_[i])
        return labels, list(map(float, confs))


def _build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=1,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    solver="liblinear",
                    multi_class="auto",
                ),
            ),
        ]
    )


def train_classifier(
    csv_path: str = DEFAULT_SEED_PATH,
    model_path: str = DEFAULT_MODEL_PATH,
    extra_rows: Optional[pd.DataFrame] = None,
) -> TrainedModel:
    """Train the classifier from a labeled CSV and persist to disk.

    ``csv_path`` must point to a file with columns ``description, category``.
    ``extra_rows`` lets callers fold in user-corrected labels at training time.
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    if not {"description", "category"}.issubset(df.columns):
        raise ValueError(
            "Training CSV must have 'description' and 'category' columns"
        )
    if extra_rows is not None and not extra_rows.empty:
        ex = extra_rows.copy()
        ex.columns = [c.strip().lower() for c in ex.columns]
        if {"description", "category"}.issubset(ex.columns):
            df = pd.concat([df, ex[["description", "category"]]], ignore_index=True)

    df = df.dropna(subset=["description", "category"])
    df["description"] = df["description"].astype(str)
    df["category"] = df["category"].astype(str)

    pipeline = _build_pipeline()
    pipeline.fit(df["description"].tolist(), df["category"].tolist())
    classes = list(pipeline.named_steps["clf"].classes_)

    model = TrainedModel(pipeline=pipeline, classes_=classes)
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    with open(model_path, "wb") as fh:
        pickle.dump(model, fh)
    return model


def load_model(model_path: str = DEFAULT_MODEL_PATH) -> Optional[TrainedModel]:
    if not os.path.exists(model_path):
        return None
    with open(model_path, "rb") as fh:
        return pickle.load(fh)


def predict_categories(
    descriptions: Iterable[str],
    model: Optional[TrainedModel] = None,
    threshold: float = LOW_CONFIDENCE,
    seed_path: str = DEFAULT_SEED_PATH,
    model_path: str = DEFAULT_MODEL_PATH,
) -> Tuple[List[str], List[float]]:
    """Predict categories for descriptions, training on the seed if needed."""
    if model is None:
        model = load_model(model_path)
    if model is None:
        if not os.path.exists(seed_path):
            return ["Other"] * len(list(descriptions)), [0.0] * len(list(descriptions))
        model = train_classifier(seed_path, model_path)
    return model.predict(list(descriptions), threshold=threshold)


def categorize_dataframe(
    df: pd.DataFrame,
    rule_fn,
    overrides: Optional[List[Tuple[str, str]]] = None,
    model: Optional[TrainedModel] = None,
    threshold: float = LOW_CONFIDENCE,
    seed_path: str = DEFAULT_SEED_PATH,
    model_path: str = DEFAULT_MODEL_PATH,
) -> pd.DataFrame:
    """Apply rules first, then classifier, then default to "Other".

    ``rule_fn`` is a callable taking ``(df, overrides)`` returning a Series of
    rule-derived categories with NaN where no rule matched.
    """
    out = df.copy()
    rules_series = rule_fn(out, overrides=overrides)
    out["category"] = rules_series

    missing_mask = out["category"].isna()
    if missing_mask.any():
        labels, _ = predict_categories(
            out.loc[missing_mask, "description"].tolist(),
            model=model,
            threshold=threshold,
            seed_path=seed_path,
            model_path=model_path,
        )
        out.loc[missing_mask, "category"] = labels

    out["category"] = out["category"].fillna("Other")
    return out
