"""Tests for app.classifier."""

from __future__ import annotations

import os
import tempfile

import pandas as pd
import pytest

from app.classifier import LOW_CONFIDENCE, TrainedModel, predict_categories, train_classifier


# A tiny labeled dataset that's still informative enough for the pipeline to learn
# distinct char n-gram signatures per category.
_TRAIN_ROWS = [
    ("Starbucks #2210", "Coffee"),
    ("Starbucks Soho", "Coffee"),
    ("Costa Coffee Camden", "Coffee"),
    ("Pret A Manger", "Coffee"),
    ("Cafe Nero Manchester", "Coffee"),
    ("Tesco Express", "Groceries"),
    ("Sainsburys Local", "Groceries"),
    ("Aldi Hackney", "Groceries"),
    ("Lidl East", "Groceries"),
    ("Waitrose Marylebone", "Groceries"),
    ("Uber Trip 9X", "Transport"),
    ("Lyft Ride", "Transport"),
    ("TfL Travel", "Transport"),
    ("Train Ticket SNCF", "Transport"),
    ("Bolt Ride", "Transport"),
    ("Netflix Subscription", "Entertainment"),
    ("Spotify Premium", "Entertainment"),
    ("Cinema Ticket", "Entertainment"),
    ("Disney Plus", "Entertainment"),
    ("Steam Game", "Entertainment"),
    ("Amazon Order", "Shopping"),
    ("eBay Purchase", "Shopping"),
    ("H&M Store", "Shopping"),
    ("Zara Online", "Shopping"),
    ("IKEA Wembley", "Shopping"),
]


def _write_seed(path: str) -> None:
    pd.DataFrame(_TRAIN_ROWS, columns=["description", "category"]).to_csv(path, index=False)


def test_train_and_predict_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        seed = os.path.join(tmp, "seed.csv")
        model_path = os.path.join(tmp, "model.pkl")
        _write_seed(seed)

        model = train_classifier(csv_path=seed, model_path=model_path)
        assert isinstance(model, TrainedModel)
        assert os.path.exists(model_path)

        # Lower threshold for the small training set; we just want the
        # argmax to be right on inputs that share strong char-ngrams with
        # training rows.
        labels, confs = model.predict(
            ["Starbucks Reserve", "Tesco Metro", "Lyft to airport"],
            threshold=0.0,
        )
        assert labels == ["Coffee", "Groceries", "Transport"]
        assert all(c >= 0 and c <= 1 for c in confs)


def test_low_confidence_falls_back_to_other():
    with tempfile.TemporaryDirectory() as tmp:
        seed = os.path.join(tmp, "seed.csv")
        model_path = os.path.join(tmp, "model.pkl")
        _write_seed(seed)

        model = train_classifier(csv_path=seed, model_path=model_path)
        # Force the threshold to 1.0 so nothing is confident enough.
        labels, _ = model.predict(["Mystery Vendor"], threshold=1.0)
        assert labels == ["Other"]


def test_train_classifier_rejects_bad_csv():
    with tempfile.TemporaryDirectory() as tmp:
        bad = os.path.join(tmp, "bad.csv")
        pd.DataFrame({"foo": ["x"], "bar": ["y"]}).to_csv(bad, index=False)
        with pytest.raises(ValueError, match="description"):
            train_classifier(csv_path=bad, model_path=os.path.join(tmp, "m.pkl"))


def test_predict_categories_trains_on_demand():
    with tempfile.TemporaryDirectory() as tmp:
        seed = os.path.join(tmp, "seed.csv")
        model_path = os.path.join(tmp, "model.pkl")
        _write_seed(seed)

        labels, _ = predict_categories(
            ["Starbucks Reserve"],
            seed_path=seed,
            model_path=model_path,
            threshold=0.0,
        )
        assert labels == ["Coffee"]
        assert os.path.exists(model_path)


def test_default_threshold_is_reasonable():
    assert 0 < LOW_CONFIDENCE < 1
