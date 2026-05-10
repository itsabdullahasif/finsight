"""Tests for app.categorize (rule engine)."""

from __future__ import annotations

import pandas as pd

from app.categorize import (
    CATEGORIES,
    DEFAULT_RULES,
    Rule,
    apply_rules,
    categorize_one,
)


def test_known_categories_present():
    # Sanity: all rule outputs are valid categories.
    valid = set(CATEGORIES)
    for r in DEFAULT_RULES:
        assert r.category in valid


def test_groceries_match():
    assert categorize_one("Tesco Express Camden") == "Groceries"
    assert categorize_one("ALDI North End") == "Groceries"


def test_coffee_match():
    assert categorize_one("Starbucks #4421") == "Coffee"
    assert categorize_one("Costa Coffee Kings Cross") == "Coffee"


def test_restaurants_priority_over_uber():
    # "Uber Eats" should hit Restaurants, not Transport.
    assert categorize_one("UBER EATS Order 9XJ") == "Restaurants"


def test_transport_match():
    assert categorize_one("Uber Trip Friday") == "Transport"
    assert categorize_one("TfL Travel Charge") == "Transport"


def test_subscriptions_match():
    # Note: "Netflix" alone hits Entertainment first which is fine.
    assert categorize_one("Spotify USA") == "Entertainment"


def test_no_match_returns_none():
    assert categorize_one("Some Random Vendor 12345") is None
    assert categorize_one("") is None


def test_apply_rules_overrides_take_precedence():
    df = pd.DataFrame({"description": ["Costa Coffee", "Starbucks"]})
    overrides = [(r"costa", "Restaurants")]
    out = apply_rules(df, overrides=overrides)
    assert out.tolist() == ["Restaurants", "Coffee"]


def test_apply_rules_returns_none_for_unmatched():
    df = pd.DataFrame({"description": ["Mystery Vendor", "Tesco Express"]})
    out = apply_rules(df)
    assert out.tolist() == [None, "Groceries"]


def test_custom_rule_object():
    rule = Rule(r"\bzap\b", "Other")
    assert rule.matches("zap thing")
    assert not rule.matches("zaplike vendor")  # zap is part of a longer word
