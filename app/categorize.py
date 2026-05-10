"""Rule-based merchant categorization.

The rule engine is the first stop in the categorization pipeline: each rule
is a regex applied (case-insensitively) to the transaction description.
The first matching rule wins. If nothing matches, callers fall back to the
ML classifier and ultimately to "Other".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import pandas as pd


CATEGORIES = [
    "Groceries",
    "Coffee",
    "Restaurants",
    "Transport",
    "Fuel",
    "Utilities",
    "Rent",
    "Salary",
    "Entertainment",
    "Shopping",
    "Health",
    "Subscriptions",
    "Travel",
    "Education",
    "Other",
]


@dataclass(frozen=True)
class Rule:
    pattern: str
    category: str

    def matches(self, text: str) -> bool:
        return re.search(self.pattern, text, flags=re.IGNORECASE) is not None


# ~30 rules covering the canonical categories. Patterns are intentionally
# broad and expressed as alternations so they are easy to extend.
DEFAULT_RULES: Tuple[Rule, ...] = (
    Rule(r"\b(tesco|sainsbury|sainsburys|aldi|lidl|asda|morrisons|whole\s*foods|trader\s*joe|kroger|safeway|walmart\s*grocery|coop|co-op)\b", "Groceries"),
    Rule(r"\b(starbucks|costa|cafe|coffee|pret|nero|dunkin|peet'?s)\b", "Coffee"),
    Rule(r"\b(mcdonald|burger\s*king|kfc|subway|chipotle|nando|wagamama|pizza|sushi|restaurant|deliveroo|ubereats|uber\s*eats|doordash|grubhub|just\s*eat)\b", "Restaurants"),
    Rule(r"\b(uber(?!\s*eats)|lyft|taxi|bolt|cab|tfl|oyster|metro|subway\s*transit|bus|train|rail|amtrak|trainline|sncf|mta)\b", "Transport"),
    Rule(r"\b(shell|bp|exxon|chevron|esso|texaco|mobil|gas\s*station|petrol|fuel|costco\s*gas)\b", "Fuel"),
    Rule(r"\b(electric|electricity|water\s*bill|gas\s*bill|utility|utilities|comcast|xfinity|verizon|at&t|t-?mobile|vodafone|ee\s*mobile|broadband|internet\s*bill|sewer)\b", "Utilities"),
    Rule(r"\b(rent|landlord|property\s*management|mortgage)\b", "Rent"),
    Rule(r"\b(salary|payroll|payslip|wages|direct\s*deposit\s*employer|stipend)\b", "Salary"),
    Rule(r"\b(netflix|spotify|hulu|disney\s*plus|disney\+|hbo|prime\s*video|apple\s*tv|youtube\s*premium|xbox\s*live|playstation|steam|cinema|movie|theatre|theater|concert|ticketmaster)\b", "Entertainment"),
    Rule(r"\b(amazon(?!\s*prime\s*video)|ebay|etsy|target|best\s*buy|h&m|zara|uniqlo|nike|adidas|ikea|home\s*depot|lowes|argos|john\s*lewis)\b", "Shopping"),
    Rule(r"\b(pharmacy|cvs|walgreens|boots|chemist|hospital|clinic|dentist|doctor|optician|gym|fitness|peloton|planet\s*fitness)\b", "Health"),
    Rule(r"\b(netflix\s*subscription|spotify\s*subscription|icloud|google\s*one|dropbox|notion|github|adobe|office\s*365|microsoft\s*365|chatgpt\s*plus|patreon|substack|new\s*york\s*times|nyt|ft\s*subscription)\b", "Subscriptions"),
    Rule(r"\b(airbnb|booking\.com|expedia|hotels\.com|hilton|marriott|hyatt|ryanair|easyjet|delta|united|british\s*airways|ba\s*flight|klm|lufthansa|airline|airways)\b", "Travel"),
    Rule(r"\b(university|college|tuition|coursera|udemy|edx|khan\s*academy|textbook|stationery|library\s*fee)\b", "Education"),
    # A few more narrow rules to fill out toward 30.
    Rule(r"\b(refund|reimbursement|cashback)\b", "Other"),
    Rule(r"\b(transfer|withdrawal|atm|cash\s*out)\b", "Other"),
    Rule(r"\b(insurance|geico|progressive|aviva|allstate|state\s*farm)\b", "Utilities"),
    Rule(r"\b(council\s*tax|property\s*tax|hoa\s*fee)\b", "Rent"),
    Rule(r"\b(pizza\s*hut|domino|papa\s*john)\b", "Restaurants"),
    Rule(r"\b(panera|bagel|donut|krispy)\b", "Coffee"),
    Rule(r"\b(parking|toll|congestion)\b", "Transport"),
    Rule(r"\b(barber|salon|haircut|spa)\b", "Health"),
    Rule(r"\b(toys|lego|game\s*store|gamestop)\b", "Shopping"),
    Rule(r"\b(book\s*store|barnes\s*&\s*noble|waterstones)\b", "Education"),
    Rule(r"\b(tax\s*refund|hmrc|irs)\b", "Salary"),
    Rule(r"\b(donation|charity|red\s*cross|oxfam)\b", "Other"),
    Rule(r"\b(theme\s*park|disneyland|six\s*flags|zoo)\b", "Entertainment"),
    Rule(r"\b(kindergarten|daycare|nursery)\b", "Education"),
    Rule(r"\b(pet\s*store|petsmart|petco|vet|veterinary)\b", "Health"),
    Rule(r"\b(furniture|wayfair|west\s*elm|crate\s*&\s*barrel)\b", "Shopping"),
)


def categorize_one(description: str, rules: Iterable[Rule] = DEFAULT_RULES) -> Optional[str]:
    """Return a category for the given description or None if no rule matches."""
    if not description:
        return None
    for rule in rules:
        if rule.matches(description):
            return rule.category
    return None


def apply_rules(
    df: pd.DataFrame,
    rules: Iterable[Rule] = DEFAULT_RULES,
    overrides: Optional[List[Tuple[str, str]]] = None,
) -> pd.Series:
    """Vectorized rule application returning a Series of category-or-None.

    ``overrides`` is a list of (regex, category) pairs taking precedence over
    the default rules. Empty list / None disables overrides.
    """
    rule_list: List[Rule] = []
    if overrides:
        rule_list.extend(Rule(p, c) for p, c in overrides if p and c)
    rule_list.extend(rules)

    descriptions = df["description"].astype(str).fillna("")
    out = []
    for desc in descriptions:
        out.append(categorize_one(desc, rule_list))
    return pd.Series(out, index=df.index, dtype=object)
