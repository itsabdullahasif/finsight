# FinSight

Local personal-finance dashboard. Drop in a CSV of bank transactions, get auto-categorized spending, monthly trends, top merchants, anomaly flags, and a budget tracker.

## What it does

- Ingests CSV transaction exports with flexible date and amount parsing
- Categorizes each transaction with a two-stage pipeline: regex rule engine first, TF-IDF + logistic-regression classifier second
- Persists transactions, budgets, and your manual category corrections to SQLite
- Renders six interactive Streamlit pages: Overview, Categories, Merchants, Trends, Anomalies, Budgets
- Detects per-category monthly spend anomalies via z-score
- Lets you re-train the classifier from the UI using your own corrections

## Tech stack

- Python 3.11+
- Streamlit (multi-page app)
- pandas
- scikit-learn (`TfidfVectorizer` + `LogisticRegression`)
- Plotly for charts
- SQLite (stdlib `sqlite3`) for persistence
- pytest

## Architecture

```
CSV file
   │
   ▼
ingest.py            (schema + date/amount parsing)
   │
   ▼
categorize.py        (regex rules)  ──▶  classifier.py  ──▶  "Other" fallback
   │                       (~30 patterns)   (TF-IDF + LR)
   ▼
storage.py           (SQLite: transactions, budgets, overrides)
   │
   ▼
analytics.py         (KPIs, monthly totals, rolling avg, z-scores, budget progress)
   │
   ▼
streamlit_app.py + pages/   (6 dashboard pages)
```

The categorization pipeline tries the rule engine first. Anything still uncategorized gets passed to the trained classifier; predictions below the confidence threshold fall back to `"Other"`. Manual corrections in the Categories page are stored as overrides and folded into the next training run.

## Setup

**Prerequisites:** Python 3.11+.

```bash
cd finsight
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Streamlit opens at http://localhost:8501.

## Usage

1. On the landing page, either upload your own bank-export CSV or click **Use sample data** to load `data/sample_transactions.csv`.
2. Walk through the six pages from the sidebar.
3. On the **Categories** page, correct any miscategorized rows — your corrections are stored as overrides.
4. Click **Re-train classifier** to fold those corrections into the model.
5. On the **Budgets** page, set a per-category monthly limit and watch this month's progress bars.

### CSV format

Required columns (case-insensitive, in any order):

- `date` — ISO `YYYY-MM-DD`, US `MM/DD/YYYY`, or European `DD/MM/YYYY` are all accepted
- `description` — merchant or memo string
- `amount` — number; negatives are expenses, positives are income; `$1,234.56` and `(45.00)` notations also accepted

Optional columns: `account`, `type` (`expense` or `income`).

## Sample data note

The CSV files in `data/` are **synthetic** and were written for development and testing. They are not from any real bank or person. Treat them as fixtures, not data.

- `data/sample_transactions.csv` — six months of believable expense and salary patterns with one anomaly month (March: heavy restaurant spend) so the Anomalies page has something to flag
- `data/training_seed.csv` — labeled `(description, category)` pairs the classifier trains on by default

## Project structure

```
finsight/
├── README.md
├── requirements.txt
├── data/
│   ├── sample_transactions.csv
│   └── training_seed.csv
├── app/
│   ├── streamlit_app.py
│   ├── ingest.py
│   ├── categorize.py
│   ├── classifier.py
│   ├── analytics.py
│   ├── storage.py
│   └── pages/
│       ├── 1_Overview.py
│       ├── 2_Categories.py
│       ├── 3_Merchants.py
│       ├── 4_Trends.py
│       ├── 5_Anomalies.py
│       └── 6_Budgets.py
└── tests/
    ├── test_ingest.py
    ├── test_categorize.py
    ├── test_classifier.py
    └── test_analytics.py
```

## How categorization works

1. **Rule engine** (`app/categorize.py`) — about 30 regex patterns covering common merchants. Patterns use word boundaries and alternation to keep them broad but unambiguous (e.g. `\b(uber(?!\s*eats)|lyft|taxi|...)\b` distinguishes Uber rides from Uber Eats).
2. **Classifier** (`app/classifier.py`) — `TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5))` plus `LogisticRegression(class_weight='balanced')`. Trained from `data/training_seed.csv` plus any corrections you've saved. Predictions below `LOW_CONFIDENCE` (0.35 by default) become `"Other"`.
3. **Manual overrides** — corrections you make in the UI are stored as `(pattern, category)` entries and applied before the rules fire on next run.

## Tests

```bash
pip install pytest
pytest
```

Tests cover ingestion edge cases (currency markers, parens-as-negative, ambiguous dates), the rule engine (priority, overrides, no-match behavior), the classifier (train, predict, low-confidence fallback), and the analytics primitives (KPIs, monthly aggregation, z-scores, anomaly thresholds, budget progress).

## Screenshots

Run the app and capture each page from the browser. Suggested filenames:

- `docs/screenshots/overview.png`
- `docs/screenshots/categories.png`
- `docs/screenshots/merchants.png`
- `docs/screenshots/trends.png`
- `docs/screenshots/anomalies.png`
- `docs/screenshots/budgets.png`

## Limitations

- Classifier accuracy is bounded by the size and diversity of the training seed; sparse or unusual merchants will fall back to `"Other"`
- Rule patterns are English-language only
- No multi-currency support — assumes one currency throughout the dataset
- No bank/Plaid integration; the only input is a CSV you supply
- Anomaly detection is a simple per-category monthly z-score; it doesn't account for seasonality, recurring annual bills, or reference periods shorter than two months
- Budget alerts are visual only — no notifications

## Future improvements

- Multi-currency support with FX conversion
- Account reconciliation across multiple bank exports
- Recurring-transaction detection (rent, subscriptions, salary)
- Forecast next month's spend per category
- Export categorized data to PDF / CSV reports
- Support more export formats (Mint, YNAB, OFX, QIF)
- Better anomaly detection (seasonal decomposition, robust z-scores)

## License

MIT
