# Fake News Pattern Detector (FNPD)

The Fake News Pattern Detector identifies manipulative linguistic patterns in text. It does not fact-check claims or label truthfulness. Instead, it highlights persuasion and manipulation cues such as sensationalism, conspiracy framing, ad hominem attacks, false certainty, clickbait, and us-vs-them language.

## Key Ideas
- The system uses lightweight lexicons and regex heuristics to surface patterns.
- A baseline ML script can be trained with weak labels generated from the heuristics.
- Outputs include labels (detected categories), evidence (matched phrases/patterns), and cues (counts like exclamation marks, ALL-CAPS words, ellipses, numbers, etc.).

## Project Structure
```
Fake News Pattern Detector/
├── cli/
│   └── fnpd_cli.py
├── data/
│   ├── sample_texts.csv
│   ├── sample_texts.txt
│   └── user_data.db  (created at runtime)
├── gui/
│   └── app.py
├── models/
│   └── README.md
├── src/
│   └── fnpd/
│       ├── __init__.py
│       ├── detector.py
│       ├── inference.py
│       ├── reporting.py
│       ├── rss_utils.py
│       ├── storage.py
│       └── patterns/
│           ├── __init__.py
│           └── lexicons.py
├── train/
│   └── baseline_train.py
├── README.md
└── requirements.txt
```

## Installation
1. Ensure Python 3.9+.
2. From the project root:
```bash
python -m pip install -r requirements.txt
```

## CLI Usage
Analyze a single text:
```bash
python cli/fnpd_cli.py --text "You won't BELIEVE what they just admitted!!!"
```

Analyze multiple lines from a file:
```bash
python cli/fnpd_cli.py --file data/sample_texts.txt
```

Run on built-in samples:
```bash
python cli/fnpd_cli.py --sample
```

Optional:
- Save analyses to DB: add `--save-db`
- Export JSON: add `--export-json data/out.json`

## GUI (Streamlit)
Launch the GUI:
```bash
streamlit run gui/app.py
```

Features:
- Paste text and click Analyze
- Upload `.txt` or `.csv` for batch processing
- Results table with labels, evidence, explanations, and highlighted text
- Export JSON/CSV/HTML/PDF reports
- Model switcher: Heuristic-only or ML model (if available at `models/baseline_model.joblib`)
- RSS fetching: fetch and analyze recent articles
- Local persistence: stores analyses and feedback in `data/user_data.db`
- Dashboard: summary stats, recent items

## Baseline Training (optional)
Train a One-vs-Rest Logistic Regression using TF-IDF + heuristic cues. If labels are missing, weak labels are generated from heuristics.
```bash
python train/baseline_train.py --csv data/sample_texts.csv --output models/baseline_model.joblib
```

Options:
- `--text-column`: name of the text column (default: `text`)
- `--use-weak-labels`: force using heuristic weak labels even if label columns exist
- `--test-size`: test split ratio when true labels exist (default: 0.2)

## Data & Learning
- Analyses and user feedback are persisted in `data/user_data.db`.
- Use CLI `--save-db` or the GUI to store runs.
- Feedback buttons in GUI allow marking outputs correct/incorrect for future training.

## Explainability
- The GUI highlights exact phrases detected. Evidence phrases and spans are returned in JSON outputs.

## Ethical Note
This tool does not determine truth or falsity. It highlights rhetorical patterns that may correlate with manipulation or low-quality information. It is intended for educational and research purposes, to promote media literacy and transparency.

## Logging
- Streamlit app and CLI print errors and key statuses. You can extend with Python's `logging` as needed.

## License
MIT
