import argparse
import json
import os
import sys
from typing import List

# Ensure src/ is on sys.path when running as a script
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
SRC_PATH = os.path.join(PROJECT_ROOT, "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from fnpd import analyze_text  # type: ignore
from fnpd.storage import init_db, insert_analysis  # type: ignore
from fnpd.detector import score_hybrid  # type: ignore
from fnpd.inference import load_model  # type: ignore


def read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fake News Pattern Detector CLI")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", type=str, help="Analyze a single text string")
    src.add_argument("--file", type=str, help="Path to a file with one text per line")
    src.add_argument("--sample", action="store_true", help="Run on built-in sample lines")

    parser.add_argument("--export-json", type=str, default="", help="Optional path to export the results as JSON")
    parser.add_argument("--save-db", action="store_true", help="Save analyses to the local SQLite database")
    parser.add_argument("--scores", action="store_true", help="Output hybrid scoring instead of raw analysis")
    parser.add_argument("--model", type=str, default="", help="Optional model path (joblib) for scoring")
    parser.add_argument("--min-score", type=float, default=0.0, help="Hide categories with score below this (scores mode)")

    args = parser.parse_args()
    if args.save_db:
        init_db()

    ml_artifact = load_model(args.model) if args.scores and args.model and os.path.exists(args.model) else None

    def handle_result(r):
        if args.save_db and not args.scores:
            insert_analysis(r["text"], r.get("labels", []), r.get("evidence", {}), r.get("cues", {}), "heuristic", "cli")
        return r

    def apply_min_score(dct):
        if not args.scores or args.min_score <= 0:
            return dct
        return {k: v for k, v in dct.items() if float(v.get("score", 0.0)) >= args.min_score}

    if args.text:
        if args.scores:
            result = score_hybrid(args.text, ml_artifact)
            result = apply_min_score(result)
        else:
            result = handle_result(analyze_text(args.text))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.export_json:
            with open(args.export_json, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
        return

    if args.file:
        lines = read_lines(args.file)
    else:
        sample_path = os.path.join(PROJECT_ROOT, "data", "sample_texts.txt")
        lines = read_lines(sample_path)

    if args.scores:
        results = [apply_min_score(score_hybrid(t, ml_artifact)) for t in lines]
    else:
        results = [handle_result(analyze_text(t)) for t in lines]
    payload = {"results": results}
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    if args.export_json:
        with open(args.export_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
