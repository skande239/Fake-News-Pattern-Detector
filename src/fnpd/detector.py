import re
from typing import Dict, List, Tuple, Any

from langdetect import detect as detect_lang  # simple heuristic lang detection

from .patterns.lexicons import LEXICONS, CATEGORY_EXPLANATIONS, CUE_REGEX_SPECS, CATEGORIES as CATEGORY_LIST


def _detect_language(text: str) -> str:
    try:
        lang = detect_lang(text)
        if lang.startswith("ar"):
            return "ar"
        return "en"
    except Exception:
        if re.search(r"[\u0600-\u06FF]", text):
            return "ar"
        return "en"


def _compile_phrase_patterns(lang: str) -> Dict[str, List[re.Pattern]]:
    compiled: Dict[str, List[re.Pattern]] = {}
    lex = LEXICONS.get(lang, LEXICONS["en"])
    for category, phrases in lex.items():
        compiled[category] = []
        for phrase in phrases:
            if lang == "en":
                pattern = r"(?i)\b" + phrase + r"\b"
            else:
                pattern = r"(?i)(?<![\u0600-\u06FF])" + phrase + r"(?![\u0600-\u06FF])"
            compiled[category].append(re.compile(pattern))
    return compiled


def _compile_cue_patterns() -> Dict[str, re.Pattern]:
    return {name: re.compile(pattern, re.MULTILINE) for name, pattern in CUE_REGEX_SPECS.items()}


CUE_PATTERNS = _compile_cue_patterns()
CATEGORIES: List[str] = list(CATEGORY_LIST)


def _find_phrase_matches(text: str, lang: str) -> Dict[str, List[Tuple[str, Tuple[int, int]]]]:
    phrase_patterns = _compile_phrase_patterns(lang)
    results: Dict[str, List[Tuple[str, Tuple[int, int]]]] = {c: [] for c in phrase_patterns}
    for category, patterns in phrase_patterns.items():
        for pattern in patterns:
            for match in pattern.finditer(text):
                results[category].append((match.group(0), match.span()))
    return results


def _compute_cues(text: str, lang: str) -> Dict[str, int]:
    cues: Dict[str, int] = {}
    for cue_name, pattern in CUE_PATTERNS.items():
        cues[cue_name] = len(pattern.findall(text))
    if lang == "en":
        cues["all_caps_words"] = cues.get("all_caps_words_en", 0) if "all_caps_words_en" in cues else len(re.findall(r"\b[A-Z]{4,}\b", text))
    return cues


def detect_patterns(text: str) -> Tuple[List[str], Dict[str, List[Dict[str, Any]]], Dict[str, int]]:
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    lang = _detect_language(text)
    phrase_matches = _find_phrase_matches(text, lang)
    cues = _compute_cues(text, lang)

    evidence: Dict[str, List[Dict[str, Any]]] = {}
    labels: List[str] = []
    for category, matches in phrase_matches.items():
        if matches:
            evidence[category] = [
                {"match": m[0], "span": m[1]}
                for m in matches
            ]
            labels.append(category)

    if "sensationalism" not in labels:
        if cues.get("excess_exclamations", 0) > 0 or cues.get("all_caps_words", 0) >= 2:
            labels.append("sensationalism")
            evidence.setdefault("sensationalism", []).append({
                "match": "cues: exclamations/all-caps",
                "span": (-1, -1),
            })
    if "clickbait" not in labels:
        if cues.get("numbers_anywhere", 0) >= 1 and cues.get("rhetorical_qmarks", 0) >= 1:
            labels.append("clickbait")
            evidence.setdefault("clickbait", []).append({
                "match": "cues: number + question mark",
                "span": (-1, -1),
            })
    if _detect_language(text) == "ar":
        if cues.get("ar_thousand_scale", 0) > 0 or cues.get("ar_military", 0) > 0:
            labels.append("sensationalism")
            evidence.setdefault("sensationalism", []).append({
                "match": "cues: military/numbers-scale",
                "span": (-1, -1),
            })

    return sorted(set(labels)), evidence, cues


def analyze_text(text: str) -> Dict[str, Any]:
    lang = _detect_language(text)
    labels, evidence, cues = detect_patterns(text)

    explanations: Dict[str, str] = {}
    for label in labels:
        explanations[label] = CATEGORY_EXPLANATIONS.get(label, label)

    return {
        "text": text,
        "language": lang,
        "labels": labels,
        "evidence": evidence,
        "cues": cues,
        "explanations": explanations,
    }

from .inference import heuristic_analyze

def score_hybrid(text: str, ml_artifact: Dict[str, Any] | None = None) -> Dict[str, Any]:
    base = heuristic_analyze(text)
    lang = base.get("language") or _detect_language(text)

    per_cat_hits: Dict[str, int] = {c: len(base.get("evidence", {}).get(c, [])) for c in CATEGORIES}
    cues = base.get("cues", {})
    heuristic_scores: Dict[str, float] = {}
    for c in CATEGORIES:
        hits = per_cat_hits.get(c, 0)
        bonus = 0.0
        if c == "sensationalism":
            bonus += 0.25 if cues.get("excess_exclamations", 0) > 0 else 0.0
            bonus += min(0.25, 0.05 * max(0, cues.get("all_caps_words", 0)))
            if lang == "ar":
                bonus += 0.2 if cues.get("ar_military", 0) > 0 else 0.0
        if c == "clickbait":
            if cues.get("numbers_anywhere", 0) > 0 and cues.get("rhetorical_qmarks", 0) > 0:
                bonus += 0.35
        h_score = min(1.0, 0.2 * hits + bonus)
        # Zero-out weak noise with no evidence
        if hits == 0 and h_score < 0.25:
            h_score = 0.0
        heuristic_scores[c] = h_score

    ml_scores: Dict[str, float] = {}
    if ml_artifact is not None:
        from .inference import model_analyze
        ma = model_analyze(text, ml_artifact)
        proba = ma.get("model_proba") or ma.get("model_scores")
        if isinstance(proba, dict):
            ml_scores = {k: float(v) for k, v in proba.items()}

    combined: Dict[str, float] = {}
    ml_min_conf = 0.6
    for c in CATEGORIES:
        h = heuristic_scores.get(c, 0.0)
        if ml_artifact is None:
            combined[c] = h
        else:
            m = ml_scores.get(c, 0.0)
            m_used = m if m >= ml_min_conf else 0.0
            combined[c] = 0.7 * h + 0.3 * m_used
        combined[c] = max(0.0, min(1.0, combined[c]))

    out: Dict[str, Any] = {}
    for c in CATEGORIES:
        out[c] = {
            "score": round(float(combined.get(c, 0.0)), 2),
            "evidence": [it.get("match", "") for it in base.get("evidence", {}).get(c, [])],
        }
    return out
