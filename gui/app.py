import os
import io
import json
from typing import Any, Dict, List, Tuple

import streamlit as st
import pandas as pd

# Make core available
import sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
SRC_PATH = os.path.join(PROJECT_ROOT, "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from fnpd.inference import heuristic_analyze, load_model, model_analyze
from fnpd.storage import init_db, insert_analysis, insert_feedback, fetch_recent, fetch_stats
from fnpd.reporting import render_html_report, render_pdf_bytes
from fnpd.detector import score_hybrid


st.set_page_config(page_title="Fake News Pattern Detector", layout="wide")
init_db()


def analyze_and_store(text: str, mode: str, artifact: Dict[str, Any] | None = None, source: str = "gui") -> Tuple[Dict[str, Any], int]:
    if mode == "Heuristic only":
        result = heuristic_analyze(text)
        result["model_used"] = "heuristic"
    else:
        if not artifact:
            result = heuristic_analyze(text)
            result["model_used"] = "heuristic"
        else:
            result = model_analyze(text, artifact)
    analysis_id = insert_analysis(text, result.get("labels", []), result.get("evidence", {}), result.get("cues", {}), result.get("model_used", mode), source)
    return result, analysis_id


def highlight_text(text: str, evidence: Dict[str, Any]) -> str:
    marks: List[Tuple[int, int]] = []
    for items in evidence.values():
        for it in items:
            s, e = it.get("span", [-1, -1])
            if s >= 0 and e > s:
                marks.append((s, e))
    if not marks:
        return text
    marks = sorted(marks, key=lambda x: x[0])
    out = ""
    last = 0
    for s, e in marks:
        out += text[last:s]
        out += f"<mark>{text[s:e]}</mark>"
        last = e
    out += text[last:]
    return out


def sidebar_controls():
    st.sidebar.header("Controls")
    model_mode = st.sidebar.selectbox("Model", ["Heuristic only", "ML model (if available)"])
    model_path = st.sidebar.text_input("Model path (joblib)", value=os.path.join(PROJECT_ROOT, "models", "baseline_model.joblib"))
    artifact = None
    if model_mode.startswith("ML") and os.path.exists(model_path):
        try:
            artifact = load_model(model_path)
            st.sidebar.success("Model loaded")
        except Exception as e:
            st.sidebar.warning(f"Failed to load model: {e}")
    return model_mode, artifact


def results_table(results: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in results:
        phrases = []
        for cat, items in r.get("evidence", {}).items():
            for it in items:
                phrases.append(f"{cat}:{it.get('match','')}")
        rows.append({
            "labels": ", ".join(r.get("labels", [])),
            "phrases": ", ".join(phrases),
            "text": r.get("text", "")[:200],
        })
    return pd.DataFrame(rows)


def page_analyze(model_mode: str, artifact: Dict[str, Any] | None):
    st.header("Analyze Text")

    col1, col2 = st.columns(2)
    with col1:
        text = st.text_area("Paste text", height=200)
        if st.button("Analyze") and text.strip():
            result, analysis_id = analyze_and_store(text, model_mode, artifact, source="gui:text")
            st.json(result)
            with st.expander("Highlighted"):
                st.markdown(highlight_text(result["text"], result.get("evidence", {})), unsafe_allow_html=True)
            fc1, fc2 = st.columns(2)
            with fc1:
                if st.button("Mark as correct"):
                    insert_feedback(analysis_id, True, "")
                    st.success("Feedback saved: correct")
            with fc2:
                if st.button("Mark as incorrect"):
                    insert_feedback(analysis_id, False, "")
                    st.success("Feedback saved: incorrect")

    with col2:
        st.write("Batch Processing (TXT/CSV)")
        uploaded = st.file_uploader("Upload .txt or .csv", type=["txt", "csv"])
        if uploaded is not None:
            if uploaded.name.lower().endswith(".txt"):
                texts = [l.strip() for l in uploaded.getvalue().decode("utf-8", errors="ignore").splitlines() if l.strip()]
            else:
                df_up = pd.read_csv(uploaded)
                colname = st.selectbox("Select text column", df_up.columns.tolist())
                texts = df_up[colname].astype(str).tolist()

            results: List[Dict[str, Any]] = []
            for t in texts:
                res, _ = analyze_and_store(t, model_mode, artifact, source="gui:upload")
                results.append(res)

            st.success(f"Processed {len(results)} items")
            st.dataframe(results_table(results))

            export_col1, export_col2, export_col3, export_col4 = st.columns(4)
            with export_col1:
                st.download_button("Download JSON", data=json.dumps({"results": results}, ensure_ascii=False, indent=2), file_name="fnpd_results.json", mime="application/json")
            with export_col2:
                df = pd.DataFrame([{"text": r["text"], "labels": ",".join(r["labels"]) } for r in results])
                st.download_button("Download CSV", data=df.to_csv(index=False).encode("utf-8"), file_name="fnpd_results.csv", mime="text/csv")
            with export_col3:
                html = render_html_report(results)
                st.download_button("Download HTML", data=html, file_name="fnpd_report.html", mime="text/html")
            with export_col4:
                pdf_bytes = render_pdf_bytes(results)
                st.download_button("Download PDF", data=pdf_bytes, file_name="fnpd_report.pdf", mime="application/pdf")

    st.divider()
    st.subheader("Fetch Articles (RSS)")
    urls = st.text_area("RSS feed URLs (one per line)", value="https://news.google.com/rss\nhttps://rss.nytimes.com/services/xml/rss/nyt/HomePage.xml")
    if st.button("Fetch & Analyze"):
        from fnpd.rss_utils import fetch_rss_entries
        feeds = fetch_rss_entries([u.strip() for u in urls.splitlines() if u.strip()], 5)
        results = []
        for entry in feeds:
            res, _ = analyze_and_store(entry["content"], model_mode, artifact, source="gui:rss")
            res["title"] = entry.get("title", "")
            res["link"] = entry.get("link", "")
            results.append(res)
        st.success(f"Analyzed {len(results)} entries")
        st.dataframe(results_table(results))


def page_dashboard():
    st.header("Dashboard")
    stats = fetch_stats()
    st.metric("Total analyses", stats.get("total", 0))

    col1, col2 = st.columns(2)
    with col1:
        label_series = pd.Series(stats.get("label_counts", {})).sort_values(ascending=False)
        st.bar_chart(label_series)
    with col2:
        phrase_series = pd.Series(stats.get("phrase_counts", {})).sort_values(ascending=False).head(20)
        st.bar_chart(phrase_series)

    st.subheader("Recent Analyses")
    rec = fetch_recent(50)
    st.dataframe(pd.DataFrame([{"id": r["id"], "labels": ",".join(r["labels"]), "text": r["text"][:120]} for r in rec]))


def main():
    st.title("Fake News Pattern Detector")
    model_mode, artifact = sidebar_controls()

    tab1, tab2, tab3 = st.tabs(["Analyze", "Dashboard", "Scores"])
    with tab1:
        page_analyze(model_mode, artifact)
    with tab2:
        page_dashboard()
    with tab3:
        st.subheader("Hybrid Scores")
        text = st.text_area("Paste text for scoring", height=200, key="score_text")
        use_model = st.checkbox("Use loaded ML model (if available)", value=True)
        min_score = st.slider("Minimum score to display", 0.0, 1.0, 0.3, 0.05)
        if st.button("Score") and text.strip():
            scores = score_hybrid(text, artifact if use_model else None)
            filtered = {k: v for k, v in scores.items() if float(v.get("score", 0.0)) >= min_score}
            st.json(filtered if filtered else scores)


if __name__ == "__main__":
    main()
