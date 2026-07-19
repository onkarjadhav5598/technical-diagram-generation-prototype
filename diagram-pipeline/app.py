"""
app.py

Streamlit UI for the diagram generation pipeline.
Lets you type a prompt, watch it route through classify -> plan -> render,
and see the automated label-check score.

Run with: streamlit run app.py
"""

import streamlit as st

import os

try:
    for key in ["GEMINI_API_KEY", "HF_TOKEN"]:
        if key in st.secrets:
            os.environ[key] = st.secrets[key]
except FileNotFoundError:
    pass  # No secrets.toml locally -- fine, we're using .env via load_dotenv() instead

from app_pipeline import run_pipeline
from evaluate import evaluate_pipeline_result

st.set_page_config(page_title="Diagram Generation Prototype", layout="centered")

st.title("AI-Assisted Diagram Generation")
st.caption("Classification-routed pipeline: known/complex diagrams -> DSL rendering, "
           "simple/loose diagrams -> AI image generation.")

prompt = st.text_input("Describe your diagram", placeholder="e.g. draw an OSI model")

if st.button("Generate", type="primary") and prompt:
    with st.spinner("Classifying..."):
        result = run_pipeline(prompt)

    classification = result["classification"]
    plan = result["plan"]

    st.subheader("Result")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Bucket", classification.get("bucket", "unknown"))
    with col2:
        st.metric("Source", classification.get("source", "unknown"))

    st.image(result["image_path"], caption=plan.get("title", prompt), use_container_width=True)

    with st.spinner("Running label check..."):
        try:
            eval_result = evaluate_pipeline_result(result)
            st.subheader("Label Check")
            st.metric("Score", f"{eval_result['score'] * 100:.0f}%")
            if eval_result["missing"]:
                st.warning(f"Missing labels: {', '.join(eval_result['missing'])}")
            else:
                st.success("All expected labels were detected.")
        except Exception as e:
            st.info(f"Label check skipped (OCR not available: {e})")

    with st.expander("Classification JSON"):
        st.json(classification)

    with st.expander("Visual Plan JSON"):
        st.json(plan)

st.divider()
st.caption("Prototype for: AI-Assisted Technical Diagram Generation Using "
           "Classification, Structured Prompts, and Tool-Based Rendering")