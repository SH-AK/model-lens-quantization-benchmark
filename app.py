# app.py
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="ModelLens", layout="wide")
st.title("🔬 ModelLens: Quantization Benchmark Dashboard")

# --- Helpers for custom models ---
def run_full_pipeline(model_path: str, safe_name: str):
    """Run quantize.py + benchmark.py for a model (HF ID or local path)."""
    progress = st.progress(0, "Starting...")
    
    progress.progress(10, "Exporting to ONNX & quantizing (2-5 min)...")
    result = subprocess.run([
        sys.executable, "quantize.py", model_path, f"models/{safe_name}_onnx"
    ], capture_output=True, text=True)
    if result.returncode != 0:
        st.error(f"Quantization failed:\n{result.stderr}")
        st.stop()
    
    progress.progress(50, "Benchmarking FP32 & INT8 (1-2 min)...")
    onnx_path = f"models/{safe_name}_onnx/model_int8.onnx"
    result = subprocess.run([
        sys.executable, "benchmark.py", model_path, onnx_path
    ], capture_output=True, text=True)
    if result.returncode != 0:
        st.error(f"Benchmark failed:\n{result.stderr}")
        st.stop()
    
    progress.progress(100, "Done!")
    time.sleep(1)
    progress.empty()
    st.success(f"Added {safe_name}. Refresh to see it.")
    st.rerun()

# Load existing results
results_dir = Path("results")
fp32_files = list(results_dir.glob("*_fp32.json"))
models = [f.stem.replace("_fp32", "") for f in fp32_files]

# --- Custom Model Benchmark Section ---
with st.sidebar.expander("➕ Benchmark New Model", expanded=False):
    tab_hf, tab_upload = st.tabs(["🤗 Hugging Face Hub", "📁 Upload Local Model"])
    
    with tab_hf:
        custom_model = st.text_input(
            "Hugging Face Model ID",
            placeholder="e.g. cardiffnlp/twitter-roberta-base-sentiment-latest",
            help="Must be a text classification model (single-label)"
        )
        if st.button("Run Benchmark (HF)", disabled=not custom_model, key="btn_hf"):
            run_full_pipeline(custom_model, custom_model.replace("/", "_"))
    
    with tab_upload:
        st.caption("Upload a pre-quantized ONNX model + provide its tokenizer")
        uploaded_onnx = st.file_uploader(
            "Upload .onnx file (INT8 quantized)",
            type=["onnx"],
            help="ONNX model quantized to INT8. If you have FP32 ONNX, quantize first."
        )
        tokenizer_id = st.text_input(
            "Tokenizer Hugging Face ID",
            placeholder="e.g. bert-base-uncased",
            help="Used for preprocessing. Must match the model's tokenizer."
        )
        upload_name = st.text_input(
            "Display Name",
            placeholder="my-uploaded-model",
            help="Name shown in dropdown after benchmark"
        )
        if st.button("Benchmark Uploaded ONNX", disabled=not (uploaded_onnx and tokenizer_id and upload_name), key="btn_upload_onnx"):
            safe_name = upload_name.replace("/", "_").replace(" ", "_")
            model_dir = Path(f"models/{safe_name}_onnx")
            model_dir.mkdir(parents=True, exist_ok=True)
            onnx_path = model_dir / "model_int8.onnx"
            onnx_path.write_bytes(uploaded_onnx.read())
            
            progress = st.progress(0, "Benchmarking uploaded ONNX...")
            result = subprocess.run([
                sys.executable, "benchmark.py", tokenizer_id, str(onnx_path)
            ], capture_output=True, text=True)
            if result.returncode != 0:
                st.error(f"Benchmark failed:\n{result.stderr}")
                st.stop()
            
            progress.progress(100, "Done!")
            time.sleep(1)
            progress.empty()
            st.success(f"Added {upload_name}. Refresh to see it.")
            st.rerun()

if not models:
    st.error("No benchmark results found. Run benchmark.py first or add a model above.")
    st.stop()

# Sidebar model selector
model = st.sidebar.selectbox("Select Model", models)

fp32 = json.loads((results_dir / f"{model}_fp32.json").read_text())
int8 = json.loads((results_dir / f"{model}_int8.json").read_text())

# Metrics row
col1, col2, col3, col4 = st.columns(4)
col1.metric("FP32 Latency", f"{fp32['latency_ms']:.1f} ms")
col2.metric("INT8 Latency", f"{int8['latency_ms']:.1f} ms", f"{fp32['latency_ms']/int8['latency_ms']:.1f}x faster")
col3.metric("FP32 Accuracy", f"{fp32['accuracy_pct']:.1f}%")
col4.metric("INT8 Accuracy", f"{int8['accuracy_pct']:.1f}%", f"{fp32['accuracy_pct']-int8['accuracy_pct']:.1f}% drop")

# Bar charts
df = pd.DataFrame({
    "Metric": ["Latency (ms)", "Accuracy (%)", "Size (MB)"],
    "FP32": [fp32["latency_ms"], fp32["accuracy_pct"], fp32.get("size_mb", fp32.get("params_m", 0) * 4)],
    "INT8": [int8["latency_ms"], int8["accuracy_pct"], int8.get("size_mb", 0)],
})

tab1, tab2 = st.tabs(["📊 Charts", "📋 Table"])
with tab1:
    c1, c2, c3 = st.columns(3)
    for col, metric in zip([c1, c2, c3], ["Latency (ms)", "Accuracy (%)", "Size (MB)"]):
        sub = df[df["Metric"] == metric].melt(id_vars="Metric", var_name="Version", value_name="Value")
        fig = px.bar(sub, x="Version", y="Value", color="Version", title=metric, text_auto=".1f")
        col.plotly_chart(fig, width="stretch")

with tab2:
    st.dataframe(df.set_index("Metric"), width="stretch")

# Explanation
st.subheader("🧠 AI Explanation")
if st.button("Generate Explanation"):
    from explain import generate_explanation
    with st.spinner("Generating..."):
        explanation = generate_explanation(
            f"results/{model}_fp32.json",
            f"results/{model}_int8.json"
        )
    st.info(explanation)
    