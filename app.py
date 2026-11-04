import streamlit as st
import time
import os
import re
from dotenv import load_dotenv
from graph import create_lecture_summarizer_graph
from state import LectureState, PipelineMetrics

# Load environment variables
load_dotenv(override=True)

# Page Setup & Styling for Premium UI
st.set_page_config(
    page_title="Video Lecture Summarizer",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)
#HEllo 
st.markdown("""
<style>
    .main-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6366F1, #A855F7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.1rem;
        text-align: center;
    }
    .sub-title {
        font-size: 1.0rem;
        color: #9CA3AF;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    .section-header {
        font-size: 1.6rem;
        font-weight: 700;
        color: #818CF8;
        margin-top: 1rem;
        margin-bottom: 1rem;
        border-left: 5px solid #A855F7;
        padding-left: 10px;
    }
    .card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        color: #F8FAFC;
    }
</style>
""", unsafe_allow_html=True)

def make_pdf_bytes(text: str) -> bytes:
    """Generates a standard PDF byte stream in pure Python."""
    lines = text.replace("(", "\\(").replace(")", "\\)").split("\n")
    stream_content = "BT\n/F1 12 Tf\n70 800 Td\n14 TL\n"
    for line in lines:
        # Wrap lines for basic PDF view
        chunks = [line[i:i+80] for i in range(0, len(line), 80)]
        for chunk in chunks:
            stream_content += f"({chunk}) Tj T*\n"
    stream_content += "ET\n"
    
    stream_len = len(stream_content.encode("utf-8", "ignore"))
    
    pdf_content = (
        "%PDF-1.4\n"
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        "4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
        "5 0 obj\n"
        f"<< /Length {stream_len} >>\n"
        "stream\n"
        f"{stream_content}"
        "endstream\n"
        "endobj\n"
        "xref\n"
        "0 6\n"
        "0000000000 65535 f \n"
        "0000000009 00000 n \n"
        "0000000056 00000 n \n"
        "0000000111 00000 n \n"
        "0000000212 00000 n \n"
        "0000000282 00000 n \n"
        "trailer\n"
        "<< /Size 6 /Root 1 0 R >>\n"
        "startxref\n"
        f"{380 + stream_len}\n"
        "%%EOF"
    )
    return pdf_content.encode("utf-8", "ignore")

# Main Header Display
st.markdown('<div class="main-title"> Video Lecture Summarizer </div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Multi-Modal Video Lecture Summarizer</div>', unsafe_allow_html=True)

# API Keys Check
has_keys = bool(
    os.getenv("GEMINI_API_KEY") or 
    os.getenv("GOOGLE_API_KEY") or 
    os.getenv("OPENROUTER_API_KEY") or 
    os.getenv("HUGGINGFACE_API_KEY") or 
    os.getenv("HF_TOKEN")
)

# Sidebar Inputs & Execution
with st.sidebar:
    st.header("Video Processing Configuration")
    video_source_input = st.text_input(
        "Lecture Source URL or File Path:",
        placeholder="YouTube link or local path",
        label_visibility="visible"
    )
    
    run_btn = st.button("🚀 Process Video", type="primary", use_container_width=True, disabled=not has_keys)
    
    if not has_keys:
        st.error("⚠️ Setup Required: Missing API key environment variables in .env file.")

# Run Summarization Pipeline
if run_btn:
    clean_source = video_source_input.strip().strip('"\'')
    if not clean_source:
        st.error("Please specify a valid YouTube URL or local video filepath.")
    else:
        status_bar = st.empty()
        p_bar = st.progress(0)
        
        initial_metrics: PipelineMetrics = {
            "total_execution_time": 0.0,
            "node_timings": {},
            "gemini_api_calls": 0,
            "vision_api_calls": 0,
            "transcript_segments": 0,
            "number_of_chunks": 0,
            "visual_cues_detected": 0,
            "frames_processed": 0,
            "estimated_token_usage": 0,
            "errors_logged": []
        }

        initial_state: LectureState = {
            "video_source": clean_source,
            "raw_transcript": [],
            "cleaned_transcript": [],
            "chunks": [],
            "visual_cues": [],
            "visual_descriptions": [],
            "fused_chunks": [],
            "local_summaries": [],
            "global_summary": {},
            "faiv_report": {},
            "evaluation_report": {},
            "reference_notes": None,
            "executed_nodes": [],
            "skipped_nodes": [],
            "metrics": initial_metrics,
            "error": None
        }

        try:
            status_bar.info("⏳ Initializing state workflow orchestration...")
            p_bar.progress(20)
            
            graph = create_lecture_summarizer_graph()
            p_bar.progress(40)
            
            status_bar.info("🏃 Executing pipeline nodes (Transcription, Chunking, Vision description, Fusion, Summarization, and FAIV Verification)...")
            final_state = graph.invoke(initial_state)
            
            p_bar.progress(100)
            status_bar.success("🎉 Processing complete!")
            st.session_state["final_state"] = final_state
        except Exception as e:
            p_bar.empty()
            status_bar.empty()
            st.error(f"❌ Execution Failure: {str(e)}")

# Display Tabular Dashboard Output
if "final_state" in st.session_state:
    state = st.session_state["final_state"]
    gsum = state.get("global_summary", {})
    faiv_report = state.get("faiv_report", {})
    eval_report = state.get("evaluation_report", {})
    local_sums = state.get("local_summaries", [])
    
    st.divider()

    # Create Tabs Layout
    tab_summary, tab_local, tab_evidence, tab_evaluation = st.tabs([
        "📋 Global Summary", 
        "🧩 Local Chunk Summaries",
        "🔍 Evidence Mapping", 
        "📊 Evaluation"
    ])

    # TAB 1: GLOBAL SUMMARY (Full Width)
    with tab_summary:
        st.markdown('<div class="section-header">Global Lecture Summary</div>', unsafe_allow_html=True)
        summary_text = gsum.get("structured_summary", "*No summary generated.*")
        st.markdown(f'<div class="card">{summary_text}</div>', unsafe_allow_html=True)
        
        # Downloads Section
        st.markdown('<div class="section-header">Download Global Summary</div>', unsafe_allow_html=True)
        dl_col1, dl_col2, dl_col3 = st.columns(3)
        with dl_col1:
            st.download_button(
                label="📄 Download Markdown (.md)",
                data=summary_text,
                file_name="lecture_summary.md",
                mime="text/markdown",
                use_container_width=True
            )
        with dl_col2:
            st.download_button(
                label="📝 Download Text (.txt)",
                data=summary_text,
                file_name="lecture_summary.txt",
                mime="text/plain",
                use_container_width=True
            )
        with dl_col3:
            pdf_data = make_pdf_bytes(summary_text)
            st.download_button(
                label="📕 Download PDF (.pdf)",
                data=pdf_data,
                file_name="lecture_summary.pdf",
                mime="application/pdf",
                use_container_width=True
            )

    # TAB 2: LOCAL CHUNK SUMMARIES (Dedicated Tab)
    with tab_local:
        st.markdown('<div class="section-header">Local Chunk Summaries</div>', unsafe_allow_html=True)
        if local_sums:
            for ls in local_sums:
                cid = ls.get("chunk_id", 0)
                with st.container():
                    st.markdown(f"""
                    <div class="card">
                        <h3 style='margin: 0 0 10px 0; color: #818CF8;'>Chunk {cid + 1} Summary</h3>
                        <strong>Key Concepts:</strong><br>
                        {"<br>".join([f"• {c}" for c in ls.get("key_concepts", [])]) if ls.get("key_concepts") else "None"}<br><br>
                        <strong>Explanation:</strong><br>
                        <em>\"{ls.get('important_explanation')}\"</em><br><br>
                        <strong>Technical Definitions:</strong><br>
                        {"<br>".join([f"• {d}" for d in ls.get("technical_definitions", [])]) if ls.get("technical_definitions") else "N/A"}
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.write("No local summaries available.")

    # TAB 2: EVIDENCE MAPPING
    with tab_evidence:
        st.markdown('<div class="section-header">Evidence Mapping Verification</div>', unsafe_allow_html=True)
        evidence = faiv_report.get("evidence_mapping", [])
        if evidence:
            for idx, item in enumerate(evidence):
                expander_label = f"Statement {idx + 1}: {item['sentence'][:80]}..."
                with st.expander(expander_label, expanded=True):
                    status_badge = "🟢 SUPPORTED" if item.get("verification") == "SUPPORTED" else "🔴 NEEDS REVIEW"
                    st.markdown(f"""
                    <div class="card">
                        <strong>Verification Status:</strong> <code>{status_badge}</code><br><br>
                        <strong>Summary Statement:</strong><br>
                        {item['sentence']}<br>
                        <div style='text-align: center; margin: 8px 0; color: #818CF8;'>↓</div>
                        <strong>Transcript Evidence:</strong><br>
                        <em>\"{item['supporting_evidence']}\"</em><br>
                        <div style='text-align: center; margin: 8px 0; color: #818CF8;'>↓</div>
                        <strong>Supporting Timestamp:</strong><br>
                        <code>{item['supporting_timestamp']}</code>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.write("No evidence mappings generated by FAIV verification checks.")

    # TAB 3: EVALUATION (G-Eval vs BERTScore Metric Cards)
    with tab_evaluation:
        st.markdown('<div class="section-header">Quantitative Evaluation Metrics</div>', unsafe_allow_html=True)
        col_eg, col_eb = st.columns(2)
        
        with col_eg:
            st.subheader("G-Eval Metrics (LLM-as-a-Judge)")
            if eval_report:
                coherence = float(eval_report.get("coherence_score", 0.0))
                completeness = float(eval_report.get("completeness_score", 0.0))
                accuracy = float(eval_report.get("factual_accuracy_score", 0.0))
                technical = float(eval_report.get("technical_accuracy_score", 0.0))
                overall = float(eval_report.get("overall_score", 0.0))
                
                st.markdown(f"""
                <div class="card">
                    <h3 style='margin: 0; color: #818CF8;'>Overall Quality Score: {overall:.2f} / 5.00</h3>
                </div>
                """, unsafe_allow_html=True)
                
                st.write("**Coherence:**")
                st.progress(coherence / 5.0, text=f"{coherence:.2f} / 5.0")
                
                st.write("**Completeness:**")
                st.progress(completeness / 5.0, text=f"{completeness:.2f} / 5.0")
                
                st.write("**Accuracy:**")
                st.progress(accuracy / 5.0, text=f"{accuracy:.2f} / 5.0")
                
                st.write("**Technical Correctness:**")
                st.progress(technical / 5.0, text=f"{technical:.2f} / 5.0")
            else:
                st.write("No G-Eval metrics computed.")
                
        with col_eb:
            st.subheader("BERTScore Metrics")
            if eval_report:
                precision = float(eval_report.get("bert_precision", 0.0))
                recall = float(eval_report.get("bert_recall", 0.0))
                f1 = float(eval_report.get("bert_f1", 0.0))
                
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.metric("BERTScore F1-Score", f"{f1:.4f}")
                st.metric("Precision", f"{precision:.4f}")
                st.metric("Recall", f"{recall:.4f}")
                st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.write("No BERTScore metrics computed.")
