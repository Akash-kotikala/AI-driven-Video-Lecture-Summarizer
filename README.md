# AI-Driven Video Lecture Summarizer MVP

A clean, modular, production-ready MVP for educational lecture video processing. Built using LangGraph, LangChain, Streamlit, and Hugging Face local models.

---

## Workflow Diagram

```mermaid
graph TD
    START --> TranscriptNode
    TranscriptNode --> CleaningNode
    CleaningNode --> ChunkingNode
    ChunkingNode --> VisualCueNode
    
    VisualCueNode -->|cues exist| VisionNode
    VisualCueNode -->|no cues| FusionNode
    
    VisionNode --> FusionNode
    FusionNode --> LocalSummaryNode
    LocalSummaryNode --> GlobalSummaryNode
    GlobalSummaryNode --> FAIVNode
    FAIVNode --> EvaluationNode
    EvaluationNode --> END
```

---

## Project Structure

The project has been refactored into a modular layout:

```text
project/
├── app.py                     # Streamlit frontend entrypoint
├── graph.py                   # LangGraph workflow definition & conditional routing
├── state.py                   # Global state definitions & type definitions
├── requirements.txt           # Package dependencies
├── README.md                  # Project documentation
├── .env.example               # Template environment variables file
├── nodes/                     # Workflow nodes
│   ├── __init__.py
│   ├── transcript_node.py     # Transcribes YouTube/local files (English only)
│   ├── cleaning_node.py       # Cleans filler words and normalizes spacing
│   ├── chunking_node.py       # Groups text into ~60s semantic chunks
│   ├── visual_cue_node.py     # Detects visual cues using sentence embeddings
│   ├── vision_node.py         # Performs frame analysis using local VLM
│   ├── fusion_node.py         # Fuses transcripts and visual descriptions
│   ├── local_summary_node.py  # Generates local batched summaries
│   ├── global_summary_node.py # Synthesizes global summaries (duration-adaptive)
│   └── faiv_node.py           # Performs factuality verification & evidence mapping
└── utils/                     # Utility services and helpers
    ├── __init__.py
    ├── config.py              # Metrics initialization and node execution loggers
    ├── llm.py                 # Unified LLM provider invocation wrappers
    ├── transcript.py          # YouTube transcript fetch and faster-whisper STT helpers
    └── video.py               # YouTube ID extraction helpers
```

---

## Required APIs & Keys

Configure these keys in a `.env` file in the root directory:

```env
# Google Gemini API key (recommended)
GEMINI_API_KEY=your_gemini_api_key_here

# OpenRouter API key (fallback option)
OPENROUTER_API_KEY=your_openrouter_api_key_here

# Hugging Face API key (optional fallback)
HUGGINGFACE_API_KEY=your_huggingface_api_key_here
```

---

## How to Run

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Environment Variables**:
   Copy `.env.example` to `.env` and fill in your API keys.

3. **Start the Streamlit Dashboard**:
   ```bash
   streamlit run app.py
   ```

4. **Run Unit Tests**:
   To verify nodes:
   ```bash
   python -m unittest test_nodes.py
   ```
   To verify the FAIV node and extraction metrics:
   ```bash
   python -m unittest test_faiv_checker.py
   ```

---

## Input & Output Example

### Example Input
* **YouTube URL**: `https://www.youtube.com/watch?v=1j0X9QMF--M`
* **Local Path**: `d:\videos\lecture_gradient_descent.mp4`

### Example Output

The Streamlit UI displays exactly three sections:

#### 1. Lecture Summary
> Neural networks are inspired by the biological nervous system and consist of layers of interconnected artificial neurons. This lecture explores how parameters (weights and biases) are adjusted via optimization processes like Gradient Descent to minimize discrepancy errors captured by a Loss Function.

#### 2. Study Notes
* Vectors represent physical quantities that possess both magnitude and direction.
* Scalars represent physical measurements with magnitude only (e.g. temperature, time).
* Gradient descent adjusts parameter weights dynamically to optimize performance.

#### 3. Evidence Mapping
* **Summary Statement**  
  Neural networks use layers of interconnected nodes.  
  ↓  
  **Transcript Evidence**  
  `"...neural networks consist of input, hidden, and output layers to process values..."`  
  ↓  
  **Timestamp**  
  `00:12 - 00:35`
