<div align="center">
  <h1>🎓 University RAG & Comparison Engine</h1>
  <p><i>An intelligent Retrieval-Augmented Generation (RAG) assistant for navigating and comparing university data.</i></p>
  
  [![Python version](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
  [![LangChain](https://img.shields.io/badge/LangChain-Integration-green.svg)](https://langchain.com/)
  [![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
  [![LLM](https://img.shields.io/badge/Google-Gemini_2.5_Flash-orange.svg)](https://aistudio.google.com/)
  [![VectorStore](https://img.shields.io/badge/Vector_DB-FAISS-purple.svg)](https://faiss.ai/)
</div>

<hr>

## 📖 Overview

The **University RAG & Comparison Engine** is an interactive, locally-indexed AI assistant designed to answer questions and compare university program data. It leverages local vector search (FAISS) combined with the reasoning capabilities of Google's Gemini LLM to provide accurate, context-aware answers and proactively suggest relevant follow-up questions.

---

## ✨ Key Features

- 💬 **Interactive Question Answering:** Ask natural language questions about universities (e.g., "What is the fees at VIT?") and get concise, factual answers.
- ⚖️ **Comparison Mode:** Toggle an enriched comparison mode to compare multiple institutions side-by-side using an extended context window, neatly formatted using markdown tables.
- 💡 **Related Follow-Ups:** Automatically generates 2-3 contextual follow-up questions to guide your institutional research.
- ⚡ **Fast & Local Embeddings:** Utilizes HuggingFace's `all-MiniLM-L6-v2` to build local FAISS vector embeddings, ensuring fast and free semantic search.
- 🧠 **Powered by Google Gemini:** Integrates LangChain with Google's `gemini-2.5-flash` model, utilizing robust and structured Pydantic outputs.
- 🎨 **User-Friendly Interface:** A clean, accessible web application crafted with Streamlit.

---

## 🛠️ Technology Stack

| Ecosystem | Technology / Library |
|-----------|----------------------|
| **UI Framework** | [Streamlit](https://streamlit.io/) |
| **Data Orchestration** | [LangChain](https://www.langchain.com/) |
| **Vector Database** | [FAISS](https://faiss.ai/) (CPU) |
| **Embeddings** | HuggingFace (`all-MiniLM-L6-v2`) |
| **LLM Engine** | Google Gemini API (`gemini-2.5-flash`) |

---

## 🚀 Getting Started

Follow these steps to set up the project locally on your machine.

### 1. Prerequisites
- **Python 3.8+** installed on your system.
- A free **Google Gemini API Key**. You can get one from [Google AI Studio](https://aistudio.google.com/).

### 2. Installation

Clone the repository and install the required dependencies:

```bash
# 1. Clone the repository (if applicable)
git clone https://github.com/yourusername/university-rag-engine.git
cd university-rag-engine

# 2. Create a virtual environment (recommended)
python -m venv venv

# 3. Activate the virtual environment
# On Windows: 
venv\Scripts\activate
# On Linux/MacOS: 
source venv/bin/activate  

# 4. Install dependencies
pip install -r requirements.txt
```

### 3. Environment Setup

Create a `.env` file in the root directory and add your Google API key:

```env
GOOGLE_API_KEY=your_google_gemini_api_key_here
```

> **Note**: If you skip this step, the Streamlit application is designed to gracefully prompt you for a temporary API key directly within the web UI.

### 4. Create the Vector Database

Before launching the application, you must index the raw university JSON data. The script will parse `data/universities.json` and generate a local FAISS index folder (`faiss_index`).

```bash
python indexing.py
```
*You should see a message indicating "Index creation complete!"*

### 5. Run the Application

Launch the Streamlit web interface:

```bash
streamlit run app.py
```
The application will open in your default web browser (typically accessible at `http://localhost:8501`).

---

## 📂 Project Structure

```text
├── app.py               # Main Streamlit application and UI logic
├── rag.py               # RAG pipeline, LLM integration, and search logic
├── indexing.py          # Script to process JSON data and build the FAISS index
├── requirements.txt     # Python package dependencies
├── data/
│   └── universities.json # Raw university metadata in JSON format
├── faiss_index/         # Auto-generated vector DB storage (created by indexing.py)
└── .env                 # Environment variables (API keys)
```
