# InterviewPrep AI — RAG Knowledge Dashboard

A local Retrieval-Augmented Generation (RAG) app built with **Flask + Python** for interview preparation. Upload documents (PDF, TXT, CSV, JSON, MD), index them, and get AI-powered answers using **Google Gemini** or **OpenAI GPT**.

---

## Features

- 📂 **Multi-file document upload** — drag & drop or browse, with per-file progress bars
- 🔍 **Dual search modes** — Vector (semantic) and Keyword (TF-IDF)
- 🤖 **Gemini & OpenAI support** — pluggable LLM backends
- ⚡ **Fast batch embedding** — indexes 100 chunks per API call
- 🛡️ **Graceful quota fallback** — auto-switches to keyword search when embedding quota is hit
- 📊 **RAG Inspector** — see retrieved source chunks and similarity scores per query
- 🌙 **Dark mode UI** — modern glassmorphism design

---

## Quick Start

### 1. Install dependencies
```bash
pip install flask flask-cors python-dotenv google-generativeai requests pypdf
```

### 2. Set up your API key
Create a `.env` file in the project root:
```
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Run the app
```bash
python app.py
```
The browser will open automatically at `http://127.0.0.1:5000`.

Or double-click **`Launch_App.bat`** on Windows.

---

## Project Structure

```
RAG MODULE 1/
├── app.py                  # Flask backend & API routes
├── rag_engine.py           # RAG engine: loading, chunking, embedding, retrieval
├── sample_guide.txt        # Sample interview guide (Data Analytics / AI Fullstack)
├── Launch_App.bat          # One-click launcher for Windows
├── static/
│   ├── index.html          # Frontend UI
│   ├── style.css           # Dark-mode CSS
│   └── script.js           # Frontend logic (upload, chat, inspector)
├── data/                   # Uploaded raw files (gitignored)
└── db/                     # Vector DB JSON store (gitignored)
```

---

## Supported File Types

| Type | Extension |
|------|-----------|
| Plain Text | `.txt` |
| Markdown | `.md` |
| CSV | `.csv` |
| JSON | `.json` |
| PDF | `.pdf` |

---

## Tech Stack

- **Backend:** Python 3.10+, Flask, Werkzeug
- **AI:** Google Gemini API (`gemini-embedding-001`, `gemini-3.5-flash`)
- **Search:** Pure Python TF-IDF + Cosine Similarity vector search
- **Frontend:** Vanilla HTML/CSS/JS (no framework)
- **Storage:** Local JSON flat-file vector database

---

## License

MIT — free to use and modify.
