# Local Resume RAG Chatbot

A local AI chatbot that answers questions about my resume using 
Retrieval-Augmented Generation (RAG) — running 100% on local 
hardware with zero API costs.

## What it does
- Loads a PDF resume and splits it into searchable chunks
- Converts chunks into vector embeddings using sentence-transformers
- Stores embeddings in ChromaDB for semantic search
- Routes questions intelligently — resume questions go through RAG,
  casual conversation goes directly to the LLM
- Answers questions using GLM-4.7 running locally via Ollama

## Architecture
```
User Question
      ↓
Relevance Scoring (ChromaDB distance)
      ↓
┌─────────────────────────────────┐
│ score > 1.5      │ score < 1.5  │
│ off-topic        │ resume query │
│ → chat directly  │ → RAG chain  │
└─────────────────────────────────┘
      ↓
GLM-4.7 (local, via Ollama)
      ↓
Answer
```

## Tech Stack
- **LLM**: GLM-4.7 Flash (30B MoE) via Ollama — runs locally
- **Orchestration**: LangChain + LCEL pipeline
- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2)
- **Vector Store**: ChromaDB
- **PDF Parsing**: PyPDFLoader

## Setup

### Requirements
- Python 3.10+
- Ollama installed with GLM-4.7 pulled
- 12GB+ VRAM recommended

### Install
```bash
git clone https://github.com/letrunghieu313/resume-rag-chatbot
cd resume-rag-chatbot

python3 -m venv venv
source venv/bin/activate

pip install langchain-ollama langchain-community langchain-core \
            langchain-text-splitters langchain-huggingface \
            chromadb pypdf sentence-transformers
```

### Run
```bash
# Make sure Ollama is running first
ollama serve

# Drop your resume PDF in the project folder
# then run:
python3 rag_resume.py
```

## Example
```
You: Am I a good fit for a software engineer role?
AI:  Yes! Based on your resume, you have a BS in Computer Science 
     from UMN, proficiency in Python/Java/JavaScript, and relevant 
     project experience...

You: hello there
AI:  Hello! How can I assist you today?
     (routes to direct chat — no resume retrieval needed)
```

## What I learned
- How RAG pipelines work end to end
- Vector embeddings and semantic similarity search
- LangChain LCEL pipeline composition with | operator
- ChromaDB distance scoring for query routing
- Running LLMs locally with Ollama on consumer hardware

## Author
Hieu Le — CS Graduate, University of Minnesota
github.com/letrunghieu313
