# Smart Librarian

Smart Librarian is an AI-powered chatbot that recommends books based on user preferences, using RAG (Retrieval-Augmented Generation), tool calling, and conversational memory.

The system combines:
- OpenAI GPT for reasoning
- ChromaDB for semantic search (RAG)
- A local book database
- A personalized recommendation engine
- Speech-to-text interaction
- Web fallback for unknown books (Open Library)

---

## Features

-  Book recommendations based on genre, theme, or context
-  Personalized suggestions using user's reading history
-  Semantic search with ChromaDB (RAG)
-  Tool calling (`get_summary_by_title`)
-  Web fallback (Open Library API)
-  Conversational memory (follow-up questions)
-  Speech-to-text input
-  Basic content moderation
-  Interactive UI built with Streamlit

---

##  Project Structure

smart-librarian/
│
├── data/
│ ├── book_summaries.json
│ ├── read_books.json
│ └── inappropriate_words.txt
│
├── src/
│ ├── recommender.py
│ ├── vector_store.py
│ ├── tools.py
│ ├── repository.py
│ ├── preference_engine.py
│ ├── audio_service.py
│ ├── moderation.py
│ ├── web_fallback.py
│ └── ui_helpers.py
│
├── app.py
├── ingest_books.py
├── requirements.txt
└── README.md

---

## Installation

### 1. Create virtual environment (optional)

    python -m venv .venv
    .venv\Scripts\activate

### 2. Install dependencies

    pip install -r requirements.txt

### 3. Configure API key

    Create a .env file:

    OPENAI_API_KEY=your_api_key_here
    CHAT_MODEL=gpt-4o-mini
    EMBEDDING_MODEL=text-embedding-3-small

---

##  Initialize Vector Store

    Before running the app, generate embeddings:

    python ingest_books.py

    This will:
   - load book summaries
   - create embeddings using OpenAI
   - store them in ChromaDB

---

## Run the Application:
    
    streamlit run app.py

---

## Open in browser:

http://localhost:8501

---

