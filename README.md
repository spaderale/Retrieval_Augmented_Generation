# Retrieval-Augmented Generation (RAG) — From Scratch

A minimal, from-first-principles implementation of a RAG pipeline: text is embedded, stored in a vector database, retrieved by similarity, and injected as context for an LLM to generate grounded answers.

The goal of this project is not to use a framework (LangChain, LlamaIndex, etc.) as a black box, but to understand — and implement — every step of the pipeline manually: embedding, vector storage, similarity search, prompt construction, and inference.

## Architecture

```
Text documents
      ↓
[chroma_test.py]     → Embedding + indexing into ChromaDB
      ↓
Vector Database (in-memory, volatile)
      ↓
User query
      ↓
[rag_completo.py]    → Query embedding → similarity search (Euclidean / L2)
      ↓
Top-N most relevant documents retrieved
      ↓
Prompt Engineering    → Structured context injection (system + user roles)
      ↓
OpenAI API (gpt-4o-mini, temperature=0.2)
      ↓
Grounded, context-aware response
```

## How It Works

**1. Vector Database — ChromaDB**
Documents are converted into embeddings and indexed in an in-memory (volatile) ChromaDB instance. No persistence layer yet — the store lives and dies with the process.

**2. Similarity Search**
Retrieval is based on **Euclidean distance (L²)** between the query embedding and the stored document embeddings. The top-N closest documents (smallest distance) are returned as the most relevant context.

**3. Prompt Engineering / Context Injection**
Retrieved documents are injected into the prompt using structured role-based blocks:
- `system` — defines constraints and behavior (e.g. "only answer using the provided context")
- `user` — carries the actual query and retrieved data

**4. Generation — OpenAI API**
Responses are generated via the `chat.completions` endpoint using `gpt-4o-mini`, with `temperature=0.2` to keep the model tightly grounded in the injected context and minimize hallucination.

## Project Structure

```
Retrieval_augmentedGeneration/
├── .gitignore          # Protects environment variables (.env)
├── chroma_test.py       # First steps: vector DB, embeddings, indexing
├── rag_completo.py       # Full pipeline: retrieval + prompt engineering + generation
├── requirements.txt      # Python dependencies
└── README.md           # This file
```

## Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/Retrieval_augmentedGeneration.git
cd Retrieval_augmentedGeneration

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# Install dependencies
pip install chromadb openai python-dotenv

# Set up your OpenAI API key
echo "OPENAI_API_KEY=your-api-key-here" > .env
```

## Usage

```bash
# Step 1 — index documents into the vector store
python chroma_test.py

# Step 2 — run a query through the full RAG pipeline
python rag_completo.py
```

## Design Notes

- **Why Euclidean distance instead of cosine similarity?** L2 was chosen as a first, more analytically transparent metric to understand how spatial proximity translates into semantic relevance, before experimenting with alternatives.
- **Why in-memory storage?** Simplicity — this version is meant to validate the retrieval + generation logic end-to-end before adding persistence.
- **Why temperature=0.2?** RAG is about grounding, not creativity. A low temperature keeps the model's output close to the retrieved context and reduces improvisation.

## Roadmap

- [ ] Persistent vector storage (ChromaDB on-disk / hosted)
- [ ] Swap Euclidean for cosine similarity and compare retrieval quality
- [ ] Chunking strategy for longer documents
- [ ] Re-ranking of retrieved results before generation
- [ ] Basic evaluation set (query → expected relevant doc) to measure retrieval accuracy
- [ ] Simple CLI or minimal UI for querying

## Notes

- Store your OpenAI API key in a `.env` file — never hardcode it or commit it.
- This is a learning-focused, from-scratch implementation — not intended for production use as-is.
