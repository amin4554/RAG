# applied-computer-science-lab

A **multimodal Retrieval-Augmented Generation (RAG)** demo built with **LangChain**, **Chroma**, **OpenAI**, and **Streamlit**.

It ingests local **PDFs, text files, images, and videos** (plus optional web URLs), embeds them into a vector database, and answers questions by retrieving the most relevant chunks and grounding an LLM response in them. For comparison, the same question is also answered by the LLM **without** retrieval.

---

## Getting Started

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Install `ffmpeg` (required for video audio transcription)
- **Windows**: `winget install Gyan.FFmpeg` (or download from https://ffmpeg.org/)
- **macOS**: `brew install ffmpeg`
- **Linux**: `sudo apt install ffmpeg`

If `ffmpeg` is missing, video audio transcription is skipped automatically — visual frame description still works.

### 3. Configure your OpenAI API key
Copy `.envTemplate` to `.env` and fill in your key:
```
OPENAI_API_KEY="sk-..."
```

### 4. Add documents
Drop files into `local_docs/` (folders are auto-created if missing):
- `local_docs/pdfs/` — `.pdf` files
- `local_docs/texts/` — `.txt` files
- `local_docs/images/` — `.jpg`, `.jpeg`, `.png`, `.webp`
- `local_docs/videos/` — `.mp4`

### 5. Run the app
```bash
streamlit run app.py
```

In the sidebar you can optionally **add web URLs** at runtime and tweak the **Top-K** number of retrieved chunks.

---

## Project Structure

```
applied-computer-science-lab/
├── app.py                  # Streamlit UI
├── rag_core.py             # Backward-compat wrapper that re-exports everything
├── rag_engine.py           # RAG vs baseline answer generation
├── vectorstore.py          # Chroma build/load + similarity search
├── document_loaders.py     # PDF, text, video, image, web loaders
├── config.py               # Paths, env loading, embedding model
├── utils.py                # Text cleaning + Chroma metadata sanitization
├── requirements.txt
├── .envTemplate            # Copy to .env and fill in your key
├── local_docs/             # Your source documents (PDFs/texts/videos/images)
└── chroma_db/              # Auto-generated vector DBs (gitignored)
```

---

## Tech Stack

| Layer            | Choice                                                          |
| ---------------- | --------------------------------------------------------------- |
| UI               | Streamlit                                                       |
| Orchestration    | LangChain (`langchain`, `langchain-community`, `langchain-huggingface`) |
| Vector DB        | Chroma (persistent, one folder per URL-set)                     |
| Embeddings       | HuggingFace `all-MiniLM-L6-v2` (384-dim)                        |
| LLM / Vision     | OpenAI `gpt-4o-mini` (chat + vision)                            |
| Audio transcript | OpenAI `whisper` (local `base` model) + `ffmpeg`                |
| PDF parsing      | `pypdf` via `PyPDFLoader`                                       |
| Image frames     | `Pillow`, `opencv-python`                                       |
| Web scraping     | `UnstructuredURLLoader` with `requests` + `BeautifulSoup` fallback |

---

## Core Theories

### 1. Retrieval-Augmented Generation (RAG)
RAG combines two powerful concepts:
- **Retrieval**: Finding relevant information from a knowledge base
- **Generation**: Using an LLM to create coherent answers

**Why RAG?** LLMs alone can hallucinate or lack specific domain knowledge. RAG grounds the LLM's responses in actual documents, making answers more accurate and verifiable.

### 2. Vector Embeddings
The system converts text into high-dimensional vectors using **all-MiniLM-L6-v2** (a HuggingFace model):
- Each chunk of text → 384-dimensional vector
- Similar meanings → similar vectors (close in vector space)
- Enables semantic search rather than just keyword matching

**Example**: "dog" and "canine" have similar vectors even though they're different words.

### 3. Semantic Search
Instead of exact keyword matching, the system finds documents by **meaning**:
- Question "What did they eat?" → embedding vector
- Compare with all document chunk vectors
- Return top-k most similar chunks (default: top 3, configurable in the sidebar)
- Uses **cosine similarity** (or L2 distance) to measure relevance

### 4. Document Chunking
Large documents are split into smaller pieces:
- **Chunk size**: 1000 characters (~200–300 words)
- **Chunk overlap**: 200 characters (preserves context across boundaries)
- **Separators (recursive)**: `"\n\n"` → `"\n"` → `"."` → `" "` → `""`
- Chunks shorter than 20 characters are dropped as junk
- **Why?** Smaller chunks = more precise retrieval; overlap prevents losing context at boundaries

### 5. Multimodal Processing
The system handles multiple data types:
- **PDFs**: Extracted text per page (`PyPDFLoader`)
- **Text files**: Direct UTF-8 loading
- **Images**: OpenAI Vision (`gpt-4o-mini`) describes visual content → searchable text
- **Videos**: 3 key frames described by Vision + Whisper transcribes audio → combined into one document
- **Web pages**: `UnstructuredURLLoader` with a `requests` + `BeautifulSoup` fallback

---

## Complete Workflow

### Phase 1: Document Ingestion & Vectorization

#### Step 1: Document Loading

**PDFs**
```
local_docs/pdfs/*.pdf → PyPDFLoader → Document objects with page metadata
```

**Text files**
```
local_docs/texts/*.txt → TextLoader (utf-8) → Document objects
```

**Videos**
```
local_docs/videos/*.mp4 →
  1. opencv extracts 3 evenly-spaced key frames → OpenAI Vision describes them
  2. Whisper transcribes audio (requires ffmpeg)
     - If a sibling .txt already exists, it is reused (cached)
     - Otherwise the transcript is saved next to the video for next time
  3. Combine: "Visual Description: ... \n\n Audio Transcription: ..."
```

**Images**
```
local_docs/images/*.{jpg,jpeg,png,webp} → OpenAI Vision API → textual description
(13s delay between images to stay under the ~5 req/min free-tier rate limit)
```

**Web URLs** (optional, added live from the Streamlit sidebar)
```
URLs → UnstructuredURLLoader
       fallback → requests + BeautifulSoup (strips <script>/<style>/<noscript>/<iframe>)
```

The Vision helper retries up to 3 times with a 10s back-off on HTTP 429 / rate-limit errors.

#### Step 2: Text Chunking
```
Raw documents → RecursiveCharacterTextSplitter →
  Chunks of ~1000 chars with 200-char overlap
  Separator priority: "\n\n" > "\n" > "." > " " > ""
```

**Why recursive?** Tries to split at natural boundaries (paragraphs, sentences) before falling back to character splits.

#### Step 3: Metadata Sanitization
```
Clean metadata → Chroma-compatible format
  Only str, int, float, bool, None allowed
  Convert complex types (lists, dicts) → string representation
```

#### Step 4: Embedding & Storage
```
Each chunk → all-MiniLM-L6-v2 → 384-dim vector →
  Stored in Chroma at chroma_db/db_<md5(urls)>/
    collection_name = "rag_penguins"

Chroma stores:
  - Original text chunks
  - Vector embeddings
  - Metadata (source, page numbers, type, ...)
```

**Smart caching**: Each unique set of URLs gets its own DB folder, keyed by an MD5 hash of the joined URLs. Streamlit's `@st.cache_resource` reuses the in-memory vectorstore for the same URL-set; a new URL-set triggers a fresh rebuild.

---

### Phase 2: Query Processing & Retrieval

#### Step 5: User question
```
User types: "What is a vector database?"
```

#### Step 6: Question embedding
```
Question text → all-MiniLM-L6-v2 → query vector (384 dims)
```
**Same model** as document embedding ensures compatibility.

#### Step 7: Similarity search
```
Chroma.similarity_search_with_score(query, k=top_k) →
  1. Compare query vector with all stored vectors
  2. Compute distance
  3. Return top-k chunks + scores
  4. similarity = 1.0 - distance (reported in the UI)
```

---

### Phase 3: Answer Generation

#### Step 8: Context assembly
```
Retrieved chunks → Format as context:

"[DOC 1 | source: penguins.pdf, page 5]
Vector databases store embeddings and enable semantic search...

[DOC 2 | source: image:cat_in_bowl.jpg]
A small tabby cat sitting inside a wooden bowl on a kitchen counter...

[DOC 3 | source: bunny_eat.mp4]
Visual Description: a rabbit eating grass ...
Audio Transcription: ..."
```

#### Step 9: RAG prompt
```
System / user prompt:
  "Answer ONLY using the context below.
   If the answer is not in the context, say:
     'I don't know based on the given documents.'
   At the end list the DOC numbers used: [Citations: DOC 1, DOC 3]"

Context: [formatted retrieved chunks]

Question: What is a vector database?
```

#### Step 10: LLM generation
```
gpt-4o-mini (max_tokens=1000) →
  Generates grounded answer with citations
```

#### Step 11: Baseline comparison
For comparison, a second answer is generated **without retrieval** — it relies purely on the LLM's training data. The Streamlit UI shows both side-by-side, plus an expandable list of every retrieved chunk and its similarity score.

---

## Data Flow Summary

```
User Documents (PDFs / texts / images / videos)  +  optional Web URLs
        │
        ▼
[Loaders]  PDF pages · Text · Image→Vision text · Video→(Vision frames + Whisper audio) · Web→clean text
        │
        ▼
[Chunking]  RecursiveCharacterTextSplitter (1000 / 200, recursive separators)
        │
        ▼
[Embedding]  all-MiniLM-L6-v2 → 384-dim vectors
        │
        ▼
[Chroma DB]  chroma_db/db_<hash>/   (one folder per URL-set, cached)


User Question
        │
        ▼
[Embedding]  Same model → query vector
        │
        ▼
[Similarity Search]  top-k chunks (k chosen in sidebar)
        │
        ▼
[Context Assembly]  format chunks with source / page metadata
        │
        ▼
[LLM Prompt]  "Answer using this context only, then cite DOCs..."
        │
        ▼
[gpt-4o-mini]  Grounded answer with citations
        │
        ▼
[Streamlit UI]  RAG answer  ·  Baseline answer  ·  Retrieved chunks (expandable)
```

---

## Notes & Tips

- **First run is slow**: embedding the local sample docs and describing images/videos with Vision can take 20–60 s. Subsequent runs with the same URL-set reuse the cached Chroma DB.
- **Re-indexing**: changing the URL-set in the sidebar builds a brand-new DB folder under `chroma_db/`. To force re-indexing local files too, delete the relevant `chroma_db/db_*` folder.
- **Rate limits**: image loading sleeps ~13 s between calls to stay under the OpenAI free-tier limit (~5 req/min). Reduce the sleep in `document_loaders.py` if you're on a paid tier.
- **Video without ffmpeg**: audio transcription is skipped gracefully; visual frame descriptions still produce searchable text.
- **Secrets**: `.env` is gitignored. Never commit your real API key — use `.envTemplate` as the public placeholder.
