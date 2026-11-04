# AI Processing Source

This folder holds the Python tooling used to process books, build local RAG indexes, run a browser UI, and extract structured campaign data.

## Code Layout

- `source/merge_site_pdfs.py`
  Downloads PDF links from a web page and merges them into one bookmarked PDF.
- `source/run_rag_pipeline.py`
  Runs PDF processing, local and shared indexing, and campaign JSON extraction; can resume from existing chunks.
- `source/rag/`
  Retrieval engine, provider wrappers, Chroma indexing, interactive querying, and the browser app.
- `source/text_processing/`
  PDF extraction, page cleanup, chunking, and chunk validation.
- `source/campaigns/`
  Brigade campaign extraction, verification, polishing, and the shared JSON template.

## Main Components

### Text processing and indexing

`text_processing/extract_pdf_to_jsonl.py`

Extracts embedded PDF text with `pdfplumber` one page at a time and writes `pages.jsonl` plus source information in `metadata.json`. Scanned pages are not OCR-processed.

`text_processing/clean_pages_jsonl.py`

Cleans `pages.jsonl` before chunking by fixing print-layout artifacts and footnote noise, which can improve retrieval quality.

`text_processing/chunk_pages_jsonl.py`

Combines cleaned page text into overlapping retrieval chunks and writes `chunks.jsonl`. The defaults are 800 words per chunk and 120 words of overlap; each chunk keeps its ID and source page numbers.

`text_processing/validate_chunks_jsonl.py`

Checks chunk sizes, continuity, and basic JSONL consistency before indexing.

`rag/build_chroma_index.py`

Embeds chunks in batches with `BAAI/bge-m3` and stores their text, vectors, and book/page metadata in a persistent ChromaDB collection under the book's `chroma_db/` directory. Uses cosine similarity. By default, chunks with IDs already in the collection are skipped; use `--reset` to rebuild the collection, including after changing chunk text while retaining existing IDs.

`rag/build_shared_chroma_index.py`

Discovers book folders containing `chunks.jsonl` and embeds their chunks into one persistent collection under `shared_chroma_db/`. IDs include each book's slug to stay unique across books, and metadata supports filtering by book or querying the whole library. Like the per-book index, it skips existing IDs by default; use `--reset` to rebuild. The first run may download the embedding model.

### RAG execution in CLI and in browser

`rag/ask_book_rag.py`

One-shot CLI querying for a single indexed book.

`rag/ask_book_rag_live.py`

Long-lived interactive CLI that keeps retrieval models loaded between questions.

`rag/rag_webapp.py`

FastAPI app that serves the browser UI and API endpoints for book selection and chat. When a shared index exists, the browser can query either one selected book or all indexed books at once.

`rag/run_rag_webapp.py`

Launcher for the browser UI with `RAG_WEBAPP_HOST` and `RAG_WEBAPP_PORT` support.

### Campaign JSON builder for NOB.hr project

`campaigns/build_brigade_campaign_json.py`

Extracts brigade campaign events from chunked book text in resumable LLM-sized batches.

`campaigns/verify_brigade_campaign_json.py`

Runs a second verification pass that merges duplicates, tightens dates, and improves coordinates.

`campaigns/polish_verified_campaign_json.py`

Polishes already-verified events by shortening operation titles and tightening notes.

`campaigns/group_verified_campaign_json.py`

Groups verified events into broader multi-event operations for clearer map display.

`requirements-rag.txt`

Package list for the local RAG workflow and browser UI.

## Book Output Folders

`<project root>/<book title>/`

Stores the output for one book. Right now that includes:

- `pages.jsonl`: one JSON object per page
- `chunks.jsonl`: one JSON object per chunk
- `metadata.json`: basic information about the source PDF and output location
- `chroma_db/`: local persistent vector store for retrieval

## Usage

All commands below assume you first switch into the source root:

```powershell
cd ".\source"
```

Merge linked PDFs from a web page into one PDF:

```powershell
python merge_site_pdfs.py "https://example.com/book-page.html" --output "..\Book.pdf"
```

Run the end-to-end pipeline for a PDF (including campaign extraction and verification):

```powershell
python run_rag_pipeline.py "..\Book.pdf" --output-root .. --max-pages 20
```

To resume the pipeline from an existing book output folder, pass its path instead:

```powershell
python run_rag_pipeline.py --chunk-dir "..\Book"
```

Run the extractor from the project root:

```powershell
python -m text_processing.extract_pdf_to_jsonl "..\..\SFRJ literatura\Milarn Rako_DruÅ¾janiÄ -11. dalmatinska brigada.pdf"
```

Then build overlapping chunks:

```powershell
python -m text_processing.clean_pages_jsonl "..\Rako Druzjanic -11. dalmatinska brigada\pages.jsonl"
python -m text_processing.chunk_pages_jsonl "..\Rako Druzjanic -11. dalmatinska brigada\cleaned_pages.jsonl"
```

Validate the chunk output:

```powershell
python -m text_processing.validate_chunks_jsonl "..\Rako Druzjanic -11. dalmatinska brigada\chunks.jsonl"
```

Build the local Chroma index:

```powershell
python -m rag.build_chroma_index "..\Rako Druzjanic -11. dalmatinska brigada" --reset
```

Ask a question against the indexed book:

```powershell
python -m rag.ask_book_rag "..\Rako Druzjanic -11. dalmatinska brigada" "Kada i gdje je osnovana 11. dalmatinska brigada?" --show-sources
```

Use OpenAI instead:

```powershell
python -m rag.ask_book_rag "..\Rako Druzjanic -11. dalmatinska brigada" "Kada i gdje je osnovana 11. dalmatinska brigada?" --provider openai --show-sources
```

Preview retrieval without calling OpenAI:

```powershell
python -m rag.ask_book_rag "..\Rako Druzjanic -11. dalmatinska brigada" "Kada i gdje je osnovana 11. dalmatinska brigada?" --retrieve-only
```

Run the long-lived interactive CLI:

```powershell
python -m rag.ask_book_rag_live "..\Rako Druzjanic -11. dalmatinska brigada" --show-sources
```

Use the faster preset for everyday interactive querying:

```powershell
python -m rag.ask_book_rag_live "..\Rako Druzjanic -11. dalmatinska brigada" --fast
```

Use the deeper preset when you want broader retrieval and reranking:

```powershell
python -m rag.ask_book_rag_live "..\Rako Druzjanic -11. dalmatinska brigada" --deep --show-sources
```

Run the interactive CLI in retrieval-only mode:

```powershell
python -m rag.ask_book_rag_live "..\Rako Druzjanic -11. dalmatinska brigada" --retrieve-only
```

Extract campaign data in resumable batches:

```powershell
python -m campaigns.build_brigade_campaign_json extract "..\Rako Druzjanic -11. dalmatinska brigada" --batch-size 8
```

Continue only a slice of batches:

```powershell
python -m campaigns.build_brigade_campaign_json extract "..\Rako Druzjanic -11. dalmatinska brigada" --batch-size 8 --start-batch 6 --end-batch 10
```

Consolidate finished batch files into the final JSON:

```powershell
python -m campaigns.build_brigade_campaign_json consolidate "..\Rako Druzjanic -11. dalmatinska brigada"
```

Run the second-stage verifier on extracted events:

```powershell
python -m campaigns.verify_brigade_campaign_json verify "..\Rako Druzjanic -11. dalmatinska brigada"
```

Then consolidate the verified groups:

```powershell
python -m campaigns.verify_brigade_campaign_json consolidate "..\Rako Druzjanic -11. dalmatinska brigada"
```

Group verified events into broader map-display operations:

```powershell
python -m campaigns.group_verified_campaign_json "..\Rako Druzjanic -11. dalmatinska brigada"
```

Launch the browser-based interface:

```powershell
python -m rag.run_rag_webapp
```

Then open:

```text
http://127.0.0.1:8000
```

The web app will list every book folder next to `source/` that contains `chunks.jsonl`.
If the shared index exists, the browser also enables an `All books` mode backed by the shared collection.
If you want the browser app to scan a different location, set `RAG_BOOKS_ROOT` to that directory before starting it.

Build or rebuild the shared library index across all books:

```powershell
python -m rag.build_shared_chroma_index --reset
```

Append only newly added books to the shared library:

```powershell
python -m rag.build_shared_chroma_index
```

Recommended workflow for a new book:

```powershell
python -m text_processing.extract_pdf_to_jsonl "..\..\SFRJ literatura\New Book.pdf" --output-root ..
python -m text_processing.clean_pages_jsonl "..\New Book\pages.jsonl"
python -m text_processing.chunk_pages_jsonl "..\New Book\cleaned_pages.jsonl"
python -m text_processing.validate_chunks_jsonl "..\New Book\chunks.jsonl"
python -m rag.build_chroma_index "..\New Book" --reset
python -m rag.build_shared_chroma_index
```

## RAG Notes

- Retrieval happens locally with ChromaDB and `BAAI/bge-m3`.
- The query script merges semantic retrieval with a lightweight lexical pass, then reranks the merged candidates with `BAAI/bge-reranker-v2-m3`.
- The retriever also applies metadata-aware boosts for chapter-heading chunks, contents-like chunks, and early historical sections when the question is about formation, chronology, commanders, or unit structure.
- Campaign-style questions about movements, locations, assaults, battles, and operations now boost operational narrative chunks and down-rank appendix-like personnel sections.
- The current query defaults use `800`-word chunks, `120`-word overlap, `40` retrieval candidates, and `8` final chunks sent to the model.
- `--fast` uses `top_k=4`, `candidate_k=12`, and skips reranking for quicker interactive use.
- `--deep` uses `top_k=10`, `candidate_k=60`, and keeps reranking on for more exhaustive retrieval.
- Cleaned pages generally work better for retrieval than raw `pdfplumber` page text because print-layout hyphenation and footnote noise are reduced before chunking.
- Generation happens through the selected provider SDK.
- Answer generation can use either OpenAI or Anthropic, selected with `--provider`. Anthropic is the default unless `RAG_PROVIDER` says otherwise.
- `ask_book_rag_live.py` is the faster choice for repeated questions because it keeps the models and Chroma client alive instead of reloading them for every query.
- `rag_webapp.py` also reuses cached engines inside the server process, so repeated questions against the same book avoid repeated startup costs.
- The Anthropic fallback default is `claude-sonnet-4-6` unless `ANTHROPIC_MODEL` is set in `.env`.
- The query script sends only the top reranked chunks to the model, not the whole book.
- `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` must be set in the environment for answer generation. The query script also auto-loads `.env` from the current working directory, `AI Processing/source/`, or the book directory.
- The first run of the embedding and reranker models may download model files from Hugging Face.
