# ✨ SCINTILLA 💫

## Scientific Corpus Intelligence and Navigation Toolkit using Large-Language-model Agents

SCINTILLA is an agentic framework for processing, organizing, and exploring
scientific document corpora. It combines workflows for document
acquisition, multimodal conversion, retrieval-oriented database construction,
and downstream evaluation.

## Package overview

SCINTILLA is organized into a small number of top-level components that reflect
the end-to-end document-processing workflow.

### `conversion/`

The `conversion/` module contains the main PDF-processing and document-conversion
pipeline. It includes:

- `pdf_to_markdown_agentic.py` for multimodal PDF-to-Markdown conversion
- `list_pdf_figures.py` for PDF figure inspection
- `extract_figure.py` for figure cropping
- `markdown_to_book/` for Markdown-to-HTML/EPUB conversion

This layer is responsible for turning scientific PDFs into structured Markdown,
with optional figure extraction and an agentic Markdown repair loop. The
`training/` subdirectory also contains utilities for building figure-detection
datasets and training, evaluating, merging, or quantizing Qwen-based figure
extraction models.

### `download/`

The `download/` module contains corpus-ingestion and batch-operations tools.
It includes:

- `export_cds_pdfs.py` for downloading the latest PDF of every record in a
  CERN Document Server (CDS) collection. It solves CDS's Anubis anti-bot
  proof-of-work automatically and can reach **restricted / ATLAS-internal
  collections** (e.g. `ATLAS Communications Physics`) by replaying a CERN
  SSO session cookie (`--cookie` / `--cookieFile`; see below).
- `export_cds_metadata.py` — companion to `export_cds_pdfs.py`: fetches every
  record's full MARC metadata **plus the Discussion (comments) tab** to JSON
  (JSONL or JSON array), resumable by recid and parallelised with `--workers`.
  `--partitionByYear DIR` mirrors a year-organised PDF layout, writing
  `DIR/<year>/metadata.jsonl` with the year taken from the ATL-COM-PHYS report
  number (the same key the year directories were organised by).
- `cds_login_helper.py` — one-shot Playwright helper that logs in to CDS in a
  browser and saves the `INVENIOSESSION` cookie to a file for
  `export_cds_pdfs.py --cookieFile`.  Also has a `--manual` mode for machines
  without a display: log in in your own browser, paste the cookie value, and
  it is verified against live CDS before saving.
- `export_category_pdfs.py` for retrieving presentation PDFs from Indico
- `download_recent_hepex_arxiv.py` for building arXiv-based corpora
- `batch_pdf_md_convert.py` for batch conversion workflows
- `check_jobs_running.py` for monitoring long-running conversion jobs
- `batch_dl_cds.sh` — batch driver sweeping CDS collections year by year
- `ssh_connect_proxy.py` — stdlib CONNECT proxy for tunneling CDS traffic via
  an ssh hop (off-site use)

This layer supports both continuous ingestion of meeting material and one-off
collection of larger document sets.

**Restricted (ATLAS-internal) CDS collections.** CDS is legacy Invenio gated
by CERN single-sign-on: there is no REST/API-token layer, so the credential is
the `INVENIOSESSION` cookie the SSO login issues. Log in to
`https://cds.cern.ch` (on a machine with a display — CERN SSO enforces 2FA),
capture the cookie with `cds_login_helper.py` (or your browser), then:

```
export_cds_pdfs.py "ATLAS Communications Physics" \
    --outputDir atlas_pdfs --cookieFile cds_cookies.txt
export_cds_pdfs.py --checkAuth --cookieFile cds_cookies.txt   # verify the session
```

The same cookie mechanism drives the metadata exporter, including a
year-partitioned sweep next to the year-organised PDFs:

```
export_cds_metadata.py "ATLAS Communications Physics" \
    --cookieFile cds_cookies.txt --workers 6 \
    --partitionByYear /global/homes/a/asopio/atlas/datasets/cds/acp
```

CERN SSO sessions expire after a few hours, so re-export the cookie when a run
fails with exit code 5. No browser is needed at download time.

On a machine with no display (login node, agent shell), skip the automated
browser entirely with `--manual` mode: log in to `https://cds.cern.ch` in your
own browser, copy the `INVENIOSESSION` value (DevTools → Application → Cookies)
and paste it in — the helper verifies it against live CDS before saving:

```
cds_login_helper.py --manual --out cds_cookies.txt
```

### `database/`

The `database/` module contains the retrieval-storage layer. It includes:

- `build_database.py` for constructing structured slide/document datasets
- `merge_vortex_shards.py` for merging sharded Vortex outputs

This stage converts converted corpora and their metadata into retrieval-ready
Parquet or Vortex datasets with preserved provenance and optional embedded page
assets.

### `evaluation/`

The `evaluation/` module contains scripts for benchmarking and downstream
analysis. It includes:

- `build_vectorstore.py` for constructing persisted Chroma vector stores
- `category_statistics.py` for corpus statistics over Indico categories
- `evaluate_generation.py` for evaluation of downstream generation workflows

This layer is intended to support comparison of retrieval and answer-generation
strategies over the processed corpus.

### `legacy/`

The `legacy/` module contains older or superseded workflows retained for
reference. At present this includes `extract_pdf_markdown_vlm.py`, which is
useful for documenting earlier design iterations but is not intended to be the
primary conversion path.

## Intended use

SCINTILLA is intended to unify four closely related capabilities:

1. acquisition of scientific PDFs from sources such as Indico and arXiv,
2. multimodal conversion of PDFs into structured Markdown,
3. construction of retrieval-oriented databases and vector stores,
4. evaluation of retrieval and generation pipelines driven by LLM agents.

In this sense, SCINTILLA is not just a converter and not just a retrieval tool.
It is a systems repository for building scientific knowledge pipelines from raw
PDF corpora to grounded LLM-assisted exploration.

## Dependencies

Key packages used by SCINTILLA:

- **LangChain DeepAgents** — agent framework used for tool-driven language-model workflows  
  https://reference.langchain.com/python/deepagents
- **Vortex** — columnar data format used for retrieval-oriented database storage  
  https://vortex.dev/
- **DuckDB** — analytical SQL database interface relevant for structured querying over stored data  
  https://duckdb.org/
- **DjVu** — document/image format used in the repository for compact page-image storage  
  https://en.wikipedia.org/wiki/DjVu

Additional dependencies:  OpenAI-compatible clients, LangChain components, Chroma, MarkItDown, PDF tooling (Poppler, QPDF), training/evaluation utilities in huggingface transformers for fine-tuning and serving LLMs.

## License 

MIT
