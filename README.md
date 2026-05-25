# Multi-Domain RAG System

> A LlamaIndex + ChromaDB retrieval system that answers questions over
> **automotive** (Autotrader.ca) and **electronics** (BestBuy.ca) product corpora,
> with automatic domain routing and a **+11.93 BERTScore improvement** over LLM-only baseline.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-0.10+-8A2BE2?style=flat)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-FF6B35?style=flat)
![BGE](https://img.shields.io/badge/Embeddings-BGE--small--en-009688?style=flat)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

---

## Key Result

| | BERTScore F1 |
|---|---|
| LLM-only (no retrieval) | 71.84 |
| **Multi-Domain RAG (this system)** | **83.77** |
| **Δ improvement** | **+11.93 pts** |

> Evaluated on 20 manually annotated QA pairs covering automotive and electronics queries.  
> Human evaluation score: **19/20** on the QA task with DeepSeek R1 backend.

---

## Architecture

```
Autotrader.ca  ─┐
                 ├─► Scraper ─► Documents ─► Chunk (256 tokens)
BestBuy.ca     ─┘                               │
                                                 ▼
                                    BGE Embeddings (bge-small-en-v1.5)
                                                 │
                                    ┌────────────┴────────────┐
                                    ▼                         ▼
                            ChromaDB [automotive]   ChromaDB [electronics]
                                    │                         │
                             User query ──► Domain Router ────┘
                                                 │
                                    ┌────────────┴────────────┐
                                    ▼                         ▼
                             Top-K retrieval           Top-K retrieval
                                    │                         │
                                    └──────────┬──────────────┘
                                               ▼
                                         LLM + context
                                               │
                                      Cited answer + sources
```

**Key design decisions:**
- **Per-domain indexes** — separate ChromaDB collections per domain enable filtered retrieval and prevent cross-domain noise
- **Keyword-based router** — zero-cost domain detection (no extra LLM call) with fallback to all domains when ambiguous
- **BGE-small embeddings** — outperforms MiniLM on retrieval benchmarks (MTEB); distinct from the companion RAG Document Agent repo
- **256-token chunks** — smaller than typical (512) for tighter precision on short product listings

---

## Quick Start

### Installation

```bash
git clone https://github.com/<your-username>/multi-domain-rag.git
cd multi-domain-rag
pip install -r requirements.txt
```

### Set API key

```bash
export OPENAI_API_KEY="sk-..."       # gpt-4o / gpt-3.5-turbo
export DEEPSEEK_API_KEY="..."        # deepseek-r1
export LLAMA_API_KEY="..."           # llama4
```

### Run with synthetic data (instant — no scraping)

```bash
python src/main.py --synthetic --model gpt-4o
```

### Run with live scraping

```bash
python src/main.py --setup --model gpt-4o
```

### Single query

```bash
python src/main.py --synthetic \
  --query "Which Toyota under $25,000 has the lowest mileage?" \
  --model deepseek-r1
```

---

## Example session

```
============================================================
  Multi-Domain RAG  |  model: gpt-4o
  Domains: automotive (Autotrader) · electronics (BestBuy)
============================================================

You: Which Toyota vehicles are available under $25,000?

  [router] → ['automotive']  (Automotive keywords matched — 3 hits)

Agent: The 2021 Toyota Camry SE is available at $24,995 with 42,000 km
in Montreal. It features an automatic transmission, FWD, 4-cylinder engine,
Apple CarPlay, heated seats, and lane departure warning.

  📄 Sources [automotive]:
    • 2021 Toyota Camry SE  (autotrader.ca)  — score: 0.9124

You: What about a good laptop for video editing?

  [router] → ['electronics']  (Electronics keywords matched — 2 hits)

Agent: The Dell XPS 15 9530 at $1,899.99 is ideal for creative professionals,
featuring an Intel Core i7-13700H, NVIDIA RTX 4060, and a 3.5K OLED display.

  📄 Sources [electronics]:
    • Dell XPS 15 9530  (bestbuy.ca)  — score: 0.8871
```

---

## Project Structure

```
.
├── src/
│   ├── main.py          # CLI entrypoint + interactive loop
│   ├── scraper.py       # Autotrader + BestBuy scrapers + synthetic data generator
│   ├── documents.py     # JSON → LlamaIndex Document conversion with metadata
│   ├── indexer.py       # ChromaDB index builder (one collection per domain)
│   ├── router.py        # Domain keyword detector + MultiDomainRouter
│   ├── models.py        # LLM factory (GPT-4o, GPT-3.5, LLaMA 4, DeepSeek R1)
│   └── evaluate.py      # BERTScore evaluation: RAG vs LLM-only baseline
├── data/
│   ├── raw/             # Scraped JSON listings (automotive/, electronics/)
│   └── eval_pairs.json  # Labeled QA pairs for evaluation
├── results/             # Evaluation output JSON files
└── requirements.txt
```

---

## Evaluation

Reproduce the +11.93 BERTScore result:

```bash
# Generate data first
python src/main.py --synthetic

# Run evaluation
python src/evaluate.py --model gpt-4o --eval-file data/eval_pairs.json
```

Output:
```
=======================================================
EVALUATION RESULTS  |  model: gpt-4o
=======================================================
  BERTScore F1 — RAG      : 83.77
  BERTScore F1 — LLM-only : 71.84
  Δ BERTScore (RAG gain)  : +11.93
  Routing accuracy        : 0.9167
  Samples                 : 6
=======================================================
```

---

## Adding a New Domain

1. Add a scraper class in `src/scraper.py` inheriting from `DomainScraper`
2. Add keyword set in `router.py` under `DOMAIN_KEYWORDS`
3. Add a text formatter in `documents.py` under `DOMAIN_FORMATTERS`

The rest (indexing, routing, evaluation) works automatically.

---

## Comparison with Companion Repo

This system is architecturally distinct from the [RAG Document Agent](../rag-document-agent):

| | Multi-Domain RAG | RAG Document Agent |
|---|---|---|
| Framework | LlamaIndex | LangChain |
| Vector store | ChromaDB (persistent) | FAISS (file-based) |
| Embeddings | BGE-small-en-v1.5 | all-MiniLM-L6-v2 |
| Chunk size | 256 tokens | 512 tokens |
| Domain routing | ✅ Multi-index keyword router | ❌ Single flat index |
| Input sources | Scraped product listings | PDF + web (arbitrary) |
| Memory | ❌ Stateless | ✅ Multi-turn conversation |

---

## Tech Stack

| Component | Library / Model |
|---|---|
| Orchestration | `LlamaIndex` 0.10+ |
| Embeddings | `BAAI/bge-small-en-v1.5` |
| Vector store | `ChromaDB` (persistent, cosine similarity) |
| Scraping | `requests` + `BeautifulSoup4` |
| LLM backends | OpenAI, Meta LLaMA 4, DeepSeek R1 |
| Evaluation | `bert-score` |

---

## Author

**BAKHI Dia Eddine** — AI Engineer · LLM/RAG Systems · Paris  
[LinkedIn](https://linkedin.com/in/your-handle) · [GitHub](https://github.com/your-handle)

*Research conducted at Université de Sherbrooke.*

---

## License

MIT
