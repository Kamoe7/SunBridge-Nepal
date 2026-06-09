# SunBridge Nepal — Compliance Workflow

Cantordust Analytics AI Engineer Assessment | Task 1
China to Nepal | Grid-Tied Solar Inverter Import Review



## What's this about

SunBridge Trading needs to import solar inverters from China into Nepal. Their manufacturer sent two PDFs. The problem is — the two PDFs don't fully agree with each other, Nepal has its own import requirements that are different from Chinese export docs, and the agent needs something concrete to review before formal submission.

So I built a pipeline that reads both PDFs, figures out what type of documents they actually are, extracts the relevant compliance fields, compares them against each other and against NEPQA 2025, and spits out a draft the agent can actually use.



## How it works

Seven nodes running in sequence via LangGraph:

```
classify_docs
     ↓
extract_pdf1 → extract_pdf2
     ↓
reconcile
     ↓
retrieve_nepqa  (RAG)
     ↓
gap_analysis
     ↓
generate_report
```

The first node — `classify_docs` — was added after I saw the initial output was bad. PDF 1 is a 72-page IEC test report packed with calibration equipment lists. Without knowing that upfront, the LLM was trying to extract product specs from oscilloscope serial numbers and calling them mismatches. Not useful. So now the pipeline reads the first 3000 chars of each PDF, identifies the document type, and every downstream node gets that context before doing anything.

`extract_pdf1` and `extract_pdf2` read the full document text — no chunking here. These are bounded documents and missing even one field could be a real compliance problem, so the LLM reads all of it.

`reconcile` compares the two extractions field by field. It knows the document types, so it won't flag "this field is missing from a test report" as a mismatch — only genuine value conflicts get flagged.

`retrieve_nepqa` is where RAG actually makes sense. NEPQA 2025 is 31 pages of regulatory text. I built a lightweight TF-IDF retriever (pure Python + numpy, no external model downloads needed) that pulls the relevant sections per compliance topic — labeling, altitude, anti-islanding, test cert requirements, etc.

`gap_analysis` takes the reconciled data and the NEPQA sections and maps what's covered, what's partial, and what's missing.

`generate_report` writes the final markdown draft.



## Why TF-IDF and not ChromaDB or hybrid search

Honest answer: the NEPQA document has explicit section headings like "ALTITUDE DERATING REQUIREMENTS" and "TEST CERTIFICATES AND STANDARDS COMPLIANCE". For a document that structured, keyword overlap works reliably. A query for "altitude Nepal" hits the right section every time.

Would hybrid search (BM25 + dense embeddings + reranking) be better? Yes, for a bigger or messier corpus. But it would also need a model download, more RAM, and more complexity. For this scope, TF-IDF is the right call.


## Tech stack

| | |
|---|---|
| Orchestration | LangGraph |
| LLM | Ollama — mistral (local, no API key) |
| RAG | TF-IDF over numpy (no external deps) |
| PDF extraction | pdfplumber |
| Language | Python 3.11+ |

## Running it yourself

You need Ollama installed and mistral pulled:

```bash
ollama pull mistral
```

Then:

```bash
git clone  https://github.com/Kamoe7/SunBridge-Nepal.git
cd sunbridge-nepal
pip install -r requirement.txt
python main.py
```

Make sure `ollama serve` is running in a separate terminal first.

Output lands in `output/draft_report.md`. There's also a `debug_<timestamp>.md` that shows the intermediate output of every node — useful if you want to see what each step actually produced.

## Using the real PDFs

Drop them in `data/pdfs/` with these exact filenames:

```
data/pdfs/
├── DSS_GZES230100125901_combined-1.pdf
├── 188_1115.pdf
└── NEPQA_2025.pdf
```

The loader checks for real files first and falls back to mock data if they're not there. No code change needed either way.


## Project structure

```
sunbridge-nepal/
├── data/    
│   └── pdfs/                  # real PDFs go here (git-ignored)
├── graph/
│   ├── state.py               # shared state schema (TypedDict)
│   ├── nodes.py               # all 7 pipeline nodes
│   └── workflow.py            # graph wiring
├── utils/
│   ├── pdf_loader.py          # handles real PDFs + mock fallback
│   └── rag_engine.py          # TF-IDF retriever for NEPQA
├── output/                    # generated reports (git-ignored)
├── main.py
├── requirements.txt
└── README.md
```


## A few decisions worth explaining

**temperature=0 on all LLM calls** — compliance work needs to be consistent. Same input, same output every time.

**mock data has real mismatches baked in** — power rating difference, altitude limit difference, max DC voltage, manufacturer legal name. These are the same kinds of inconsistencies that actually show up in Chinese export documents, so the pipeline could be tested properly without waiting for real PDFs.

**the classify node came from a real failure** — the first version of the pipeline went straight to extraction and the reconciliation output was garbage because PDF 1 is a test report, not a datasheet. Adding classification first fixed it. I kept that node in rather than hardcoding assumptions about doc types because the pipeline should work even if someone swaps in different documents.

**model quality matters** — running locally on mistral/llama means some field extractions will be off. The altitude field in the spec table sometimes gets confused with the temperature range. A production version of this would use a larger model. The pipeline itself is model-agnostic, one line to change.


## Sample output

The pipeline correctly identified:
- Manufacturer: NingBo Deye Inverter Technology Co., Ltd.
- Models: SUN-3K-G06P3-EU-AM2 through SUN-15K-G06P3-EU-AM2
- Test lab: SGS-CSTC Standards Technical Services Co., Ltd. Guangzhou Branch
- Standards covered: IEC 62116:2014, IEC 61727:2004, IEC/EN 62109-1:2010
- Real mismatches: IP rating (IP67 vs IP65), operating temperature range, model number suffix inconsistency

Key gaps flagged for SunBridge before Nepal agent submission:
1. Consistent model number across both documents
2. IEC 62109-2 test certificate not found in either source
3. Manufacturer authorization letter missing
4. Labeling — neither document mentions Nepali language requirement
5. Altitude operating range not explicitly stated (critical for Nepal highland installs)


## Video demo
https://drive.google.com/file/d/1pyPvVtI_QfQVviOLgd-nCTvPozpWxo_H/view?usp=sharing

