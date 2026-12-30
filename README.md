# TravelJoy AI

AI-powered travel assistant that answers travel questions from real trip data. Built in layers: data analysis → RAG → agents → deployment.

![TravelJoy AI system design: trip documents are embedded once with Gemini and stored in a Chroma index on disk. Each CLI question is embedded, matched to trips by meaning with an optional month filter, and trips that are too far away are dropped. The remaining trips go to a primary Gemini model with a fallback, and the grounded answer is printed. Separate exits cover an empty index, no matching trips, and Gemini being unavailable.](docs/architecture-live.svg)

- **Index:** built once from `data/trips_clean.csv` and stored on disk in `.chroma/`, so each question only needs its own embedding.
- **Fallback:** for answers, timeouts, lost connections, and error codes 429, 500, 503, and 504 move on to the fallback model. Embeddings have no fallback, because vectors from different models can't be compared.
- **No match:** the CLI prints a hint and no answer is generated.

`src/structured_demo.py` is a separate entry point that uses the same Gemini client without retrieval.


## Features

### ✅ Data analysis
- Cleaned and standardized a raw dataset of 139 records into 137 trips (costs, dates, destinations, transport, nationalities)
- Derived `City`, `Country`, and `Total cost` columns
- Exploratory analysis in `notebooks/01_explore_trips.ipynb`

### ✅ Structured outputs (Gemini)
- Structured outputs (Gemini) using Pydantic: the LLM returns a validated `TripRecommendation` object (city, country, best month, budget, travel style, reasons) instead of free text

### ✅ Gemini client
- Shared client (`src/llm.py`) used by every feature: `generate_text()`, `generate_structured()`, and `embed_texts()`
- Automatic model fallback for text and structured generation on transient errors (429, 500, 503, 504)
- 30-second request timeout, so a slow or unresponsive model cannot block the program indefinitely
- Model names configured in `.env`, never hardcoded; the API key is loaded from `.env` and never included in prompts or in the project's log messages

### ✅ RAG pipeline
- **Document ingestion:** converts each trip into a document with natural-language text for retrieval and structured metadata for filtering
- **Privacy by design:** traveler names, gender, and nationality are excluded and age is generalized to an age group (e.g. "30s") before any text reaches an LLM; names and nationalities verified absent from all 137 documents
- **Vector index:** embeds every trip with Gemini and stores the vectors in a Chroma database on disk; re-running updates trips instead of duplicating them
- **Semantic retrieval:** finds trips by meaning, so "cheap beach holiday" returns trips to Bali and Phuket although no document contains the word "beach"
- **Month filter:** when a question names a month (e.g. "in May"), only trips starting in that month are searched
- **Distance cutoff:** trips too far in meaning from the question are dropped, so unrelated questions return no match
- **Keyword retrieval (baseline):** ranks trips by shared terms weighted by inverse document frequency (IDF), so rare terms like a city name outweigh common ones
- **Grounded answers:** retrieved trips are sent to Gemini as context; the model is instructed to cite trip IDs (e.g. `[trip-89]`) and to say so when the data can't answer; no answer is generated when no trips match
- Missing source fields handled explicitly and never guessed
- Dataset path resolved from the module's location, so ingestion works from any working directory
- Document shape mirrors LangChain and Chroma (`id`, `text`, `metadata`)

**Known limitations**
- Answers use only the closest trips (5 by default), so questions about the whole dataset, such as "list every trip to Japan", get a partial answer
- Exact conditions other than a single month, such as a price limit or a range of months, are matched by meaning and can be missed
- The distance cutoff was chosen from eight sample questions and is specific to `gemini-embedding-001`

### ✅ Command-line interface
- Interactive question loop (`main.py`): prints each grounded answer followed by the IDs of the trips retrieved for it
- Shows example questions on startup
- `--top-k` option sets how many trips are retrieved per question (default: 5)
- Exits cleanly on `quit`, `exit`, an empty line, or Ctrl+C
- Shows a friendly message instead of a traceback when Gemini is unavailable, and keeps the session running
- Explains how to build the index if it's missing
- Logs model fallback events from the project's Gemini client while keeping third-party libraries at warning level

### ✅ Automated tests
- 48 pytest tests covering document ingestion, embeddings, the vector index, retrieval, and grounded answers
- **Privacy checks:** identity columns are dropped, and no traveler name or nationality appears in any document's text
- **Data handling:** no missing values in document text or metadata; trips with missing transport or no city are described without guessed values
- **Embeddings:** vectors keep the order of the texts, incomplete responses are rejected, and only transient errors are reported as "unavailable"
- **Semantic search:** no duplicates after indexing twice, closest trips first, distant trips dropped, and the month filter
- **Keyword retrieval:** IDF ranking order, case-insensitive matching, the top-k limit, and empty results when no trip matches
- **Grounded answers:** prompt format, no text generation when no trips match, the system instruction is sent with every model call, and model errors are passed to the caller
- Gemini calls are replaced with fakes and the vector index uses a temporary database, so the suite runs offline, costs nothing, and never calls the real API



## Tech Stack
- **Language:** Python
- **Data:** Pandas, NumPy, Jupyter
- **LLM and embeddings:** Google Gemini via `google-genai`
- **Vector database:** Chroma
- **Retrieval:** semantic search with a month filter; keyword search with IDF weighting (pure Python) as a baseline
- **Validation:** Pydantic
- **Config:** python-dotenv
- **Testing:** pytest
- **Code quality:** Ruff (linting and formatting)

## Project Structure
```
traveljoy-ai/
├── data/                  # raw and cleaned datasets
├── docs/                  # architecture diagram
├── notebooks/             # exploratory analysis
├── src/
│   ├── llm.py             # Gemini client: text, structured output, embeddings
│   ├── structured_demo.py # structured trip recommendation
│   └── rag/
│       ├── ingest.py      # trips → documents
│       ├── index.py       # documents → embeddings → Chroma
│       ├── retrieve.py    # semantic retrieval + keyword baseline
│       └── answer.py      # retrieved trips + question → grounded answer
├── tests/
│   ├── test_ingest.py     # privacy filtering, missing data, age groups
│   ├── test_llm.py        # embeddings (fake Gemini client)
│   ├── test_retrieve.py   # keyword baseline: IDF ranking, empty results, top-k
│   ├── test_semantic_search.py  # Chroma index, distance cutoff, month filter
│   └── test_answer.py     # prompt building, no-match guard (fake Gemini)
├── main.py                # CLI: ask travel questions in a loop
├── requirements.txt
└── README.md
```

## Setup
Tested with Python 3.13. On Intel Macs, Python 3.14 doesn't work because a Chroma dependency (`onnxruntime`) has no build for it.

```bash
git clone https://github.com/joystephan/traveljoy-ai.git
cd traveljoy-ai
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, use `py -3.13 -m venv .venv` and `.venv\Scripts\activate` instead.

All direct dependency versions are pinned in `requirements.txt`.

Create a `.env` file in the project root (never committed):
```
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=your_main_model
GEMINI_FALLBACK_MODEL=your_fallback_model
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

Get a free API key at [Google AI Studio](https://aistudio.google.com/).

Build the vector index once before asking questions. It takes about a minute, because requests are spaced out to stay within the free tier:
```bash
python -m src.rag.index
```

## Usage
```bash
python main.py                                                           # interactive Q&A over the trip dataset
python main.py --top-k 3                                                 # retrieve 3 trips per question instead of 5
python main.py --help                                                    # list CLI options
python -m src.structured_demo                                            # structured trip recommendation from Gemini
python -m src.rag.ingest                                                 # load trips as RAG documents
python -m src.rag.index                                                  # build or update the vector index
python -m src.rag.retrieve "cheap beach holiday"                         # compare keyword and semantic search
python -m src.rag.answer "Which London trip had the lowest total cost?"  # grounded answer from Gemini
```

## Testing
Run from the project root:
```bash
python -m pytest      # run all tests
python -m pytest -v   # list each test by name
```

Tests don't need an API key or network access.

## Code quality
Code is formatted and linted with Ruff:
```bash
ruff check main.py src tests            # lint
ruff format --check main.py src tests   # verify formatting
```

## Roadmap
- [x] Data analysis (Pandas, NumPy)
- [x] Structured outputs with Gemini + Pydantic
- [x] RAG document ingestion
- [x] Keyword retrieval + grounded LLM answers
- [x] CLI query interface
- [x] Automated tests (pytest)
- [x] Embeddings + Chroma vector database
- [ ] LangGraph agent with tools + MCP
- [ ] FastAPI + Docker deployment
- [ ] Fine-tuning / multimodal

## Data & License
- **Traveler Trip Dataset** by Kiattisak Rattanaporn — [Kaggle](https://www.kaggle.com/datasets/rkiattisak/traveler-trip-data)
- Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Changes made:** removed empty rows, standardized costs, dates, destinations, transport and nationality names; added City, Country, Total cost columns. Raw file: `data/trips.csv` (originally `Travel details dataset.csv`), cleaned file: `data/trips_clean.csv`. For the RAG documents, traveler names, gender, and nationality are removed and ages are generalized to age groups.
