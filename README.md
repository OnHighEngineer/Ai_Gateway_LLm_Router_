# AI Gateway — Smart LLM Router

A lightweight AI gateway that routes every prompt to the right LLM, balancing cost, speed, and quality.

Instead of sending every query to the most powerful (and expensive) model, the gateway classifies each prompt using a purpose-built ML routing model and directs it to either a **Fast model** (simple tasks) or a **Capable model** (complex tasks). The research question: does smarter routing actually work, and where does it fail?

---

## The Two Models

| Label | Model | Provider | Use Case |
|-------|-------|----------|----------|
| **Fast Model** | Llama 3.1 8B | [Groq](https://console.groq.com/) — free tier | Simple queries, factual Q&A, chit-chat, trivial tasks |
| **Capable Model** | Gemini 1.5 Flash | [Google AI Studio](https://aistudio.google.com/) — free tier | Code generation, reasoning, system design, complex analysis |

Both models are **free tier with no credit card required**.

---

## Quick Start (5 commands)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure API keys
cp .env.example .env        # then edit .env with your Groq and Google API keys

# 3. Run the PoC (no API keys needed)
python poc.py

# 4. Start the gateway server
python gateway_server.py

# 5. Launch the dashboard
streamlit run log_viewer.py
```

Get free API keys:
- **Groq**: https://console.groq.com/
- **Google AI Studio**: https://aistudio.google.com/

---

## Architecture

```
User Prompt
    |
    v
+-------------------+
|   Cache Layer     |  <-- TF-IDF cosine similarity (threshold: 0.92)
+-------------------+
    | cache miss
    v
+-------------------+
|   Routing Model   |  <-- Embedding NN (primary) / TF-IDF + LogReg (fallback)
|   ~12ms / <1ms    |      8-class intent classifier
+-------------------+
    |           |
    v           v
+--------+  +----------+
|  Fast  |  | Capable  |
|  Model |  |  Model   |
| Llama  |  | Gemini   |
| 3.1 8B |  | 1.5 Flash|
+--------+  +----------+
    |           |
    v           v
       Response + metadata
  (model used, intent, confidence,
   latency, cache hit/miss, cost)
```

---

## Components

### 1. Routing Model (`routing_model.py`)

The core research contribution. A dual-backend intent classifier that automatically selects the best available engine:

| Backend | Method | Model Size | Avg Latency | Confidence Range |
|---------|--------|-----------|-------------|-----------------|
| **Embedding + NN** (primary) | Sentence-BERT embeddings → 3-layer neural network | 229 KB + 22 MB MiniLM | ~12 ms | 0.47 – 0.99 |
| **TF-IDF + LogReg** (fallback) | TF-IDF bigrams → Logistic Regression | 75 KB | < 1 ms | 0.18 – 0.52 |

The system auto-selects: if `sentence-transformers` and `torch` are installed, the Embedding+NN backend is used. Otherwise it falls back to TF-IDF.

**8 intent categories:**

| Intent | Route | Typical Patterns |
|--------|-------|-----------------|
| `simple_factual` | Fast | "What is…", "Who invented…", "When did…" |
| `simple_task` | Fast | "List…", "Convert…", "Translate…" |
| `chit_chat` | Fast | "Hello", "Thanks", greetings |
| `code_generation` | Capable | "Write a function…", "Implement…" |
| `code_analysis` | Capable | "Debug this…", "Find the bug…" |
| `complex_reasoning` | Capable | "Compare…", "Trade-offs between…" |
| `system_design` | Capable | "Design a schema…", "Architect…" |
| `explanation_detailed` | Capable | "Explain step by step…", "Walk through…" |

**Training data:** 108 manually labeled examples built into `routing_model.py`, ~12–18 per intent category.

### 2. Gateway Server (`gateway_server.py`)

FastAPI server with a single `POST /chat` endpoint that accepts any prompt, routes it internally, and returns the response with full metadata.

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/chat` | POST | Send prompt → get routed LLM response |
| `/route` | POST | Get routing decision only (no LLM call) |
| `/health` | GET | Gateway health check |
| `/stats` | GET | Statistics, cost analysis, cache metrics |
| `/logs` | GET | Full request log |
| `/cache` | DELETE | Clear response cache |
| `/logs` | DELETE | Clear logs |

**Response includes:**
```json
{
  "response": "The capital of France is Paris.",
  "model_used": "fast",
  "model_label": "Fast Model (Groq Llama 3.1 8B)",
  "routing_reason": "Intent: simple_factual (embedding+NN, conf: 0.98, 11ms)",
  "intent": "simple_factual",
  "confidence": 0.983,
  "latency_ms": 245.3,
  "cache_hit": false,
  "tokens_input": 12,
  "tokens_output": 9,
  "cost_usd": 0.0000013
}
```

### 3. Cache Layer (`cache_layer.py`)

TF-IDF cosine similarity cache. Before routing to any model, checks if a near-identical prompt was already answered.

- **Similarity threshold:** 0.92 (configurable via `CACHE_SIMILARITY_THRESHOLD` in `.env`)
- **Fallback:** Exact hash match for instant lookup
- **Eviction:** LRU (least recently used)
- **Effect:** Higher threshold → fewer hits, more accurate. Lower → more hits, risk of stale answers.

### 4. Dashboard (`log_viewer.py`)

5-tab Streamlit dashboard:

| Tab | Contents |
|-----|----------|
| **Dashboard** | Live metrics, routing split chart, cost comparison |
| **Chat** | Send prompts directly, see routing decision + response |
| **Logs** | Filterable request log table, CSV export |
| **Cache** | Hit/miss breakdown, threshold explainer |
| **PoC Runner** | One-click runs `poc.py`, shows accuracy table |

---

## Proof of Concept (PoC)

The `poc.py` script evaluates the routing model **independently** of the gateway server. No API keys required. Judges can run it directly.

```bash
# Default evaluation (30 prompts: 20 core + 10 edge cases)
python poc.py

# Side-by-side comparison: TF-IDF vs Embedding+NN
python poc.py --compare

# Custom test file
python poc.py --file my_tests.json

# Interactive mode
python poc.py --interactive

# JSON output
python poc.py --json
```

### Evaluation Results

**Core test suite (20 prompts):**

| Metric | TF-IDF + LogReg | Embedding + NN |
|--------|----------------|----------------|
| Accuracy | 100% (20/20) | 100% (20/20) |
| False Positives | 0 | 0 |
| False Negatives | 0 | 0 |
| Avg Latency | < 1 ms | ~12 ms |

**Full test suite (30 prompts — includes 10 edge cases):**

| Metric | TF-IDF + LogReg | Embedding + NN |
|--------|----------------|----------------|
| Overall Accuracy | 80.0% (24/30) | **83.3% (25/30)** |
| Edge-Case Accuracy | 40% (4/10) | **50% (5/10)** |
| False Positive Rate | 10% | 16.7% |
| False Negative Rate | 10% | 0% |
| Avg Latency | **< 1 ms** | 12.5 ms |
| Model Size | **75 KB** | 229 KB + 22 MB |

**Research finding:** The Embedding+NN router is 3.3% more accurate overall and 10% better on edge cases, but adds ~12ms of latency per request. For latency-critical deployments, TF-IDF wins. For accuracy-critical routing, the NN backend is preferred.

### Failure Case Analysis

The following edge-case prompts expose the limits of keyword-based routing:

**Failure 1 — Trivial code over-routed to Capable:**
```
Prompt:   "Write a Python function to print Hello World"
Expected: fast    (trivial, no reasoning required)
Predicted: capable (conf: 0.79)
Root cause: The pattern "write a function" strongly matches code_generation training
            examples, which always route to capable. The router cannot distinguish
            trivial from non-trivial code requests without task-complexity signals.
```

**Failure 2 — Simple explanation over-routed to Capable:**
```
Prompt:   "Explain what a variable is in programming"
Expected: fast    (introductory concept, one-sentence answer)
Predicted: capable (conf: 0.50)
Root cause: "Explain" keyword activates explanation_detailed intent. The router
            has no way to gauge explanation depth from the prompt alone.
```

**Failure 3 — One-liner code question over-routed to Capable:**
```
Prompt:   "How do I reverse a string in Python?"
Expected: fast    (answer: s[::-1] — a single line)
Predicted: capable (conf: 0.32)
Root cause: Any Python code question activates code_generation. The router
            conflates "code-related" with "code-complex".
```

**What these failures reveal:** The routing model uses intent categories, not task complexity directly. A category like `code_generation` maps to capable regardless of whether the task takes one line or 100 lines. Fixing this would require a finer-grained complexity signal within each category (e.g., prompt length, keyword density, presence of constraints).

---

## Research Methodology

### 1. Problem Framing

Complexity was defined along three dimensions:
- **Reasoning depth** — does the answer require multi-step logic or comparison?
- **Output structure** — is a list, code block, or explanation needed?
- **Domain specificity** — does the question require specialized knowledge?

Simple = answerable with a single fact, conversion, or short phrase. Complex = requires reasoning, generation, design, or structured explanation.

### 2. Signal Selection

| Signal | Used | Reason |
|--------|------|--------|
| TF-IDF bigrams | Yes | Captures intent-specific phrases ("step by step", "design schema") |
| Sentence embeddings | Yes | Captures semantic meaning beyond keyword matching |
| Prompt length | No | Not reliable — short prompts can be complex ("Compare SQL vs NoSQL") |
| Punctuation/code syntax | No | Too brittle — rejected in favor of learned features |
| LLM-as-router | No | 100–500ms overhead defeats the purpose of routing |

### 3. Model Design Rationale

Two approaches were built and compared:

| Approach | Latency | Size | Accuracy (edge cases) | Chosen? |
|----------|---------|------|-----------------------|---------|
| TF-IDF + LogReg | < 1 ms | 75 KB | 40% | Fallback |
| Sentence Embedding + NN | ~12 ms | 22 MB | 50% | Primary |

TF-IDF was the initial choice for its speed and size. The embedding model was added as a research comparison — it achieves higher accuracy on ambiguous prompts by understanding semantic similarity rather than surface keywords.

### 4. Evaluation Design

- **20 core prompts:** Unambiguous, clearly simple or complex. Used to verify baseline accuracy.
- **10 edge cases:** Deliberately ambiguous prompts at the simple/complex boundary. Used to stress-test the router and produce honest failure cases.
- **Ground truth:** Labeled by asking "which model gives a meaningfully better answer?" — not by complexity alone.
- **Cost of mis-route:** A false negative (complex → fast) risks poor quality. A false positive (simple → capable) wastes ~3–4× tokens.

---

## Cost Analysis

### Pricing (per 1K tokens)

| Model | Input | Output |
|-------|-------|--------|
| Groq Llama 3.1 8B (Fast) | $0.00005 | $0.00008 |
| Gemini 1.5 Flash (Capable) | $0.000075 | $0.0003 |

Token counting uses **tiktoken** (`cl100k_base` encoding).

### Cost Savings Formula

```python
actual_cost   = fast_tokens * fast_rate + capable_tokens * capable_rate
baseline_cost = all_tokens  * capable_rate   # always-capable baseline
savings_pct   = (baseline_cost - actual_cost) / baseline_cost * 100
```

With a typical 50/50 workload split, expected savings are **30–40%** over an always-capable baseline.

---

## Project Structure

```
LLm_router/
├── gateway_server.py    # FastAPI server — POST /chat, /route, /health, /stats, /logs
├── routing_model.py     # Dual-backend router: Embedding+NN (primary), TF-IDF (fallback)
├── cache_layer.py       # TF-IDF cosine similarity cache
├── log_viewer.py        # 5-tab Streamlit dashboard
├── poc.py               # Standalone PoC evaluator (no server needed)
├── test_suite.json      # 30 labeled prompts: 20 core + 10 edge cases
├── router_tfidf.pkl     # Trained TF-IDF model (75 KB)
├── router_nn.pth        # Trained neural network weights (229 KB)
├── requirements.txt     # Python dependencies
├── .env.example         # API key template
└── README.md
```

---

## Customizing the Router

Add training examples directly in `routing_model.py`:

```python
TRAINING_DATA = [
    ("Your custom prompt", 3),   # 3 = code_generation → capable
    ("Another example",   0),    # 0 = simple_factual  → fast
]
```

Then retrain:

```bash
python routing_model.py train
```

**Intent label reference:**

| Label | Intent | Route |
|-------|--------|-------|
| 0 | simple_factual | fast |
| 1 | simple_task | fast |
| 2 | chit_chat | fast |
| 3 | code_generation | capable |
| 4 | code_analysis | capable |
| 5 | complex_reasoning | capable |
| 6 | system_design | capable |
| 7 | explanation_detailed | capable |

---

## Success Criteria

| Metric | Target | Result |
|--------|--------|--------|
| Routing accuracy (core 20) | > 75% | **100%** |
| Routing accuracy (full 30 with edge cases) | > 75% | **83.3%** |
| Model size | < 100 MB | **75 KB / 229 KB** |
| Routing latency | < 5 ms (TF-IDF) | **< 1 ms** |
| False positive rate | < 25% | **16.7%** |
| False negative rate | < 25% | **0%** |
| Cost reduction vs always-capable | > 25% | ~30–40% |

---

## License

MIT License
