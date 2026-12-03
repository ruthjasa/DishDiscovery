# Dish Discovery — Information Retrieval Pipeline

An end-to-end Information Retrieval system for recipe search using field-weighted **BM25F** ranking, metadata filtering, and quantitative benchmark evaluation.

IMPORTANT NOTE: We edited the README and added evaluate_stratified.py and corresponding data as of 12/3/2026 to add the separated benchmark data that Dr. Huang wanted to see in our final report. No edits were made to the code that changes the actual application. The original benchmark file (evaluate_benchmark.py) remains the same as prior to the noon deadline on Sunday, November 29 as well as its results (results/benchmark_comparison.csv), so these files can be viewed to see the original testing process. The queries used for testing also remain the same as before. More details of why we needed to separate our testing is in our final report.

---

## Environment Setup & Installation

Follow these steps to set up the environment and install project dependencies locally.

### Prerequisites

- **Python 3.9+** (Python 3.10–3.12 recommended)
- **Git**

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/DishDiscovery.git
cd DishDiscovery
```

### 2. Create and Activate a Virtual Environment

Recommended, but not required.

**Windows:**

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

Install the required libraries (pandas, numpy, nltk, rank-bm25, scikit-learn) specified in `requirements.txt`:

```bash
pip install -r requirements.txt
```
---
## Testing vs. Deployed Application

There are two ways to use this project:

- **Local testing pipeline:** `main.py` loads the 100-recipe
  `data/sample_recipes.csv` file. It demonstrates preprocessing, indexing,
  BM25F search, and basic evaluation without using the entire dataset.
- **Deployed Streamlit application:** `app.py` loads the full search index
  from `data/search_engine.pkl.gz`. If that cached index is unavailable,
  it downloads the packaged full index from the GitHub Release.

Use `main.py` to verify the core algorithms quickly. Use `app.py` to run the
complete application:

```bash
streamlit run app.py
```
---

## Running the System

- `main.py` is the main entry point for Dish Discovery
- It integrates `RecipeIndexer`, `RecipeSearch`, and `IREvaluator` together
- Run the pipeline from the project root directory using:

```bash
python main.py
```

### Expected Output

- 100 recipes are successfully preprocessed
- The inverted index and field length statistics are built
- A sample search for `'breakfast pizza'` with a 30-minute max cooking time yields 2 results, with IDs `31490` and `52443`
- The evaluator outputs performance metrics for Mean Precision@5, MAP, and Mean NDCG@5

---

## Running Automated Tests

We use `unittest` to verify that the system functions properly.

To run the full test suite from the project root:

```bash
python -m unittest discover -s tests
```

To run specific test files:

```bash
python -m unittest tests/test_evaluator.py
python -m unittest tests/test_search.py
python -m unittest tests/test_indexing.py
```

---

## Quantitative Benchmarking & Stratified Evaluation

We evaluate Field-Weighted BM25F + Metadata Filters against a flat TF-IDF + Cosine Similarity baseline across 20 benchmark queries using top-10 pooled evaluation (`Precision@10`, `MAP`, and `NDCG@10`).

### 1. Full 20-Query Benchmark (`tests/evaluate_benchmark.py`)

Runs the full 20-query evaluation and exports per-query comparisons to `results/benchmark_comparison.csv`:

```powershell
# Windows (PowerShell)
$env:PYTHONPATH=".;tests"; python tests\evaluate_benchmark.py
```

```bash
# macOS / Linux
PYTHONPATH=".:tests" python3 tests/evaluate_benchmark.py
```

### 2. Stratified Benchmark Evaluation (`tests/evaluate_stratified.py`)

To isolate pure lexical ranking improvements from hard metadata filtering, `tests/evaluate_stratified.py` partitions the 20 benchmark queries into:

- **Unfiltered Queries (N=6):** `max_mins=None, diet=None`
- **Constraint-Filtered Queries (N=14)**

```powershell
# Windows (PowerShell)
$env:PYTHONPATH=".;tests"; python tests\evaluate_stratified.py
```

```bash
# macOS / Linux
PYTHONPATH=".:tests" python3 tests/evaluate_stratified.py
```

### Generated Benchmark Outputs

- `results/benchmark_summary_stratified.csv` — Aggregated `Precision@10`, `MAP`, and `NDCG@10` across Unfiltered (N=6), Filtered (N=14), and Overall (N=20) subsets.
- `results/benchmark_per_query_labels.csv` — Per-query metric breakdowns alongside the deterministic `0/1/2` pooled relevance judgment arrays (`TFIDF_Labels` and `BM25F_Labels`).