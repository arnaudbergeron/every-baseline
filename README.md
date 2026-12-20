# Baseline scores from arXiv papers

This code builds a database of baseline scores: the benchmark results that papers report for released language models,
each with the evaluation settings the paper states. It goes from arXiv metadata to a table of verified scores.

```
01_harvest_metadata   arXiv metadata                      data/oai/*.jsonl
02_select_papers      papers to read                      <db>, <db>.fetch.tsv
03_fetch_html         arXiv HTML pages                    data/arxiv_html/
04_build_text         page -> text, tables kept aligned   raw_content
05_extract            one request per paper      (GPU)    results, paper_meta, paper_hardware
06_normalize          0-100 scores, checkpoint ids        results.score_pct, .model_id
07_verify             one request per table      (GPU)    data/verify/verdicts.jsonl
08_apply_verdicts     corrections and exclusions          results
```

## Install

Python 3.12. The steps without a GPU need only three small packages:

```bash
pip install -e .
```

Extraction and verification send requests to a vLLM server running Qwen3.8-Flash-Next-FP8 on four 80 GB GPUs.
`requirements-lock.txt` is the exact environment we used:

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
```

## Run

Try the whole pipeline on a few papers first:

```bash
(head -1 reference/corpus.tsv; grep -E '^(2506.06009|2506.15556|2602.19327|2602.20117)' reference/corpus.tsv) > sample.tsv

python scripts/02_select_papers.py --db data/baselines.db --corpus sample.tsv
python scripts/03_fetch_html.py --list data/baselines.fetch.tsv
python scripts/04_build_text.py --db data/baselines.db

scripts/serve_model.sh /path/to/Qwen3.8-Flash-Next-FP8      # in another shell; ready when /health answers

python scripts/05_extract.py --db data/baselines.db
python scripts/06_normalize.py --db data/baselines.db
python scripts/07_verify.py select --db data/baselines.db --out data/verify
python scripts/07_verify.py run --out data/verify
python scripts/08_apply_verdicts.py --db data/baselines.db --verify data/verify --write
```

For our corpus, pass `--corpus reference/corpus.tsv` to step 02. It lists the 25,136 papers we read, with the version
of each. At arXiv's crawl delay of 15 s per page, the download takes more than four days.

To select papers again instead, harvest the metadata with step 01 and run step 02 without `--corpus`. Our corpus has three
parts: 1,463 papers that cite DAPO (arXiv 2503.14476); a monthly selection filled up to 700 papers (`--per-month 700`);
and all remaining papers of tier 2 (`--tiers 2 --per-month 100000`). The `source` column says where each paper comes
from.

Every step can be stopped and run again: it continues where it stopped. On a Slurm cluster, `slurm/with_server.sbatch`
starts the server and runs one of the GPU steps against it.

Only one process may write a database at a time. On a network file system, do not even read it from another machine
while a step is writing it: SQLite's locks do not cross machines and the file can be corrupted.

## The results table

One row is one score of a released checkpoint, evaluated without further training. `baselinedb/db.py` documents every
column. The ones to know:

| column | meaning |
|---|---|
| `model_id` | Hugging Face repository, or `api:<vendor>/<name>` for a closed model; NULL if undecided |
| `score_pct` | the score from 0 to 100; NULL if it is not a percentage. `score` is the number as printed |
| `aggregation`, `k` | `mean@1` (one answer, or the average over several), `maj@k` (vote) or `pass@k` (any of k correct) |
| `excluded_reason` | why the score cannot be compared across papers; NULL if it can |
| `score_source` | `measured_here`, or `cited` from another paper |
| `sampling_*`, `max_response_length`, `thinking_mode`, ... | evaluation settings; NULL if the paper does not state them |
| `verify_action` | the verifier's decision: `keep`, `fix` or `no_row`; NULL if the row was not checked |
| `pre_verify` | the values before the correction |

`baselinedb.cells.cell_key(row)` groups the rows that report the same quantity: same checkpoint, benchmark,
aggregation and number of turns. It returns None for a row that cannot be compared.

## Reference files

| file | content |
|---|---|
| `prompts/extraction.txt`, `prompts/verification.txt` | the two system prompts, as used |
| `reference/corpus.tsv` | the papers and versions we read |
| `reference/model_canon.tsv` | printed model name -> checkpoint id. Status `reviewed` means that the id was decided in a review of the candidates, mostly by an LLM |
| `reference/agentic_benchmarks.tsv` | benchmarks that need tools or an environment, excluded from comparison |
| `reference/benchmark_names.tsv`, `reference/hub_models.tsv.gz` | benchmark spellings and Hugging Face repositories, shown to the verifier |

`scripts/build_model_ids.py` and `scripts/build_benchmark_names.py` extend these tables to a new corpus.

## What to expect when reproducing

- Extraction decodes greedily but is not deterministic: batching and caching on the server change some answers, mostly
  which tables of a long paper are read. Verification samples at temperature 1.0.
- `05_extract.py` labels agentic benchmarks immediately, so the verifier does not see them. We added that list after our
  verification run, where these rows were checked first and then excluded. They are excluded in both cases.
- Pages are fetched at the listed version, but arXiv may render a page again, which can change its text slightly.

## Tests

```bash
pip install pytest && pytest
```
