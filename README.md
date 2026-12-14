# ITSM Ticket Classification and Orchestration Agent

Multilingual, multi-level classification of IT service-management (ITSM) tickets with TF-IDF,
mBERT, XLM-R and ByT5, and a LangGraph agent that turns a customer conversation into a routed,
approved ticket.

This repository holds the code of a thesis. It answers three questions:

- **Agent prototype.** To what extent does an agentic prototype meet the functional requirements
  of an ML-assisted self-service chat-bot? It should accept a request in any language of the
  helpdesk corpus, collect the description over several turns, predict type, priority and queue,
  ask once about every uncertain prediction, offer knowledge articles, and dispatch a ticket only
  after approval.
- **Routing quality.** To what extent can ML improve ticket routing in multilingual and
  multi-level support structures? The comparison covers ByT5, mBERT, XLM-R and TF-IDF on
  multilingual and on two-level hierarchical classification, and asks whether conditioning the
  second level on the first helps.
- **Byte-level encoders.** Is ByT5 a viable alternative to subword encoders? Viable means it is
  not worse than the better subword encoder by more than 0.02 macro-F1, tested for
  non-inferiority. Training cost, inference latency and deployment footprint are reported beside
  the score.

## Contents

1. [Corpora](#corpora)
2. [Architectures and HPO stages](#architectures-and-hpo-stages)
3. [Repository layout](#repository-layout)
4. [Requirements and installation](#requirements-and-installation)
5. [Data pipeline](#data-pipeline)
6. [Training (HPO)](#training-hpo)
7. [Experiment tracking](#experiment-tracking)
8. [Evaluation](#evaluation)
9. [Analysis notebooks](#analysis-notebooks)
10. [The agent](#the-agent)
11. [Local service stack](#local-service-stack)
12. [Pre-trained models and results](#pre-trained-models-and-results)
13. [Testing](#testing)
14. [Development](#development)
15. [Status and known gaps](#status-and-known-gaps)
16. [Code references](#code-references)
17. [Citation and rights](#citation-and-rights)

---

## Corpora

Each corpus serves one question, so neither is both multilingual and hierarchical.

| Corpus | Source | Heads (classes) | Languages | Records after cleaning (train / test) |
|---|---|---|---|---|
| `multi_lang` (helpdesk) | Kaggle, [Multilingual Customer Support Tickets](https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets) | `type` (4), `priority` (3), `queue` (10); flat | en, de, es, fr, pt | 44,083 (39,670 / 4,413) |
| `linux_bugs` (bug reports) | collected for this work from the public [Linux kernel Bugzilla](https://bugzilla.kernel.org) REST API | `priority` (5), `l1` product (17), `l2` component (73), `flattened` product/component pair (83) | en | 40,333 (36,260 / 4,073) |

- **Cascade.** In `linux_bugs`, `l2` and `flattened` are children of `l1`
  (`src/config/etl.py::CORPUS_SPECS`). A model can condition them on the `l1` prediction. How it
  does so is a searched axis (see `fusion_mode` below).
- **Rare classes.** Product/component pairs with fewer than 100 reports are merged into their
  parent or removed (`--min-bugs`, `BUGZILLA_P_C_MERGE_MAP`).
- **Not redistributed.** The data is not part of this repository. The Kaggle dataset is subject
  to its own licence, so download it yourself (see [Data pipeline](#data-pipeline)).

## Architectures and HPO stages

Three architectures, one stage vocabulary `<arch><phase>` (`src/schema/mlflow_naming.py`):

| Architecture | Stages | What it is | Families |
|---|---|---|---|
| `tfidf` | `tf1`-`tf4` | per-head sklearn pipelines: TF-IDF vectoriser plus linear SVM, logistic regression or complement naive Bayes | tfidf |
| `shared` | `sh1`-`sh4` | one encoder feeds every head through its own classification head | mbert, xlmr, byt5 |
| `independent` | `uh1`-`uh4` | one fine-tuned specialist encoder per head, frozen, plus a trainable combiner over their embeddings | mbert, xlmr, byt5 |

What each stage searches (`src/schema/hp_registry.py::HP_REGISTRY`):

| Stage | Searches |
|---|---|
| `sh1` | structure: pooling, input representation, layer aggregation (which hidden layers feed pooling) |
| `sh2` | optimisation: learning rate, dropout, batch size, sequence length |
| `sh3` | depth and regularisation: unfrozen layers, learning rate under a warm-up/cosine/plateau schedule, `fusion_mode` (how and where the child head is conditioned on its parent), child-head loss weight |
| `uh1` | the per-head specialists: learning rate and unfrozen layers, from the `sh2` recipe |
| `uh2` | combiner architecture: combiner type, hidden size, cascade mode, dropout (on cached embeddings) |
| `uh3` | combiner optimisation: learning rate, dropout, batch size |
| `tf1`-`tf3` | wide search over vectoriser and classifier settings, then two narrowing passes |
| `sh4`, `uh4`, `tf4` | phase four: score the selected configuration on the held-out test split, optionally retrain it with other weight seeds (`--seed-replicates`), and promote the checkpoint |

Between phases, a statistics engine decides which settings to freeze and which ranges to narrow.
It uses equivalence tests, nuisance adjustment and Gaussian-process optimum curves
(`src/evaluation/hpo_report.py`, `src/evaluation/hpo_bayes.py`). The advisor notebooks show its
verdicts (see [Analysis notebooks](#analysis-notebooks)).

## Repository layout

```
agent/            LangGraph agent: graph, nodes, routers, feedback log, System One questions
app/              FastAPI gateway (app/main.py) and the static chat UI (app/static/index.html)
lib/              async REST clients (model, ticketing system, knowledge, Squid, external RAG,
                  LLM, System One) and retry / circuit-breaker helpers
src/
  config/         corpus specs, model registry, application config loader
  etl/            extract (Kaggle, Bugzilla) -> normalise -> deduplicate/clean -> pre-tokenise
  model/          TF-IDF, subword and ByT5 models, training loop, workers, System One classifier
  hpo/            HPO entry points and stage classes (tf*, sh*, uh*), search-space sampling
  schema/         pydantic and dataclass contracts: trials, MLflow naming, HP registry, API
  evaluation/     phase-four scoring, significance, voting, HPO statistics engines, agent KPIs,
                  System One benchmark, raw-test robustness
  tracking/       MLflow logging and loading, DB migration, latency and footprint, PII scrubbing
utils/            paths, logging set-up, timing, Colab SOCKS forwarder
eda/              marimo notebooks and their helper modules (eda/_*.py)
scripts/          offline jobs: data and evaluation builders, retraining exports, notebook caches
docker/           mock services, the real model service, compose files, seed data, test DB
tests/            pytest suite (mirrors src/), Bruno API collection, fixtures
data/ docs/ logs/ checkpoints/   runtime folders (only their layout is tracked)
```

## Requirements and installation

Python 3.12; training and the HPO runs happen on Linux (WSL or Colab) with a CUDA GPU. Install
the extras for the parts you use (`pyproject.toml`):

| Extra | For |
|---|---|
| `train` | everything `src.hpo.transformer_hpo` imports: torch, transformers, the Postgres driver, pydantic, statsmodels |
| `etl` | the extract and cleaning steps: aiohttp, kagglehub, xxhash |
| `eval` | the HPO statistics engines: optuna, pymc, arviz |
| `eda` | the marimo notebooks: marimo, altair, datasketch, plotly |
| `agent` | the gateway and agent: langgraph, fastapi, uvicorn, httpx, checkpointer back ends |
| `test`, `dev` | pytest and plugins; black, isort, pylint, mypy |

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[train,etl,eval,eda,agent,test,dev]"
cp config.yaml.example config.yaml      # agent, services, LLM, System One, MLflow settings
cp .env.example .env                    # MLflow Postgres credentials
cp docker/.env.example docker/.env      # compose settings (model service, Ollama)
```

`requirements.txt` is generated from the base dependencies plus `train` (what the Colab
notebook `src/model/colab_training.ipynb` installs); do not edit it by hand. `uv.lock` records
the training environment's installed versions, because MLflow checks them when it logs a model.
`kagglehub` needs Kaggle API credentials (`~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` /
`KAGGLE_KEY`).

## Data pipeline

```bash
# 1. Extract
python -m src.etl.extract_kaggle --out-dir data/raw
python -m src.etl.extract_bugzilla --min-bugs 100         # --test fetches 10 bugs to check the API

# 2. Normalise both sources to one schema; --tag-language {label,detected} sets the <xx> prefix
python -m src.etl.transform_normalize

# 3. Clean, deduplicate (exact + MinHash-LSH near-duplicates) and split train/test
python -m src.etl.transform_cleaning

# 4. Pre-tokenise per family, sequence length and input representation
python -m src.etl.load_model --family mbert xlmr byt5 --corpus multi_lang linux_bugs
```

The outputs land in `data/raw/`, `data/normalized/`, `data/cleaned/<corpus>/` and
`data/processed/` (`utils/paths.py`).

**Language tag.** Normalisation prefixes each text with its language (`<de> `). The cleaning
step records in `data/cleaned/<corpus>/cleaning_meta.json` whether the tag survived, and the
model service adds the tag only for a model that was trained with it.

**Raw test twin.** `python -m scripts.build_eval_data raw-test` writes an uncleaned copy of each test split
(`data/cleaned/<corpus>/test_raw.parquet`). It matches the stored test rows back to their raw
text, so labels and row order are unchanged, then tokenises the copy into
`data/raw_test/processed/`. [Evaluation](#evaluation) uses it to measure how much the cleaning
matters at inference.

## Training (HPO)

Each call runs one stage once, logging every trial to MLflow. Cycles over stages, families or
corpora are driven by an outer shell loop.

```bash
# Transformer families (mbert | xlmr | byt5), shared line
python -m src.hpo.transformer_hpo --stage sh1 --family mbert --corpus multi_lang --n_trials 50
python -m src.hpo.transformer_hpo --stage sh2 --family xlmr --corpus multi_lang \
    --fixed_params batch_size=16 --clip_ranges learning_rate=1e-5,5e-5
python -m src.hpo.transformer_hpo --stage sh3 --family xlmr --corpus linux_bugs --device cuda

# Independent line: specialists, then the combiner
python -m src.hpo.transformer_hpo --stage uh1 --family xlmr --corpus multi_lang --device cuda
python -m src.hpo.transformer_hpo --stage uh2 --family xlmr --corpus multi_lang

# TF-IDF
python -m src.hpo.tfidf_hpo --stage tf1 --corpus multi_lang --n_trials 300 --n_jobs 4
python -m src.hpo.tfidf_hpo --stage tf2 --corpus multi_lang --drop_models cnb
```

Each stage inherits the recipe of the stage before it (`sh2` from `sh1`, `uh1` from `sh2`, and
so on). Useful overrides:

| Flag | Effect |
|---|---|
| `--sweep_params` | keep searching an undecided axis alongside the stage's own |
| `--fixed_params` | pin an axis to one value |
| `--drop_params` | drop an axis from the search |
| `--clip_ranges` | narrow a numeric range |
| `--lr_sched*`, `--early_stop*` | the LR scheduler and early stopping |
| `--precision`, `--grad_ckpt`, `--oom_rollback` | memory handling |
| `--temp_limit` | GPU thermal guard |
| `--data_seed`, `--val_frac`, `--seed` | the data protocol |

`python -m src.hpo.transformer_hpo --help` lists all of them. Checkpoints go to `checkpoints/`
(`src/schema/checkpoint_layout.py`; `ITSM_CHECKPOINTS_DIR` redirects them).

## Experiment tracking

All runs log to PostgreSQL-backed MLflow, in one experiment per family:

- HPO: `ticket_cls_tfidf`, `ticket_cls_mbert`, `ticket_cls_xlmr`, `ticket_cls_byt5`;
- other experiments: `system_one`, `raw_test_robustness` and the agent KPI runs.

Credentials come from `.env` (`MLFLOW_PG_USER`, `MLFLOW_PG_PASSWORD`, `MLFLOW_PG_HOST`,
`MLFLOW_PG_PORT`, `MLFLOW_PG_DB`). `MLFLOW_PG_ENV=test` marks a disposable database; any other
value counts as production.

```bash
set -a && source .env && set +a
mlflow ui --backend-store-uri "postgresql+psycopg2://$MLFLOW_PG_USER:$MLFLOW_PG_PASSWORD@$MLFLOW_PG_HOST:$MLFLOW_PG_PORT/$MLFLOW_PG_DB" \
          --default-artifact-root ./docs/artifacts
```

**Metric names** follow `{metric}__{head}__{lang}__{agg}`:

- `metric`: `f1`, `accuracy`, `recall`, and on the test split also `pr_auc`;
- `head`: `type`, `priority`, `queue`, `l1`, `l2`, `flattened`, or `global` (the mean over heads);
- `lang`: `all` or an ISO code;
- `agg`: `m` (mean), `s` (standard deviation), `w` (weighted).

So `f1__l2__all__m` is the mean F1 on the `l2` head. Phase-four scores carry a `test__` prefix
and raw-test scores a `test_raw__` prefix. `src/schema/mlflow_naming.py` defines every key.

## Evaluation

| What | How |
|---|---|
| Phase four (test split) | `--stage sh4` / `uh4` / `tf4` on the HPO entry points; `--seed-replicates N` retrains the selected recipe with other weight seeds |
| Significance | McNemar's test per head, and a two-level paired bootstrap of macro-F1 for the non-inferiority test with Holm correction (`src/evaluation/model_significance.py`, `model_bootstrap.py`, `stats_utils.py`) |
| Uninformed baseline | majority-class and random-guess reference scores (`src/evaluation/scoring.py`) |
| PR curves | macro, per-class and per-language PR-AUC with figures, logged by sh4/uh4 (`src/evaluation/scoring_pr_curves.py`); older runs are back-filled by the db_migrate step `metrics:backfill_pr_auc` |
| Soft voting | ensembles over phase-four models, weights tuned on the fixed validation slice only: `python -m src.evaluation.model_voting --corpus multi_lang ...` |
| Raw-test robustness | promoted models scored on the uncleaned test twin: `python -m src.evaluation.model_raw_test_cli --corpus multi_lang --arch shared --family xlmr` |
| Latency and footprint | offline inference latency `python -m src.tracking.latency_bench [--log-mlflow]`; parameter counts and artefact size in `src/tracking/model_footprint.py`; peak training VRAM per recipe in `src/evaluation/model_peak_vram.py`; all shown in `eda/cost_report.py` |
| Agent KPIs | completion rate, turns and per-target precision over scripted conversations: `python -m scripts.build_eval_data scenarios --n 200 --seed 0`, then `python -m src.evaluation.agent_kpi --scenarios data/agent_eval/scenarios.jsonl --strategy raw_append --out docs/results/agent_kpi/` |
| PII scrubbing | the pattern and local-model scrubbers compared on synthetic cases: `python -m scripts.pii_eval evaluate --model llama3.1` |

## Analysis notebooks

The analysis notebooks are reactive [marimo](https://marimo.io) notebooks:

| Notebook | Shows |
|---|---|
| `eda/findings.py` | the thesis's results: one answer per research question with its verdict, then the evidence (test-split scores, paired comparisons, the assistant's KPIs, cost), every number generated from the staged result tables |
| `eda/eda.py` | corpus profile: languages, text length, label imbalance, tokenisation, deduplication |
| `eda/data_statistics.py` | statistics of the cleaned corpora and sequence-length coverage per model |
| `eda/hpo_advisor.py` | sweep-to-sweep guidance for the transformer families: freeze/tune verdicts, power, coverage, next-sweep recommendations |
| `eda/tfidf_hpo_advisor.py` | the same guidance for `tf1`-`tf3` |
| `eda/worker_analysis.py` | HPO phase summary: what data exists; per phase and family what was swept, the configuration carried on, the best validation scores and the cost; how each design got from its searches to its test score |
| `eda/cost_report.py` | training cost, model footprint and inference latency |
| `eda/worker_admin.py`, `eda/agent_replay.py` | local-only tools: run administration with the database health check, and conversation replay |

```bash
marimo edit eda/worker_analysis.py
```

Every chart is drawn with the five forms of `eda/_chart_forms.py` (interval dots, annotated
matrices, bars from zero, distributions, lines) in the family colours of
`src/schema/display_names.py`, so the notebooks read the same way: a dot is a mean and its bar
the 95 % interval, thin ticks are single runs, a hollow dot has no interval, and a verdict is blue
with ▲ or vermillion with ▼.

### Exporting the notebooks to the browser (WASM)

Seven notebooks export to a static, self-contained page that runs in the browser (Pyodide) and
needs no database: `findings`, `eda`, `data_statistics`, `hpo_advisor`, `tfidf_hpo_advisor`,
`worker_analysis` and `cost_report`.

In the browser a notebook reads only files under `eda/public/`. The five DB-backed notebooks
read data staged by `scripts/precompute_hpo_cache.py`, so stage it first, with the
production DB reachable (it only reads). `--only` stages one part at a time, which keeps the
peak memory down on a machine that is also training:

```bash
python -m scripts.precompute_hpo_cache                    # everything
python -m scripts.precompute_hpo_cache --only mlflow_trim # or one part at a time
```

`hpo_advisor` and `tfidf_hpo_advisor` read `mlflow_trim`, a trimmed copy of the MLflow
database (tens of MB instead of the multi-GB dump). It holds every finished HPO trial, so a
reviewer sees the same verdicts and numbers as a live session, but only the tables, columns and
metric keys these notebooks read: no per-language or test metrics, no artifact or source paths,
no backfill bookkeeping, and batch-level loss curves downsampled outside LR-scheduler runs. The
notebooks run the same loader against it as against the live DB (`src/tracking/trial_frames.py`,
`TrialTables`). Their data-source picker offers it as "Published snapshot": the only option in
the browser, and locally the default whenever it is staged, so an export bakes from exactly the
data the browser reads (pick "Production DB" for live work). Both open on a small default
selection (XLM-R sh2, TF-IDF tf2), and the snapshot is stored per stage, so the browser reads
only the picked stages; larger selections load on request. `worker_analysis` reads a small
phase summary built from the same snapshot (`--only mlflow_trim worker_analysis`) and the
search-to-test table (`--only lineage`, after `findings`), and `cost_report` reads its own
staged parquet. Both advisors and `worker_analysis` open with the counts of every experiment's
runs (`--only inventory`, after `mlflow_trim`; one read-only query).

Then export one notebook at a time, with [uv](https://docs.astral.sh/uv/) on `PATH`:

```bash
marimo export html-wasm eda/<nb>.py -o <dir> --execute --sandbox
```

with `<nb>` one of `findings`, `eda`, `data_statistics`, `hpo_advisor`, `tfidf_hpo_advisor`,
`worker_analysis` or `cost_report`. `findings` reads the result tables `--only findings` stages
(test-split predictions, bootstrap intervals and the assistant's runs; several CPU minutes);
`scripts/scan_export.py <dir>` checks an export for paths, addresses and credentials before it is
shared.

- `--sandbox` builds a throwaway environment from the notebook's own `# /// script` header.
  This matters: the notebooks import sibling helpers (`eda/_*.py`), and only marimo 0.24 or
  newer packs those into the page as wheels (`<dir>/public/wheels/`). An export from an older
  marimo still shows its baked outputs, but every cell fails live in the browser with
  `No module named '_...'`. The sandbox also drops header dependencies marked
  `sys_platform != 'emscripten'` (the Postgres driver) from the browser build.
- `--execute` runs the notebook once natively, so the page opens with its outputs already
  rendered. For the DB-backed notebooks, that native run reads the production DB.

The export copies the whole `eda/public/` folder (several hundred MB) into `<dir>/public/`.
Before publishing, keep `wheels/` plus only what that notebook reads:

| Notebook | Keep under `<dir>/public/` |
|---|---|
| every notebook | `wheels/` |
| `eda` | `data/normalized/multi_lang.csv`, `data/normalized/linux_bugs.parquet` (the two corpora loaded by default) |
| `data_statistics` | `data/cleaned/`, `data/normalized/row_counts.json`, `data/length_coverage.json` |
| `hpo_advisor`, `tfidf_hpo_advisor` | `precomputed/inventory/production/`, `precomputed/mlflow_trim/production/` and `precomputed/manifest.json`; for `hpo_advisor` also `precomputed/hpo_advisor/production/` when a next-sweep action table was staged there |
| `worker_analysis` | `precomputed/inventory/production/`, `precomputed/worker_analysis/production/phase_summary.parquet` and `lineage.parquet`, `precomputed/mlflow_trim/production/` and `precomputed/manifest.json` |
| `cost_report` | `precomputed/cost_report/production/` and `precomputed/manifest.json` |
| `findings` | `precomputed/findings/production/` |

The manifest lists only the targets that were staged (production by default), so the exported
page never offers a data source it has no files for. Serve the folder over HTTP to check it
before publishing (WASM pages do not load from `file://`):

```bash
python -m http.server --directory <dir> 8000
```

Check the page after Pyodide has finished loading, not only its first paint, because the baked
outputs render even when the live run fails. A live failure shows up in the browser console as
`[STDERR]` lines. Also confirm the export carries no local paths before publishing (run from
the repository root, where the export ran):

```bash
grep -c "$PWD" <dir>/index.html   # expect 0
```

## The agent

A LangGraph agent (`agent/graph.py`) turns a multi-turn conversation into a routed ticket. Nodes
marked ⏸ pause the graph until the customer answers (`INTERRUPT_BEFORE`):

```
START -> clarification --(description incomplete)--> END: ask, wait for the next turn
              |   `--(turn limit reached)--> escalation -> manual_review ⏸ --> dispatch
              v
        classification --(uncertain targets)--> END: one closed question, wait for the answer
              |   `--(turn limit reached)--> escalation
              v
          enrichment --(articles found)--> self_help_present -> self_help_review ⏸ --(resolved)--> END
              |                                                     |
              v                                                     v (not resolved)
            draft <-------------------------------------------------'
              v
        human_review ⏸ --(approved)--> dispatch -> END
              `--(rejected)--> enrichment
```

| Node | Does |
|---|---|
| `clarification` | collects the problem description over several turns |
| `classification` | calls `/predict`, checks every target against its confidence threshold and uncertainty gates, and checks the predicted `l1`/`l2` pair against Squid's routing table |
| `enrichment` | fetches knowledge articles (the ticketing system's knowledge base and an external search) |
| `self_help_present`, `self_help_review` | offer articles above `agent.self_help_min_relevance` before any ticket is raised |
| `draft` | shows the ticket title and description that will be filed, word for word, with any article snippets |
| `human_review` | waits for approval |
| `dispatch` | creates the incident through the ticketing system's Incident REST API |
| `escalation`, `manual_review` | hand an incomplete ticket to the customer for manual submission |

The nodes that write to the customer answer in the conversation's language
(`agent/translation.py`), and every node is timed (`agent/timing.py`).

**How a ticket is completed.** The text sent to the classifier is the customer's own messages,
joined unchanged. Only when they exceed the model's token window (which `/predict` reports) is
the oldest part shortened, so that later answers are always read. Every target the classifier is
unsure of (below its threshold, or with a flat class distribution) is asked about once, all in
one message, with the classifier's most probable labels as options. A chosen option becomes the
label. A reply that settles nothing leaves the target open, and the assistant then shows what it
has and lets the customer submit it manually. That ticket goes through the same dispatch step and
is recorded as the assistant having failed (`submission_mode: manual`, feedback event
`agent_failed`). The first substantial message fixes the conversation's language.

**Thresholds** live in `config.yaml`'s `agent:` block (`config.yaml.example` has the full list and
defaults): `type`/`priority`/`l1` at 0.60, `queue` at 0.50, `l2` at 0.55, and a clarification turn
cap of 5 before escalation. `src/evaluation/agent_kpi.py --thresholds` sweeps them without editing
the config.

### Checkpointer back end

`config.yaml`'s `checkpointer:` block selects how conversation state survives between turns:

| `kind` | Behaviour | Use for |
|---|---|---|
| `memory` | `MemorySaver`, lost on process restart | local development and the test suite |
| `sqlite` | `AsyncSqliteSaver`, durable, single process | one gateway process (`scripts/chat_repl.py` too) |
| `postgres` | `AsyncPostgresSaver`, durable, safe under concurrent writers | more than one uvicorn worker or pod |

Any deployment outside local development should set `sqlite` or `postgres` (`agent/checkpointer.py`).
The test suite always forces `memory` (`tests/conftest.py`).

### Running the agent

```bash
uvicorn app.main:app --port 8000
```

| Prefix | Router | Purpose |
|---|---|---|
| `/chat` | `agent/chat.py` | the conversation front door: `POST /chat/{session_id}/message`, `POST /chat/{session_id}/review` |
| `/incidents` | `agent/incidents.py` | the ticketing system's incidents |
| `/support` | `agent/support.py` | support groups (Squid) |
| `/squid` | `agent/squid.py` | the `l1`/`l2` routing check |
| `/prediction` | `agent/prediction.py` | the classifier's `/predict` |
| `/knowledge` | `agent/knowledge.py` | knowledge articles |
| `/chat-ui` | `app/static/index.html` | a small HTML/JS chat page for the `/chat` routes, with no build step |

Swagger UI is at `http://localhost:8000/docs`. `scripts/chat_repl.py` drives the graph directly
from a terminal, without HTTP.

**The `/predict` service** must run at `cfg.model.base_url` (default `http://localhost:8002`, the
mock). To serve a promoted checkpoint (a `tf4`/`sh4`/`uh4` run with a `final_model` artefact) from
`docker/model_service` instead:

```bash
# 1. Vocab for the served corpus
mkdir -p docker/artifacts/vocab && cp data/cleaned/multi_lang/*_vocab.json docker/artifacts/vocab/

# 2. docker/artifacts/manifest.json (git-ignored: it holds the MLflow DB URI). Fields are
#    docker/model_service/model_manifest.py's ModelManifest; take mlflow_tracking_uri from
#    src.tracking.mlflow_db.resolve_tracking_uri() with the host written as host.docker.internal.

# 3. Set MLFLOW_ARTIFACT_ROOT in docker/.env (see docker/.env.example), then
cd docker && docker compose build model && docker compose up -d model
curl -s http://localhost:8003/health        # "status": "ok" once the model has loaded
```

The image pins torch, transformers and mlflow to the training environment's versions, because the
artefact is a pickled module. The container is CPU-only, capped at 3 GB and 2 cores, and needs one
`data/models/<family>` tokenizer mount per served family (`docker/docker-compose.yml`). Set
`model.base_url: http://localhost:8003` in `config.yaml` to switch the agent over.

### Local LLM (Ollama, CPU) and the chat UI

The agent's text-writing LLM calls (`agent/description.py`, `agent/questions.py`, `agent/answers.py`,
`agent/translation.py`) share one client (`agent/settings.py`) from `lib/llm_client.py`, which speaks
the OpenAI-compatible `/v1/chat/completions` shape and Anthropic's Messages API. `config.yaml`'s
`llm:` block targets a local Ollama server in CPU-only mode, which keeps the GPU free for training:

```bash
ollama pull llama3.2:3b
OLLAMA_NUM_GPU=0 ollama serve
uvicorn app.main:app --reload --port 8000
# then open http://localhost:8000/chat-ui
```

### System One (optional)

A System One model answers fixed, typed questions about a conversation turn and generates no
text. The answers come in three forms: a yes/no probability, one of N options, or a level on a
rubric. It does not replace the LLM calls above, which all write text. Instead it covers decisions
the graph otherwise takes with a fixed rule. `agent/system_one.py` asks two observation question
sets, one request per node (for `enrichment`, one per article the self-help offer would show):

| Node | Question set | Rule it is recorded next to |
|---|---|---|
| `clarification` | is the description specific enough, what is missing, how the last message reads | the length/word-count completeness check |
| `enrichment` | per article: same system, same kind of problem, gives steps, carries text addressed to the assistant | "offer self-help if any article came back" |

A third set, whether an LLM-written review note stays within what the user said, is no longer
asked: the review step now shows the ticket text that will be filed, so no note is written.

The questions follow the vendor's own guidance for writing them: one judgement per question,
score levels that describe what can be seen in the text, and only the needed context in the
state. The rules are listed at the top of `agent/system_one.py`. `config.yaml`'s `system_one:`
block controls it:

| `mode` | Behaviour |
|---|---|
| `off` | No call is made. The default, and what a `config.yaml` without the block gets. |
| `observe` | Each answer is appended to `data/system_one_events.jsonl` next to the outcome of the node's own rule. The conversation and the routing are unchanged. |
| `decide` | As `observe`, and one answer is acted on: which option a customer's reply to a closed question chooses (`agent/answers.py`). `agent.answer_readers` sets who reads a reply, in order (default `system_one`, `llm`, `match`). |

**Providers:**

- `ollama`: a local Ollama 0.35 or newer, serving an open-weight model such as `tev1` or `nimble`. No text leaves the machine.
- `cloudflare`: Jev through Workers AI.
- `typesafe`: Jev through TypeSafe's own API.

The last two are external services. Set `base_url` to the provider's own endpoint only. The
client works against anything that answers `/v1/systemone`, but sites that resell access under
the model's name are not the vendor and state no terms for the text they receive.

```bash
# Local, open-weight: needs Ollama >= 0.35 for the /v1/systemone endpoint
ollama pull tev1
OLLAMA_NUM_GPU=0 ollama serve
# then set system_one.mode: observe in config.yaml

# No model at all: the deterministic mock (both request shapes) on port 8007
cd docker && docker compose up -d system-one

# The compose `ollama` service (pinned to 0.40.2) serves /v1/systemone as well. If a natively
# installed Ollama already owns port 11434, set OLLAMA_HOST_PORT=11435 in docker/.env and use
# base_url http://localhost:11435. Start that container from WSL, not from Git Bash: the model
# store path in docker/.env is a WSL path and resolves to an empty folder from Windows.
docker compose exec ollama ollama pull tev1:0.8b
```

#### A System One model as the classifier

A System One model can also answer the `/predict` contract itself, for comparison with the
fine-tuned classifiers. `src/model/system_one_classifier.py` poses each head as one choice
question over the head's label names, with no training and no labelled example. The heads are
type, priority and queue, or priority, product and component. Two entry points use it:

```bash
# Score a corpus split; responses are cached, so a rerun or a resumed run costs nothing twice
python -m src.evaluation.agent_system_one --corpus multi_lang --limit 50

# Serve it behind the same contract as docker/model_service, then set
# config.yaml's model.base_url to http://localhost:8008
SYSTEM_ONE_CORPUS=multi_lang python -m uvicorn src.model.system_one_service:create_app --factory --port 8008
```

Both read the provider, URL, credentials and model from the `system_one:` block (the benchmark
also takes them as flags) and ignore its `mode`. The benchmark writes a summary, a metrics CSV
and a predictions artefact that `src/evaluation/model_significance.py` can compare with a phase-four
run. With a hosted provider, both send the text they classify to an external service.

How the benchmark handles errors:

- It waits out rate limits, overload and timeouts.
- It does not repeat a request the provider refuses as it is.
- It stops at once on a wrong key, URL or model name, or when the account has no balance left.
  Cloudflare bills Jev from prepaid AI Gateway credits and answers 402 without them; a payment
  method on file is not a balance.
- It uses its own `--timeout` (120 s by default), not the block's, which is sized for a user's
  turn.

Some models take fewer options than a head has labels: the locally served ones take 24, against
73 components on `linux_bugs`. For such a head, the model is asked within its parent's class in a
second request. Two optional settings change that request:

- `--beam-width N` asks within the N most probable parent classes;
- `--catch-all` also offers "None of the above".

The service takes them as `SYSTEM_ONE_BEAM_WIDTH` and `SYSTEM_ONE_CATCH_ALL`. Choose them on
`--split val`, then keep them for the test split.

A baseline run, step by step. Every response is cached: a step run twice asks the provider
nothing the second time, and an interrupted step resumes where it stopped.

```bash
# one made-up ticket: body shape, model version, tokens
python -m src.evaluation.agent_system_one --check
# first 50 rows, not logged to MLflow
python -m src.evaluation.agent_system_one --corpus multi_lang --limit 50 --no-mlflow
# test split, compared with xlmr sh4, logged
python -m src.evaluation.agent_system_one --corpus multi_lang --split test --compare-family xlmr
# the validation slice, the same way
python -m src.evaluation.agent_system_one --corpus multi_lang --split val --compare-family xlmr
```

The `test` and `val` runs log to the MLflow experiment `system_one`, one run per corpus, split, model and
question plan. Repeating a command updates its run in place. Scores carry the names the
phase-four stages use (`test__f1__<head>__<lang>__m`), so a run reads next to an `sh4` run; cost
and calibration figures sit beside them under plain names. Pairing with another classifier:

- `--compare-family xlmr` reads the
  newest finished `sh4` run's predictions from MLflow and runs McNemar's test per head;
- `--compare-run <id>` and `--compare <file.npz>` name the other classifier directly;
- `--no-mlflow` writes the files only.

A second arm shows the model example tickets. `python -m scripts.build_eval_data system-one-descriptions` draws
them per class from the training split. It never draws from the validation slice, nor a text
that also occurs in validation or test. `--descriptions <file>` then sends every option as an
object with the label and its examples, and on `linux_bugs` also the product(s) a component
exists under. That is a few-shot arm, reported next to the names-only one. Two variants:

- `--examples-per-label 0` gives the arm that states the product and shows no ticket;
- `--max-options 24` enforces the product instead, by asking for the component within the
  predicted product.

```bash
python -m scripts.build_eval_data system-one-descriptions --corpus multi_lang --name k2
python -m src.evaluation.agent_system_one --corpus multi_lang --split val --compare-family xlmr \
    --descriptions data/system_one_descriptions/multi_lang/k2.json
```

### Feedback and retraining exports

The agent appends feedback events (dispatch, routing corrections, rejected drafts, failures) to
its feedback log (`agent/feedback_log.py`). Four offline jobs turn them into retraining data:

| Job | What it does |
|---|---|
| `python -m scripts.feedback_events reconcile` | compares dispatched tickets with their current routing in the ticketing system |
| `python -m scripts.feedback_export candidates` | exports labelled candidates |
| `python -m scripts.feedback_export corrections` | exports a labelled-correction dataset |
| `python -m scripts.feedback_events sweep` | records self-help offers that were never resolved |

The training-candidate export passes every text through the PII scrubber in `src/tracking/pii.py`,
which applies regex patterns and then a guarded local-model pass.

## Local service stack

`docker/docker-compose.yml` runs mocks of every external service, so the gateway and the agent
work without any live system:

| Service | Port | What |
|---|---|---|
| `mongo` | 27020 | backing store of the mocks (user `root`, password `example`) |
| `tickets` | 8001 | mock of the ticketing system's Incident REST API |
| `prediction` | 8002 | mock `/predict` |
| `model` | 8003 | the real model service (`docker/model_service`) |
| `knowledge` | 8004 | mock knowledge-base API |
| `squid` | 8005 | mock Squid support-structure and routing API |
| `external-rag` | 8006 | mock external document search |
| `system-one` | 8007 | deterministic System One mock |
| `ollama` | 11434 (`OLLAMA_HOST_PORT`) | CPU-only Ollama |

```bash
cd docker
docker compose up -d --build     # first time or after code changes
python seed/seed.py              # populate MongoDB with mock data
docker compose down
```

`docker/docker-compose.gpu.yml` is an opt-in override that gives the Ollama container the GPU. `docker/test_db/` holds a disposable Postgres
for rehearsing database migrations (see `DEVELOPMENT.md`).

### Offline demo

The demo runs the whole agent on one machine with no tracking database: each conversation picks
its classifier (TF-IDF, mBERT, XLM-R or ByT5), and a page beside the chat shows what the graph ran
and decided.

| Piece | What |
|---|---|
| `scripts/build_demo_model_bundle.py` | copies each family's phase-four model, vocabularies and tokenizer files into `docker/artifacts/demo/` (reads the tracking database once, read-only) |
| `docker/docker-compose.demo.yml` | serves that bundle: one model service, a manifest per backend, loaded on demand (`MAX_RESIDENT_BACKENDS`) |
| `config.demo.yaml` | gateway settings: local mocks, the bundle's backends, native Ollama, System One mock in observe mode, `gateway.demo_trace` on |
| `app/static/demo.html` | the demo page: chat, trace (`GET /chat/{id}/trace`), classifier comparison (`POST /chat/compare`), dispatched ticket |
| `scripts/demo/stories.yaml`, `scripts/demo/record_demo.py` | scripted conversations played over HTTP; `--check` rehearses them, the recording replays in the page without a backend |

```bash
python scripts/build_demo_model_bundle.py --dry-run     # which runs, and whether each is local
python scripts/build_demo_model_bundle.py
cd docker && docker compose -f docker-compose.yml -f docker-compose.demo.yml up -d --build && python seed/seed.py && cd ..
ITSM_CONFIG=config.demo.yaml uvicorn app.main:app --host 127.0.0.1 --port 8000
python -m scripts.demo.record_demo --preflight          # every backend classifies one ticket
python -m scripts.demo.record_demo --check              # every story ends as expected
```

`seed/seed.py` reads `MONGO_URL` (`mongodb://root:example@localhost:27020/` for the compose mongo). To serve a
bundle kept outside `docker/artifacts/demo`, set `DEMO_BUNDLE_DIR` in `docker/.env` (relative to `docker/`). The demo
keeps the compose `ollama` container off (profile `cpu-ollama`) because a native Ollama owns port 11434, but
`docker/.env` still needs `OLLAMA_MODELS_HOST_DIR`, which the base file reads.

Then open `http://127.0.0.1:8000/chat-ui/demo.html`. A recording plays back from any static host
as `demo.html?replay=<recording.json>`. The trace and comparison endpoints expose every
session's state, so `gateway.demo_trace` stays off outside a local demo.

## Pre-trained models and results

The trained checkpoints and the MLflow store are not published. Phase four promotes each final
model as an MLflow `final_model` artefact, which `docker/model_service` serves.

The tables give macro-F1 on the test split: the mean of three replicates for each transformer,
and one fitted copy for TF-IDF. The baseline is uninformed. "Shared" is one encoder for all
targets, "specialists" is one encoder per target. A gap in a table is not by itself a shown
difference; the paired tests are reported in the thesis.

Helpdesk corpus (4,413 test tickets):

| Classifier         | Type | Priority | Queue |
|--------------------|-----:|---------:|------:|
| Baseline           | 0.25 |     0.33 |  0.10 |
| TF-IDF             | 0.85 |     0.66 |  0.64 |
| mBERT, shared      | 0.82 |     0.55 |  0.46 |
| XLM-R, shared      | 0.83 |     0.58 |  0.50 |
| ByT5, shared       | 0.79 |     0.44 |  0.32 |
| mBERT, specialists | 0.80 |     0.49 |  0.42 |
| XLM-R, specialists | 0.82 |     0.49 |  0.41 |
| ByT5, specialists  | 0.78 |     0.41 |  0.30 |

Bug reports (4,073 test reports; "pair" is product and component as one target):

| Classifier         | Product | Component | Pair | Severity |
|--------------------|--------:|----------:|-----:|---------:|
| Baseline           |    0.06 |      0.01 | 0.01 |     0.20 |
| TF-IDF             |    0.54 |      0.55 | 0.53 |     0.35 |
| mBERT, shared      |    0.60 |      0.52 | 0.50 |     0.33 |
| XLM-R, shared      |    0.58 |      0.53 | 0.51 |     0.29 |
| ByT5, shared       |    0.57 |      0.47 | 0.45 |     0.30 |
| mBERT, specialists |    0.55 |      0.51 | 0.49 |     0.28 |
| XLM-R, specialists |    0.56 |      0.52 | 0.50 |     0.29 |
| ByT5, specialists  |    0.53 |      0.43 | 0.41 |     0.27 |

## Testing

```bash
python -m tests.suite                 # unit tests + benchmarks + coverage (gate: 80%)
python -m tests.suite --no-bench --no-cov
pytest tests/ -m "not benchmark"
```

The suite reads `config.yaml` when it is imported, so create it from `config.yaml.example`
first. Some tests need services and skip without them:

| Marker | Needs |
|---|---|
| `requires_mongo` | the compose `mongo` service on port 27020 |
| `requires_postgres` | a non-production Postgres (`docker/test_db`) |
| `integration` | the live mocks plus the gateway |

The Bruno collection in `tests/bruno/itsm-gateway/` covers every gateway route. Run it with
`scripts/run_bruno.sh`, or with `BRUNO=1` through `tests/integration/test_bruno_contracts.py`.

`tests/README_TESTS.md` describes the layout, the conventions (fail-complete tests, benchmark
names, fixture placement) and how to run the suite.

## Development

`DEVELOPMENT.md` covers formatting, linting and type checks, the CI workflow, the environment
and lock files, the test database and the MLflow migration tool.

## Status and known gaps

Implemented:

- the full HPO pipeline for all three architectures and four families, including phase four,
  seed replicates and checkpoint promotion;
- the statistics engines and advisor notebooks;
- significance testing, soft voting, raw-test robustness, latency, footprint and VRAM reporting;
- the agent with closed questions, self-help, approval, manual submission, routing check,
  translation, feedback log and retraining exports;
- the model service, the mock stack and the agent KPI harness;
- the System One observation mode and the System One benchmark.

Not covered:

- **Live ITSM instance.** The integration is validated against the mocks, which follow the
  interface specifications, and not against a live instance.
- **Knowledge retrieval.** Out of scope: the agent defines the interface, and the mocks answer it.
- **Voice.** Input and output are anticipated in `agent/voice.py` but not implemented.
- **Italian.** Neither corpus contains it.
- **Subword + ByT5 ensemble.** Such an ensemble trains, but cannot be served live, because the
  models use different tokenisers and would not fit on one 6 GB GPU together.
- **Clean clone.** The test suite needs a local `config.yaml` (see [Testing](#testing)).

## Code references

| Topic | Where |
|---|---|
| Corpus specs and heads | `src/config/etl.py::CORPUS_SPECS` |
| Hyperparameter registry | `src/schema/hp_registry.py::HP_REGISTRY` |
| Search-space sampling | `src/hpo/hpo_search_space.py` |
| Stage vocabulary and metric names | `src/schema/mlflow_naming.py` |
| MLflow logging and loading | `src/tracking/mlflow_logging.py`, `src/tracking/mlflow_db.py`, `src/tracking/trial_frames.py` |
| Checkpoint layout | `src/schema/checkpoint_layout.py` |
| Trial contract | `src/schema/trial_request.py` |
| `/predict` contract | `docker/model_service/model_manifest.py`, `docker/model_service/app.py` |
| HPO statistics engines | `src/evaluation/hpo_report.py`, `src/evaluation/hpo_bayes.py`, `src/evaluation/hpo_cohort.py` |
| Agent graph and nodes | `agent/graph.py`, `agent/nodes.py`, `agent/ticket_nodes.py`, `agent/state.py` |
| Agent constants and wording | `agent/settings.py`, `agent/prompts.py` |
| Agent description, questions and routing | `agent/description.py`, `agent/questions.py`, `agent/routing.py` |

## Citation and rights

This code accompanies a thesis that is in preparation; citation details will follow at
submission.

No licence is granted. All rights are reserved, and the code is published for review and
reference only. For any other use, contact the author through GitHub
([slinkyness](https://github.com/slinkyness)).

The corpora stay under their own terms: the Kaggle dataset under its published licence, and the
Bugzilla reports under the Linux kernel Bugzilla's terms.
