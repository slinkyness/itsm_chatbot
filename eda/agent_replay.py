# LOCAL-ONLY: replays labelled tickets through the running agent and model service
# (`config.yaml`'s model.base_url). It needs that service and the agent package, so it is
# never exported to WASM and reads no eda/public/ data; run it with `marimo edit`.
import marimo

__generated_with = "0.23.9"
app = marimo.App(width="full", app_title="Agent Classification Replay")


@app.cell
def _():
    import os
    import sys
    from pathlib import Path

    import marimo as mo

    _project_root = Path(os.environ.get("PROJECT_ROOT", Path(__file__).parent.parent))
    sys.path.insert(0, str(_project_root))

    from agent.replay import replay_classification, sample_corpus_rows
    from src.config.app import cfg
    from src.config.model import CORPUS_ENSEMBLE_HEADS

    return CORPUS_ENSEMBLE_HEADS, cfg, mo, replay_classification, sample_corpus_rows


@app.cell
def _(cfg, mo):
    mo.md(f"""
    # Agent Classification Replay

    Feeds real labeled ticket text through `clarification_node ->
    classification_node` (`agent/replay.py`) and compares the model's
    prediction to the known ground-truth label — a manual sanity check that
    the deployed model + agent wiring agree with each other, **not** a
    substitute for `TF4Stage`/`SH4Stage`/`UH4Stage`'s own macro-F1 test-split
    evaluation.

    Currently pointed at: `{cfg.model.base_url}` (`config.yaml`'s
    `model.base_url` — populate `docker/model_service`'s manifest with the
    chosen winning MLflow run before this is meaningful; until then this will
    hit whatever is running there, mock or real).
    """)
    return


@app.cell
def _(CORPUS_ENSEMBLE_HEADS, mo):
    corpus_picker = mo.ui.dropdown(
        options=list(CORPUS_ENSEMBLE_HEADS.keys()), value="multi_lang", label="Corpus"
    )
    n_picker = mo.ui.slider(start=5, stop=100, step=5, value=20, label="Rows to sample")
    seed_picker = mo.ui.number(start=0, stop=10_000, step=1, value=0, label="Sample seed")
    mo.hstack([corpus_picker, n_picker, seed_picker])
    return corpus_picker, n_picker, seed_picker


@app.cell
def _(CORPUS_ENSEMBLE_HEADS, corpus_picker, mo):
    head_picker = mo.ui.dropdown(
        options=list(CORPUS_ENSEMBLE_HEADS[corpus_picker.value]),
        value=CORPUS_ENSEMBLE_HEADS[corpus_picker.value][0],
        label="Head to compare",
    )
    head_picker
    return (head_picker,)


@app.cell
def _(corpus_picker, head_picker, mo, n_picker, sample_corpus_rows, seed_picker):
    try:
        rows = sample_corpus_rows(
            corpus=corpus_picker.value,
            head=head_picker.value,
            n=n_picker.value,
            seed=int(seed_picker.value),
        )
        sample_error = None
    except (FileNotFoundError, ValueError) as exc:
        rows = []
        sample_error = str(exc)

    _status = (
        mo.callout(mo.md(f"**Could not sample rows:** {sample_error}"), kind="danger")
        if sample_error
        else mo.md(f"Sampled {len(rows)} row(s) from `{corpus_picker.value}` for head `{head_picker.value}`.")
    )
    _status
    return (rows,)


@app.cell
async def _(head_picker, mo, replay_classification, rows):
    _results = []
    for _row in rows:
        try:
            _predictions = await replay_classification(_row.text)
            _pred = _predictions.get(head_picker.value)
            _results.append(
                {
                    "text": _row.text[:80],
                    "true_label": _row.true_label,
                    "predicted_label": _pred.label if _pred else None,
                    "confidence": _pred.confidence if _pred else None,
                    "match": (_pred.label == _row.true_label) if _pred else False,
                }
            )
        except Exception as exc:  # pylint: disable=broad-except
            _results.append(
                {
                    "text": _row.text[:80],
                    "true_label": _row.true_label,
                    "predicted_label": f"ERROR: {exc}",
                    "confidence": None,
                    "match": False,
                }
            )

    _n_match = sum(1 for r in _results if r["match"])
    _summary = (
        mo.md(f"**{_n_match}/{len(_results)} matched** (informal — not a substitute for a real eval split)")
        if _results
        else mo.md("No rows to replay.")
    )
    mo.vstack([_summary, mo.ui.table(_results)])
    return


if __name__ == "__main__":
    app.run()
