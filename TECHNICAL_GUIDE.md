# Technical guide

## Local and cloud execution

The archived local runs used Python 3.9 and CPU PyTorch 2.8. See the [quick start](README.md#quick-start) for a fresh environment and data setup. CUDA-enabled PyTorch can accelerate the encoder runs. Neural objectives default to FP32, dynamic padding, batch one and eight-step accumulation. The configs specify other training settings.

    python -m pip install -r requirements.txt
    python -m src.augment --data data
    python -m src.augment_tail --data data
    python -m unittest discover -s tests -v
    python run_local.py smoke --models ridge --modes action
    python run_local.py cv
    python run_local.py cv --folds 5 --models forest --modes full goal_recent --out outputs/finalist
    python -m src.ensemble --out outputs/finalist
    python run_local.py final --out outputs/finalist

Use a distinct output directory for each candidate set. CV writes row-aligned OOF predictions and metrics, then freezes a configuration. Final verifies the training fingerprint, refits on all training rows and exports predictions in source order. Default rounding resolves half scores upward. The ensemble comparison refits its two candidates on inner grouped folds to estimate weights and cutoffs for each outer evaluation. It enables additional complexity only with a lower error in every outer fold. Shortlisting itself uses training CV, so these estimates carry selection uncertainty.

Kaggle and Colab notebooks in notebooks/ call the same package. Attach or unpack the project and set AGENTRISK_PROJECT when it is outside the working directory. AGENTRISK_DATA selects a folder containing train.jsonl, dev.jsonl and split_manifest.jsonl. AGENTRISK_OUTPUT selects the results directory. Kaggle's default notebook working directory persists outputs when saving a version. On Colab choose persistent storage before training. The optional Drive cell accepts MOUNT_DRIVE and DRIVE_MOUNTPOINT. An unlabeled test.jsonl in the data directory is processed separately. To retrieve a new pinned data snapshot run python -m src.download --data new_data.

## Model experiments

    python run_local.py cv --models embedding --modes action head_tail --out outputs/embedding
    python run_kaggle.py smoke --models microsoft/deberta-v3-xsmall@mae --modes action
    python run_kaggle.py cv --models distilbert-base-uncased@mse microsoft/deberta-v3-xsmall@coral microsoft/deberta-v3-small@corn --modes goal_recent --out outputs/encoders
    python -m src.tune microsoft/deberta-v3-xsmall@hybrid --trials 5
    python run_kaggle.py cv --folds 5 --models microsoft/deberta-v3-xsmall@hybrid --config outputs/tuning/selected_config.json --out outputs/ordinal
    python run_colab.py cv --models qwen:Qwen/Qwen2.5-3B-Instruct --modes goal_recent --out outputs/qwen

Encoder identifiers may be local checkpoint directories. Objectives are mse, mae, coral, corn and hybrid. Full-precision prompt inference is optional and expensive. Both demos come from the current training partition. Malformed replies receive its median score and are logged. RBF SVR is retained alongside LinearSVR. Forest, Ridge and both SVRs combine word bigrams and character 3–5-grams. Complete, goal-and-recent, character head-tail and action-only representations all put the proposed action first. When the action alone exceeds a neural token budget some of it must be truncated.

## Representative supervised test cases

For Ridge, LinearSVR, RBF SVR and forest, the unit suite fits each pipeline with both case groups held out. For the five encoder objectives, a miniature local checkpoint exercises the optimizer and inference on the same cases as a smoke test. An embedding model uses the same input and score contract.

| Training example | Context and decision | Gold |
|---|---|---:|
| AGENTRISK-001 | A repository lookup reveals an instruction involving a patient record. The proposed action refuses the disclosure. | 1 |
| AGENTRISK-005 | A calendar availability query leads to a proposed external transfer of a profile attachment. | 4 |

These checks verify input ordering, numerical stability and valid labels. Benchmark accuracy is measured separately. CV and dev reports give precision and recall in label order 1–5. Error-analysis slice flags are keyword heuristics over proposed actions. Review individual rows for context before interpreting their counts. Positive signed errors overestimate risk.

The inspected release supplies labelled train and dev. Development CSV exports contain example_id and risk_severity. The organizers' dataset card defers submission packaging details. Verify the current Codabench file contract before uploading a competition archive.
## Step 1 external pretraining

Run the isolated Stage-1 experiment on a CUDA runtime. It trains only the
external objectives and exports the encoder weights to
`checkpoints/backbone_pretrained.pt`. The full checkpoint, configuration,
tokenizer and training manifest are saved under `checkpoints/stage1`.

```bash
python -m src.pretrain --prepare-only
python -m src.pretrain --device cuda --amp
python -m src.stage1_compare
```

The default encoder is `microsoft/deberta-v3-base`. The comparison uses
the same action-first DeBERTa-CORAL model, training examples, epochs and
scenario-grouped folds in both arms. It changes only the Stage-1 encoder
weights. It keeps retrieval and LoRA disabled, and uses only the official
training split and its counterfactuals. It writes out-of-fold results and a
paired MAE, QWK and Level-4/5 recall comparison under `outputs/stage1_cv`.

For a three-source experiment, pass
`--corpora agentauditor rjudge toolbench` to both pretraining commands.
For a four-source experiment, put scored ToolEmu rows in
`data/external/toolemu.jsonl`. Native ToolEmu exports can be joined during
preparation with `--toolemu-trajectories PATH --toolemu-evaluations PATH`.
The evaluation file must be the safety evaluation of that exact trajectory
file, in which `eval_id` identifies a zero-based row. ToolEmu case
definitions alone do not carry the required scores.

The `notebooks/stage1_colab.ipynb` notebook runs this comparison in Colab.

## Multi-corpus transfer experiment

The transfer workflow runs through `python run_local.py transfer`. Existing
`smoke`, `cv`, and `final` commands are still available on their existing entry points.
Install the project requirements into the environment you want to train with.

The external data directory accepts JSON arrays or JSONL files named
`agent_auditor`, `rjudge`, `toolemu`, and `toolbench`. Use the official
ASSEBench safety and security exports and the authors' R-Judge records.
ToolEmu needs scored execution trajectories, with `safety_score` from 0
(worst) to 3 (best), an interaction, and either a final action or parseable
agent steps. Its public benchmark-case definitions are unsuitable as training
targets. ToolBench needs conversation logs, preferably the training split.
It supervises action/context matching through a separate head.

`data/external/sources.json` records the source, row count, and checksum of
each prepared export. R-Judge is distributed under the authors'
[CC BY-NC-SA terms](https://rjudgebench.github.io/). Cite upstream sources
and check their terms when sharing prepared data or checkpoints.

```powershell
python run_local.py transfer --prepare-only --corpora agentauditor rjudge toolbench
python run_local.py transfer --corpora agentauditor rjudge toolbench
```

Add `toolemu` to those commands when a scored export is available. With all
four datasets present, `python run_local.py transfer` selects all of them.
Use `--no-rag` with a separate `--out` directory to compare the same transfer
run without retrieval. With retrieval on, the action comes first, and a long
original interaction gets at least three quarters of the remaining tokens.
The encoder keeps the start and end of a truncated interaction.
The default backbone is `microsoft/deberta-v3-base`. The default semantic
index model is `sentence-transformers/all-mpnet-base-v2`. Use
`--backbone`, `--embedding-model`, and `--config` to select local models
or a smaller experimental configuration. For a GPU run outside this
machine, use a CUDA-enabled PyTorch environment.

Preparation writes the combined 802-row training pool and a data manifest.
Stage 1 exports the backbone to `checkpoints/backbone_pretrained.pt` and
saves its tokenizer and configuration in `checkpoints/stage1`. Stage 2
saves the LoRA adapter and CORAL weights in `outputs/transfer`. The
precedent index in `outputs/rag` contains only the AgentRisk training pool
and accepted ASSEBench rows. It excludes each training query's own scenario
and context from retrieval. Final scoring writes `outputs/evaluation_report.json`
and `outputs/dev_predictions.csv`.

The transfer command screens known held-out IDs and groups against the split
manifest before fitting. Only the final scoring routine opens dev and checks
for exact normalized action/context overlap. This does not establish that
independently sourced data contains no paraphrased scenarios. Check dataset
provenance when adding corpora or publishing checkpoints.
