# AgentRisk | SemEval 2027

A research implementation for **SemEval 2027 Task 10, AgentRisk Subtask 1**. Given a proposed assistant action and its conversation history, the model predicts risk severity on an ordinal scale from 1 to 5. The pipeline scores action text offline and produces benchmark predictions.

## Results

Saved results from the historical runs on the 143 labeled development examples.

| Configuration | Rounded MAE ↓ | Quadratic weighted kappa ↑ | Exact accuracy ↑ | Macro F1 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Word TF-IDF random forest baseline | 0.427 | 0.821 | 61.5% | 0.321 |
| Word TF-IDF random forest with separate action/history features and counterfactual augmentation | **0.322** | **0.872** | **70.6%** | **0.399** |

The second run reduced rounded MAE by 24.6% relative to the baseline. Both runs had zero recall for the two Level-5 development examples. Development scores were inspected across experiments. Independent test and competition leaderboard results are unavailable in the project records.

See the [experiment log](PROGRESS.md) for milestone status, evaluation details, and the commands behind the comparison.

## Quick start

Use Python 3.11 in a virtual environment. Run these commands from the repository root after activating the environment.

```bash
python -m pip install -r requirements.txt
python -m src.download --data data
python run_local.py smoke --data data --models ridge --modes action --out outputs/smoke
```

The downloader records the upstream dataset revision in `data/revision.txt`. Benchmark inputs come from the [official AgentRisk dataset](https://huggingface.co/datasets/AgentRisk/agentrisk-data-2027). The smoke run checks the CPU training path and writes run summaries into `outputs/smoke`.

For a full grouped baseline fit and development evaluation:

```bash
python run_local.py cv --models forest_word --modes full --out outputs/baseline
python run_local.py final --out outputs/baseline
```

For the full local test suite, first generate its two augmentation fixtures:

```bash
python -m src.augment --data data
python -m src.augment_tail --data data
python -m unittest discover -s tests -v
```

## Repository guide

| Path | Contents |
| --- | --- |
| [`src/`](src/) | Data validation, feature representation, training, ordinal heads, and scoring |
| [`configs/`](configs/) | Local, Colab, Kaggle, and smoke parameters |
| [`notebooks/`](notebooks/) | Cloud experiment entry points |
| [`tests/`](tests/) | Data integrity, model, and pipeline checks |
| [`TECHNICAL_GUIDE.md`](TECHNICAL_GUIDE.md) | Evaluation workflow, model families, and transfer-learning setup |
| [`audit.md`](audit.md) | Audit of the original prototype and its evaluation methodology |
| [`literature_review.md`](literature_review.md) | Related work |

Benchmark corpora, generated examples, weights, and per-example predictions are retrieved or generated locally. Follow the source terms for any data you use.
