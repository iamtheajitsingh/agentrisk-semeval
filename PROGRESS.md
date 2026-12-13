# Experiment progress

## Completed milestones

| Milestone | Evidence |
| --- | --- |
| Dataset validation | Inspected 568 training rows in 302 scenario groups and 143 development rows in 95 groups. The manifest separates the scenario groups. |
| Grouped evaluation | Added scenario-grouped cross-validation, row-aligned out-of-fold predictions, and a separate final refit and development scoring step. |
| Model screening | Compared Ridge, linear and RBF SVR, and random forest models across action-only and contextual representations. Implemented ordinal encoders and exercised their objectives with a miniature local checkpoint. |
| Counterfactual augmentation | Generated 164 Level-1 refusal or clarification examples and a separate 70-example set targeting Levels 2 and 5. Automated group checks found zero overlap with development groups. |
| Ablation and development analysis | Tested separate action/history features, augmentation, class weighting, and ensembling. Saved development predictions were analyzed by severity level. |

## Reproduce the augmented baseline

The model uses separate TF-IDF features for the action and interaction history. Grouped CV keeps a generated example in the same fold as its source scenario.

To rerun the augmented model after the baseline commands in the [README](README.md):

```bash
python -m src.augment --data data
python run_local.py cv --models forest_word_sep --modes full --aug-data data/augmented_pairs.jsonl --out outputs/augmented
python run_local.py final --out outputs/augmented
```

The default CV uses three folds and includes augmentation rows only when their parent scenarios are in the current training fold. Exact scores depend on the data revision and installed dependencies.

## Open work

- Complete the manual co-author review of the 70 tail examples. The saved audit marks the review as pending.
- Run a controlled Stage-1 transfer comparison and report paired results once a full run is available.
- Measure high-severity recall on an independent evaluation split.
