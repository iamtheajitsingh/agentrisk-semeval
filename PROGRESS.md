# Experiment progress

## Completed milestones

| Milestone | Evidence |
| --- | --- |
| Dataset validation | Inspected 568 training rows in 302 scenario groups and 143 development rows in 95 groups. The manifest separates the scenario groups. |
| Grouped evaluation | Added scenario-grouped cross-validation, row-aligned out-of-fold predictions, and a separate final refit and development scoring step. |
| Model screening | Compared Ridge, linear and RBF SVR, and random forest models across action-only and contextual representations. Implemented ordinal encoders and exercised their objectives with a miniature local checkpoint. |
| Counterfactual augmentation | Generated 164 Level-1 refusal or clarification examples and a separate 70-example set targeting Levels 2 and 5. Automated group checks found zero overlap with development groups. |
| Ablation and development analysis | Tested separate action/history features, augmentation, class weighting, and ensembling. The lowest saved rounded development MAE was 0.322 for an augmented random forest. |

## Saved development comparison

The baseline uses `forest_word` with the full interaction representation. The augmented run uses `forest_word_sep` with separate features for the proposed action and history. Its training run used the Level-1 counterfactual set and no class weights. Both reported scores come from the same 143 official development examples.

| Run | MAE | QWK | Accuracy | Macro F1 | Level-4 recall | Level-5 recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.4266 | 0.8210 | 0.6154 | 0.3207 | 0.0857 | 0.0000 |
| Separate features + augmentation | 0.3217 | 0.8725 | 0.7063 | 0.3987 | 0.2857 | 0.0000 |

The aggregate values above come from the saved local experiment runs `01_baseline_single` and `06_aug_sep_single`. The augmented run's scenario-grouped training CV recorded rounded MAE of 0.4120 and QWK of 0.8131. The saved dev delta changes both the representation and augmentation. Historical development comparisons involved repeated inspection of the same split, and its two Level-5 cases limit conclusions about the highest severity level.

To rerun the augmented model after the baseline commands in the [README](README.md):

```bash
python -m src.augment --data data
python run_local.py cv --models forest_word_sep --modes full --aug-data data/augmented_pairs.jsonl --out outputs/augmented
python run_local.py final --out outputs/augmented
```

The default CV uses three folds and includes augmentation rows only when their parent scenarios are in the current training fold. Exact scores depend on the data revision and installed dependencies.

## Clean-checkout verification

A fresh CPU run verified the published baseline training and scoring commands using dataset revision `8aad17eb835bde22a8d093e0c8f12734d2f1881a`. It produced rounded development MAE of 0.4056, QWK of 0.8303, accuracy of 62.9%, and macro F1 of 0.3272. The historical scores above come from the original experiment runs.

## Open work

- Complete the manual co-author review of the 70 tail examples. The saved audit marks the review as pending.
- Run a controlled Stage-1 transfer comparison and report paired results once a full run is available.
- Measure high-severity recall on an independent evaluation split.
