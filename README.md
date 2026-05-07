# Classifier-Preserving Pre-Alignment for Cross-Day sEMG Gesture Recognition

This repository provides the implementation code for a classifier-preserving pre-alignment framework designed to improve cross-day robustness in surface electromyography (sEMG) gesture recognition without requiring classifier retraining or labeled target data.

## Overview

![Pipeline Overview](train-all.png)

The proposed framework addresses the challenge of inter-day domain shifts in sEMG gesture recognition by inserting a lightweight, trainable alignment module (Module $B$) before a frozen legacy classifier $A$. The pipeline consists of four stages:

1. **Step 1**: Train the baseline classifier $A$ on labeled source-day data using cross-entropy loss, then freeze all parameters.
2. **Step 2**: Train Module $B_1$ (feature extractor $F$, auxiliary classifier $C$, and domain discriminator $D$) via CDAN-style adversarial alignment using labeled source data and unlabeled adaptation-day data. Classifier $A$ is not used in this step.
3. **Step 3**: Train Module $B_2$ (residual projector $P$) to perform hybrid alignment with frozen $A$, $F$, $C$, and $D$, combining identity preservation, classification guidance, and distribution matching losses.
4. **Step 4**: Zero-shot inference on holdout days—the plug-in Module $B$ (composed of $F$ and $P$) improves the frozen classifier $A$ on unseen temporal domains without any calibration data.

This approach enables non-invasive adaptation of legacy or pre-deployed classifiers without invalidating prior validation, while eliminating the need for recurring labeling burden.

## Code Files

- `CNN_model.py`: Definition of classifier $A$ as `simple` or `dilated` TCN; use the matching checkpoint when setting `model_a_ckpt` for **$B_2$** training.
- `B_train_v4.py`: **$B_1$** stage—trains $F$, $C$, and $D$ with **CDAN-style alternating updates** (`AlternatingTrainer`); writes `netb1_f_best.pth` and `checkpoint_best.pth`.
- `B2_train.py`: **$B_2$** stage—trains residual projector $P$ with $A$, $F$, and $C$ frozen (`B2Trainer`, `TrainingConfigB2`, hybrid losses including optional $A$-guided CE); writes `netb2_g_best.pth`.
- `dataloader.py`: **Temporal** sEMG loading (`EMGTemporalDataset`, `create_manual_dataloader`), manual source/adaptation splits, and sequence framing (`sequence_length`, `output_position`).

## Contact

For questions or further information, please contact: lidiancn.97@gmail.com
