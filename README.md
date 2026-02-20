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

- **`CNN_model.py`**: Implements the baseline classifier $A$ (I2CNet) with both simple CNN and dilated TCN architectures.
- **`B_train_v4.py`**: Implements Stage B1 training, which learns the feature extractor $F$ and auxiliary classifier $C$ via CDAN-style adversarial alignment.
- **`B2_train.py`**: Implements Stage B2 training, which learns the residual projector $P$ for hybrid alignment with frozen components.
- **`dataloader.py`**: Provides data loading utilities for EMG temporal datasets, supporting manual domain specification for source/target splits.

## Data Format

See `data_format.md` for details on the expected data directory structure and file format.

## Requirements

See `requirements.txt` for required Python packages.

## Contact

For questions or further information, please contact: lidiancn.97@gmail.com
