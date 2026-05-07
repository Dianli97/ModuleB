# Classifier-preserving pre-alignment (Module B)

Training code for the plug-in module **B** used with a **frozen** classifier **A**. Classifier **A** is not trained here; supply a compatible checkpoint when training stage **B2H**.

## Data

Windows are loaded as sequences by `EMGTemporalDataset` / `create_manual_dataloader` in `dataloader.py`: `sequence_length=3`, `output_position=1`, each frame shape `(C, L)` with `C=8`, `L=100`.

## Order

1. **B1** — `B_train_v4.py`: train **F**, **C**, and domain discriminator **D** (CDAN-style alternating updates) on labeled source days and unlabeled adaptation days. Outputs `netb1_f_best.pth` and `checkpoint_best.pth` under `save_dir`.
2. **B2H** — `B2_train.py`: train residual projector **P** with **A**, **F**, and **C** frozen. Set `f_checkpoint_path`, `fc_checkpoint_path`, and `model_a_ckpt` on `TrainingConfigB2`. Outputs `netb2_g_best.pth` under `save_dir`.

Inference: for each window, compute `z=F(x)`, `p̂=C(z)`, `x_aligned = x + P(x,z,p̂)`, then `y = A(x_aligned)`.

## Hyperparameters (aligned with `subject_wise_full_eval_6_temporal.py`)

**B1** (`TrainingConfigV4`): `batch_size=64`, `epochs=10`, `lr_f=lr_c=lr_d=1e-3`, `weight_decay=1e-4`, `lambda_domain=2.0`, `n_critic=3`, `grl_max_lambda=1.3`, `grl_alpha=10.0`, `warmup_epochs=5`, `d_pretrain_epochs=5`, `dropout=0.3`, `d_hidden_dim=640`, `seq_len=3`, `use_sequence=True`, `num_classes` matches labels (e.g. 6), `in_channels=8`.

**B2H** (`TrainingConfigB2`): `batch_size=64`, `num_epochs=10`, `lr_g=1e-3`, `lr_d=1e-4`, `lr_f=5e-4`, `weight_decay=1e-5`, `grad_clip=5.0`, `lambda_rec=1.0`, `lambda_mmd=0.5`, `lambda_adv=0.0`, `lambda_a_ce=2.0`, `lambda_identity=0.1`, `identity_loss_type="mse"`, `identity_warmup_epochs=3`, `lambda_proto=0`, `lambda_latent_adv=0.0`, `use_cdan_latent=True`, `projector_dropout=0.1`, `projector_input_noise_std=0.02`, `latent_discriminator_hidden_dim=512`, `sequence_length=3`, `output_position=1`, `model_type="dilated"`, `num_classes` consistent with **A**/**B1**.

## Files in this folder

- `B_train_v4.py` — B1 trainer (`AlternatingTrainer`).
- `B2_train.py` — B2H projector trainer (`B2Trainer`, `TrainingConfigB2`).
- `dataloader.py` — temporal EMG loading and domain splits.
- `CNN_model.py` — **A** architecture (`I2CNet`; `model_type` `simple` or `dilated`).

