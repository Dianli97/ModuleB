import os
import sys
import json
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils import spectral_norm


CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from dataloader import create_manual_dataloader
from CNN_model import I2CNet
from netb1 import FeatureExtractorF, ClassifierC


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class TrainingConfigB2:
    root_dir: str = r"C:\temp\re_dataset"
    source_subjects: List[str] = field(default_factory=lambda: ["LD"])
    target_subjects: List[str] = field(default_factory=lambda: ["LD"])
    source_days: Optional[List[str]] = field(default_factory=lambda: ["20251027"])
    target_days: Optional[List[str]] = field(default_factory=lambda: ["20251028", "20251029", "20251030"])
    subject_date_mapping: Optional[Dict[str, Dict[str, List[str]]]] = None
    target_sampling_fraction: float = 1.0
    target_date_sampling_fraction: Optional[Dict[str, float]] = None
    sequence_length: int = 3
    output_position: int = 1

    in_channels: int = 8
    window_size: int = 100
    latent_dim: int = 128
    num_classes: int = 6
    use_sequence: bool = True
    model_type: str = "dilated"
    normalize_inputs: bool = False

    batch_size: int = 64
    num_workers: int = 0
    pin_memory: bool = True
    seed: int = 42

    num_epochs: int = 10
    lr_g: float = 1e-3
    lr_d: float = 1e-4
    lr_f: float = 5e-4
    weight_decay: float = 1e-5
    grad_clip: float = 5.0
    unfreeze_f_epoch: Optional[int] = None
    lambda_a_ce: float = 2.0

    lambda_rec: float = 1.0
    lambda_mmd: float = 0.5
    lambda_adv: float = 0.0
    lambda_identity: float = 0.1
    identity_warmup_epochs: int = 3
    identity_loss_type: str = "mse"
    lambda_proto: float = 0.0
    lambda_latent_adv: float = 0.0
    prototype_momentum: float = 0.96
    proto_temperature: float = 0.1
    proto_loss_type: str = "l2"
    use_cdan_latent: bool = True

    mmd_bandwidths: List[float] = field(default_factory=lambda: [2.0, 5.0, 10.0, 20.0])

    save_dir: str = field(default_factory=lambda: str(CURRENT_DIR / "checkpoints_B2H"))
    save_every: int = 5
    log_every: int = 20

    fc_checkpoint_path: Optional[str] = None
    f_checkpoint_path: Optional[str] = None
    resume_path: Optional[str] = None
    model_a_ckpt: Optional[str] = None

    projector_hidden_dims: List[int] = field(default_factory=lambda: [512, 1024, 2048])
    projector_use_tanh: bool = False
    projector_dropout: float = 0.1
    projector_input_noise_std: float = 0.02
    latent_discriminator_hidden_dim: int = 512

    def to_dict(self) -> Dict:
        return asdict(self)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @property
    def total_epochs(self) -> int:
        return self.num_epochs


class ProjectorG(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        num_classes: int,
        seq_len: int,
        in_channels: int,
        window_size: int,
        hidden_dims: Optional[List[int]] = None,
        use_tanh: bool = False,
        dropout: float = 0.0,
        input_noise_std: float = 0.0,
        conditional_on_class: bool = True,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.seq_len = seq_len
        self.in_channels = in_channels
        self.window_size = window_size
        self.x_shape = (seq_len, in_channels, window_size)
        self.use_class_conditioning = conditional_on_class and num_classes > 0
        self.input_noise_std = input_noise_std
        self.output_activation = nn.Tanh() if use_tanh else None

        hidden_channels = 32
        self.hidden_channels = hidden_channels
        in_c = seq_len * in_channels

        self.conv_in = nn.Conv1d(in_c, hidden_channels, kernel_size=3, padding=1, bias=True)
        self.conv_mid = nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False)
        self.bn_mid = nn.BatchNorm1d(hidden_channels)
        self.conv_out = nn.Conv1d(hidden_channels, in_c, kernel_size=3, padding=1, bias=True)

        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()

        cond_dim = latent_dim + (num_classes if self.use_class_conditioning else 0)
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2 * hidden_channels),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        f: torch.Tensor,
        x: Optional[torch.Tensor] = None,
        class_logits: Optional[torch.Tensor] = None,
        class_probs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if x is None:
            raise ValueError("Projector requires original x for residual reconstruction")

        B, S, C, L = x.shape
        if (S, C, L) != self.x_shape:
            raise ValueError(f"Expected x shape (B,{self.x_shape}), got {x.shape}")

        if self.use_class_conditioning:
            if class_probs is None:
                if class_logits is None:
                    raise ValueError("Projector requires class_logits or class_probs")
                class_probs = torch.softmax(class_logits, dim=-1)
            cond = torch.cat([f, class_probs], dim=-1)
        else:
            cond = f

        if self.training and self.input_noise_std and self.input_noise_std > 0:
            cond = cond + torch.randn_like(cond) * self.input_noise_std

        cond_out = self.cond_mlp(cond)
        gamma, beta = torch.chunk(cond_out, chunks=2, dim=-1)

        x_flat = x.view(B, S * C, L)
        h = self.conv_in(x_flat)
        gamma = gamma.unsqueeze(-1)
        beta = beta.unsqueeze(-1)
        h = h * (1.0 + gamma) + beta
        h = self.relu(h)
        h = self.dropout(h)

        h_res = self.conv_mid(h)
        h_res = self.bn_mid(h_res)
        h_res = self.relu(h_res)
        h_res = self.dropout(h_res)
        h = h + h_res

        delta_flat = self.conv_out(h)
        if self.output_activation is not None:
            delta_flat = self.output_activation(delta_flat)

        delta = delta_flat.view(B, S, C, L)
        x_proj = x + delta
        return x_proj, delta


class RawDomainDiscriminator(nn.Module):

    def __init__(
        self,
        in_channels: int,
        window_size: int,
        seq_len: int,
        base_channels: int = 32,
    ):
        super().__init__()
        conv_in = in_channels * seq_len
        self.seq_len = seq_len
        self.in_channels = in_channels
        self.window_size = window_size

        self.feature = nn.Sequential(
            nn.Conv1d(conv_in, base_channels, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(base_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(base_channels, base_channels * 2, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(base_channels * 2, base_channels * 4, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(base_channels * 4, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, seq_len, C, T) -> (B, seq_len*C, T)
        bsz, seq_len, channels, timesteps = x.shape
        x = x.view(bsz, seq_len * channels, timesteps)
        feat = self.feature(x).view(bsz, -1)
        return self.fc(feat)


class LatentDomainDiscriminator(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Linear(input_dim, hidden_dim)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Linear(hidden_dim, hidden_dim)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Linear(hidden_dim, 1)),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def pairwise_squared_distances(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x_norm = (x ** 2).sum(dim=1, keepdim=True)
    y_norm = (y ** 2).sum(dim=1, keepdim=True)
    dist = x_norm + y_norm.transpose(0, 1) - 2.0 * x @ y.transpose(0, 1)
    return torch.clamp(dist, min=0.0)


def rbf_kernel(x: torch.Tensor, y: torch.Tensor, gamma: float) -> torch.Tensor:
    dist = pairwise_squared_distances(x, y)
    return torch.exp(-dist * gamma)


def compute_rbf_mmd(x: torch.Tensor, y: torch.Tensor, bandwidths: List[float]) -> torch.Tensor:
    if x is None or y is None or x.size(0) == 0 or y.size(0) == 0:
        device = x.device if x is not None else y.device
        return torch.tensor(0.0, device=device)
    x = x.view(x.size(0), -1)
    y = y.view(y.size(0), -1)
    xx = yy = xy = 0.0
    for bw in bandwidths:
        gamma = 1.0 / (2.0 * bw ** 2)
        k_xx = rbf_kernel(x, x, gamma)
        k_yy = rbf_kernel(y, y, gamma)
        k_xy = rbf_kernel(x, y, gamma)
        xx += k_xx.mean()
        yy += k_yy.mean()
        xy += k_xy.mean()
    num_kernels = len(bandwidths)
    mmd = (xx + yy - 2.0 * xy) / max(1, num_kernels)
    return torch.clamp(mmd, min=0.0)


class B2Trainer:

    def __init__(self, config: TrainingConfigB2):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.start_epoch = 0
        os.makedirs(config.save_dir, exist_ok=True)
        config.save(Path(config.save_dir) / "config_b2.json")
        self.key_idx = min(config.output_position, config.sequence_length - 1)

        self._init_models()
        self._init_prototypes()
        self._load_backbone_weights()
        self._init_model_a()
        self._init_optimizer()
        self.optimizer_F: Optional[optim.Optimizer] = None
        self._init_dataloader()
        self.history: Dict[str, List[float]] = {
            "epoch": [],
            "step": [],
            "loss_total_G": [],
            "loss_adv": [],
            "loss_mmd": [],
            "loss_identity": [],
            "loss_D": [],
            "dx_acc": [],
            "loss_latent_adv": [],
            "loss_proto": [],
            "loss_Dz": [],
            "dz_acc": [],
            "loss_ce": [],
        }
        self._global_step = 0
        self.best_metric = float("inf")
        self.best_model_path = None

        if config.resume_path:
            self._resume_from_checkpoint(config.resume_path)

    def _init_models(self) -> None:
        cfg = self.config
        self.F = FeatureExtractorF(
            in_channels=cfg.in_channels,
            latent_dim=cfg.latent_dim,
            seq_len=cfg.sequence_length,
            use_sequence=cfg.use_sequence,
        ).to(self.device)
        self.C = ClassifierC(
            latent_dim=cfg.latent_dim,
            num_classes=cfg.num_classes,
        ).to(self.device)
        self.G = ProjectorG(
            latent_dim=cfg.latent_dim,
            num_classes=cfg.num_classes,
            seq_len=cfg.sequence_length,
            in_channels=cfg.in_channels,
            window_size=cfg.window_size,
            hidden_dims=cfg.projector_hidden_dims,
            use_tanh=cfg.projector_use_tanh,
            dropout=cfg.projector_dropout,
            input_noise_std=cfg.projector_input_noise_std,
        ).to(self.device)
        self.Dx = RawDomainDiscriminator(
            in_channels=cfg.in_channels,
            window_size=cfg.window_size,
            seq_len=cfg.sequence_length,
        ).to(self.device)
        dz_input_dim = cfg.latent_dim * cfg.num_classes if cfg.use_cdan_latent else cfg.latent_dim
        self.Dz = LatentDomainDiscriminator(
            input_dim=dz_input_dim,
            hidden_dim=cfg.latent_discriminator_hidden_dim,
        ).to(self.device)

        self.F.eval()
        for param in self.F.parameters():
            param.requires_grad_(False)
        self.C.eval()
        for param in self.C.parameters():
            param.requires_grad_(False)

    def _init_model_a(self) -> None:
        self.model_a: Optional[I2CNet] = None
        self.ce_criterion: Optional[nn.Module] = None
        if self.config.lambda_a_ce <= 0:
            return
        if not self.config.model_a_ckpt:
            raise ValueError("lambda_a_ce > 0 but model_a_ckpt is not provided")
        self.model_a = self._load_model_a(self.config.model_a_ckpt)
        self.ce_criterion = nn.CrossEntropyLoss()
        self.model_a.eval()
        for param in self.model_a.parameters():
            param.requires_grad_(False)

    def _load_model_a(self, ckpt_path: str) -> I2CNet:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Model A weights not found: {ckpt_path}")
        model = I2CNet(
            in_planes=self.config.in_channels,
            num_classes=self.config.num_classes,
            model_type=self.config.model_type,
        ).to(self.device)
        checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state_dict, strict=False)
        print(f"[B2] Loaded Model A from {ckpt_path}")
        return model

    def _load_backbone_weights(self) -> None:
        cfg = self.config
        loaded_f = False
        loaded_c = False

        def _load_state(target_module: nn.Module, state_obj: Dict) -> None:
            target_module.load_state_dict(state_obj)

        if cfg.fc_checkpoint_path and os.path.exists(cfg.fc_checkpoint_path):
            checkpoint = torch.load(cfg.fc_checkpoint_path, map_location=self.device, weights_only=False)
            if "F" in checkpoint:
                _load_state(self.F, checkpoint["F"])
                loaded_f = True
            for key in ["C", "classifier", "classifier_state_dict"]:
                if key in checkpoint and hasattr(self, "C"):
                    _load_state(self.C, checkpoint[key])
                    loaded_c = True
                    break
            print(f"[B2] Loaded F/C from {cfg.fc_checkpoint_path}")

        if not loaded_f and cfg.f_checkpoint_path and os.path.exists(cfg.f_checkpoint_path):
            state = torch.load(cfg.f_checkpoint_path, map_location=self.device, weights_only=False)
            state_dict = state.get("model_state_dict", state)
            _load_state(self.F, state_dict)
            loaded_f = True
            print(f"[B2] Loaded F from {cfg.f_checkpoint_path}")

        if not loaded_f:
            raise FileNotFoundError("Failed to load frozen feature extractor F")
        if not loaded_c:
            print("[B2][Warning] Failed to load classifier head C weights, will use random initialized classifier to generate conditions.")

    def _init_optimizer(self) -> None:
        cfg = self.config
        self.optimizer = optim.AdamW(self.G.parameters(), lr=cfg.lr_g, weight_decay=cfg.weight_decay)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=cfg.total_epochs)
        self.optimizer_D = optim.Adam(self.Dx.parameters(), lr=cfg.lr_d, weight_decay=cfg.weight_decay)
        self.optimizer_Dz = optim.Adam(self.Dz.parameters(), lr=cfg.lr_d, weight_decay=cfg.weight_decay)
        self.bce = nn.BCEWithLogitsLoss()

    def _init_dataloader(self) -> None:
        cfg = self.config
        self.dataloader = create_manual_dataloader(
            root_dir=cfg.root_dir,
            source_subjects=cfg.source_subjects,
            target_subjects=cfg.target_subjects,
            source_days=cfg.source_days,
            target_days=cfg.target_days,
            subject_date_mapping=cfg.subject_date_mapping,
            batch_size=cfg.batch_size,
            sequence_length=cfg.sequence_length,
            output_position=cfg.output_position,
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory,
            seed=cfg.seed,
            use_balanced_sampler=True,
            target_sampling_fraction=cfg.target_sampling_fraction,
            target_date_sampling_fraction=cfg.target_date_sampling_fraction,
            normalize_inputs=cfg.normalize_inputs,
        )
        print(f"[B2] DataLoader initialized, total {len(self.dataloader)} batches")

    def _init_prototypes(self) -> None:
        cfg = self.config
        self.class_prototypes = torch.zeros(cfg.num_classes, cfg.latent_dim, device=self.device)
        self.prototype_counts = torch.zeros(cfg.num_classes, device=self.device)

    def _enable_f_training(self) -> None:
        if self.optimizer_F is not None:
            return
        for param in self.F.parameters():
            param.requires_grad_(True)
        self.F.train()
        self.optimizer_F = optim.AdamW(self.F.parameters(), lr=self.config.lr_f, weight_decay=self.config.weight_decay)

    def _maybe_unfreeze_f(self, epoch: int) -> None:
        cfg = self.config
        if cfg.unfreeze_f_epoch is None:
            return
        if epoch < cfg.unfreeze_f_epoch:
            return
        if self.optimizer_F is not None:
            return
        self._enable_f_training()
        print(f"[B2] Unfreezing F from epoch {epoch} with lr={cfg.lr_f} fine-tuning.")

    def _resume_from_checkpoint(self, path: str) -> None:
        if not os.path.exists(path):
            print(f"[B2] Resume path {path} does not exist, ignoring")
            return
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.G.load_state_dict(checkpoint["projector"])
        discriminator_state = checkpoint.get("discriminator")
        if discriminator_state is not None:
            self.Dx.load_state_dict(discriminator_state)
        latent_discriminator_state = checkpoint.get("latent_discriminator")
        if latent_discriminator_state is not None:
            try:
                self.Dz.load_state_dict(latent_discriminator_state)
            except RuntimeError:
                print("[B2][Warning] Dz state does not match current structure, re-initialized.")
        feature_extractor_state = checkpoint.get("feature_extractor")
        if feature_extractor_state is not None:
            self.F.load_state_dict(feature_extractor_state)
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        optimizer_d_state = checkpoint.get("optimizer_D")
        if optimizer_d_state is not None:
            self.optimizer_D.load_state_dict(optimizer_d_state)
        optimizer_dz_state = checkpoint.get("optimizer_Dz")
        if optimizer_dz_state is not None:
            self.optimizer_Dz.load_state_dict(optimizer_dz_state)
        optimizer_f_state = checkpoint.get("optimizer_F")
        if optimizer_f_state is not None:
            self._enable_f_training()
            self.optimizer_F.load_state_dict(optimizer_f_state)
        if "scheduler" in checkpoint and checkpoint["scheduler"] is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.history = checkpoint.get("history", self.history)
        self._global_step = len(self.history.get("step", []))
        self.start_epoch = checkpoint.get("epoch", 0)
        self.best_metric = checkpoint.get("best_metric", self.best_metric)
        self.best_model_path = checkpoint.get("best_model_path", self.best_model_path)
        if "class_prototypes" in checkpoint:
            self.class_prototypes = checkpoint["class_prototypes"].to(self.device)
        if "prototype_counts" in checkpoint:
            self.prototype_counts = checkpoint["prototype_counts"].to(self.device)
        print(f"[B2] Resumed from {path}, continuing from epoch {self.start_epoch + 1}")

    def _extract_batch(
        self, batch: Dict[str, torch.Tensor]
    ) -> (Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]):
        src_x = batch.get("source_sequences")
        tgt_x = batch.get("target_sequences")
        src_y = batch.get("source_labels")

        if src_x is not None:
            src_x = src_x.to(self.device, non_blocking=True).float()
        if tgt_x is not None:
            tgt_x = tgt_x.to(self.device, non_blocking=True).float()
        if src_y is not None:
            src_y = src_y.to(self.device, non_blocking=True)

        return src_x, src_y, tgt_x

    @staticmethod
    def _set_requires_grad(module: Optional[nn.Module], requires_grad: bool) -> None:
        if module is None:
            return
        for param in module.parameters():
            param.requires_grad_(requires_grad)

    @staticmethod
    def _compute_dx_accuracy(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> float:
        with torch.no_grad():
            real_correct = (real_logits > 0).float().mean()
            fake_correct = (fake_logits < 0).float().mean()
            return 0.5 * (real_correct + fake_correct).item()

    @staticmethod
    def _cdan_features(z: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if z is None or logits is None:
            raise ValueError("CDAN features requires both z and logits")
        probs = torch.softmax(logits, dim=-1)
        outer = torch.bmm(probs.unsqueeze(2), z.unsqueeze(1))
        return outer.view(z.size(0), -1)

    def _build_latent_features(self, z: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if not self.config.use_cdan_latent:
            return z
        return self._cdan_features(z, logits)

    def _update_prototypes(self, features: torch.Tensor, labels: Optional[torch.Tensor]) -> None:
        if labels is None:
            return
        if features is None or features.numel() == 0:
            return
        momentum = self.config.prototype_momentum
        for cls in labels.unique():
            cls_int = int(cls.item())
            mask = labels == cls
            if mask.sum() == 0:
                continue
            cls_feat = features[mask].mean(dim=0)
            if self.prototype_counts[cls_int] == 0:
                self.class_prototypes[cls_int] = cls_feat
            else:
                self.class_prototypes[cls_int] = (
                    momentum * self.class_prototypes[cls_int] + (1 - momentum) * cls_feat
                )
            self.prototype_counts[cls_int] += mask.sum()

    def _compute_proto_loss(self, z_hat_t: torch.Tensor, class_logits: torch.Tensor) -> torch.Tensor:
        if self.config.lambda_proto <= 0:
            return torch.tensor(0.0, device=self.device)
        valid_mask = self.prototype_counts > 0
        if not torch.any(valid_mask):
            return torch.tensor(0.0, device=self.device)
        prototypes = self.class_prototypes[valid_mask].detach()
        if self.config.proto_loss_type == "l2":
            probs = torch.softmax(class_logits[:, valid_mask], dim=-1)
            diff = z_hat_t.unsqueeze(1) - prototypes.unsqueeze(0)
            dist_sq = (diff ** 2).mean(dim=-1)
            weighted = (probs * dist_sq).sum(dim=1)
            return weighted.mean()
        logits_subset = class_logits[:, valid_mask]
        target_probs = torch.softmax(logits_subset, dim=-1)
        proj_logits = torch.matmul(z_hat_t, prototypes.t()) / max(1e-6, self.config.proto_temperature)
        log_probs = torch.log_softmax(proj_logits, dim=-1)
        loss = -(target_probs * log_probs).sum(dim=1).mean()
        return loss

    def _compute_identity_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mode = self.config.identity_loss_type
        if mode == "mse":
            return torch.mean((pred - target) ** 2)

        flat_pred = pred.reshape(pred.size(0), -1)    # (B, S*C*W)
        flat_target = target.reshape(target.size(0), -1)

        if mode == "cosine":
            return 1.0 - torch.nn.functional.cosine_similarity(flat_pred, flat_target, dim=1).mean()

        if mode == "pearson":
            pred_centered = flat_pred - flat_pred.mean(dim=1, keepdim=True)
            target_centered = flat_target - flat_target.mean(dim=1, keepdim=True)
            pred_norm = pred_centered / pred_centered.norm(dim=1, keepdim=True).clamp(min=1e-8)
            target_norm = target_centered / target_centered.norm(dim=1, keepdim=True).clamp(min=1e-8)
            return 1.0 - (pred_norm * target_norm).sum(dim=1).mean()

        raise ValueError(f"Unknown identity_loss_type: {mode}, options: mse / cosine / pearson")

    def _get_identity_weight(self, epoch: int) -> float:
        if self.config.lambda_identity <= 0:
            return 0.0
        if self.config.identity_warmup_epochs <= 0:
            return self.config.lambda_identity
        if epoch > self.config.identity_warmup_epochs:
            return 0.0
        warmup_ratio = 1.0 - (epoch - 1) / max(1, self.config.identity_warmup_epochs)
        return self.config.lambda_identity * warmup_ratio

    def _save_projector(self, path: str) -> None:
        torch.save(
            {
                "projector_state_dict": self.G.state_dict(),
                "latent_dim": self.config.latent_dim,
                "seq_len": self.config.sequence_length,
                "in_channels": self.config.in_channels,
                "window_size": self.config.window_size,
                "config": self.config.to_dict(),
            },
            path,
        )
        print(f"[B2] Projector weights saved to {path}")

    def _active_prototype_classes(self) -> int:
        if not hasattr(self, "prototype_counts"):
            return 0
        return int((self.prototype_counts > 0).sum().item())

    def _save_checkpoint(self, epoch: int) -> None:
        checkpoint = {
            "epoch": epoch,
            "projector": self.G.state_dict(),
            "discriminator": self.Dx.state_dict(),
             "latent_discriminator": self.Dz.state_dict(),
            "feature_extractor": self.F.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "optimizer_D": self.optimizer_D.state_dict(),
            "optimizer_Dz": self.optimizer_Dz.state_dict(),
            "optimizer_F": self.optimizer_F.state_dict() if self.optimizer_F is not None else None,
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "history": self.history,
            "best_metric": self.best_metric,
            "best_model_path": self.best_model_path,
            "class_prototypes": self.class_prototypes.detach().cpu(),
            "prototype_counts": self.prototype_counts.detach().cpu(),
        }
        path = Path(self.config.save_dir) / f"checkpoint_epoch_{epoch:03d}.pth"
        torch.save(checkpoint, path)
        print(f"[B2] Checkpoint saved: {path}")

    def _log_epoch(self, epoch: int, metrics: Dict[str, float]) -> None:
        print(
            f"[B2][Epoch {epoch:03d}] "
            f"G_Total:{metrics['loss_total_G']:.4f} "
            f"Adv:{metrics['loss_adv']:.4f} "
            f"MMD:{metrics['loss_mmd']:.4f} "
            f"Id:{metrics.get('loss_identity', 0.0):.4f} "
            f"Proto:{metrics.get('loss_proto', 0.0):.4f} "
            f"LatAdv:{metrics.get('loss_latent_adv', 0.0):.4f} "
            f"CE_A:{metrics.get('loss_ce', 0.0):.4f} "
            f"D:{metrics['loss_D']:.4f} "
            f"Dz:{metrics.get('loss_Dz', 0.0):.4f} "
            f"DxAcc:{metrics.get('dx_acc', 0.0):.3f} "
            f"DzAcc:{metrics.get('dz_acc', 0.0):.3f} "
            f"ProtoCls:{self._active_prototype_classes()}"
        )

    def _record_history(self, epoch: int, metrics: Dict[str, float]) -> None:
        self.history["epoch"].append(epoch)

    def _record_history_step(
        self,
        loss_total_G: float,
        loss_adv: float,
        loss_mmd: float,
        loss_identity: float,
        loss_D: float,
        dx_acc: float,
        loss_latent_adv: float,
        loss_proto: float,
        loss_Dz: float,
        dz_acc: float,
        loss_ce: float,
    ) -> None:
        self.history["step"].append(self._global_step)
        self.history["loss_total_G"].append(loss_total_G)
        self.history["loss_adv"].append(loss_adv)
        self.history["loss_mmd"].append(loss_mmd)
        self.history["loss_identity"].append(loss_identity)
        self.history["loss_D"].append(loss_D)
        self.history["dx_acc"].append(dx_acc)
        self.history["loss_latent_adv"].append(loss_latent_adv)
        self.history["loss_proto"].append(loss_proto)
        self.history["loss_Dz"].append(loss_Dz)
        self.history["dz_acc"].append(dz_acc)
        self.history["loss_ce"].append(loss_ce)
        self._global_step += 1

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.G.train()
        self.Dx.train()
        self.Dz.train()
        accumulators = {
            "loss_total_G": 0.0,
            "loss_adv": 0.0,
            "loss_mmd": 0.0,
            "loss_identity": 0.0,
            "loss_D": 0.0,
            "dx_acc": 0.0,
            "loss_latent_adv": 0.0,
            "loss_proto": 0.0,
            "loss_Dz": 0.0,
            "dz_acc": 0.0,
            "loss_ce": 0.0,
        }
        steps = 0

        for batch_idx, batch in enumerate(self.dataloader):
            src_x, src_y, tgt_x = self._extract_batch(batch)
            if (
                src_x is None
                or src_x.size(0) == 0
                or tgt_x is None
                or tgt_x.size(0) == 0
            ):
                continue

            with torch.no_grad():
                f_src = self.F(src_x)
                logits_src = self.C(f_src)
                f_tgt = self.F(tgt_x)
                logits_tgt = self.C(f_tgt)
            self._update_prototypes(f_src.detach(), src_y)

            self._set_requires_grad(self.Dx, True)
            self._set_requires_grad(self.Dz, True)
            with torch.no_grad():
                x_proj_t_for_d, _ = self.G(f_tgt, x=tgt_x, class_logits=logits_tgt)
                z_hat_t_for_d = self.F(x_proj_t_for_d)
                logits_proj_for_d = self.C(z_hat_t_for_d)

            real_logits = self.Dx(src_x)
            fake_logits = self.Dx(x_proj_t_for_d.detach())
            real_labels = torch.ones_like(real_logits)
            fake_labels = torch.zeros_like(fake_logits)
            loss_D = self.bce(real_logits, real_labels) + self.bce(fake_logits, fake_labels)

            self.optimizer_D.zero_grad()
            loss_D.backward()
            self.optimizer_D.step()
            dx_acc = self._compute_dx_accuracy(real_logits, fake_logits)

            real_latent_feat = self._build_latent_features(f_src.detach(), logits_src.detach())
            fake_latent_feat = self._build_latent_features(z_hat_t_for_d.detach(), logits_proj_for_d.detach())
            real_latent_logits = self.Dz(real_latent_feat)
            fake_latent_logits = self.Dz(fake_latent_feat)
            latent_real_labels = torch.ones_like(real_latent_logits)
            latent_fake_labels = torch.zeros_like(fake_latent_logits)
            loss_Dz = self.bce(real_latent_logits, latent_real_labels)
            loss_Dz += self.bce(fake_latent_logits, latent_fake_labels)
            self.optimizer_Dz.zero_grad()
            loss_Dz.backward()
            self.optimizer_Dz.step()
            dz_acc = self._compute_dx_accuracy(real_latent_logits, fake_latent_logits)

            self._set_requires_grad(self.Dx, False)
            self._set_requires_grad(self.Dz, False)
            x_proj_t, _ = self.G(f_tgt, x=tgt_x, class_logits=logits_tgt)
            z_hat_t = self.F(x_proj_t)
            logits_proj = self.C(z_hat_t)

            mmd_loss = compute_rbf_mmd(f_src.detach(), z_hat_t, self.config.mmd_bandwidths)
            fake_logits_for_g = self.Dx(x_proj_t)
            adv_loss = self.bce(fake_logits_for_g, torch.ones_like(fake_logits_for_g))
            latent_feat_for_g = self._build_latent_features(z_hat_t, logits_proj)
            latent_logits_for_g = self.Dz(latent_feat_for_g)
            latent_adv_loss = self.bce(latent_logits_for_g, torch.ones_like(latent_logits_for_g))
            proto_loss = self._compute_proto_loss(z_hat_t, logits_proj)
            
            identity_weight = self._get_identity_weight(epoch)
            need_src_proj = identity_weight > 0 or (self.model_a is not None and self.config.lambda_a_ce > 0)
            x_proj_src = None
            identity_loss = torch.tensor(0.0, device=self.device)
            
            if need_src_proj:
                x_proj_src, _ = self.G(f_src, x=src_x, class_logits=logits_src)
                if identity_weight > 0 and src_x is not None:
                    identity_loss = self._compute_identity_loss(x_proj_src, src_x)

            ce_loss = torch.tensor(0.0, device=self.device)
            if (
                self.model_a is not None
                and self.ce_criterion is not None
                and x_proj_src is not None
                and src_y is not None
            ):
                recon_key = x_proj_src[:, self.key_idx, :, :]
                logits_a = self.model_a(recon_key)
                ce_loss = self.ce_criterion(logits_a, src_y)

            total_loss_G = (
                self.config.lambda_adv * adv_loss
                + self.config.lambda_mmd * mmd_loss
                + identity_weight * identity_loss
                + self.config.lambda_latent_adv * latent_adv_loss
                + self.config.lambda_proto * proto_loss
                + self.config.lambda_a_ce * ce_loss
            )

            self.optimizer.zero_grad()
            if self.optimizer_F is not None:
                self.optimizer_F.zero_grad()
            total_loss_G.backward()
            if self.config.grad_clip and self.config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.G.parameters(), self.config.grad_clip)
                if self.optimizer_F is not None:
                    torch.nn.utils.clip_grad_norm_(self.F.parameters(), self.config.grad_clip)
            self.optimizer.step()
            if self.optimizer_F is not None:
                self.optimizer_F.step()
            self._set_requires_grad(self.Dx, True)

            accumulators["loss_total_G"] += total_loss_G.item()
            accumulators["loss_adv"] += adv_loss.item()
            accumulators["loss_mmd"] += mmd_loss.item()
            accumulators["loss_identity"] += identity_loss.item()
            accumulators["loss_D"] += loss_D.item()
            accumulators["dx_acc"] += dx_acc
            accumulators["loss_latent_adv"] += latent_adv_loss.item()
            accumulators["loss_proto"] += proto_loss.item()
            accumulators["loss_Dz"] += loss_Dz.item()
            accumulators["dz_acc"] += dz_acc
            accumulators["loss_ce"] += ce_loss.item()
            steps += 1
            self._record_history_step(
                total_loss_G.item(),
                adv_loss.item(),
                mmd_loss.item(),
                identity_loss.item(),
                loss_D.item(),
                dx_acc,
                latent_adv_loss.item(),
                proto_loss.item(),
                loss_Dz.item(),
                dz_acc,
                ce_loss.item(),
            )

            if (batch_idx + 1) % self.config.log_every == 0:
                print(
                    f"[B2][Epoch {epoch:03d}] "
                    f"Batch {batch_idx+1}/{len(self.dataloader)} "
                    f"G:{total_loss_G.item():.4f} "
                    f"Adv:{adv_loss.item():.4f} "
                    f"MMD:{mmd_loss.item():.4f} "
                    f"Id:{identity_loss.item():.4f} "
                    f"Proto:{proto_loss.item():.4f} "
                    f"CE:{ce_loss.item():.4f} "
                    f"D:{loss_D.item():.4f} "
                    f"DxAcc:{dx_acc:.3f} "
                    f"Dz:{loss_Dz.item():.4f} "
                    f"DzAcc:{dz_acc:.3f}"
                )

        if steps == 0:
            raise RuntimeError("DataLoader did not return any batch containing source/target samples.")

        metrics = {
            "loss_total_G": accumulators["loss_total_G"] / steps,
            "loss_adv": accumulators["loss_adv"] / steps,
            "loss_mmd": accumulators["loss_mmd"] / steps,
            "loss_identity": accumulators["loss_identity"] / steps,
            "loss_D": accumulators["loss_D"] / steps,
            "dx_acc": accumulators["dx_acc"] / steps,
            "loss_latent_adv": accumulators["loss_latent_adv"] / steps,
            "loss_proto": accumulators["loss_proto"] / steps,
            "loss_Dz": accumulators["loss_Dz"] / steps,
            "dz_acc": accumulators["dz_acc"] / steps,
            "loss_ce": accumulators["loss_ce"] / steps,
        }
        return metrics

    def train(self) -> Dict[str, List[float]]:
        total_epochs = self.config.total_epochs
        for epoch in range(self.start_epoch, total_epochs):
            self._maybe_unfreeze_f(epoch + 1)
            metrics = self.train_epoch(epoch + 1)
            self._log_epoch(epoch + 1, metrics)
            self._record_history(epoch + 1, metrics)

            if metrics["loss_total_G"] < self.best_metric:
                self.best_metric = metrics["loss_total_G"]
                best_path = Path(self.config.save_dir) / "netb2_g_best.pth"
                self._save_projector(str(best_path))
                self.best_model_path = str(best_path)

            if (epoch + 1) % self.config.save_every == 0:
                self._save_checkpoint(epoch + 1)

            self.scheduler.step()

        final_path = Path(self.config.save_dir) / "netb2_g.pth"
        self._save_projector(str(final_path))
        history_path = Path(self.config.save_dir) / "b2_training_history.json"
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2, ensure_ascii=False)
        print(f"[B2] Training completed, history recorded to {history_path}")
        print(f"[B2] Best model: {self.best_model_path}")
        return self.history


def main():
    config = TrainingConfigB2()
    set_seed(config.seed)
    trainer = B2Trainer(config)
    trainer.train()


if __name__ == "__main__":
    main()

