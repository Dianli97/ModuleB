# B_train_v4.py
"""
正确的域对抗训练实现

关键修复：
- 使用交替训练策略，而不是同时更新
- 步骤1：训练D（正常训练，让D学会区分域）
- 步骤2：训练F（通过GRL，让F学会欺骗D）

之前的问题：
- D接收GRL处理后的特征 → D无法正常学习 → D变差而不是F变好
- 训练时D准确率~50%只是因为D被GRL"保护"了，F并没有真正学到域无关特征
"""

import os
import sys
from pathlib import Path
from datetime import datetime
import json
import random

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image, ImageDraw, ImageFont

from dataloader import create_manual_dataloader
from netb1 import FeatureExtractorF, ClassifierC, get_model_size
from loss import GradientReversalLayer
from snapshot_system.image_embed import save_image_with_metadata
from snapshot_system.metadata_manager import generate_metadata, save_metadata_json
from snapshot_system.snapshot_manager import create_snapshot

class LatentDomainDiscriminator(nn.Module):

    def __init__(self, input_dim=1024, hidden_dim=512, dropout=0.3, output_dim=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.BatchNorm1d(hidden_dim // 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout * 0.5),
            
            nn.Linear(hidden_dim // 4, hidden_dim // 8),
            nn.BatchNorm1d(hidden_dim // 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Linear(hidden_dim // 8, output_dim)
        )
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.net(x)


def build_conditional_features(
    features: torch.Tensor,
    logits: torch.Tensor = None,
    probs: torch.Tensor = None
) -> torch.Tensor:
    if probs is None:
        if logits is None:
            raise ValueError("Either logits or probs must be provided.")
        probs = F.softmax(logits, dim=1)
    batch_size = features.size(0)
    feat = features.unsqueeze(2)  # [B, f, 1]
    prob = probs.unsqueeze(1)     # [B, 1, C]
    outer = torch.bmm(feat, prob)  # [B, f, C]
    return outer.view(batch_size, -1)


class TrainingConfigV4:
    def __init__(self):
        self.root_dir = r"PATH_TO_YOUR_DATASET"
        self.source_subjects = ['SUBJECT1']
        self.target_subjects = ['SUBJECT1']
        self.source_days = ['DATE1']
        self.target_days = ['DATE2', 'DATE3', 'DATE4']
        self.target_sampling_fraction = 1.0
        self.target_date_sampling_fraction = {
            'DATE2': 1 / 3,
            'DATE3': 1 / 3,
            'DATE4': 1 / 3
        }
        
        self.in_channels = 8
        self.latent_dim = 128
        self.num_classes = 6
        self.seq_len = 3
        self.use_sequence = True
        self.dropout = 0.3
        self.d_hidden_dim = 640
        self.normalize_inputs = False
        
        self.batch_size = 64
        self.epochs = 10
        
        self.lr_f = 1e-3
        self.lr_c = 1e-3
        self.lr_d = 1e-3
        self.weight_decay = 1e-4
        
        self.lambda_domain = 2.0
        self.n_critic = 3
        
        self.grl_max_lambda = 1.3
        self.grl_alpha = 10.0
        
        self.warmup_epochs = 5
        self.d_pretrain_epochs = 5
        
        self.save_dir = str(CURRENT_DIR / "checkpoints_B1")
        self.save_every = 10
        self.log_every = 10
        
        self.seed = 42
    
    def to_dict(self):
        return {k: v for k, v in self.__dict__.items()}
    
    def save(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def get_grl_lambda(epoch, total_epochs, high=1.0, alpha=10.0):
    progress = epoch / total_epochs
    return high * (2.0 / (1.0 + np.exp(-alpha * progress)) - 1.0)

class AlternatingTrainer:
    def __init__(self, config: TrainingConfigV4):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        os.makedirs(config.save_dir, exist_ok=True)
        config.save(os.path.join(config.save_dir, 'config.json'))
        
        self._init_domain_mapping()
        self._init_models()
        self._init_optimizers()
        self._init_dataloader()
        
        self.criterion_cls = nn.CrossEntropyLoss()
        self.criterion_domain = nn.CrossEntropyLoss()
        
        self.history = {
            'epoch': [], 'cls_loss': [], 'domain_loss_d': [], 'domain_loss_f': [],
            'source_acc': [], 'd_domain_acc': [], 'd_src_acc': [], 'd_tgt_acc': [],
            'grl_lambda': []
        }
        
        self.best_score = float('inf')
        self.workspace_dir = CURRENT_DIR
        self.backup_dir = PROJECT_ROOT / "backup"
        self.results_dir = PROJECT_ROOT / "results"
        self.snapshot_context = None
        self.latest_artifact_paths = None
    
    def _init_domain_mapping(self):
        config = self.config
        domain_keys = set()
        
        subject_date_mapping = getattr(config, 'subject_date_mapping', None)
        if subject_date_mapping:
            for mapping in subject_date_mapping.values():
                for d in mapping.get('source', []):
                    domain_keys.add(f"source:{d}")
                for d in mapping.get('target', []):
                    domain_keys.add(f"target:{d}")
        else:
            for d in getattr(config, 'source_days', []) or []:
                domain_keys.add(f"source:{d}")
            for d in getattr(config, 'target_days', []) or []:
                domain_keys.add(f"target:{d}")
        
        if not domain_keys:
            domain_keys.update(["source", "target"])
        
        self.domain_keys = sorted(domain_keys)
        self.domain2id = {k: i for i, k in enumerate(self.domain_keys)}
        self.num_domains = len(self.domain_keys)
        print(f"Domain classes ({self.num_domains}): {self.domain_keys}")
    
    def _init_models(self):
        print("=" * 60)
        print("Initializing Models (Alternating Training)")
        print("=" * 60)
        
        config = self.config
        
        self.F = FeatureExtractorF(
            in_channels=config.in_channels,
            latent_dim=config.latent_dim,
            seq_len=config.seq_len,
            use_sequence=config.use_sequence,
            dropout=config.dropout
        ).to(self.device)
        
        self.C = ClassifierC(
            latent_dim=config.latent_dim,
            num_classes=config.num_classes,
            dropout=config.dropout
        ).to(self.device)
        
        self.D = LatentDomainDiscriminator(
            input_dim=config.latent_dim * config.num_classes,
            hidden_dim=config.d_hidden_dim,
            dropout=config.dropout,
            output_dim=self.num_domains
        ).to(self.device)
        
        self.grl = GradientReversalLayer(lambda_=1.0)
        
        print(f"F: {get_model_size(self.F)['total']:,} params")
        print(f"C: {get_model_size(self.C)['total']:,} params")
        print(f"D: {get_model_size(self.D)['total']:,} params")
    
    def _init_optimizers(self):
        config = self.config
        
        self.opt_fc = optim.Adam(
            list(self.F.parameters()) + list(self.C.parameters()),
            lr=config.lr_f,
            weight_decay=config.weight_decay
        )
        
        self.opt_d = optim.Adam(
            self.D.parameters(),
            lr=config.lr_d,
            weight_decay=config.weight_decay
        )
        
        self.sch_fc = optim.lr_scheduler.CosineAnnealingLR(self.opt_fc, T_max=config.epochs)
        self.sch_d = optim.lr_scheduler.CosineAnnealingLR(self.opt_d, T_max=config.epochs)
    
    def _init_dataloader(self):
        print("\nLoading Data...")
        config = self.config
        self.dataloader = create_manual_dataloader(
            root_dir=config.root_dir,
            source_subjects=config.source_subjects,
            target_subjects=config.target_subjects,
            source_days=config.source_days,
            target_days=config.target_days,
            batch_size=config.batch_size,
            sequence_length=config.seq_len,
            output_position=1,
            num_workers=0,
            pin_memory=True,
            seed=config.seed,
            use_balanced_sampler=True,
            target_sampling_fraction=getattr(config, 'target_sampling_fraction', 1.0),
            target_date_sampling_fraction=getattr(config, 'target_date_sampling_fraction', None),
            normalize_inputs=getattr(config, 'normalize_inputs', False),
            sampler_mode="domain_label"
        )
        print(f"DataLoader: {len(self.dataloader)} batches")
    
    def _build_domain_labels(self, batch_s: int, batch_t: int, batch: dict) -> torch.Tensor:
        labels = []
        src_meta = batch.get('source_metadata', []) or []
        tgt_meta = batch.get('target_metadata', []) or []
        
        for meta in src_meta:
            key = f"source:{meta.get('date')}"
            labels.append(self.domain2id.get(key, self.domain2id.get('source', 0)))
        
        for meta in tgt_meta:
            key = f"target:{meta.get('date')}"
            labels.append(self.domain2id.get(key, self.domain2id.get('target', 0)))
        
        if len(labels) != batch_s + batch_t:
            raise ValueError(f"Domain label size mismatch: labels={len(labels)}, expected={batch_s + batch_t}")
        
        return torch.tensor(labels, device=self.device, dtype=torch.long)
    
    def train_epoch(self, epoch, pretrain_d_only=False):
        self.F.eval()
        
        if pretrain_d_only:
            self.C.eval()
        else:
            self.C.train()
        self.D.train()
        
        config = self.config
        
        if pretrain_d_only:
            grl_lambda = 0.0
            train_f_domain = False
        elif epoch < config.warmup_epochs:
            warmup_progress = (epoch + 1) / config.warmup_epochs
            grl_lambda = 0.5 + 0.5 * warmup_progress * config.grl_max_lambda
            train_f_domain = True
        else:
            adjusted_epoch = epoch - config.warmup_epochs
            adjusted_total = config.epochs - config.warmup_epochs
            grl_lambda = get_grl_lambda(adjusted_epoch, adjusted_total, config.grl_max_lambda, config.grl_alpha)
            train_f_domain = True
        
        self.grl.set_lambda(grl_lambda)
        
        stats = {
            'cls': 0, 'd_loss': 0, 'f_domain_loss': 0,
            'src_correct': 0, 'src_total': 0,
            'd_correct': 0, 'd_total': 0,
            'd_src_correct': 0, 'd_src_total': 0,
            'd_tgt_correct': 0, 'd_tgt_total': 0
        }
        num_batches = 0
        
        for batch_idx, batch in enumerate(self.dataloader):
            if 'source_sequences' not in batch or 'target_sequences' not in batch:
                continue
            
            src_x = batch['source_sequences'].to(self.device)
            src_y = batch['source_labels'].to(self.device)
            tgt_x = batch['target_sequences'].to(self.device)
            
            batch_s, batch_t = src_x.size(0), tgt_x.size(0)
            
            all_domain = self._build_domain_labels(batch_s, batch_t, batch)
            
            with torch.no_grad():
                src_feat = self.F(src_x)
                tgt_feat = self.F(tgt_x)
                tgt_logits = self.C(tgt_feat)
                src_label_probs = torch.zeros(batch_s, config.num_classes, device=self.device)
                src_label_probs.scatter_(1, src_y.unsqueeze(1), 1.0)
                src_cond = build_conditional_features(src_feat, probs=src_label_probs)
                tgt_cond = build_conditional_features(tgt_feat, logits=tgt_logits)
            all_feat = torch.cat([src_cond, tgt_cond], dim=0)
            
            for _ in range(config.n_critic):
                self.opt_d.zero_grad()
                
                d_out = self.D(all_feat)
                d_loss = self.criterion_domain(d_out, all_domain)
                
                d_loss.backward()
                self.opt_d.step()
            
            with torch.no_grad():
                d_out_eval = self.D(all_feat)
                d_pred = torch.argmax(d_out_eval, dim=1)
                stats['d_correct'] += (d_pred == all_domain).sum().item()
                stats['d_total'] += batch_s + batch_t
                
                d_src_pred = d_pred[:batch_s]
                d_tgt_pred = d_pred[batch_s:]
                src_labels = all_domain[:batch_s]
                tgt_labels = all_domain[batch_s:]
                stats['d_src_correct'] += (d_src_pred == src_labels).sum().item()
                stats['d_src_total'] += batch_s
                stats['d_tgt_correct'] += (d_tgt_pred == tgt_labels).sum().item()
                stats['d_tgt_total'] += batch_t
            
            stats['d_loss'] += d_loss.item()
            
            if not pretrain_d_only:
                self.opt_fc.zero_grad()
                
                src_feat = self.F(src_x)
                tgt_feat = self.F(tgt_x)
                src_logits = self.C(src_feat)
                tgt_logits = self.C(tgt_feat)
                src_label_probs = torch.zeros(batch_s, self.config.num_classes, device=self.device)
                src_label_probs.scatter_(1, src_y.unsqueeze(1), 1.0)
                
                cls_loss = self.criterion_cls(src_logits, src_y)
                
                if train_f_domain and grl_lambda > 0:
                    src_cond = build_conditional_features(src_feat, probs=src_label_probs)
                    tgt_cond = build_conditional_features(tgt_feat, logits=tgt_logits)
                    all_feat = torch.cat([src_cond, tgt_cond], dim=0)
                    all_feat_grl = self.grl(all_feat)
                    d_out_for_f = self.D(all_feat_grl)
                    f_domain_loss = self.criterion_domain(d_out_for_f, all_domain)
                    total_loss = cls_loss + config.lambda_domain * f_domain_loss
                else:
                    f_domain_loss = torch.tensor(0.0, device=self.device)
                    total_loss = cls_loss
                
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.F.parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(self.C.parameters(), 1.0)
                self.opt_fc.step()
                
                stats['cls'] += cls_loss.item()
                stats['f_domain_loss'] += f_domain_loss.item() if isinstance(f_domain_loss, torch.Tensor) else f_domain_loss
                
                _, pred = src_logits.max(1)
                stats['src_correct'] += pred.eq(src_y).sum().item()
                stats['src_total'] += batch_s
            
            num_batches += 1
            
            if (batch_idx + 1) % config.log_every == 0:
                d_acc = 100.0 * stats['d_correct'] / stats['d_total'] if stats['d_total'] > 0 else 0
                if pretrain_d_only:
                    print(f"  Batch [{batch_idx+1}/{len(self.dataloader)}] "
                          f"D_loss:{d_loss.item():.3f} "
                          f"D_acc:{d_acc:.1f}%")
                else:
                    src_acc = 100.0 * stats['src_correct'] / stats['src_total'] if stats['src_total'] > 0 else 0
                    print(f"  Batch [{batch_idx+1}/{len(self.dataloader)}] "
                          f"Cls:{cls_loss.item():.3f} "
                          f"D_acc:{d_acc:.1f}% "
                          f"Src_acc:{src_acc:.1f}%")
        
        if num_batches == 0:
            return None
        
        if stats['src_total'] > 0:
            source_acc = 100.0 * stats['src_correct'] / stats['src_total']
            cls_loss_avg = stats['cls'] / num_batches
        else:
            source_acc = 0.0
            cls_loss_avg = 0.0
        
        return {
            'cls_loss': cls_loss_avg,
            'domain_loss_d': stats['d_loss'] / num_batches if num_batches > 0 else 0,
            'domain_loss_f': stats['f_domain_loss'] / num_batches if num_batches > 0 else 0,
            'source_acc': source_acc,
            'd_domain_acc': 100.0 * stats['d_correct'] / stats['d_total'] if stats['d_total'] > 0 else 0,
            'd_src_acc': 100.0 * stats['d_src_correct'] / stats['d_src_total'] if stats['d_src_total'] > 0 else 0,
            'd_tgt_acc': 100.0 * stats['d_tgt_correct'] / stats['d_tgt_total'] if stats['d_tgt_total'] > 0 else 0,
            'grl_lambda': grl_lambda
        }
    
    def save_checkpoint(self, epoch, is_best=False):
        config = self.config
        
        checkpoint = {
            'epoch': epoch,
            'F': self.F.state_dict(),
            'C': self.C.state_dict(),
            'D': self.D.state_dict(),
            'history': self.history,
            'config': config.to_dict()
        }
        
        if (epoch + 1) % config.save_every == 0:
            torch.save(checkpoint, os.path.join(config.save_dir, f'checkpoint_epoch_{epoch+1}.pth'))
        
        if is_best:
            torch.save(checkpoint, os.path.join(config.save_dir, 'checkpoint_best.pth'))
            torch.save({
                'model_state_dict': self.F.state_dict(),
                'model_type': 'FeatureExtractorF',
                'latent_dim': config.latent_dim,
                'in_channels': config.in_channels,
                'seq_len': config.seq_len,
                'use_sequence': config.use_sequence
            }, os.path.join(config.save_dir, 'netb1_f_best.pth'))
            print(f"  ✅ Best model saved!")
    
    def _latest_history_value(self, key):
        """Safely return the latest recorded value for a metric key."""
        values = self.history.get(key)
        return values[-1] if values else None

    def _collect_training_metrics(self):
        """Normalize the latest training metrics into a common schema."""
        return {
            'metrics_context': 'training',
            'total_epochs': len(self.history['epoch']),
            'source_acc': self._latest_history_value('source_acc'),
            'target_acc': self._latest_history_value('d_tgt_acc'),
            'domain_acc': self._latest_history_value('d_domain_acc'),
            'domain_acc_src': self._latest_history_value('d_src_acc'),
            'cls_loss': self._latest_history_value('cls_loss'),
            'domain_loss_d': self._latest_history_value('domain_loss_d'),
            'domain_loss_f': self._latest_history_value('domain_loss_f'),
            'grl_lambda': self._latest_history_value('grl_lambda'),
            'best_d_confusion': self.best_score,
        }

    def format_test_metrics(self, eval_results):
        """Convert domain test eval results into the standard metrics schema."""
        return {
            'metrics_context': 'domain_test',
            'domain_acc': eval_results.get('overall_acc'),
            'source_acc': eval_results.get('source_acc'),
            'target_acc': eval_results.get('target_acc'),
        }

    def _build_metrics_image(self, snapshot_version: str, metrics: dict) -> Image.Image:
        """Render a simple PNG summarising the provided metrics payload."""
        width, height = 1200, 600
        image = Image.new("RGB", (width, height), color=(14, 17, 36))
        draw = ImageDraw.Draw(image)
        try:
            title_font = ImageFont.truetype("arial.ttf", 36)
            body_font = ImageFont.truetype("arial.ttf", 26)
        except OSError:
            title_font = ImageFont.load_default()
            body_font = ImageFont.load_default()

        def format_value(value, suffix=""):
            if value is None:
                return "N/A"
            if isinstance(value, (int, float)):
                return f"{value:.2f}{suffix}"
            return str(value)

        context_label = metrics.get("metrics_context", "training").replace("_", " ").title()
        draw.text(
            (40, 30),
            f"Snapshot {snapshot_version} · {context_label}",
            fill=(245, 245, 245),
            font=title_font,
        )
        line_y = 120
        line_height = 40
        rows = [
            ("Classification Acc", metrics.get("cls_acc"), "%"),
            ("Cls Acc (Src)", metrics.get("source_cls_acc"), "%"),
            ("Cls Acc (Tgt)", metrics.get("target_cls_acc"), "%"),
            ("Source Accuracy", metrics.get("source_acc"), "%"),
            ("Target Accuracy", metrics.get("target_acc"), "%"),
            ("Domain Accuracy", metrics.get("domain_acc"), "%"),
            ("Domain Acc (Src)", metrics.get("domain_acc_src"), "%"),
            ("Classifier Loss", metrics.get("cls_loss"), ""),
            ("Domain Loss (D)", metrics.get("domain_loss_d"), ""),
            ("Domain Loss (F)", metrics.get("domain_loss_f"), ""),
            ("GRL Lambda", metrics.get("grl_lambda"), ""),
            ("Best D Confusion", metrics.get("best_d_confusion"), ""),
        ]
        for title, value, suffix in rows:
            if value is None:
                continue
            draw.text(
                (60, line_y),
                f"{title}: {format_value(value, suffix)}",
                fill=(220, 220, 230),
                font=body_font,
            )
            line_y += line_height
        return image

    def _ensure_snapshot_context(self):
        """Ensure a workspace snapshot exists and return its context."""
        if self.snapshot_context:
            return self.snapshot_context
        os.makedirs(self.results_dir, exist_ok=True)
        snapshot_version, snapshot_path = create_snapshot(
            str(self.workspace_dir),
            str(self.backup_dir),
        )
        print(f"[Snapshot] Saved as {snapshot_version}")
        self.snapshot_context = {
            "snapshot_version": snapshot_version,
            "snapshot_path": snapshot_path,
            "results_dir": str(self.results_dir),
        }
        return self.snapshot_context

    def export_results_artifacts(self, display_metrics=None):
        """
        Create metadata JSON + PNG using either training or external metrics.

        Args:
            display_metrics: Dict in normalized schema to render on the image.
        """
        snapshot = self._ensure_snapshot_context()
        training_metrics = self._collect_training_metrics()
        active_metrics = (display_metrics or {}).copy()
        if not active_metrics:
            active_metrics = training_metrics.copy()
        active_metrics.setdefault("metrics_context", "training")

        image_filename = f"metrics_summary_{snapshot['snapshot_version']}.png"
        metadata = generate_metadata(snapshot_version=snapshot["snapshot_version"])
        image = self._build_metrics_image(snapshot["snapshot_version"], active_metrics)
        image_path = save_image_with_metadata(
            image=image,
            metadata=metadata,
            results_dir=snapshot["results_dir"],
            filename=image_filename,
        )
        metadata_filename = f"{Path(image_filename).stem}_metadata.json"
        json_path = save_metadata_json(
            metadata=metadata,
            output_dir=snapshot["results_dir"],
            filename=metadata_filename,
        )
        self.latest_artifact_paths = {
            "image": image_path,
            "metadata": json_path,
        }
        print(f"[Metadata] Embedded into {Path(image_path).name}")
        print(f"[Metadata] JSON saved to {json_path}")

    def train(self, auto_finalize=True):
        config = self.config
        
        print(f"Device: {self.device}")
        start_time = datetime.now()
        
        print("\n" + "=" * 60)
        print(f"Phase 0: D Pretraining ({config.d_pretrain_epochs} epochs)")
        print("=" * 60)
        
        for pretrain_epoch in range(config.d_pretrain_epochs):
            metrics = self.train_epoch(pretrain_epoch, pretrain_d_only=True)
            if metrics:
                print(f"  D Pretrain Epoch [{pretrain_epoch+1}/{config.d_pretrain_epochs}] "
                      f"D_Loss: {metrics['domain_loss_d']:.4f} "
                      f"D_Acc: {metrics['d_domain_acc']:.2f}% "
                      f"(Src:{metrics['d_src_acc']:.1f}%, Tgt:{metrics['d_tgt_acc']:.1f}%)")
        
        print("\n" + "=" * 60)
        print(f"Phase 1-2: Main Training ({config.epochs} epochs)")
        print("=" * 60)
        
        for epoch in range(config.epochs):
            if epoch < config.warmup_epochs:
                phase_str = f"[Warmup {epoch+1}/{config.warmup_epochs}]"
            else:
                phase_str = f"[Main {epoch+1-config.warmup_epochs}/{config.epochs-config.warmup_epochs}]"
            
            print(f"\nEpoch [{epoch+1}/{config.epochs}] {phase_str}")
            print("-" * 40)
            
            metrics = self.train_epoch(epoch, pretrain_d_only=False)
            if metrics is None:
                continue
            
            self.sch_fc.step()
            self.sch_d.step()
            
            self.history['epoch'].append(epoch + 1)
            for k in ['cls_loss', 'domain_loss_d', 'domain_loss_f', 'source_acc',
                      'd_domain_acc', 'd_src_acc', 'd_tgt_acc', 'grl_lambda']:
                self.history[k].append(metrics[k])
            
            print(f"\n  Epoch {epoch+1} Summary:")
            print(f"    Cls Loss: {metrics['cls_loss']:.4f}")
            print(f"    Source Acc: {metrics['source_acc']:.2f}%")
            print(f"    D Domain Acc: {metrics['d_domain_acc']:.2f}% (Src:{metrics['d_src_acc']:.1f}%, Tgt:{metrics['d_tgt_acc']:.1f}%)")
            print(f"    GRL Lambda: {metrics['grl_lambda']:.4f}")
            
            random_acc = 100.0 / self.num_domains
            d_confusion = abs(metrics['d_domain_acc'] - random_acc)
            is_best = d_confusion < self.best_score and metrics['source_acc'] > 80
            if is_best:
                self.best_score = d_confusion
                print(f"    🎯 New best D confusion: {d_confusion:.2f} (random={random_acc:.2f}%)")
            
            self.save_checkpoint(epoch, is_best)
        
        print("\n" + "=" * 60)
        print("Training Completed!")
        print(f"Total time: {datetime.now() - start_time}")
        print(f"Best D confusion: {self.best_score:.2f}")
        print("=" * 60)
        
        torch.save({
            'model_state_dict': self.F.state_dict(),
            'model_type': 'FeatureExtractorF',
            'latent_dim': config.latent_dim,
            'in_channels': config.in_channels,
            'seq_len': config.seq_len,
            'use_sequence': config.use_sequence
        }, os.path.join(config.save_dir, 'netb1_f.pth'))
        
        with open(os.path.join(config.save_dir, 'training_history.json'), 'w') as f:
            json.dump(self.history, f, indent=2)
        
        self._ensure_snapshot_context()
        if auto_finalize:
            self.export_results_artifacts()
        return self.history


def main():
    config = TrainingConfigV4()
    set_seed(config.seed)
    trainer = AlternatingTrainer(config)
    trainer.train(auto_finalize=False)


if __name__ == "__main__":
    main()

