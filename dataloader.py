# dataloader.py
import io
import os
import math
import hashlib
from collections import deque
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from pathlib import Path
import random
from typing import List, Tuple, Dict, Optional
import re

class EMGTemporalDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        source_subjects: List[str],
        target_subjects: List[str],
        source_days: Optional[List[str]] = None,
        target_days: Optional[List[str]] = None,
        subject_date_mapping: Optional[Dict[str, Dict[str, str]]] = None,
        sequence_length: int = 3,
        output_position: int = 1,
        window_size: int = 100,
        seed: int = 42,
        target_sampling_fraction: float = 1.0,
        target_date_sampling_fraction: Optional[Dict[str, float]] = None,
        normalize_inputs: bool = False,
    ):
        self.root_dir = root_dir
        self.source_subjects = source_subjects
        self.target_subjects = target_subjects
        self.source_days = source_days
        self.target_days = target_days
        self.subject_date_mapping = subject_date_mapping
        self.sequence_length = sequence_length
        self.output_position = output_position
        self.window_size = window_size
        self.seed = seed
        self.target_sampling_fraction = max(0.0, min(1.0, target_sampling_fraction))
        self.target_date_sampling_fraction = {
            date: max(0.0, min(1.0, frac))
            for date, frac in (target_date_sampling_fraction or {}).items()
        }
        self.normalize_inputs = normalize_inputs
        
        random.seed(seed)
        np.random.seed(seed)
        
        self._validate_inputs()
        
        self.samples = []
        self._load_data()
        
        self.total_source_samples = sum(1 for s in self.samples if s['domain_type'] == 'source')
        self.total_target_samples = sum(1 for s in self.samples if s['domain_type'] == 'target')
        self.source_ratio = self.total_source_samples / (self.total_source_samples + self.total_target_samples) if (self.total_source_samples + self.total_target_samples) > 0 else 0.5
        self.num_labels = max((s['label_id'] for s in self.samples), default=-1) + 1
        self.domain_keys = sorted({s.get('domain_key', f"{s['domain_type']}:{s.get('date', '')}") for s in self.samples})
        self.domain2id = {k: i for i, k in enumerate(self.domain_keys)}
        
        print(f"Dataset loaded")
        print(f"  Source subjects: {self.source_subjects}")
        print(f"  Target subjects: {self.target_subjects}")
        if self.source_days is not None and self.target_days is not None:
            print(f"  Source days: {self.source_days}")
            print(f"  Target days: {self.target_days}")
        if self.subject_date_mapping is not None:
            print(f"  Per-subject date split:")
            for subject, mapping in self.subject_date_mapping.items():
                print(f"    {subject} - Source: {mapping.get('source', [])}")
                print(f"    {subject} - Target: {mapping.get('target', [])}")
        print(f"  Total samples: {len(self.samples)}")
        print(f"  Source samples: {self.total_source_samples}")
        print(f"  Target samples: {self.total_target_samples}")
        print(f"  Source ratio: {self.source_ratio:.2f}")

    def _validate_inputs(self):
        all_subjects = self._get_all_subjects()
        
        invalid_source = [s for s in self.source_subjects if s not in all_subjects]
        invalid_target = [s for s in self.target_subjects if s not in all_subjects]
        
        if invalid_source:
            raise ValueError(f"Source subjects not found: {invalid_source}")
        if invalid_target:
            raise ValueError(f"Target subjects not found: {invalid_target}")
        
        common_subjects = set(self.source_subjects) & set(self.target_subjects)
        if common_subjects:
            print(f"Warning: Common subjects in both source and target: {common_subjects}")
        
        if self.subject_date_mapping is not None:
            for subject in self.subject_date_mapping:
                if subject not in all_subjects:
                    raise ValueError(f"Subject {subject} in date mapping not found in dataset")
    
    def _get_target_fraction(self, date: str) -> float:
        if date in self.target_date_sampling_fraction:
            return self.target_date_sampling_fraction[date]
        return self.target_sampling_fraction
    
    def _get_sampling_seed(self, date: str, round_name: str, label_id: int) -> int:
        key = f"{self.seed}_{date}_{round_name}_{label_id}"
        digest = hashlib.sha256(key.encode('utf-8')).hexdigest()
        return int(digest[:16], 16)
    
    def _maybe_subsample_target(self, samples: List[Dict], date: str, round_name: str, label_id: int, domain_type: str) -> List[Dict]:
        if domain_type != 'target' or not samples:
            return samples
        
        fraction = self._get_target_fraction(date)
        if fraction >= 1.0:
            return samples
        if fraction <= 0.0:
            return []
        
        target_count = max(1, math.floor(len(samples) * fraction))
        target_count = min(target_count, len(samples))
        
        if target_count >= len(samples):
            return samples
        
        rng = random.Random(self._get_sampling_seed(date, round_name, label_id))
        selected_indices = sorted(rng.sample(range(len(samples)), target_count))
        return [samples[idx] for idx in selected_indices]
    
    def _get_all_subjects(self) -> List[str]:
        root_path = Path(self.root_dir)
        subjects = []
        for item in root_path.iterdir():
            if item.is_dir():
                subjects.append(item.name)
        subjects.sort()
        return subjects
    
    def _load_data(self):
        all_subjects = list(set(self.source_subjects + self.target_subjects))
        
        for subject in all_subjects:
            subject_path = Path(self.root_dir) / subject
            if not subject_path.exists():
                continue
            
            if self.subject_date_mapping is not None:
                self._load_general_mode_data(subject, subject_path)
            elif self.source_days is not None and self.target_days is not None:
                self._load_intra_mode_data(subject, subject_path)
            else:
                self._load_inter_mode_data(subject, subject_path)
    
    def _load_general_mode_data(self, subject: str, subject_path):
        if subject not in self.subject_date_mapping:
            return
        
        subject_mapping = self.subject_date_mapping[subject]
        source_dates = subject_mapping.get('source', [])
        target_dates = subject_mapping.get('target', [])
        
        for date_dir in sorted(subject_path.iterdir()):
            if not date_dir.is_dir():
                continue
            if date_dir.name in source_dates:
                self._process_date_dir(subject, date_dir, 'source')
        
        for date_dir in sorted(subject_path.iterdir()):
            if not date_dir.is_dir():
                continue
            if date_dir.name in target_dates:
                self._process_date_dir(subject, date_dir, 'target')
    
    def _load_intra_mode_data(self, subject: str, subject_path):
        for date_dir in sorted(subject_path.iterdir()):
            if not date_dir.is_dir():
                continue
            if date_dir.name in self.source_days:
                self._process_date_dir(subject, date_dir, 'source')
        
        for date_dir in sorted(subject_path.iterdir()):
            if not date_dir.is_dir():
                continue
            if date_dir.name in self.target_days:
                self._process_date_dir(subject, date_dir, 'target')
    
    def _load_inter_mode_data(self, subject: str, subject_path):
        domain_type = 'source' if subject in self.source_subjects else 'target'
        
        for date_dir in sorted(subject_path.iterdir()):
            if not date_dir.is_dir():
                continue
            self._process_date_dir(subject, date_dir, domain_type)
    
    def _process_date_dir(self, subject: str, date_dir, domain_type: str):
        for round_dir in sorted(date_dir.iterdir()):
            if not round_dir.is_dir() or not round_dir.name.startswith('round_'):
                continue
            
            for label_dir in sorted(round_dir.iterdir()):
                if not label_dir.is_dir() or not label_dir.name.startswith('label'):
                    continue
                
                self._process_npz_files(subject, date_dir.name, round_dir.name, label_dir, domain_type)
    
    def _process_npz_files(self, subject, date, round_name, label_dir, domain_type):
        label_id = int(re.search(r'label(\d+)', label_dir.name).group(1)) - 1
        
        npz_files = []
        for npz_file in sorted(label_dir.glob('*.npz')):
            filename = npz_file.name
            sequence_idx = int(filename.split('_')[-1].split('.')[0])
            npz_files.append((sequence_idx, str(npz_file)))
        
        npz_files.sort(key=lambda x: x[0])
        
        expected_indices = list(range(len(npz_files)))
        actual_indices = [f[0] for f in npz_files]
        if actual_indices != expected_indices:
            print(f"Warning: Non-consecutive sequence indices in {label_dir}")
            return
        
        candidate_samples = []
        for start_idx in range(0, len(npz_files) - self.sequence_length + 1):
            seq_files = [f[1] for f in npz_files[start_idx:start_idx + self.sequence_length]]
            seq_indices = [f[0] for f in npz_files[start_idx:start_idx + self.sequence_length]]
            
            temporal_start = seq_indices[0] * 0.05
            temporal_end = seq_indices[-1] * 0.05 + 0.2
            
            candidate_samples.append({
                'seq_files': seq_files,
                'label_id': label_id,
                'subject_id': subject,
                'date': date,
                'round': round_name,
                'domain_type': domain_type,
                'domain_key': f"{domain_type}:{date}",
                'sequence_indices': seq_indices,
                'temporal_span': (temporal_start, temporal_end),
                'output_idx': start_idx + self.output_position,
                'unique_id': f"{subject}_{date}"
            })
        
        selected_samples = self._maybe_subsample_target(
            candidate_samples,
            date=date,
            round_name=round_name,
            label_id=label_id,
            domain_type=domain_type
        )
        self.samples.extend(selected_samples)
    
    def __len__(self):
        return len(self.samples)

    def _load_npz_emg_window(self, file_path: str) -> np.ndarray:
        p = Path(file_path)
        try:
            raw = p.read_bytes()
        except OSError as e:
            raise OSError(f"Failed to read npz file: {p}") from e
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            if "emg_signal" in data.files:
                emg_signal = np.asarray(data["emg_signal"], dtype=np.float32)
            else:
                first_key = data.files[0]
                emg_signal = np.asarray(data[first_key], dtype=np.float32)

        if emg_signal.shape != (8, self.window_size):
            if emg_signal.shape[1] > self.window_size:
                emg_signal = emg_signal[:, : self.window_size].copy()
            else:
                padded = np.zeros((8, self.window_size), dtype=np.float32)
                padded[:, : emg_signal.shape[1]] = emg_signal
                emg_signal = padded
        return emg_signal
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        windows = []
        for file_path in sample['seq_files']:
            emg_signal = self._load_npz_emg_window(file_path)
            windows.append(emg_signal)
        
        sequence = torch.tensor(np.stack(windows), dtype=torch.float32)
        if self.normalize_inputs:
            sequence = self._normalize_sequence(sequence)
        key_window_label = sample['label_id']
        
        return {
            'sequence': sequence,
            'key_label': key_window_label,
            'domain_type': sample['domain_type'],
            'unique_id': sample['unique_id'],
            'metadata': {
                'subject_id': sample['subject_id'],
                'date': sample['date'],
                'round': sample['round'],
                'label_id': sample['label_id'],
                'sequence_indices': sample['sequence_indices'],
                'temporal_span': sample['temporal_span'],
                'output_idx': sample['output_idx']
            }
        }

    @staticmethod
    def _normalize_sequence(sequence: torch.Tensor) -> torch.Tensor:
        mean = sequence.mean(dim=(0, 2), keepdim=True)
        std = sequence.std(dim=(0, 2), keepdim=True)
        std = torch.clamp(std, min=1e-5)
        return (sequence - mean) / std

class BalancedDomainSampler(Sampler):

    def __init__(self, dataset, batch_size, seed=42):
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        
        self.source_ratio = dataset.source_ratio
        
        self.source_indices = []
        self.target_indices = []
        
        for i, sample in enumerate(dataset.samples):
            if sample['domain_type'] == 'source':
                self.source_indices.append(i)
            else:
                self.target_indices.append(i)
        
        self.rng = random.Random(seed)
    
    def __iter__(self):
        source_indices = self.source_indices.copy()
        target_indices = self.target_indices.copy()
        self.rng.shuffle(source_indices)
        self.rng.shuffle(target_indices)
        
        source_per_batch = int(self.batch_size * self.source_ratio)
        target_per_batch = self.batch_size - source_per_batch
        
        source_per_batch = min(source_per_batch, len(source_indices))
        target_per_batch = min(target_per_batch, len(target_indices))
        
        source_batches = [source_indices[i:i+source_per_batch] 
                         for i in range(0, len(source_indices), source_per_batch)]
        target_batches = [target_indices[i:i+target_per_batch] 
                         for i in range(0, len(target_indices), target_per_batch)]
        
        min_batches = min(len(source_batches), len(target_batches))
        
        for i in range(min_batches):
            batch = source_batches[i] + target_batches[i]
            self.rng.shuffle(batch)
            yield batch
    
    def __len__(self):
        source_batches = len(self.source_indices) // int(self.batch_size * self.source_ratio)
        target_batches = len(self.target_indices) // int(self.batch_size * (1 - self.source_ratio))
        return min(source_batches, target_batches)

class BalancedDomainLabelSampler(Sampler):
    def __init__(self, dataset, batch_size, seed=42):
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.rng = random.Random(seed)
        
        self.groups = {}
        for idx, sample in enumerate(dataset.samples):
            domain_key = sample.get('domain_key', f"{sample['domain_type']}:{sample.get('date', '')}")
            label = sample['label_id']
            self.groups.setdefault((domain_key, label), []).append(idx)
        
        self.domain_keys = sorted({g[0] for g in self.groups})
        self.labels = sorted({g[1] for g in self.groups})
        self.num_domains = len(self.domain_keys)
        self.num_labels = len(self.labels)
        
        self.base_per_group = max(1, self.batch_size // (self.num_domains * self.num_labels))
        self.remainder = self.batch_size - self.base_per_group * self.num_domains * self.num_labels
        
        self.num_batches = max(1, math.ceil(len(dataset) / self.batch_size))
    
    def _reshuffle_group(self, items: list) -> deque:
        buf = items.copy()
        self.rng.shuffle(buf)
        return deque(buf)
    
    def _take(self, pool: dict, key, k: int):
        if key not in pool:
            pool[key] = self._reshuffle_group(self.groups[key])
        q = pool[key]
        out = []
        for _ in range(k):
            if not q:
                q = self._reshuffle_group(self.groups[key])
                pool[key] = q
            out.append(q.popleft())
        return out
    
    def __iter__(self):
        pool = {k: self._reshuffle_group(v) for k, v in self.groups.items()}
        group_order = sorted(self.groups.keys())
        for _ in range(self.num_batches):
            batch = []
            for g in group_order:
                batch.extend(self._take(pool, g, self.base_per_group))
            for i in range(self.remainder):
                g = group_order[i % len(group_order)]
                batch.extend(self._take(pool, g, 1))
            self.rng.shuffle(batch)
            yield batch[:self.batch_size]
    
    def __len__(self):
        return self.num_batches

def supcon_collate_fn(batch):
    source_batch = [item for item in batch if item['domain_type'] == 'source']
    target_batch = [item for item in batch if item['domain_type'] == 'target']
    
    result = {}
    
    if source_batch:
        source_sequences = torch.stack([item['sequence'] for item in source_batch])
        source_labels = torch.tensor([item['key_label'] for item in source_batch])
        result.update({
            'source_sequences': source_sequences,
            'source_labels': source_labels,
            'source_metadata': [item['metadata'] for item in source_batch]
        })
    
    if target_batch:
        target_sequences = torch.stack([item['sequence'] for item in target_batch])
        target_labels = torch.tensor([item['key_label'] for item in target_batch])
        result.update({
            'target_sequences': target_sequences,
            'target_labels': target_labels,
            'target_metadata': [item['metadata'] for item in target_batch]
        })
    
    all_sequences = torch.stack([item['sequence'] for item in batch])
    all_labels = torch.tensor([item['key_label'] for item in batch])
    all_domains = [item['domain_type'] for item in batch]
    
    result.update({
        'all_sequences': all_sequences,
        'all_labels': all_labels,
        'all_domains': all_domains,
        'all_metadata': [item['metadata'] for item in batch]
    })
    
    return result

def create_manual_dataloader(
    root_dir: str,
    source_subjects: List[str],
    target_subjects: List[str],
    source_days: Optional[List[str]] = None,
    target_days: Optional[List[str]] = None,
    subject_date_mapping: Optional[Dict[str, Dict[str, str]]] = None,
    batch_size: int = 16,
    sequence_length: int = 3,
    output_position: int = 1,
    num_workers: int = 0,
    pin_memory: bool = True,
    seed: int = 42,
    use_balanced_sampler: bool = True,
    target_sampling_fraction: float = 1.0,
    target_date_sampling_fraction: Optional[Dict[str, float]] = None,
    sampler_mode: str = "domain_label",
    normalize_inputs: bool = False,
) -> DataLoader:
    dataset = EMGTemporalDataset(
        root_dir=root_dir,
        source_subjects=source_subjects,
        target_subjects=target_subjects,
        source_days=source_days,
        target_days=target_days,
        subject_date_mapping=subject_date_mapping,
        sequence_length=sequence_length,
        output_position=output_position,
        seed=seed,
        target_sampling_fraction=target_sampling_fraction,
        target_date_sampling_fraction=target_date_sampling_fraction,
        normalize_inputs=normalize_inputs,
    )
    
    if use_balanced_sampler:
        if sampler_mode == "domain_label":
            sampler = BalancedDomainLabelSampler(
                dataset=dataset,
                batch_size=batch_size,
                seed=seed
            )
        else:
            sampler = BalancedDomainSampler(
                dataset=dataset,
                batch_size=batch_size,
                seed=seed
            )
        dataloader = DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=supcon_collate_fn
        )
    else:
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=supcon_collate_fn,
            drop_last=True
        )
    
    return dataloader

if __name__ == "__main__":
    ROOT_DIR = r"PATH_TO_YOUR_DATASET"
    BATCH_SIZE = 32
    
    dataloader_intra = create_manual_dataloader(
        root_dir=ROOT_DIR,
        source_subjects=['SUBJECT1'],
        target_subjects=['SUBJECT1'],
        source_days=['DATE1'],
        target_days=['DATE1', 'DATE2', 'DATE3', 'DATE4'],
        batch_size=BATCH_SIZE,
        sequence_length=3,
        output_position=1,
        seed=42
    )
    
    print("Intra mode DataLoader created successfully")
    for i, batch in enumerate(dataloader_intra):
        print(f"Intra Batch {i}: All sequences shape: {batch['all_sequences'].shape}")
        print(f"  All domains: {batch['all_domains']}")
        if i == 0: break
    
    
    print("\nAll modes DataLoader test completed!")