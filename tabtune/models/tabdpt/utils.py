from functools import wraps
from typing import Literal

import faiss
import numpy as np
import torch
try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except ImportError:
    # Fallback for older torch or cpu-only environments where this might be missing/different
    from contextlib import contextmanager
    
    class SDPBackend:
        FLASH_ATTENTION = 0
        
    @contextmanager
    def sdpa_kernel(*args, **kwargs):
        yield
from sklearn.base import BaseEstimator, TransformerMixin


def convert_to_torch_tensor(x):
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x)
    return x


def generate_random_permutation(n, seed=None):
    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(seed)
    return torch.randperm(n, generator=generator)


def flash_context(func):
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        if getattr(self, "use_flash", False):
            assert torch.cuda.is_available(), "FlashAttention requires CUDA support"
            bf_support = torch.cuda.get_device_capability()[0] >= 8
            dtype = torch.bfloat16 if bf_support else torch.float16
            with (
                torch.autocast(device_type="cuda", dtype=dtype),
                sdpa_kernel(SDPBackend.FLASH_ATTENTION),
            ):
                return func(self, *args, **kwargs)
        else:
            return func(self, *args, **kwargs)
    return wrapper


def normalize_data(x, eval_pos, return_mean_std=False):
    if eval_pos == -1:
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True)
    else:
        mean = x[:eval_pos].mean(dim=0, keepdim=True)
        std = x[:eval_pos].std(dim=0, keepdim=True)
    x = (x - mean) / (std + 1e-6)
    if return_mean_std:
        return x, mean, std
    return x


def clip_outliers(x, eval_pos, n_sigma=4):
    if eval_pos == -1:
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True)
    else:
        mean = x[:eval_pos].mean(dim=0, keepdim=True)
        std = x[:eval_pos].std(dim=0, keepdim=True)
    x = torch.clamp(x, mean - n_sigma * std, mean + n_sigma * std)
    return x


def pad_x(x, max_features):
    if x.shape[-1] < max_features:
        pad = torch.zeros(*x.shape[:-1], max_features - x.shape[-1], device=x.device)
        x = torch.cat([x, pad], dim=-1)
    return x


class Log1pScaler(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.sign(X) * np.log1p(np.abs(X))

    def inverse_transform(self, X):
        return np.sign(X) * (np.exp(np.abs(X)) - 1)


import pickle
import os

from typing import List, Optional, Dict, Union

class FAISS:
    def __init__(self, X, metric: Literal["l2", "ip"] = "l2", metadata: Optional[List[Dict]] = None, index_factory_str: Optional[str] = None):
        self.metric = metric
        self.d = X.shape[1]
        self.index_factory_str = index_factory_str
        self.index = self._create_index()
        
        # Train if needed (for ANN indices like IVF)
        if hasattr(self.index, "train") and not self.index.is_trained:
             self.index.train(X.astype(np.float32))
             
        self.index.add(X.astype(np.float32))
        self.metadata = metadata if metadata is not None else [{} for _ in range(len(X))]
        
        # Snapshot for reset
        self.X_orig = X.copy()
        self.metadata_orig = list(self.metadata)

    def _create_index(self):
        if self.index_factory_str:
            return faiss.index_factory(self.d, self.index_factory_str, faiss.METRIC_INNER_PRODUCT if self.metric == "ip" else faiss.METRIC_L2)
        return faiss.IndexFlatL2(self.d) if self.metric == "l2" else faiss.IndexFlatIP(self.d)

    def add(self, X, metadata: Optional[List[Dict]] = None):
        if hasattr(self.index, "train") and not self.index.is_trained:
             # Retraining ANN on incremental update is hard/expensive. 
             # For now, we assume index is already trained or training on append is skipped 
             # (which allows adding but might degrade quality if distribution shifts).
             # Some indices (like Flat) don't need training.
             pass
             
        self.index.add(X.astype(np.float32))
        new_metadata = metadata if metadata is not None else [{} for _ in range(len(X))]
        self.metadata.extend(new_metadata)

    def reset(self):
        self.index = self._create_index()
        if hasattr(self.index, "train") and not self.index.is_trained:
             self.index.train(self.X_orig.astype(np.float32))
        self.index.add(self.X_orig.astype(np.float32))
        self.metadata = list(self.metadata_orig)

    def _check_match(self, meta_val, filter_val):
        """Helper to match a single metadata value against a filter criterion."""
        if isinstance(filter_val, dict):
             # Complex filter: {'>': 10}, {'in': [1,2]}
             for op, crit in filter_val.items():
                 if op == '>':
                     if not (meta_val > crit): return False
                 elif op == '<':
                     if not (meta_val < crit): return False
                 elif op == '>=':
                     if not (meta_val >= crit): return False
                 elif op == '<=':
                     if not (meta_val <= crit): return False
                 elif op == 'in':
                     if meta_val not in crit: return False
                 elif op == '!=':
                     if meta_val == crit: return False
                 else:
                     # Fallback for exact match inside dict? Or error?
                     pass
             return True
        else:
             # Exact match
             return meta_val == filter_val

    def get_knn_indices(self, X, k, filter: Optional[Dict] = None):
        X = X.astype(np.float32)

        if not filter:
            _, indices = self.index.search(X, k)
            return indices
        
        # Metadata filtering
        valid_indices = []
        for i, meta in enumerate(self.metadata):
             match = True
             for col, val in filter.items():
                 meta_val = meta.get(col)
                 if meta_val is None:
                     match = False
                     break
                 if not self._check_match(meta_val, val):
                     match = False
                     break
             if match:
                 valid_indices.append(i)
        
        if not valid_indices:
             return np.full((X.shape[0], k), -1, dtype=np.int64)

        # Reconstruct vectors for valid indices
        # Note: IndexFlat supports reconstruct. IVF supports reconstruct only if make_direct_map is called.
        # This implementation assumes reconstruct works or we need to keep a copy of X in memory.
        # Improving robustness: fallback to stored X_orig + append buffer if index doesn't support reconstruct.
        # But we don't store append buffer explicitly in Python aside from inside faiss.
        # LIMITATION: This filtered search relies on index.reconstruct.
        
        try:
            vectors = np.zeros((len(valid_indices), self.d), dtype=np.float32)
            for idx_i, orig_idx in enumerate(valid_indices):
                vectors[idx_i] = self.index.reconstruct(int(orig_idx))
        except Exception as e:
            # If reconstruct fails (e.g. IVF without direct map), we can't easily filter
            # without keeping a copy of all data in python.
            raise RuntimeError(f"Filtered search requires an index that supports reconstruction: {e}")
            
        temp_index = self._create_index()
        # Train temp index if needed (e.g. if original was IVF, temp needs training too, 
        # but for small filtered subset, Flat is better/faster).
        # Actually, for filtering, we should always use FlatL2/IP for the temporary index 
        # because the subset `vectors` is usually small.
        # Override factory for temp index to Flat.
        if self.metric == "l2":
            temp_index = faiss.IndexFlatL2(self.d)
        else:
            temp_index = faiss.IndexFlatIP(self.d)
            
        temp_index.add(vectors)
        
        _, temp_indices = temp_index.search(X, min(k, len(valid_indices)))
        
        final_indices = np.full((X.shape[0], k), -1, dtype=np.int64)
        
        for i in range(X.shape[0]):
             row_indices = temp_indices[i]
             valid_row_indices = row_indices[row_indices != -1]
             original_ids = np.array(valid_indices)[valid_row_indices]
             final_indices[i, :len(original_ids)] = original_ids

        return final_indices

    def save(self, path):
         """Saves index and metadata."""
         faiss.write_index(self.index, f"{path}.index")
         with open(f"{path}.meta", "wb") as f:
             pickle.dump({
                 'metadata': self.metadata,
                 'metadata_orig': self.metadata_orig,
                 'X_orig': self.X_orig,
                 'metric': self.metric,
                 'index_factory_str': self.index_factory_str
             }, f)

    @classmethod
    def load(cls, path):
         """Loads index and metadata."""
         index = faiss.read_index(f"{path}.index")
         with open(f"{path}.meta", "rb") as f:
             data = pickle.load(f)
         
         # Reconstruct object
         # We cheat a bit by creating a dummy then populating it
         # because __init__ expects X.
         # Actually, we can create a classmethod alternate init or just dummy it.
         
         obj = cls.__new__(cls)
         obj.metric = data['metric']
         obj.index_factory_str = data.get('index_factory_str')
         obj.index = index
         obj.d = index.d
         obj.metadata = data['metadata']
         obj.metadata_orig = data['metadata_orig']
         obj.X_orig = data['X_orig']
         
         return obj