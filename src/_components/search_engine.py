from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

# NUMERIC AND DATAFRAME =====================================
import numpy as np
import pandas as pd

# TORCH AND DEEP LEARNING ===================================
import torch
import torch.nn as nn
import torch.nn.functional as F


# FAISS FOR MEMORY RETRIEVAL ================================
import faiss



# FAISS PATTERN SEARCH ENGINE ========================================

class FAISSPatternSearchEngine:
    """
    A memory search engine using FAISS for fast approximate nearest neighbor retrieval.

    Args:
        encoder: TrajectoryEncoder or compatible encoder with `encode_numpy`.
        memory_buffer: MemoryBuffer instance with pre-computed summary_vectors.
        top_k (int): Default number of nearest memories to return in similarity queries.
    """
    def __init__(self, encoder, memory_buffer, top_k: int = 5):
        self.encoder = encoder
        self.memory_buffer = memory_buffer
        self.top_k = top_k
        self.index = None

    def build_index(self):
        """
        Rebuilds the FAISS index using all current memory summary vectors.
        """
        if len(self.memory_buffer.memories) == 0:
            return

        # Get embedding dimension from the first memory
        first = self.memory_buffer.memories[0].summary_vector

        if not isinstance(first, np.ndarray):
            raise ValueError(f"[FAISS] summary_vector must be np.ndarray, got {type(first)}")

        # Flatten first vector if needed
        first = first.squeeze()
        dim = first.shape[0]

        # Build flat L2 index
        self.index = faiss.IndexFlatL2(dim)

        # Safely stack all summary vectors
        vectors = np.array([
            m.summary_vector.squeeze() if m.summary_vector.ndim > 1 else m.summary_vector
            for m in self.memory_buffer.memories
        ], dtype='float32')

        if vectors.ndim != 2 or vectors.shape[1] != dim:
            raise ValueError(f"[FAISS] Summary vectors must be shape (N, {dim}), got {vectors.shape}")

        self.index.add(vectors)


    def retrieve_with_similarity(self, features: np.ndarray):
        """
        Retrieve top-k most similar memories to the encoded feature vector.

        Args:
            features (np.ndarray): Flattened trajectory or feature sequence.

        Returns:
            List of (memory, distance) tuples for the top-k nearest neighbors.
        """
        query_vec = self.encoder.encode_numpy(features).astype(np.float32)
        query_vec = query_vec / (np.linalg.norm(query_vec) + 1e-8)

        if self.index is None or self.index.ntotal != len(self.memory_buffer.memories):
            self.build_index()

        if self.index is None or self.index.ntotal == 0:
            return []

        D, I = self.index.search(query_vec[None, :], self.top_k)
        results = []

        for i, dist in zip(I[0], D[0]):
            if 0 <= i < len(self.memory_buffer.memories):
                results.append((self.memory_buffer.memories[i], dist))

        return results

    def query(self, context_embed, k: int = 1):
        """
        Query top-k nearest memories given a context embedding.

        Args:
            context_embed (np.ndarray or torch.Tensor): Embedded context vector.
            k (int): Number of memories to retrieve.

        Returns:
            List of StrategicMemoryEntry objects (top-k matches).
        """
        self.build_index()

        if self.index is None or self.index.ntotal == 0:
            return []

        # Normalize context input
        if isinstance(context_embed, torch.Tensor):
            context_np = context_embed.detach().cpu().numpy().astype('float32')
        else:
            context_np = np.array(context_embed, dtype='float32')

        if context_np.ndim == 1:
            context_np = context_np[None, :]  # (1, D)

        assert context_np.shape[1] == self.index.d, \
            f"[FAISS] Query dim {context_np.shape[1]} != index dim {self.index.d}"

        D, I = self.index.search(context_np, k)
        results = []

        for idx in I[0]:
            if 0 <= idx < len(self.memory_buffer.memories):
                results.append(self.memory_buffer.memories[idx])

        return results
        
    def search(self, context_embed, top_k: int = None):
        """
        Unified interface for hybrid retrieval:
        Given an embedded context, return top-k (vectors, entries)
    
        Args:
            context_embed (np.ndarray or torch.Tensor): shape [D]
            top_k (int): override default top_k
    
        Returns:
            - np.ndarray [K, D]: memory summary vectors
            - List[StrategicMemoryEntry]
        """
        k = top_k or self.top_k
        self.build_index()
    
        if self.index is None or self.index.ntotal == 0:
            return np.zeros((k, self.encoder.embedding_dim)), []
    
        if isinstance(context_embed, torch.Tensor):
            context_np = context_embed.detach().cpu().numpy().astype('float32')
        else:
            context_np = np.array(context_embed, dtype='float32')
    
        if context_np.ndim == 1:
            context_np = context_np[None, :]  # (1, D)
    
        D, I = self.index.search(context_np, k)
        idxs = I[0]
    
        vectors = []
        entries = []
        for i in idxs:
            if 0 <= i < len(self.memory_buffer.memories):
                entry = self.memory_buffer.memories[i]
                vectors.append(entry.summary_vector)
                entries.append(entry)
    
        if not vectors:
            return np.zeros((k, self.encoder.embedding_dim)), []
    
        return np.stack(vectors), entries
