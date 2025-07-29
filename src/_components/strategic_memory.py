import numbers

import torch
import torch.nn as nn


# STANDARD LIBRARIES ========================================
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

# NUMERIC AND DATAFRAME =====================================
import numpy as np

from typing import Dict

from src.constants import DEFAULT_DEVICE

# Strategic memory entry used to track episodic experience -------
@dataclass
class StrategicMemoryEntry:
    features: np.ndarray
    actions: np.ndarray
    outcomes: np.ndarray
    oracle_score: float = 0.0
    summary_vector: np.ndarray = field(default_factory=lambda: np.zeros(32))
    meta: Dict[str, Any] = field(default_factory=dict)



# Episodic memory buffer with oracle-aligned usefulness scoring -------
class MemoryBuffer:
    def __init__(self, max_size: int = 1000):
        """
        Initializes a memory buffer with bounded capacity.

        Args:
            max_size (int): Maximum number of entries to store.
        """
        self.memories: List[StrategicMemoryEntry] = []
        self.max_size = max_size

    def add(self,
            obs: np.ndarray,
            actions: np.ndarray,
            rewards: np.ndarray = None,
            meta: Dict[str, Any] = None):
        """
        Add a memory entry using raw components.

        Args:
            obs (np.ndarray): Sequence of observation features.
            actions (np.ndarray): Sequence of actions taken.
            rewards (np.ndarray): Sequence of rewards received.
            meta (dict): Additional metadata.
        """
        rewards = rewards if rewards is not None else np.zeros(len(actions))
        meta = meta if meta is not None else {}

        memory_id = len(self.memories)
        meta["id"] = memory_id

        entry = StrategicMemoryEntry(
            features=obs,
            actions=actions,
            outcomes=rewards,
            meta=meta
        )
        self.add_memory(entry)

    def add_memory(self, entry: StrategicMemoryEntry):
        """
        Adds a memory entry to the buffer, removing the least useful one if full.

        Args:
            entry (StrategicMemoryEntry): Memory object to add.
        """
        if len(self.memories) >= self.max_size:
            scores = [
                m.meta.get("usefulness_score", m.oracle_score if hasattr(m, "oracle_score") else 0.0)
                for m in self.memories
            ]
            idx_to_remove = int(np.argmin(scores))
            self.memories.pop(idx_to_remove)

        self.memories.append(entry)

    def get_summary_matrix(self) -> np.ndarray:
        """
        Returns stacked summary vectors of all memory entries.

        Returns:
            np.ndarray: Matrix of shape (n_entries, summary_dim)
        """
        if not self.memories:
            return np.empty((0, 32), dtype=np.float32)
        return np.stack([m.summary_vector for m in self.memories])

    def get_normalized_summary_matrix(self) -> np.ndarray:
        """
        Returns normalized summary matrix (L2 norm per row).

        Returns:
            np.ndarray: Normalized summary vectors.
        """
        matrix = self.get_summary_matrix()
        norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8
        return matrix / norms

    def retrospectively_score_usefulness(self):
        """
        Assign usefulness scores to memory entries based on how well the agent's actions
        aligned with the oracle across reward-weighted sequences.
        """
        scored = 0
        scores = []

        for mem in self.memories:
            oracle_seq = mem.meta.get("oracle_action_seq", [])
            action_seq = mem.meta.get("action_seq", [])
            reward_seq = mem.meta.get("reward_seq", [])

            # Skip invalid or incomplete sequences -------
            if not (len(oracle_seq) == len(action_seq) == len(reward_seq)) or len(oracle_seq) == 0:
                mem.meta["usefulness_score"] = 0.0
                continue

            useful_reward = 0.0
            missed_reward = 0.0

            for o, a, r in zip(oracle_seq, action_seq, reward_seq):
                if o == a:
                    useful_reward += abs(r)
                else:
                    missed_reward += abs(r)

            usefulness = useful_reward / (useful_reward + missed_reward + 1e-8)
            mem.meta["usefulness_score"] = round(float(usefulness), 4)
            mem.meta["retrospect_mode"] = True

            scores.append(usefulness)
            scored += 1
'''
    def retrospectively_score_usefulness(self, advisor=None, encoder=None, top_k=5):
        """
        Scores memory entries based on how useful they are for recent episodes.

        Each memory entry gets an oracle-aligned usefulness score:
        - Based on how close the advisor's suggestion (using this memory) aligns with oracle action.
        - Can be extended with real score prediction.

        Args:
            advisor: The advisor model used for scoring.
            encoder: The encoder for context.
            top_k: Number of random samples to simulate retrieval for.
        """
        if advisor is None or encoder is None or len(self.memories) == 0:
            return

        device = next(advisor.parameters()).device

        scores = []
        for mem in self.memories:
            if not hasattr(mem, "features") or not hasattr(mem, "oracle_score"):
                scores.append(0.0)
                continue

            # Simulate context from memory (or last context used)
            context_seq = torch.tensor(mem.features, dtype=torch.float32).unsqueeze(0).to(device)
            memory_emb = torch.tensor(mem.summary_vector, dtype=torch.float32).unsqueeze(0).to(device)

            with torch.no_grad():
                context_emb = encoder.encode(context_seq)
                out = advisor(context_emb, memory_emb)
                logits = out["logits"]
                suggested_action = torch.argmax(logits, dim=-1).item()

            oracle_action = int(mem.meta.get("oracle_action", -1))
            match = int(suggested_action == oracle_action)
            scores.append(match)

        # Normalize and store
        scores = np.array(scores, dtype=np.float32)
        normed_scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-6)

        for i, mem in enumerate(self.memories):
            mem.oracle_score = float(normed_scores[i])

    def prune_low_usefulness(self, threshold=0.1):
        """
        Remove memories below usefulness threshold.
        """
        before = len(self.memories)
        self.memories = [m for m in self.memories if getattr(m, "oracle_score", 0.0) >= threshold]
        after = len(self.memories)
        print(f"[MemoryBuffer] Pruned {before - after} entries (threshold={threshold:.2f})")
'''


# MEMORY RETRIEVAL LOGGER ========================================

class MemoryRetrievalLogger:
    """
    Tracks memory retrieval steps per episode, including similarity scores,
    advisor outputs, and oracle scores.
    """
    def __init__(self):
        self.current_episode_logs = []
        self.full_log = []

    def log_step(
        self,
        step_idx: int,
        memory_ids: List[int],
        similarity_scores: np.ndarray = None,
        advisor_logits: np.ndarray = None,
        advisor_conf: float = None,
        advisor_mistake: float = None,
        memory: Any = None
    ):
        """
        Log retrieval and advisor outputs for a step.
        """
        log_entry = {
            "step": step_idx,
            "memory_ids": memory_ids,
            "similarities": similarity_scores.tolist() if similarity_scores is not None else None,
            "advisor_logits": advisor_logits.tolist() if advisor_logits is not None else None,
            "confidence": advisor_conf,
            "mistake": advisor_mistake,
            "oracle_score": getattr(memory, "oracle_score", None),
            "summary_vector": memory.summary_vector.tolist() if memory and hasattr(memory, "summary_vector") else None,
        }
        self.current_episode_logs.append(log_entry)

    def finalize_episode(self):
        """
        Store current episode log and reset buffer.
        """
        self.full_log.append(self.current_episode_logs.copy())
        self.current_episode_logs = []

    def get_last_episode_log(self):
        """
        Return logs from the most recent episode.
        """
        return self.full_log[-1] if self.full_log else []




class MemoryAdvisor(nn.Module):
    def __init__(self, context_dim, memory_dim, n_actions, hidden_dim=128,device=DEFAULT_DEVICE):
        super().__init__()

        # Fix: Allow numpy integers and cast safely
        if not isinstance(n_actions, numbers.Integral) or n_actions <= 0:
            raise ValueError(f"[MemoryAdvisor] Invalid n_actions={n_actions} ({type(n_actions)}), expected int > 0")
        n_actions = int(n_actions)  # safely cast to built-in int

        self._n_actions = n_actions
        self.device = device #torch.device("cpu" if torch.cpu.is_available() else "cpu")

        self.net = nn.Sequential(
            nn.Linear(context_dim + memory_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.action_head = nn.Linear(hidden_dim, self._n_actions)
        self.confidence_head = nn.Linear(hidden_dim, 1)
        self.mistake_head = nn.Linear(hidden_dim, 1)

        # Debug param check
        print("[DEBUG] Checking parameters before .to()")
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if param.data is None:
                print(f"  [WARN] Param {name} has no data.")
            elif torch.isnan(param).any():
                print(f"  [WARN] Param {name} has NaNs!")
            elif param.is_meta:
                print(f"  [WARN] Param {name} is a meta tensor!")
            elif param.dtype == torch.float32 and param.numel() > 0 and param.abs().max().item() > 1e6:
                print(f"  [WARN] Param {name} has large values: max={param.abs().max().item():.2e}")

        print("[DEBUG] Delaying .to(device) — use `move_to_device()`")

    def move_to_device(self):
        try:
            print(f"[MOVE] Moving model to device: {self.device}")
            self.to(self.device)
            print("[MOVE] Success.")
        except RuntimeError as e:
            print(f"[MOVE FAIL] {e}")
            print("[FALLBACK] Moving to CPU due to cpu error.")
            self.device = torch.device("cpu")
            self.to(self.device)

    def forward(self, context_emb: torch.Tensor, memory_emb: torch.Tensor) -> Dict[str, torch.Tensor]:
        context_emb = context_emb.to(self.device)
        memory_emb = memory_emb.to(self.device)

        x = torch.cat([context_emb, memory_emb], dim=-1)
        x = self.net(x)
        return {
            "logits": self.action_head(x),
            "confidence": torch.sigmoid(self.confidence_head(x)),
            "mistake": torch.sigmoid(self.mistake_head(x))
        }



# PATCHED MEMORY BUFFERS ========================================

class PatchedMemoryBuffer(MemoryBuffer):
    """
    Memory buffer that computes oracle_score and static usefulness_score on add.
    """
    def add(self, obs, actions, rewards, meta=None):
        if meta is None:
            meta = {}

        summary_vector = encoder(torch.tensor(obs).flatten().float().unsqueeze(0)).squeeze(0).detach().cpu().numpy()
        oracle_score = np.mean(rewards) if rewards is not None else 0.0
        usefulness_score = abs(oracle_score)

        meta["usefulness_score"] = usefulness_score

        entry = StrategicMemoryEntry(
            features=np.array(obs),
            actions=np.array(actions),
            outcomes=np.array(rewards),
            summary_vector=summary_vector,
            oracle_score=oracle_score,
            meta=meta
        )
        self.add_memory(entry)


class PatchedMemoryBufferV1(MemoryBuffer):
    """
    Memory buffer that uses lookahead reward to define usefulness_score.
    """
    def add(self, obs, actions, rewards, meta=None):
        if meta is None:
            meta = {}

        summary_vector = encoder(torch.tensor(obs).flatten().float().unsqueeze(0)).squeeze(0).detach().cpu().numpy()

        rewards = np.array(rewards)
        lookahead = 5
        future_reward = np.sum(rewards[-lookahead:])
        usefulness_score = float(future_reward)
        oracle_score = float(np.mean(rewards))

        meta["usefulness_score"] = usefulness_score

        entry = StrategicMemoryEntry(
            features=np.array(obs),
            actions=np.array(actions),
            outcomes=rewards,
            summary_vector=summary_vector,
            oracle_score=oracle_score,
            meta=meta
        )
        self.add_memory(entry)


import torch
import torch.nn as nn
import torch.nn.functional as F

class MemoryAttentionModule(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.query_proj = nn.Linear(dim, dim)
        self.key_proj = nn.Linear(dim, dim)
        self.value_proj = nn.Linear(dim, dim)

    def forward(self, query, memory):  
        """
        query:  [B, D]
        memory: [B, K, D]
        returns: [B, D], [B, K]  (attended memory, attention weights)
        """
        B, K, D = memory.shape
        q = self.query_proj(query).unsqueeze(1)         # [B, 1, D]
        k = self.key_proj(memory)                       # [B, K, D]
        v = self.value_proj(memory)                     # [B, K, D]

        attn_scores = torch.bmm(q, k.transpose(1, 2))   # [B, 1, K]
        attn_scores = attn_scores / (D ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)   # [B, 1, K]
        attended = torch.bmm(attn_weights, v).squeeze(1)  # [B, D]

        return attended, attn_weights.squeeze(1)



class HybridMemoryRetriever(nn.Module):
    def __init__(self, encoder, search_engine, dim=128, top_k=32):
        super().__init__()
        self.encoder = encoder  # TrajectoryEncoder (pretrained or trainable)
        self.search_engine = search_engine  # FAISS wrapper
        self.attn = MemoryAttentionModule(dim)
        self.top_k = top_k

    def forward(self, obs_sequence_batch):  # [B, seq_len, feat_dim]
        """
        Returns: retrieved_memory: [B, D], attn_weights: [B, K]
        """
        device = obs_sequence_batch.device
        B = obs_sequence_batch.shape[0]

        with torch.no_grad():
            context_emb = self.encoder(obs_sequence_batch.to(device))  # [B, D]
            context_np = context_emb.detach().cpu().numpy()

        topk_vectors = []

        for i in range(B):
            mem_vecs_np, _ = self.search_engine.search(context_np[i], top_k=self.top_k)
            mem_vecs_tensor = torch.tensor(mem_vecs_np, dtype=torch.float32, device=device)  # <- moved to correct device
            topk_vectors.append(mem_vecs_tensor)

        memory_tensor = torch.stack(topk_vectors).to(device)  # [B, K, D]
        retrieved, attn_weights = self.attn(context_emb.to(device), memory_tensor)
        return retrieved, attn_weights
