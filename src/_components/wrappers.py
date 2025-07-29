# NUMERIC AND DATAFRAME =====================================
import numpy as np
import pandas as pd
import sqlite3

# TORCH AND DEEP LEARNING ===================================
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.constants import DEFAULT_DEVICE

import gymnasium as gym
from gymnasium import spaces, Wrapper

from src._components.strategic_memory import StrategicMemoryEntry
from src._components.contrast import MemoryTripletSampler,triplet_loss
# ADVISOR FEATURE WRAPPER ========================================

class AdvisorFeatureWrapper(Wrapper):
    """
    Augments the environment with:
    - Context + memory embedding (concatenated to observation)
    - Memory retrieval based on current trajectory
    - Optional memory writing with strategic metadata

    Args:
        env: Base Gym environment.
        encoder: TrajectoryEncoder instance.
        advisor: Advisor model (used in callbacks).
        search_engine: FAISSPatternSearchEngine with memory_buffer.
        n_actions: Action space size.
        context_len: Number of steps in context window.
        write_enabled: Whether to store retrieved memories into buffer.
    """
    def __init__(self, env, encoder, advisor, search_engine, n_actions, context_len=10, write_enabled=True):
        super().__init__(env)
        self.encoder = encoder
        self.advisor = advisor
        self.search_engine = search_engine
        self.memory_buffer = search_engine.memory_buffer
        self.n_actions = n_actions
        self.context_len = context_len
        self.write_enabled = write_enabled

        # Episode buffers -------
        self.traj_obs = []
        self.traj_actions = []
        self.traj_rewards = []
        self.oracle_actions = []
        self.infos = []

        self.prev_obs = None
        self.step_idx = 0

        # Last embeddings -------
        self.last_context_emb = torch.zeros((1, encoder.embedding_dim))
        self.last_memory_emb = torch.zeros((1, encoder.embedding_dim))

        # Patch observation space -------
        obs_dim = env.observation_space.shape[0]
        embed_dim = encoder.embedding_dim
        augmented_dim = obs_dim + embed_dim * 2
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(augmented_dim,), dtype=np.float32
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        assert isinstance(obs, np.ndarray), f"[RESET] Expected ndarray, got {type(obs)}"
    
        # Reset episode buffers -------
        self.traj_obs.clear()
        self.traj_actions.clear()
        self.traj_rewards.clear()
        self.oracle_actions.clear()
        self.infos.clear()
        self.step_idx = 0
        self.prev_obs = obs
    
        # === Compute context window ===
        context_np = self._get_context_window().reshape(1, -1)
    
        # === Safety checks before tensor conversion ===
        if not isinstance(context_np, np.ndarray):
            raise ValueError("[RESET] Context window is not a numpy array")
    
        if np.isnan(context_np).any():
            raise ValueError("[RESET] NaNs detected in context window")
    
        expected_dim = getattr(self.encoder, 'input_dim', context_np.shape[-1])
        if context_np.shape[-1] != expected_dim:
            raise ValueError(f"[RESET] Context shape mismatch: expected {expected_dim}, got {context_np.shape[-1]}")
    
        # === Safe tensor conversion on CPU ===
        context_tensor = torch.tensor(context_np, dtype=torch.float32)
    
        # === Move to device AFTER verification ===
        device = next(self.encoder.parameters()).device
        context_tensor = context_tensor.to(device)
    
        # === Encode and retrieve memory ===
        with torch.no_grad():
            self.last_context_emb = self.encoder(context_tensor)
            self.last_memory_emb = self._retrieve_memory(self.last_context_emb)
    
        return self._augment_obs(obs), info


    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        assert isinstance(obs, np.ndarray), f"[STEP] Expected ndarray, got {type(obs)}"

        # Track step info -------
        info["step_idx"] = self.step_idx
        info["action_taken"] = int(action)
        info["oracle_action"] = info.get("oracle_action", None)
        self.infos.append(info)

        # Store previous observation -------
        if isinstance(self.prev_obs, np.ndarray):
            self.traj_obs.append(self.prev_obs.copy())
        else:
            print(f"[WARN] Invalid prev_obs: {type(self.prev_obs)}")

        self.traj_actions.append(action)
        self.traj_rewards.append(reward)
        self.oracle_actions.append(info.get("oracle_action", None))
        self.step_idx += 1
        self.prev_obs = obs

        # Store memory if episode ends -------
        if done and self.write_enabled:
            self._store_episode_memory()

        # Update embeddings -------
        
        context_tensor = torch.tensor(
            self._get_context_window().reshape(1, -1),
            dtype=torch.float32,
            device=next(self.encoder.parameters()).device  # dynamically move to encoder's device
        )
        with torch.no_grad():
            self.last_context_emb = self.encoder(context_tensor)
            self.last_memory_emb = self._retrieve_memory(self.last_context_emb)

        return self._augment_obs(obs), reward, done, truncated, info

    def _get_context_window(self) -> np.ndarray:
        obs_dim = self.prev_obs.shape[-1]
        if len(self.traj_obs) == 0:
            return np.zeros((self.context_len, obs_dim))
        elif len(self.traj_obs) >= self.context_len:
            return np.stack(self.traj_obs[-self.context_len:])
        else:
            pad_len = self.context_len - len(self.traj_obs)
            pad = np.zeros((pad_len, obs_dim), dtype=np.float32)
            return np.concatenate([pad, np.stack(self.traj_obs)], axis=0)

    def _retrieve_memory(self, context_tensor: torch.Tensor) -> torch.Tensor:
        if len(self.memory_buffer.memories) == 0:
            return torch.zeros((1, self.encoder.embedding_dim))

        query_vec = context_tensor.squeeze(0).detach().cpu().numpy()
        topk = self.search_engine.query(query_vec, k=1)
        if topk:
            return torch.tensor(topk[0].summary_vector, dtype=torch.float32).unsqueeze(0)
        else:
            return torch.zeros((1, self.encoder.embedding_dim))

    def _augment_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        context_arr = self.last_context_emb.detach().cpu().numpy().squeeze()
        memory_arr = self.last_memory_emb.detach().cpu().numpy().squeeze()
        return np.concatenate([raw_obs, context_arr, memory_arr], axis=0).astype(np.float32)

    def _store_episode_memory(self):
        try:
            features = np.stack(self.traj_obs[-self.context_len:])
            if features.shape[0] < self.context_len:
                pad = np.zeros((self.context_len - features.shape[0], features.shape[1]))
                features = np.concatenate([pad, features], axis=0)

            actions = np.array(self.traj_actions[-self.context_len:])
            rewards = np.array(self.traj_rewards[-self.context_len:])
            oracles = np.array(self.oracle_actions[-self.context_len:])
            oracle_score = float(np.sum(rewards))
            #summary = self.encoder.encode_numpy(features)
            # Debug: print where features is being processed
            #print(f"[DEBUG] features type: {type(features)} | dtype: {features.dtype}")

            # Convert to torch tensor manually and check device
            #features_tensor = torch.tensor(features, dtype=torch.float32)
            features_tensor = torch.tensor(features, dtype=torch.float32)
            if hasattr(self.encoder, 'device'):
                features_tensor = features_tensor.to(self.encoder.device)
            else:
                self.encoder.to(DEFAULT_DEVICE)
                features_tensor = features_tensor.to(DEFAULT_DEVICE)

            # Encode
            summary = self.encoder(features_tensor.unsqueeze(0)).detach().cpu().numpy()
            final_info = self.infos[-1] if self.infos else {}
            meta = {
                "trajectory_len": len(self.traj_obs),
                "step_idx": final_info.get("step_idx"),
                "oracle_action": final_info.get("oracle_action"),
                "action_taken": final_info.get("action_taken"),
                "oracle_action_seq": oracles.tolist(),
                "action_seq": actions.tolist(),
                "reward_seq": rewards.tolist(),
            }

            entry = StrategicMemoryEntry(
                features=features,
                actions=actions,
                outcomes=rewards,
                oracle_score=oracle_score,
                summary_vector=summary,
                meta=meta
            )
            self.memory_buffer.add_memory(entry)
            self.search_engine.build_index()

        except Exception as e:
            print(f"[MEMORY] Failed to store memory: {e}")

        # Clear episode buffers
        self.traj_obs.clear()
        self.traj_actions.clear()
        self.traj_rewards.clear()
        self.oracle_actions.clear()
        self.infos.clear()
    def get_context_sequence(self) -> np.ndarray:
        """
        Returns the most recent context window as a NumPy array.
        Shape: [context_len, obs_dim]
        """
        return self._get_context_window()

    def get_memory_embeddingV0(self) -> np.ndarray:
        """
        Returns the most recent retrieved memory embedding.
        Shape: [embedding_dim]
        """
        return self.last_memory_emb.detach().cpu().numpy().squeeze()
        
    def get_memory_embedding(self, return_tensor=False):
        if return_tensor:
            return self.last_memory_emb.detach()
        else:
            return self.last_memory_emb.detach().cpu().numpy().squeeze()

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import trange
import numpy as np
class OfflineMemoryTrainer(nn.Module):
    def __init__(self, encoder, attention_module, memory_buffer, search_engine, device=DEFAULT_DEVICE, top_k=5):
        super().__init__()
        self.encoder = encoder.to(device)
        self.attn = attention_module.to(device)
        self.memory_buffer = memory_buffer
        self.top_k = top_k
        self.device = device
        self.search_engine = search_engine
        self.triplet_sampler = MemoryTripletSampler(self.memory_buffer.memories)
        self.triplet_loss = triplet_loss
        self.optimizer = optim.Adam(
            list(self.encoder.parameters()) + list(self.attn.parameters()), lr=1e-4
        )

    def sample_batch(self, batch_size=64):
        triplets = self.triplet_sampler.sample_batch(batch_size=batch_size)

        def to_tensor(batch):
            batch_np = np.stack(batch).astype(np.float32)
            return torch.tensor(batch_np, device=self.device)

        anchors_np   = [t[0].features for t in triplets]
        positives_np = [t[1].features for t in triplets]
        negatives_np = [t[2].features for t in triplets]

        anchors   = to_tensor(anchors_np)
        positives = to_tensor(positives_np)
        negatives = to_tensor(negatives_np)

        anchor_labels   = [getattr(t[0], "label", 0) for t in triplets]
        positive_labels = [getattr(t[1], "label", 0) for t in triplets]

        return anchors, positives, negatives, anchor_labels, positive_labels

    def attention_supervision_loss(self, context_emb, topk_memory_vecs, topk_labels, temperature=0.1):
        if topk_memory_vecs.ndim != 3:
            raise ValueError(f"[attn_loss] Expected topk_memory_vecs with 3 dims (B, K, D), got shape {topk_memory_vecs.shape}")
        B, K, D = topk_memory_vecs.shape

        _, attn_weights = self.attn(context_emb, topk_memory_vecs)  # [B, K]

        target_weights = torch.stack([
            F.softmax(torch.tensor(labels, dtype=torch.float32) / temperature, dim=-1)
            for labels in topk_labels
        ]).to(self.device)

        return F.kl_div((attn_weights + 1e-8).log(), target_weights, reduction='batchmean')

    def train_epoch(self, batch_size=64):
        self.encoder.train()
        self.attn.train()

        anchors, positives, negatives, anchor_labels, _ = self.sample_batch(batch_size=batch_size)

        anchor_emb   = self.encoder(anchors)
        positive_emb = self.encoder(positives)
        negative_emb = self.encoder(negatives)

        loss_triplet = self.triplet_loss(anchor_emb, positive_emb, negative_emb)

        topk_vectors = []
        topk_labels = []

        for anchor_vector in anchors:
            context_emb = self.encoder(anchor_vector.unsqueeze(0))  # [1, D]
            query = context_emb.squeeze(0).detach().cpu().numpy()

            topk = self.search_engine.query(query, k=self.top_k)
            label_seq = [getattr(m, "label", 0) for m in topk]
            vecs = [np.squeeze(m.summary_vector) for m in topk]  # ✅ fix shape

            pad_size = self.top_k - len(vecs)
            if pad_size > 0:
                vecs += [np.zeros(self.encoder.embedding_dim, dtype=np.float32)] * pad_size
                label_seq += [0] * pad_size

            topk_vectors.append(torch.tensor(vecs, dtype=torch.float32))
            topk_labels.append(label_seq)

        try:
            topk_tensor = torch.stack(topk_vectors, dim=0).to(self.device)  # [B, K, D]
        except Exception as e:
            raise ValueError(f"[train_epoch] Failed to stack topk_vectors: {e}\nShapes: {[v.shape for v in topk_vectors]}")

        loss_attn = self.attention_supervision_loss(anchor_emb, topk_tensor, topk_labels)

        total_loss = loss_triplet + 0.5 * loss_attn
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return {
            "Total": float(total_loss.item()),
            "Triplet": float(loss_triplet.item()),
            "Attn": float(loss_attn.item())
        }

    def train(self, epochs=10, steps_per_epoch=100):
        for epoch in range(epochs):
            losses = []
            for _ in trange(steps_per_epoch, desc=f"Epoch {epoch+1}"):
                loss_dict = self.train_epoch()
                losses.append(loss_dict)

            avg = {k: np.mean([d[k] for d in losses]) for k in losses[0]}
            print(f"[Epoch {epoch+1}] Total={avg['Total']:.4f} | Triplet={avg['Triplet']:.4f} | Attn={avg['Attn']:.4f}")


def collect_memory_episodes(env, memory_buffer,episodes=10):
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            # Oracle-guided exploratory phase
            if hasattr(env.unwrapped, "oracle_action"):
                action = env.unwrapped.oracle_action(obs)
            else:
                action = env.action_space.sample()
            obs, rew, done, _, info = env.step(action)

    print(f"[Collector] Total memory entries: {len(memory_buffer.memories)}")