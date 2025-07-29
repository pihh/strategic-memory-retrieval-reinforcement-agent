
# NUMERIC AND DATAFRAME =====================================
import numpy as np
import pandas as pd
import sqlite3

# TORCH AND DEEP LEARNING ===================================
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.constants import DEFAULT_DEVICE

# TRAJECTORY ENCODER ========================================

class TrajectoryEncoder(nn.Module):
    """
    Dynamically built trajectory encoder that flattens and embeds sequences
    into a fixed-size vector for memory-based retrieval.

    Features:
        - Autodetects input dimension.
        - Rebuilds layers if input shape changes.
        - Supports Torch and NumPy encoding.
    """
    def __init__(self, embedding_dim: int = 128, device=DEFAULT_DEVICE):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.device = device 
        self.encoder = None
        self._built = False
        self.input_dim = None
        self.to(self.device)

    def build(self, input_dim: int):
        """
        Build or rebuild the encoder network for given input shape.

        Args:
            input_dim (int): Flattened feature size of input.
        """
        self.input_dim = input_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, self.embedding_dim),
            nn.ReLU(),
            nn.Linear(self.embedding_dim, self.embedding_dim)
        )
        self._built = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for embedding.

        Args:
            x (torch.Tensor): Input tensor (B, T*F)

        Returns:
            torch.Tensor: Embedded output (B, embedding_dim)
        """
        if not callable(x.size):
            print(x)
            print(f"x.size: {x.size}, callable: {callable(x.size)}")
        x = x.view(x.size(0), -1)
        input_dim = x.shape[1]

        if not self._built:
            self.build(input_dim)
        elif self.input_dim != input_dim:
            print(f"[TrajectoryEncoder] Rebuilding encoder: {self.input_dim} → {input_dim}")
            self.build(input_dim)

        return self.encoder(x)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Alias for `forward`, used for consistency.
        """
        return self.forward(x)

    def encode_numpy(self, features: np.ndarray) -> np.ndarray:
        """
        Encode a single trajectory in NumPy format.

        Args:
            features (np.ndarray): Trajectory (T, F) or flat (T*F,)

        Returns:
            np.ndarray: Embedded vector of shape (embedding_dim,)
        """
        with torch.no_grad():
            if features.ndim == 2:  # shape (T, F)
                x = torch.tensor(features, dtype=torch.float32).view(1, -1)
            elif features.ndim == 1:  # shape (T*F,)
                x = torch.tensor(features, dtype=torch.float32).view(1, -1)
            else:
                raise ValueError(f"[TrajectoryEncoder] Unexpected shape: {features.shape}")
            return self.forward(x).squeeze(0).numpy()


# TRAJECTORY COLLECTOR ========================================

class TrajectoryCollector:
    """
    Collects trajectory data (obs, actions, rewards, outcomes) for storage
    in memory or for offline analysis.

    Args:
        feature_dim (int): Number of observation features to retain.
    """
    def __init__(self, feature_dim: int):
        self.feature_dim = feature_dim
        self.reset()

    def reset(self):
        """
        Clear all recorded data.
        """
        self.observations = []
        self.actions = []
        self.rewards = []
        self.outcomes = []

    def record(self, obs: np.ndarray, action: int, reward: float, outcome: float = None):
        """
        Record a single step of the trajectory.

        Args:
            obs (np.ndarray): Observation vector (must match feature_dim).
            action (int): Action taken.
            reward (float): Immediate reward.
            outcome (float, optional): True outcome (e.g., final result), defaults to reward.
        """
        #  Safety check: ensure obs is array and correctly shaped
        obs = np.array(obs, dtype=np.float32)

        assert obs.ndim == 1, f"[TrajectoryCollector] Expected 1D obs, got shape {obs.shape}"
        assert obs.shape[0] >= self.feature_dim, (
            f"[TrajectoryCollector] obs length {obs.shape[0]} < feature_dim={self.feature_dim}"
        )

        obs_clipped = obs[:self.feature_dim]  # never overwrite `obs.size`!
        self.observations.append(obs_clipped)

        self.actions.append(int(action))
        self.rewards.append(float(reward))
        self.outcomes.append(float(outcome) if outcome is not None else float(reward))
