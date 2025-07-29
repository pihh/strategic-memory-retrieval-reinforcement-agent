import os
import torch
import random
import warnings
import numpy as np
import gymnasium as gym


warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'  # 0=all, 1=INFO, 2=WARNING, 3=ERROR
os.environ["cpu_LAUNCH_BLOCKING"] = "1"


# ──────────────────────────────────────────────────────────────
# 1. Seed management to ensure every exp is fair and 
#    both candidate and baselines are trained
#    and testes in the same conditions
# ──────────────────────────────────────────────────────────────

class SeedManager:
    """
    SeedManager handles global seeding across random, numpy, torch, and gymnasium.
    It ensures reproducibility and consistent random state across the entire project.
    """
    _seed = None  

    @staticmethod
    def set_seed(seed: int, deterministic_torch: bool = False, verbose=0):
        """
        Set and apply the global seed.

        Args:
            seed (int): The global seed value.
            deterministic_torch (bool): Whether to enforce deterministic torch behavior.
        """
        SeedManager._seed = seed

        # Python
        random.seed(seed)

        # Numpy
        np.random.seed(seed)

        # Torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = deterministic_torch
        torch.backends.cudnn.benchmark = not deterministic_torch

        # Env vars
        os.environ["PYTHONHASHSEED"] = str(seed)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"  # for CUDA >= 10.2 and deterministic behavior
        
        if verbose == 1:
            print(f"[SeedManager] Seed set to {seed}")

    @staticmethod
    def get_seed() -> int:
        return SeedManager._seed

    @staticmethod
    def get_random_state() -> np.random.RandomState:
        """Returns a compatible random state for scikit-learn."""
        assert SeedManager._seed is not None, "Seed not set yet."
        return np.random.RandomState(SeedManager._seed)

    @staticmethod
    def make_env(env_id: str, **kwargs) -> gym.Env:
        """
        Creates a Gymnasium environment and seeds it automatically.

        Args:
            env_id (str): Gym environment ID.
            **kwargs: Extra kwargs to pass to `gym.make`.

        Returns:
            gym.Env: A seeded Gymnasium environment.
        """
        env = gym.make(env_id, **kwargs)
        if SeedManager._seed is not None:
            env.reset(seed=SeedManager._seed)
        return env


    
def boot(seed:int = 314):
    SeedManager.set_seed(seed)

    return SeedManager.get_seed()

boot()