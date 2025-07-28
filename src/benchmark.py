import time

import torch
import torch.nn as nn

import numpy as np
import pandas as pd

from gymnasium.wrappers import RecordEpisodeStatistics
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from tabulate import tabulate
from tqdm import tqdm

from src.agent import TraceRL
from src.environments import MemoryTaskEnv
from src.memory import StrategicMemoryBuffer, StrategicMemoryTransformerPolicy

from src.constants import DEFAULT_DEVICE


def build_memory_agent(env, config):
    """
    Factory for creating an TraceRL with proper memory and aux modules.
    Args:
        env: Gymnasium environment.
        config: dict with agent, memory, policy, and aux setup.
    Returns:
        Initialized TraceRL agent.
    """
    mem_dim = config.get("mem_dim", 32)
    policy_class = config.get("policy_class", StrategicMemoryTransformerPolicy)
    memory = StrategicMemoryBuffer(
        obs_dim=env.observation_space.shape[0],
        action_dim=1,
        mem_dim=mem_dim,
        max_entries=config.get("max_entries", 16),
        device=config.get("device", DEFAULT_DEVICE)
    )
    aux_modules = config.get("aux_modules", [])
    agent = TraceRL(
        policy_class=policy_class,
        env=env,
        memory=memory,
        memory_learn_retention=config.get("memory_learn_retention", True),    
        memory_retention_coef=config.get("memory_retention_coef", 0.01),  
        aux_modules=aux_modules,
        device=config.get("device", DEFAULT_DEVICE),
        use_rnd=config.get("use_rnd", True),
        ent_coef=config.get("ent_coef", 0.1),
        learning_rate=config.get("learning_rate", 1e-3),
        her=config.get("her", False),
        verbose=config.get("verbose", 1),
        reward_norm=config.get("reward_norm", False),
    
    )
    return agent


class AgentPerformanceBenchmark:
    """
    Benchmark class for standardized evaluation and reporting of agent performance
    on memory-based RL tasks. Handles experiment setup, training, evaluation, and result display.
    """

    def __init__(self, env_config, memory_agent_config=None):
        """
        Initializes the benchmark runner with experiment parameters.

        Parameters
        ----------
        env_config : dict
            Environment and training configuration.
        memory_agent_config : dict or None
            If provided, specifies construction of memory-based agent.
        """
        self.env_config = env_config
        self.env = MemoryTaskEnv(
            delay=env_config["delay"],
            difficulty=env_config.get("difficulty", 0)
        )
        self.n_eval_episodes = env_config.get("n_eval_episodes", 20)
        self.verbose = env_config.get("verbose", 0)
        self.log_interval = env_config.get("log_interval", 250)
        self.learning_rate = env_config.get("learning_rate", 1e-3)
        self.total_timesteps = env_config.get("total_timesteps", 10000)
        self.eval_base = env_config.get("eval_base", False)
        self.mode_name = env_config.get(
            "mode_name", "EASY" if env_config.get("difficulty", 0) == 0 else "HARD"
        )
        self.memory_agent_config = memory_agent_config

    def print_train_results(self, reward, std, model_name):
        """Prints formatted summary of evaluation results."""
        print(
            f"[{model_name} @ MemoryTaskEnv with delay={self.env_config['delay']} in {self.mode_name} Mode]  "
            f"mean_ep_rew: {reward*100:.1f}% .  std_ep_rew: {std:.2f} in {self.n_eval_episodes} episodes"
        )

    def evaluate(self, model, model_name, deterministic=True, verbose=False):
        """
        Evaluates an agent over multiple episodes, balancing both target classes.
        Returns mean and std reward.
        """
        returns = []
        target_counter = [0, 0]
        eval_complete = False
        eval_runs = 0
        n_target_samples = int(self.n_eval_episodes / 2)

        while not eval_complete:
            if hasattr(model, "reset_trajectory") and callable(getattr(model, "reset_trajectory")):
                model.reset_trajectory()
            obs, _ = self.env.reset()
            target = int(obs[0])
            eval_runs += 1
            if eval_runs > 1000:
                print("Warning: Evaluation ran over 1000 attempts, aborting early.")
                break
            if target_counter[target] >= n_target_samples:
                continue
            target_counter[target] += 1
            done = False
            total_reward = 0.0
            while not done:
                action = model.predict(obs, deterministic=deterministic)
                if isinstance(action, tuple):
                    action = action[0]
                obs, reward, done, _, _ = self.env.step(action)
                total_reward += reward
            returns.append(total_reward)
            eval_complete = sum(target_counter) >= self.n_eval_episodes

        mean_return = np.mean(returns)
        std_return = np.std(returns)
        if verbose:
            self.print_train_results(mean_return, std_return, model_name)
        return mean_return, std_return

    def run(self):
        """
        Runs the full training and evaluation pipeline for all specified agents.
        Returns a list of dicts with experiment metrics.
        """
        results = []
        print(
            f"\nTraining in {self.mode_name} mode with delay of {self.env_config['delay']} steps\n"
        )

        # --- Agent setup list (order matters for report) ---
        agents = []
        if self.eval_base:
            agents.append(('PPO', lambda: PPO(
                'MlpPolicy',
                RecordEpisodeStatistics(self.env),
                learning_rate=self.learning_rate,
                verbose=self.verbose
            )))
            agents.append(('RecurrentPPO', lambda: RecurrentPPO(
                "MlpLstmPolicy",
                RecordEpisodeStatistics(self.env),
                verbose=self.verbose,
                learning_rate=self.learning_rate
            )))

        # --- Add your custom memory agent here ---
        if self.memory_agent_config is not None:
            agents.append(('TraceRL', lambda: build_memory_agent(
                self.env, self.memory_agent_config
            )))

        # --- Training & evaluation loop ---
        with tqdm(total=len(agents) * 2 + 1, desc="Benchmark Progress", unit="step") as pbar:
            for agent_name, agent_builder in agents:
                # TRAIN
                pbar.set_description(f"Training {agent_name}")
                start_time = time.time()
                model = agent_builder()
                model.learn(
                    total_timesteps=self.total_timesteps,
                    log_interval=self.log_interval
                )
                duration = time.time() - start_time
                pbar.update(1)
                # EVALUATE
                pbar.set_description(f"Evaluating {agent_name}")
                mean, std = self.evaluate(model, agent_name, verbose=False)
                pbar.update(1)
                results.append({
                    **self.env_config,
                    'agent': agent_name,
                    'mean_return': mean,
                    'std_return': std,
                    'duration': duration
                })
            pbar.set_description("Finalizing Results")
            pbar.update(1)

        # --- Format & Print Table ---
        pdf = pd.DataFrame(results)
        pdf = pdf[['agent', 'delay', 'mode_name', 'mean_return', 'std_return', 'duration']]
        pdf.rename(
            columns={
                "agent": "Agent",
                "delay": "Delay",
                "mode_name": "Mode",
                "mean_return": "Mean Ep Rew",
                "std_return": "Std Ep Rew",
                "duration": "Duration (s)"
            },
            inplace=True
        )
        print(tabulate(pdf, headers="keys", tablefmt="rounded_outline"))
        return results


class SimpleTransformerPolicy(nn.Module):
    def __init__(self, obs_dim, action_dim=2, mem_dim=32, nhead=4, n_layers=1):
        super().__init__()
        self.embed = nn.Linear(obs_dim, mem_dim)
        self.pos_embed = nn.Embedding(256, mem_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=mem_dim, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.policy_head = nn.Linear(mem_dim, action_dim)
        self.value_head = nn.Linear(mem_dim, 1)

    def forward(self, trajectory):
        T = trajectory.shape[0]
        x = self.embed(trajectory)
        pos = torch.arange(T, device=trajectory.device)
        x = x + self.pos_embed(pos)
        x = x.unsqueeze(0)
        x = self.transformer(x)
        feat = x[0, -1]
        logits = self.policy_head(feat)
        value = self.value_head(feat)
        return logits, value.squeeze(-1)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np

# -------------------------------
# Simple Transformer Policy (no memory module)
# -------------------------------
class SimpleTransformerPolicy(nn.Module):
    def __init__(self, obs_dim, action_dim=2, mem_dim=32, nhead=4, n_layers=1, **kwargs):
        super().__init__()
        self.mem_dim = mem_dim
        self.embed = nn.Linear(obs_dim, mem_dim)
        self.pos_embed = nn.Embedding(256, mem_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=mem_dim, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.policy_head = nn.Linear(mem_dim, action_dim)
        self.value_head = nn.Linear(mem_dim, 1)

    def forward(self, trajectory):
        T = trajectory.shape[0]
        x = self.embed(trajectory)
        pos = torch.arange(T, device=trajectory.device)
        x = x + self.pos_embed(pos)
        x = x.unsqueeze(0)
        x = self.transformer(x)
        feat = x[0, -1]    # Last token
        logits = self.policy_head(feat)
        value = self.value_head(feat)
        return logits, value.squeeze(-1)

# -------------------------------
# Baseline Transformer Agent
# -------------------------------
class TransformerAgent:
    def __init__(
        self,
        env,
        learning_rate=1e-3,
        gamma=0.99,
        lam=0.95,
        ent_coef=0.01,
        device="cpu",
        early_stop=True,
        early_stop_n_samples=100,
        early_stop_mean_threshold=0.95,
        early_stop_std_threshold=0.05,
        **kwargs
    ):
        self.env = env
        self.device = torch.device(device)
        self.gamma = gamma
        self.lam = lam
        self.ent_coef = ent_coef
        self.early_stop = early_stop
        self.early_stop_n_samples = early_stop_n_samples
        self.early_stop_mean_threshold = early_stop_mean_threshold
        self.early_stop_std_threshold = early_stop_std_threshold
        obs_dim = env.observation_space.shape[0]
        self.policy = SimpleTransformerPolicy(obs_dim=obs_dim, **kwargs).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.episode_rewards = []
        self.episode_lengths = []

    def run_episode(self):
        obs, _ = self.env.reset()
        done = False
        trajectory, actions, rewards, log_probs, values = [], [], [], [], []
        while not done:
            obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device)
            trajectory.append(obs_t)
            traj = torch.stack(trajectory)
            logits, value = self.policy(traj)
            dist = Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            obs, reward, done, _, _ = self.env.step(action.item())
            actions.append(action)
            log_probs.append(log_prob)
            rewards.append(torch.tensor(reward, dtype=torch.float32, device=self.device))
            values.append(value)
        return trajectory, actions, rewards, log_probs, values

    def learn(self, total_timesteps=2000, log_interval=100):
        steps, episodes = 0, 0
        start_time = time.time()
        while steps < total_timesteps:
            trajectory, actions, rewards, log_probs, values = self.run_episode()
            T = len(rewards)
            rewards_t = torch.stack(rewards)
            values_t = torch.stack(values)
            log_probs_t = torch.stack(log_probs)
            last_value = 0.0
            # Standard GAE computation (could import your compute_gae)
            advantages = self.compute_gae(rewards_t, values_t, last_value)
            returns = advantages + values_t.detach()

            policy_loss = -(log_probs_t * advantages.detach()).sum()
            value_loss = F.mse_loss(values_t, returns)
            entropy = torch.stack([Categorical(logits=self.policy(torch.stack(trajectory[:i+1]))[0]).entropy()
                                   for i in range(len(trajectory))]).mean()

            loss = (
                policy_loss
                + 0.5 * value_loss
                - self.ent_coef * entropy
            )
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_reward = sum([r.item() for r in rewards])
            self.episode_rewards.append(total_reward)
            self.episode_lengths.append(T)
            episodes += 1
            steps += T

            # Early stopping check
            if (
                self.early_stop and
                len(self.episode_rewards) >= self.early_stop_n_samples
            ):
                mean_rew = np.mean(self.episode_rewards[-self.early_stop_n_samples:])
                std_rew = np.std(self.episode_rewards[-self.early_stop_n_samples:])
                if mean_rew > self.early_stop_mean_threshold and std_rew <= self.early_stop_std_threshold:
                    elapsed = int(time.time() - start_time)
                    print(f"Early stopping: {episodes} episodes, mean reward {mean_rew:.2f}, std {std_rew:.2f}, time {elapsed}s")
                    return

            if episodes % log_interval == 0:
                elapsed = int(time.time() - start_time)
                mean_rew = np.mean(self.episode_rewards[-log_interval:])
                std_rew = np.std(self.episode_rewards[-log_interval:])
                mean_len = np.mean(self.episode_lengths[-log_interval:])
                print(f"[{episodes} eps | {steps} steps] rew: {mean_rew:.2f} ± {std_rew:.2f} | len: {mean_len:.1f} | time: {elapsed}s")

    def compute_gae(self, rewards, values, last_value):
        gamma, lam = self.gamma, self.lam
        advantages = torch.zeros_like(rewards)
        gae = 0
        for t in reversed(range(len(rewards))):
            next_value = values[t+1] if t + 1 < len(values) else torch.tensor(last_value, device=rewards.device)
            delta = rewards[t] + gamma * next_value - values[t]
            gae = delta + gamma * lam * gae
            advantages[t] = gae
        return advantages

    def evaluate(self, n_episodes=10, deterministic=False, verbose=True):
        returns = []
        for _ in range(n_episodes):
            obs, _ = self.env.reset()
            done = False
            trajectory = []
            total_reward = 0.0
            while not done:
                obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device)
                trajectory.append(obs_t)
                traj = torch.stack(trajectory)
                logits, _ = self.policy(traj)
                action = torch.argmax(logits).item() if deterministic else Categorical(logits=logits).sample().item()
                obs, reward, done, _, _ = self.env.step(action)
                total_reward += reward
            returns.append(total_reward)
        mean_return = np.mean(returns)
        std_return = np.std(returns)
        if verbose:
            print(f"TransformerAgent evaluation: mean return {mean_return:.2f} ± {std_return:.2f}")
        return mean_return, std_return
