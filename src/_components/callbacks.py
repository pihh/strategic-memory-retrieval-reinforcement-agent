import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3.common.callbacks import BaseCallback
from src.constants import DEFAULT_DEVICE

class MemoryUsefulnessCallback(BaseCallback):
    def __init__(self, memory_buffer, advisor, encoder, verbose=0):
        super().__init__(verbose)
        self.memory_buffer = memory_buffer
        self.advisor = advisor
        self.encoder = encoder
        self.optimizer = torch.optim.Adam(self.advisor.parameters(), lr=1e-3)

        self.acc_policy_buffer = []
        self.acc_oracle_buffer = []
        self.usefulness_scores = []

        self.proj = None  # Optional projection layer

    def get_wrapped_env(self):
        if hasattr(self.training_env, 'envs'):
            return self.training_env.envs[0]
        return self.training_env

    def _on_step(self) -> bool:
        try:
            device = self.advisor.device
            env = self.get_wrapped_env()

            if not hasattr(env, "get_context_sequence"):
                raise AttributeError("Wrapped environment does not expose `get_context_sequence()`")

            context = env.get_context_sequence()  # (T, context_dim)
            memory = env.get_memory_embedding()   # (embedding_dim,)

            context_tensor = torch.tensor(context, dtype=torch.float32, device=device).unsqueeze(0)  # [1, T, D]
            memory_tensor = torch.tensor(memory, dtype=torch.float32, device=device).view(1, 1, -1)  # [1, 1, D]

            # Apply projection if context_dim != embedding_dim
            if context_tensor.shape[-1] != memory_tensor.shape[-1]:
                if self.proj is None:
                    self.proj = torch.nn.Linear(context_tensor.shape[-1], memory_tensor.shape[-1]).to(device)
                context_tensor = self.proj(context_tensor)

            memory_tensor = memory_tensor.expand_as(context_tensor)  # [1, T, D]

            advisor_out = self.advisor(context_tensor, memory_tensor)
            suggested_logits = advisor_out["logits"]  # [1, T, n_actions]
            confidence = advisor_out["confidence"]    # [1, T, 1]
            mistake_pred = advisor_out["mistake"]     # [1, T, 1]

            actions = torch.as_tensor(self.locals["actions"], dtype=torch.long, device=device).view(-1)
            oracle_action = self.locals["infos"][0].get("oracle_action", None)
            oracle_tensor = torch.tensor([oracle_action], dtype=torch.long, device=device) if oracle_action is not None else None

            # Get final timestep prediction and targets
            suggested_logits = suggested_logits[:, -1, :]  # [1, n_actions]
            confidence = confidence[:, -1, :]              # [1, 1]
            mistake_pred = mistake_pred[:, -1, :]          # [1, 1]

            action_tensor = actions[-1].view(1)  # [1]
            suggested_action = torch.argmax(suggested_logits, dim=-1)  # [1]

            # Targets
            mistake_label = (suggested_action != action_tensor).float().view(1, 1)

            rewards = self.locals.get("rewards", None)
            if rewards is None:
                conf_target = torch.zeros_like(confidence)
            elif isinstance(rewards, (float, int)):
                conf_target = torch.tensor([[rewards]], dtype=torch.float32, device=device)
            else:
                conf_target = torch.tensor(rewards, dtype=torch.float32, device=device)
                if conf_target.ndim == 1:
                    conf_target = conf_target.view(1, 1)
                if conf_target.shape != confidence.shape:
                    conf_target = conf_target.expand_as(confidence)

            loss_ce = F.cross_entropy(suggested_logits, action_tensor)
            loss_conf = F.mse_loss(confidence, conf_target)
            loss_mistake = F.binary_cross_entropy(mistake_pred, mistake_label)
            loss_total = loss_ce + loss_conf + loss_mistake

            self.optimizer.zero_grad()
            loss_total.backward()
            self.optimizer.step()

            self.acc_policy_buffer.append((suggested_action == action_tensor).float().mean().item())
            if oracle_tensor is not None and oracle_tensor.ndim == 1:
                self.acc_oracle_buffer.append((suggested_action == oracle_tensor).float().mean().item())

            if self.n_calls % 50 == 0 and self.verbose > 0:
                self.logger.record("advisor/policy_action", action_tensor.item())
                self.logger.record("advisor/suggested_action", suggested_action.item())
                self.logger.record("advisor/loss_ce", loss_ce.item())
                self.logger.record("advisor/loss_conf", loss_conf.item())
                self.logger.record("advisor/loss_mistake", loss_mistake.item())

        except Exception as e:
            print(f"[MemoryUsefulnessCallback ERROR] {e}")
            return True

        return True

    def _on_rollout_end(self):
        env = self.get_wrapped_env()

        if self.acc_policy_buffer:
            self.logger.record("advisor/accuracy_vs_policy", np.mean(self.acc_policy_buffer))
        if self.acc_oracle_buffer:
            self.logger.record("advisor/accuracy_vs_oracle", np.mean(self.acc_oracle_buffer))

        self.acc_policy_buffer.clear()
        self.acc_oracle_buffer.clear()

        scores = [m.oracle_score for m in self.memory_buffer.memories if hasattr(m, "oracle_score")]
        if scores:
            usefulness = float(np.mean(scores))
            self.logger.record("memory/usefulness_mean", usefulness)
            self.usefulness_scores.append(usefulness)

        if hasattr(env, "search_engine") and hasattr(env.search_engine, "memory_buffer"):
            buffer = env.search_engine.memory_buffer
            if hasattr(buffer, "retrospectively_score_usefulness"):
                buffer.retrospectively_score_usefulness()


import os
import torch
import pickle
from stable_baselines3 import PPO


class StrategicCheckpointManager:
    def __init__(self, path="checkpoints"):
        self.path = path
        os.makedirs(self.path, exist_ok=True)

    def save_all(self, model, encoder, attention_module, advisor,
                 memory_buffer, search_engine, run_id="default"):
        run_path = os.path.join(self.path, run_id)
        os.makedirs(run_path, exist_ok=True)

        # Save PPO model
        model.save(os.path.join(run_path, "ppo_model.zip"))

        # Save encoder and attention
        torch.save(encoder.state_dict(), os.path.join(run_path, "contrastive_encoder.pth"))
        torch.save(attention_module.state_dict(), os.path.join(run_path, "memory_attention.pth"))

        # Save advisor if not None
        if advisor is not None:
            torch.save(advisor.state_dict(), os.path.join(run_path, "advisor.pth"))

        # Save memory buffer entries
        with open(os.path.join(run_path, "memory_buffer.pkl"), "wb") as f:
            pickle.dump(memory_buffer.memories, f)

        # Save FAISS index
        if hasattr(search_engine, "save_index"):
            search_engine.save_index(os.path.join(run_path, "faiss.index"))

        print(f"[CheckpointManager] Saved all to: {run_path}")

    def load_all(self, model, encoder, attention_module, advisor,
                 memory_buffer, search_engine, vec_env, run_id="default", device=DEFAULT_DEVICE):
        run_path = os.path.join(self.path, run_id)

        # Load PPO model
        model = PPO.load(os.path.join(run_path, "ppo_model.zip"), env=vec_env, device=device)

        # Load encoder and attention
        encoder.load_state_dict(torch.load(os.path.join(run_path, "contrastive_encoder.pth"), map_location=device))
        attention_module.load_state_dict(torch.load(os.path.join(run_path, "memory_attention.pth"), map_location=device))
        encoder.eval()
        attention_module.eval()

        # Load advisor
        if advisor is not None:
            advisor.load_state_dict(torch.load(os.path.join(run_path, "advisor.pth"), map_location=device))
            advisor.move_to_device()

        # Load memory buffer entries
        with open(os.path.join(run_path, "memory_buffer.pkl"), "rb") as f:
            memory_buffer.memories = pickle.load(f)

        # Load FAISS index
        if hasattr(search_engine, "load_index"):
            search_engine.load_index(os.path.join(run_path, "faiss.index"))

        print(f"[CheckpointManager] Loaded all from: {run_path}")
        return model

    @staticmethod
    def describe():
        print("""
# SAVE ---------------------------

ckpt = StrategicCheckpointManager()
vec_env = DummyVecEnv([lambda: make_env(phase=1)])  # You must provide env here

model = ckpt.load_all(
    model=None,
    encoder=encoder,
    attention_module=attention_module,
    advisor=advisor,
    memory_buffer=memory_buffer,
    search_engine=search_engine,
    vec_env=vec_env,
    run_id="phase2b",
    device="cpu"
)


# LOAD ---------------------------

ckpt = StrategicCheckpointManager()
ckpt.save_all(
    model=model,
    encoder=encoder,
    attention_module=attention_module,
    advisor=advisor,
    memory_buffer=memory_buffer,
    search_engine=search_engine,
    run_id="phase2b"
)
""")