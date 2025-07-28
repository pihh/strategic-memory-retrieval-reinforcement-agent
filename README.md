# Roadmap

## Changes

From now on TradeRL will focus on expanding the environments with wrappers and handle custom policies externally. Since I'm a single dev and this project can get really complex, I'll assign all the workload I can to libraries that already do the heavylifting for me.

## V3 Overview

TraceRL implements a strategic RL agent enhanced by an external memory system and an attention-based advisor. The goal is to improve generalization and long-term decision-making in complex environments like financial trading.

The agent maintains a memory buffer of past encoded experiences (trajectories), retrieves relevant ones during each step using FAISS, and consults an **advisor module** that suggests actions and estimates confidence and potential mistakes. Memory usefulness is retrospectively scored using behavior alignment and rewards.

The system is structured for plug-and-play enhancements across memory storage, retrieval, scoring, and usage logic.

---

## Architecture Diagram

![Diagram](diagram.png)

---

## System Features

- **Memory tracking**: Stores summary-encoded trajectory representations per episode.
- **Context-aware memory retrieval**: Uses the last `N` observations as the query.
- **Advisor module**: Receives `[context, memory]` pair and outputs:

  - Action suggestion
  - Confidence score
  - Mistake probability

- **Memory usefulness scoring**: Retrospectively labels each memory based on reward-weighted behavioral alignment with oracle actions.
- **Modular integration**: PPO-compatible via `AdvisorFeatureWrapper` and `MemoryUsefulnessCallback`.

---

## Stages

| Phase | Name          | Superpower                       | Status  |
| ----- | ------------- | -------------------------------- | ------- |
| 0     | TraceRL       | Memory + Retrieval               | Done    |
| 1     | TraceRL+      | Usefulness + Self-eval           | Done    |
| 2     | TraceRL-C     | Contrastive Learning             | Ongoing |
| 3     | TraceRL-WM    | Predictive Imagination           | Next    |
| 4     | TraceRL-Curr  | Strategic Learning               | Future  |
| 5     | TraceRL-AM    | Active Memory Mgmt               | Future  |
| 6     | TraceRL-Xfer  | Cross-Episode Transfer           | Future  |
| 7     | TraceRL-ReAct | Deliberative Planning            | Future  |
| 8     | TraceRL-MO    | Multi-objective Reasoning        | Future  |
| 9     | TraceRL-X     | Fully Reflective Strategic Agent | Future  |
