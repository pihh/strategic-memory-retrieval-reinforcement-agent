# Strategic Memory Retrieval

An experimental reinforcement learning agent with learnable episodic memory.

## Motivation

I started this project in 2025 to explore a question that I find particularly interesting in reinforcement learning: can an agent learn not only how to act, but also what is worth remembering?

In partially observable environments, the information required to make a decision may no longer be present in the current observation. Relevant events may have occurred hundreds or even thousands of steps earlier.

Rather than relying exclusively on recurrent hidden states or observation histories, this project explores an alternative approach based on external episodic memory, learnable retention and attention-based retrieval.

## Research Hypothesis

An agent that learns which experiences to retain, discard and retrieve may be better equipped to solve tasks involving long-term dependencies, partial observability and delayed rewards.

The objective is to investigate whether memory management can become part of the learning process itself, rather than being entirely defined by predefined retention and retrieval rules.

## Architecture

The experimental architecture combines Proximal Policy Optimization (PPO) with internal and external memory mechanisms.

The main components are:

- **Policy network:** responsible for action selection.
- **Internal memory:** maintains information about the current experience.
- **External episodic memory:** stores compressed representations of previous experiences.
- **Retention mechanism:** determines which experiences are worth preserving or discarding.
- **Attention-based retrieval:** identifies past experiences relevant to the current observation.
- **Value network:** estimates expected future returns.

The design aims to integrate memory retention and retrieval into the reinforcement learning process.

### Architecture Overview

```mermaid
flowchart TD
    A[Current Observation] --> B[Internal Memory]
    A --> C[Attention-Based Retrieval]

    B --> D[Learnable Retention]
    D -->|Store or Discard| E[Episodic Memory]
    E -->|Past Experiences| C

    B --> F[PPO Actor-Critic]
    C --> F

    F --> G[Action Selection]
    F --> H[Value Estimation]

    classDef input fill:#334155,color:#fff,stroke:#64748b
    classDef memory fill:#4c1d95,color:#fff,stroke:#8b5cf6
    classDef retention fill:#92400e,color:#fff,stroke:#f59e0b
    classDef network fill:#065f46,color:#fff,stroke:#10b981

    class A input
    class B,C,E memory
    class D retention
    class F,G,H network
```

*Conceptual overview of the proposed memory-augmented PPO architecture.*

## Design Objectives

- Learn which experiences are worth remembering.
- Retrieve relevant information when making decisions.
- Reduce dependence on recent observations.
- Investigate long-horizon decision-making.
- Avoid relying on task-specific memory cues.
- Support experimentation with alternative memory architectures.

## Related Approaches

The project draws inspiration from established research in memory-augmented reinforcement learning, recurrent networks and attention mechanisms.

| Approach | Memory mechanism |
|---|---|
| Recurrent PPO | Recurrent hidden state |
| Differentiable Neural Computer | Differentiable external memory |
| Neural Episodic Control | Episodic dictionary and nearest-neighbour retrieval |
| Neural Map | Spatially structured memory |
| MERLIN | Predictive latent memory |
| Decision Transformer | Trajectory-based sequence modelling |
| GTrXL | Transformer-based history representation |
| Strategic Memory Retrieval | Episodic memory with learnable retention and attention-based retrieval |

These approaches address memory and decision-making in different ways. The table describes architectural differences rather than relative performance.

## Experimental Evaluation

The proposed architecture is intended to be evaluated on environments where successful decision-making depends on information that is no longer directly observable.

Relevant evaluation criteria include:

- Mean episodic return
- Task success rate
- Sample efficiency
- Performance as observation delays increase
- Memory utilisation
- Computational and storage overhead
- Stability across random seeds

Useful comparisons would include standard PPO, recurrent PPO and alternative memory retention strategies.

Ablation studies would help isolate the contribution of the retention mechanism, external memory and attention-based retrieval.

## Limitations

This repository represents an exploratory research project, not a validated state-of-the-art reinforcement learning system.

Several questions remain open:

- Whether learned retention consistently improves performance over simpler memory strategies.
- How well the architecture generalises across different environments.
- How computational costs increase with memory capacity.
- Whether compressed trajectory representations preserve sufficient information.
- Whether attention weights provide meaningful insight into the agent's decisions.

Claims of superiority over existing methods require controlled, reproducible experiments.

## References

- Schulman et al. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
- Hausknecht and Stone (2015). Deep Recurrent Q-Learning for Partially Observable MDPs.
- Graves et al. (2016). [Hybrid Computing Using a Neural Network with Dynamic External Memory](https://www.nature.com/articles/nature20101).
- Blundell et al. (2016). [Model-Free Episodic Control](https://arxiv.org/abs/1606.04460).
- Pritzel et al. (2017). [Neural Episodic Control](https://arxiv.org/abs/1703.01988).
- Parisotto and Salakhutdinov (2018). Neural Map: Structured Memory for Deep Reinforcement Learning.
- Wayne et al. (2018). [Unsupervised Predictive Memory in a Goal-Directed Agent (MERLIN)](https://arxiv.org/abs/1803.10760).
- Parisotto et al. (2020). [Stabilizing Transformers for Reinforcement Learning](https://proceedings.mlr.press/v119/parisotto20a.html).
- Chen et al. (2021). [Decision Transformer: Reinforcement Learning via Sequence Modeling](https://arxiv.org/abs/2106.01345).
- Sukhbaatar et al. (2015). [End-To-End Memory Networks](https://arxiv.org/abs/1503.08895).

## Project Status

Independent experimental research project, originally developed in 2025.

## Author

**Filipe Sá**

Senior Software Engineer with a professional background in enterprise AI platforms, frontend architecture and full-stack development.

[GitHub](https://github.com/pihh/) | [Email](mailto:filipemotasa@hotmail.com)
