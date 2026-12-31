# Tabular-Multi-Agent-Reinforcement-algorithms

## Overview
This repository contains implementations of basic multi-agent tabular reinforcement learning algorithms, including PHC, WoLF-PHC, MAQ, and NashQ. It also provides custom grid and matrix environments designed to evaluate agent interactions, competition, and cooperation in multi-agent settings. The project includes a unified training loop with automatic logging of rewards, loss, and configuration saving.

---
## Results
|Algorithm|Environment|Plot|
|-|-|-|
|MAQ|GridV2|!(MAQ agent trained in GridV2 env)[plots/MAQ-GridV2.png]|
|MAQ|Matrix|!(MAQ agent trained in Matrix env)[plots/MAQ-Matrix.png]|
|NashQ|GridV1|!(NashQ agent trained in GridV1 env)[plots/NashQ-GridV1.png]|
|NashQ|GridV2|!(NashQ agent trained in GridV2 env)[plots/NashQ-GridV2.png]|
|NashQ|Matrix|!(NashQ agent trained in Matrix env)[plots/NashQ-Matrix.png]|
|PHC|Matrix|!(PHC agent trained in Matrix env)[plots/PHC-Matrix.png]|
|WoLF_PHC|Matrix|!(WoLF_PHC agent trained in Matrix env)[plots/WoLF_PHC-Matrix.png]|

---
## Algorithms
- **PHC**: Policy Hill-Climbing
- **WoLF_PHC**: Win or Learn Fast Policy Hill-Climbing
- **MAQ**: Multi-Agent Q-Learning
- **NashQ**: Nash Q-Learning (uses `nashpy` for exact Nash equilibrium computation via support enumeration)

---
## Environments
- **GridV1 / GridV2 / GridV3**: Custom grid-world environments with specific transition dynamics, collision penalties, and target rewards for multi-agent scenarios.
- **MatrixEnv**: A simple matrix game environment for testing fundamental multi-agent dynamics and payoff matrices.

---
## Dependencies
```text
numpy>=1.21.0
nashpy>=0.0.35
tqdm>=4.64.0
```

---
## Project structure
```text
Tabular-Multi-Agent-Reinforcement-algorithms
├── agents/
|   ├── PHC/                     # Policy Hill-Climbing agent implementation
|   ├── WoLF_PHC/                # Win or Learn Fast PHC agent implementation
|   ├── ma_q_leaning/            # Multi-Agent Q-Learning agent implementation
|   ├── nash_q_leaning/          # Nash Q-Learning agent implementation (uses nashpy)
|   ├── utils/                   # Utility functions (saving JSON/NumPy, helpers)
|   ├── base.py                  # Base agent class with training loop and logging
|   └── __init__.py
├── env/
|   ├── base.py                  # Base environment class
|   ├── configs.py               # Configuration dataclasses for environments
|   ├── envs.py                  # GridV1, GridV2, GridV3, and MatrixEnv implementations
|   └── __init__.py
├── logs/                        # Directory for training logs (JSON) and models (NumPy)
├── plots/                       # Directory for saving training plots
├── const.py                     # Global project constants
├── plot.py                      # Script for visualizing training results
└── train.py                     # Main training entry point
```

---
## Get started (Windows)
1. Download the project
```bash
    git clone https://github.com/Flahhhh/Tabular-Multi-Agent-Reinforcement-algorithms.git
    cd Tabular-Multi-Agent-Reinforcement-algorithms
```

2. Create venv and install dependencies
```bash
   py -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
```

3. Run training
```bash
   py train.py
```

## License
MIT License
