# Tabular-Multi-Agent-Reinforcement-algorithms

## Overview
This repository contains implementations of basic multi-agent tabular reinforcement learning algorithms, including PHC, WoLF-PHC, MAQ, and NashQ. It also provides custom grid and matrix environments designed to evaluate agent interactions, competition, and cooperation in multi-agent settings. The project includes a unified training loop with automatic logging of rewards, loss, and configuration saving.

---
## Results
| **Algorithm** | **NashQ** | **WoLF-PHC** |
|-|-|-|
| **Environment** | **GridV2** | **Matrix** |
| **Plot** | <img src="plots/NashQ-GridV2.png" alt="NashQ agent trained in GridV2 env" width="700"> | <img src="plots/WoLFPHC-Matrix.png" alt="WoLF-PHC agent trained in Matrix env" width="700"> |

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

## Credits & References
- To the Bauman Moscow State Technical University (BMSTU) - for the [study guide / teaching materials](https://bmstu.press/catalog/item/7425/) upon which the project is based.
- WoLF-PHC: Bowling, M., & Veloso, M. (2002). Multiagent Learning Using a Variable Learning Rate. Artificial Intelligence, 136(2), 215-250.
- Nash Q-Learning: Hu, J., & Wellman, M. P. (2003). Nash Q-Learning for General-Sum Stochastic Games. Journal of Machine Learning Research, 4, 1039-1069.

## License
MIT License
