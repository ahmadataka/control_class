# Control Class Repository

This repository is organized around the cart-pole control examples, experiments, and course materials. The shared environment remains at the repo root as `continuous_cartpole.py` so tests and scripts can import it consistently.

## Structure

- `controllers/`: main controller implementations and control-analysis scripts
- `control-engineering/`: course-facing material kept as prepared for the control engineering project
- `experiment/`: generated experiment outputs and plotting utilities
- `rl/`: reinforcement learning training and evaluation scripts
- `models/`: saved RL model artifacts
- `templates/`: starter templates for student work
- `tests/`: small environment and control experiments/tests
- `student-submissions/`: archived student work and result files
- `assets/`: supporting static assets

## Duplicate Python Files

The repo contains intentional duplicates of:

- `templates/template_cartpole_classic.py`
- `templates/template_cartpole_pid.py`

Those same files are also kept under `control-engineering/sample-python-code/` because that folder is the course-distribution copy and was left unchanged on purpose.
