# VMASK

Official implementation for our work under review at IEEE Transactions on
Information Forensics and Security (TIFS).

This repository provides the VMASK source code, experimental configurations,
and execution scripts.

## Repository Contents

- `src/vmask_exp/`: VMASK and learning implementation.
- `scripts/`: experiment, benchmark, and summarization entry points.
- `configs/`: experimental configurations.
- `tests/`: protocol and regression tests.
- `requirements.txt`: Python dependencies.

## Environment

Use the Python version specified in `pyproject.toml` to install this release.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-torch.txt
python -m pip install -r requirements.txt
python -m pip install -e .
```
## Datasets

The experiments use two publicly available datasets, MNIST and CIFAR-10.
The implementation supports downloading and loading both datasets
through torchvision.

## Verification

```bash
python -m unittest discover -s tests -v
```
