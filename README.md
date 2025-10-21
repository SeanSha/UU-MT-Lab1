# Neural Language Model (LSTM) Training

This project implements a neural language model using LSTM for text generation on the WikiText-2 dataset.

## Files

- `nlm.py` - Main training script with LSTM implementation
- `model.py` - LSTM model definition
- `data.py` - Data loading and preprocessing utilities
- `generate.py` - Text generation script
- `jobs/run_gpu_assignment3.sh` - SLURM job script for GPU training
- `data/wikitext-2/` - WikiText-2 dataset

## Usage

### Local Training
```bash
python nlm.py --cuda --epochs 10
```

### SLURM GPU Training
```bash
sbatch jobs/run_gpu_assignment3.sh
```

## Features

- LSTM-based language model
- GPU acceleration support
- Gradient clipping
- Dropout regularization
- Model checkpointing
- Text generation capabilities

## Requirements

- PyTorch
- CUDA (for GPU training)
- tqdm (for progress bars)
