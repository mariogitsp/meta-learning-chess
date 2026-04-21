# Zero-Shot Chess Opening Move Prediction with Meta-Learning

This project provides a Google Colab-friendly notebook that trains and evaluates:

- a standard supervised baseline for next-move prediction in chess openings
- a first-order MAML meta-learning model that adapts to a held-out opening with only a few support examples

The main entry point is:

- [chess_opening_meta_learning_colab.ipynb](C:\Users\mario\Documents\Codex\2026-04-21-write-a-python-project-that-implements\chess_opening_meta_learning_colab.ipynb)

## What the notebook does

- Loads Lichess opening data from Hugging Face by default
- Optionally supports a Kaggle CSV export or a raw Lichess PGN file
- Converts opening lines into `(board position -> next move)` training examples
- Groups meta-learning tasks by opening name or ECO code
- Holds out one opening entirely for zero-shot testing
- Trains:
  - a baseline Transformer move predictor
  - a first-order MAML model with support/query episodic training
- Evaluates Top-1 accuracy and cross-entropy on the held-out opening before and after few-shot adaptation

## Colab usage

1. Open the notebook in Google Colab.
2. Enable a GPU runtime if available.
3. Run the install/setup cell.
4. Keep the default `cfg.data_source = "huggingface"` for the easiest path.
5. Run all cells to preprocess data, train both models, and evaluate on the held-out opening.

## Default dataset

The notebook defaults to:

- Hugging Face: [Lichess/chess-openings](https://huggingface.co/datasets/Lichess/chess-openings)

This dataset contains opening lines with:

- `eco`
- `name`
- `pgn`
- `uci`
- `epd`

The notebook also includes helper functions for:

- Kaggle CSV exports of the same openings dataset
- raw PGN game files from the official Lichess database

## Files

- [README.md](C:\Users\mario\Documents\Codex\2026-04-21-write-a-python-project-that-implements\README.md)
- [requirements-colab.txt](C:\Users\mario\Documents\Codex\2026-04-21-write-a-python-project-that-implements\requirements-colab.txt)
- [chess_opening_meta_learning_colab.ipynb](C:\Users\mario\Documents\Codex\2026-04-21-write-a-python-project-that-implements\chess_opening_meta_learning_colab.ipynb)

## Notes

- The move vocabulary is a universal UCI move space, so the model can score moves that never appeared in training openings as long as they are legal in the current position.
- The held-out opening is excluded from training tasks and used for zero-shot few-shot evaluation only.
- The notebook is written for Python 3.11 and PyTorch on Colab.
