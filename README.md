# Character-level RNN Language Model (from scratch)

A vanilla recurrent neural network implemented **entirely from scratch in PyTorch** — no `nn.RNN`, `nn.RNNCell`, or `nn.LSTM`. Every recurrent weight matrix is allocated and multiplied by hand, so the recurrence is fully explicit and transparent. It's trained as a next-character language model on the [`Shekswess/technical-manuals`](https://huggingface.co/datasets/Shekswess/technical-manuals) dataset from Hugging Face.

A good reference for understanding how RNN language models worked internally before the Transformer era.

## Features

- **Manual RNN cell** — `h_t = tanh(x_t·W_xhᵀ + h_{t-1}·W_hhᵀ + b_h)` with hand-allocated `nn.Parameter` tensors and explicit `F.linear` calls (`ManualRNNCell`).
- **Stacked multi-layer RNN** — an explicit Python time-loop feeds each layer's output into the next (`ManualRNN`).
- **Truncated BPTT** — hidden states are carried across consecutive batches within an epoch and `.detach()`-ed each step, so gradients flow back `seq_len` characters while state values warm-start the next batch.
- **Sliding-window dataset** — overlapping chunks (`stride < chunk`) yield far more training examples from the same corpus (`CharDataset`).
- **PyTorch `Dataset` / `DataLoader`** — shuffled, batched, `pin_memory`-enabled pipeline.
- **Train / validation split** — disjoint spans of the token stream (avoids leakage from overlapping windows) with **perplexity** reporting each epoch.
- **Fast cached generation** — the prompt is run once to prime the hidden-state cache; each new token then costs a single time-step instead of re-running the whole context.
- **`tqdm` everywhere** — dataset loading, encoding, per-epoch batches, validation, and generation.

## Project layout

```
.
├── pyproject.toml          # uv-managed deps (torch, datasets, tqdm)
├── uv.lock
├── main.ipynb              # (empty — notebook stub)
└── rnn_from_scratch.py     # the whole model + data pipeline + training loop
```

## Setup & run

This project uses [`uv`](https://docs.astral.sh/uv/) throughout — no manual venv or pip.

```bash
# install dependencies into an isolated .venv
uv sync

# train + generate (single command)
uv run python rnn_from_scratch.py
```

Requires Python ≥ 3.13 and a CUDA GPU for the configured speeds (falls back to CPU automatically).

## Configuration

Constants live at the top of `rnn_from_scratch.py` and in `main()`:

| Setting        | Default | Where                         |
|----------------|---------|-------------------------------|
| `SEED`         | 1337    | module-level                  |
| `seq_len`      | 64      | `main()`                      |
| `batch_size`   | 64      | `main()`                      |
| `stride`       | 16      | `main()` (overlap = 64-16=48) |
| `embed_dim`    | 64      | `main()`                      |
| `hidden_size`  | 256     | `main()`                      |
| `num_layers`   | 2       | `main()`                      |
| `dropout`      | 0.1     | `main()`                      |
| `epochs`       | 15      | `train()`                     |
| `lr`           | 3e-3    | `train()`                     |
| `val_frac`     | 0.1     | `split_corpus()`              |

## Architecture

```
token ids  →  Embedding  →  ManualRNN (2 layers)  →  Dropout  →  Linear  →  logits
(B, T)         (B, T, 64)     (B, T, 256)            (B, T, 256)        (B, T, 70)
```

The `ManualRNN.forward` time-loop steps through `T` timesteps, and for each timestep runs each layer's `ManualRNNCell` sequentially. Hidden states are threaded between batches for truncated BPTT.

## Expected output

```
Using device: cuda
Corpus: 502,191 chars, vocab size: 70
Train tokens: 451,971  Val tokens: 50,220
Sliding-window: chunk=65, stride=16
Train chunks: 28243  Val chunks: 3135
Model parameters: 235,974
[init] val_loss=4.261  val_ppl=70.9
Epoch: 100%|██████████| 15/15 [01:00<00:00,  4.0s/ep, tr=0.642, vl=0.651, ppl=1.9]
================ FINAL SAMPLES ================
--- prompt: 'Technical ' ...
--- prompt: 'The system ' ...
--- prompt: 'Maintenance ' ...
```

A trained model reaches ~1.9 validation perplexity (it's a small 70-char vocabulary over repetitive technical-manual prose, so the loss drops fast).

## Files of interest (code references)

- `ManualRNNCell.forward` — `rnn_from_scratch.py:82` — the single hand-written timestep.
- `ManualRNN.forward` — `rnn_from_scratch.py:140` — explicit time-loop + TBPTT state threading.
- `CharDataset.__getitem__` — `rnn_from_scratch.py:255` — sliding-window slice.
- `CharRNNLanguageModel.generate` — `rnn_from_scratch.py:185` — cached-state generation.
- `evaluate` — `rnn_from_scratch.py:288` — cross-entropy + perplexity.
- `train` — `rnn_from_scratch.py:322` — truncated-BPTT training loop with `.detach()`.