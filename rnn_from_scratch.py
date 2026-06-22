from __future__ import annotations

import math
import random
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 1337
random.seed(SEED)
torch.manual_seed(SEED)

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# ===========================================================================
# 1. Data: load + build a character-level vocabulary
# ===========================================================================
def load_corpus() -> str:
    """Concatenate the `text` field of every example into one big string."""
    print("Loading Shekswess/technical-manuals ...")
    ds = load_dataset("Shekswess/technical-manuals", split="train")
    # Column access; iterating the Dataset row-by-row is stub-typed awkwardly,
    # so pull the whole `text` column (a list[str]) and join over tqdm.
    texts = cast(list[str], ds["text"])
    parts: list[str] = []
    for t in tqdm(texts, desc="Concatenating", unit="ex"):
        parts.append(t)
    # separate examples with newlines so the model learns paragraph boundaries
    return "\n\n".join(parts)


def build_vocab(text: str) -> tuple[dict[str, int], dict[int, str]]:
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    return stoi, itos


# ===========================================================================
# 2. Manual vanilla RNN cell — implemented from scratch
# ===========================================================================
class ManualRNNCell(nn.Module):
    """A single vanilla-RNN time-step, written by hand.

        h_t = tanh( x_t @ W_xh.T + h_{t-1} @ W_hh.T + b_h )

    No `nn.RNNCell` is used; the parameters are plain `nn.Parameter` tensors and
    the recurrence is an explicit `torch.mm`.
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Input-to-hidden weights  (hidden_size, input_size)
        self.W_xh = nn.Parameter(torch.empty(hidden_size, input_size))
        # Hidden-to-hidden weights (hidden_size, hidden_size)
        self.W_hh = nn.Parameter(torch.empty(hidden_size, hidden_size))
        # Hidden bias
        self.b_h = nn.Parameter(torch.zeros(hidden_size))
        self._init_parameters()

    def _init_parameters(self) -> None:
        # Xavier/Glorot uniform, matching what nn.RNNCell does
        std = 1.0 / math.sqrt(self.hidden_size)
        nn.init.uniform_(self.W_xh, -std, std)
        nn.init.uniform_(self.W_hh, -std, std)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """
        x: (B, input_size)   one time-step of inputs for the whole batch
        h: (B, hidden_size)  previous hidden state
        returns new hidden state (B, hidden_size)
        """
        # x @ W_xh.T -> (B, hidden_size),  h @ W_hh.T -> (B, hidden_size)
        return torch.tanh(F.linear(x, self.W_xh) + F.linear(h, self.W_hh) + self.b_h)

    def init_hidden(self, batch_size: int) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_size, device=self.W_xh.device)


class ManualRNN(nn.Module):
    """Stack of `num_layers` manual RNN cells applied over a full sequence.

    The time-loop is explicit Python — we step through `seq_len` times, feeding
    each cell the previous layer's output at that step. This is the slow but
    transparent way to build an RNN, which is the point of this exercise.

    Supports truncated BPTT: pass an `h_states` list into `forward` (carried from
    the previous batch) and it returns the final per-layer hidden states so the
    caller can detach them and thread them into the next batch.
    """

    def __init__(self, input_size: int, hidden_size: int, num_layers: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        cells = []
        for layer in range(num_layers):
            in_size = input_size if layer == 0 else hidden_size
            cells.append(ManualRNNCell(in_size, hidden_size))
        self.cells = nn.ModuleList(cells)

    def init_hidden(self, batch_size: int) -> list[torch.Tensor]:
        return [cast(ManualRNNCell, self.cells[i]).init_hidden(batch_size)
                for i in range(len(self.cells))]

    def forward(
        self,
        x: torch.Tensor,
        h_states: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """x: (B, T, input_size).

        Returns (outputs (B, T, hidden_size), final_h_states per layer).
        If `h_states` is None, hidden states are zero-initialised.
        """
        B, T, _ = x.shape
        if h_states is None:
            h_states = [cast(ManualRNNCell, self.cells[i]).init_hidden(B)
                        for i in range(len(self.cells))]
        h_out: list[torch.Tensor] = h_states
        outputs = []
        for t in range(T):
            layer_in = x[:, t, :]
            for li in range(len(self.cells)):
                cell = cast(ManualRNNCell, self.cells[li])
                h_out[li] = cell(layer_in, h_out[li])
                layer_in = h_out[li]
            outputs.append(layer_in)
        return torch.stack(outputs, dim=1), h_out  # (B, T, H), list[H]


# ===========================================================================
# 3. Full language model: embedding -> stacked manual RNN -> output head
# ===========================================================================
class CharRNNLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_size: int,
                 num_layers: int, dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.rnn = ManualRNN(embed_dim, hidden_size, num_layers)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(
        self,
        idx: torch.Tensor,
        h_states: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """idx: (B, T) token ids -> (logits (B, T, vocab_size), final h_states)."""
        x = self.embed(idx)                  # (B, T, embed_dim)
        y, h_states = self.rnn(x, h_states)  # (B, T, hidden_size)
        y = self.dropout(y)
        return self.head(y), cast(list[torch.Tensor], h_states)

    def step(
        self,
        idx: torch.Tensor,
        h_states: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Single-time-step forward for fast generation.

        idx: (B, 1)         one freshly sampled token id
        h_states: list of (B, H) per layer — mutated in place & returned
        returns logits (B, 1, vocab) and updated h_states.
        """
        x = self.embed(idx)                  # (B, 1, embed_dim)
        y, h_states = self.rnn(x, h_states)  # (B, 1, hidden)
        return self.head(y), h_states

    @torch.no_grad()
    def generate(
        self,
        stoi: dict[str, int],
        itos: dict[int, str],
        prompt: str,
        n_new: int = 300,
        temperature: float = 0.85,
    ) -> str:
        """Generate text with *cached* hidden states.

        The prompt is run once to prime the per-layer hidden state cache; each
        new token then costs a single time-step instead of re-running the whole
        context, which is O(n_new * seq_len) -> O(n_new).
        """
        self.eval()
        ids = [stoi[c] for c in prompt if c in stoi]
        if not ids:
            ids = [stoi[" "]]
        x = torch.tensor([ids], device=DEVICE)         # (1, T)

        # Prime the cache: run the whole prompt once and keep the final h_states.
        h_states = self.rnn.init_hidden(1)
        logits, h_states = self.forward(x, h_states)  # (1, T, vocab)
        last_logits = logits[:, -1, :] / temperature  # (1, vocab)

        out_ids: list[int] = list(ids)
        bar = tqdm(range(n_new), desc="Generating", unit="tok")
        for _ in bar:
            probs = F.softmax(last_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # (1, 1)
            out_ids.append(int(next_id.item()))
            # Single-step forward with the cached hidden state — cheap.
            logits, h_states = self.step(next_id, h_states)   # (1, 1, vocab)
            last_logits = logits[:, -1, :] / temperature      # (1, vocab)

        self.train()
        return "".join(itos[i] for i in out_ids)


# ===========================================================================
# 4. Data pipeline: encode + torch Dataset / DataLoader
# ===========================================================================
def encode_text(text: str, stoi: dict[str, int]) -> torch.Tensor:
    # tqdm over each character is too granular; chunk it.
    chunk = 10_000
    ids: list[int] = []
    for i in tqdm(range(0, len(text), chunk), desc="Encoding", unit="chunk"):
        ids.extend(stoi[c] for c in text[i : i + chunk])
    return torch.tensor(ids, dtype=torch.long)


class CharDataset(Dataset):
    """Sliding-window character-level dataset.

    Slices a 1-D token tensor into overlapping chunks of length `seq_len + 1`
    spaced `stride` tokens apart. With `stride < seq_len + 1` the windows overlap,
    yielding many more training examples from the same corpus
    (n = (len - chunk) // stride + 1 instead of len // chunk).

    `__getitem__` returns one chunk of length `seq_len + 1` so the caller can
    split it into input (`chunk[:-1]`) / target (`chunk[1:]`).
    """

    def __init__(self, data: torch.Tensor, seq_len: int, stride: int):
        if data.dim() != 1:
            raise ValueError(f"Expected a 1-D token tensor, got shape {tuple(data.shape)}")
        self.chunk = seq_len + 1
        if stride < 1:
            raise ValueError("stride must be >= 1")
        n = (data.size(0) - self.chunk) // stride + 1
        if n <= 0:
            raise ValueError("Corpus is shorter than one chunk — reduce seq_len.")
        self.data = data
        self.stride = stride
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> torch.Tensor:
        start = idx * self.stride
        return self.data[start : start + self.chunk]


# ===========================================================================
# 5. Train / validation split + perplexity
# ---------------------------------------------------------------------------
# NB: we split the *token tensor* (not the examples) so train and val come from
# disjoint spans of the corpus. This avoids leakage that an example-wise split
# would have with overlapping sliding-window chunks.
# ===========================================================================
def split_corpus(
    data: torch.Tensor,
    val_frac: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = data.size(0)
    cut = int(n * (1.0 - val_frac))
    return data[:cut], data[cut:]


@torch.no_grad()
def evaluate(
    model: CharRNNLanguageModel,
    loader: DataLoader,
) -> tuple[float, float]:
    """Return (avg cross-entropy loss, perplexity) over `loader`.

    Hidden states are NOT carried here — validation reinitialises per batch so
    every chunk is scored independently, which matches how perplexity is normally
    reported for an LM.
    """
    model.eval()
    n_chars = model.head.out_features
    total_loss = 0.0
    total_tokens = 0
    bar = tqdm(loader, desc="  Val  ", unit="batch", leave=False)
    for block in bar:
        block = block.to(DEVICE, non_blocking=True)  # (B, seq_len+1)
        inp = block[:, :-1].contiguous()
        tgt = block[:, 1:].contiguous()
        logits, _ = model(inp)                       # (B, T-1, vocab)
        loss = F.cross_entropy(
            logits.reshape(-1, n_chars), tgt.reshape(-1), reduction="sum"
        )
        total_loss += loss.item()
        total_tokens += tgt.numel()
    model.train()
    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity


# ===========================================================================
# 6. Training loop with truncated BPTT (hidden-state carry-over)
# ===========================================================================
def train(
    model: CharRNNLanguageModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    stoi: dict[str, int],
    itos: dict[int, str],
    epochs: int = 15,
    lr: float = 3e-3,
    sample_every: int = 5,
) -> None:
    optim = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()

    n_chars = model.head.out_features
    epoch_bar = tqdm(range(1, epochs + 1), desc="Epoch", unit="ep")
    for epoch in epoch_bar:
        # ---------------------------------------------------------------
        # Truncated BPTT: carry a per-batch hidden state through the epoch.
        # We can't carry across different batch identities when shuffle=True,
        # so we keep one hidden state per *position in the shuffled order*
        # (the DataLoader gives us a fresh random order each epoch but the
        # same batch_size throughout). The trick: detach the hidden state
        # after each step so gradients truncate at `seq_len` chars while the
        # *values* still flow forward as a warm start for the next batch.
        # ---------------------------------------------------------------
        running_loss = 0.0
        n_batches = 0
        carry: list[torch.Tensor] | None = None   # hidden cache for TBPTT
        batch_bar = tqdm(
            train_loader, desc=f"  ep{epoch} train ", unit="batch", leave=False
        )
        for block in batch_bar:
            block = block.to(DEVICE, non_blocking=True)   # (B, seq_len+1)
            inp = block[:, :-1].contiguous()               # (B, T)
            tgt = block[:, 1:].contiguous()                # (B, T)

            if carry is not None:
                # detach: truncate the computational graph here
                carry = [h.detach() for h in carry]
            logits, carry = model(inp, carry)              # (B, T, vocab), h's

            loss = F.cross_entropy(
                logits.reshape(-1, n_chars), tgt.reshape(-1)
            )
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()

            running_loss += loss.item()
            n_batches += 1
            batch_bar.set_postfix(loss=f"{loss.item():.3f}")

        train_loss = running_loss / max(n_batches, 1)
        val_loss, val_ppl = evaluate(model, val_loader)
        epoch_bar.set_postfix(
            tr=f"{train_loss:.3f}",
            vl=f"{val_loss:.3f}",
            ppl=f"{val_ppl:.1f}",
        )

        if epoch % sample_every == 0 or epoch == 1:
            sample = model.generate(stoi, itos, "The ", n_new=150)
            print(f"\n--- sample (epoch {epoch}) ---")
            print(sample)
            print("--- end sample ---\n")


# ===========================================================================
# main
# ===========================================================================
def main() -> None:
    # --- data ---
    text = load_corpus()
    stoi, itos = build_vocab(text)
    print(f"Corpus: {len(text):,} chars, vocab size: {len(stoi)}")

    data_ids = encode_text(text, stoi)
    print(f"Encoded tokens: {data_ids.numel():,}")

    # disjoint train/val spans of the token stream
    train_ids, val_ids = split_corpus(data_ids, val_frac=0.1)
    print(f"Train tokens: {train_ids.numel():,}  Val tokens: {val_ids.numel():,}")

    seq_len, batch_size, stride = 64, 64, 16   # stride<seq_len => overlap
    train_ds = CharDataset(train_ids, seq_len=seq_len, stride=stride)
    val_ds = CharDataset(val_ids, seq_len=seq_len, stride=stride)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=False, drop_last=True,
        pin_memory=DEVICE.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, drop_last=False,
        pin_memory=DEVICE.type == "cuda",
    )
    print(f"Sliding-window: chunk={seq_len + 1}, stride={stride}")
    print(f"Train chunks: {len(train_ds)}  Val chunks: {len(val_ds)}")
    print(f"Train batches/epoch: {len(train_loader)}  "
          f"Val batches/epoch: {len(val_loader)}")

    # --- model ---
    model = CharRNNLanguageModel(
        vocab_size=len(stoi),
        embed_dim=64,
        hidden_size=256,
        num_layers=2,
        dropout=0.1,
    ).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # --- initial validation baseline ---
    init_loss, init_ppl = evaluate(model, val_loader)
    print(f"[init] val_loss={init_loss:.3f}  val_ppl={init_ppl:.1f}")

    # --- train ---
    train(model, train_loader, val_loader, stoi, itos,
          epochs=15, lr=3e-3, sample_every=5)

    # --- final generation ---
    print("\n================ FINAL SAMPLES ================\n")
    for prompt in ["Technical ", "The system ", "Maintenance "]:
        out = model.generate(stoi, itos, prompt, n_new=250, temperature=0.8)
        print(f"--- prompt: {prompt!r} ---")
        print(out)
        print()


if __name__ == "__main__":
    main()