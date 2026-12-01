"""Character-level GPT language model.

This file is a library imported by experiments.ipynb. It contains:
  - GPTConfig / CONFIGS : hyperparameters and the experiment configurations
  - CharTokenizer, data helpers, describe_dataset
  - the transformer model (with switches for attention bias and skip connections)
  - train, evaluate_text, baselines, generate, save_run / load_run

Running `python gpt.py [config_name] [max_iters]` trains one configuration as a quick demo.
"""
import json
import math
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

# ---------------------------------------------------------------- paths & device
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "results" / "models"
LOGS_DIR = ROOT / "results" / "logs"
FIGURES_DIR = ROOT / "results" / "figures"

TRAIN_FILE = DATA_DIR / "input_childSpeech_trainingSet.txt"
TEST_FILE = DATA_DIR / "input_childSpeech_testSet.txt"
SHAKESPEARE_FILE = DATA_DIR / "input_shakespeare.txt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- hyperparameters
@dataclass
class GPTConfig:
    batch_size: int = 64        # independent sequences per training step
    block_size: int = 256       # maximum context length
    max_iters: int = 5000
    eval_interval: int = 500
    learning_rate: float = 3e-4
    eval_iters: int = 200       # batches averaged when estimating train/val loss
    n_embd: int = 384
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.2
    attn_bias: bool = False     # bias terms in the key/query/value projections, Q(i)d
    use_residual: bool = True   # skip connections around attention and feed-forward, Q(i)e
    seed: int = 1337


CONFIGS = {
    # original model from the assignment (~10.7M parameters), reference only
    "original": GPTConfig(),
    # Model A: shrink width; parameters grow with n_embd^2, so this is the biggest saving
    "A_small_width": GPTConfig(n_embd=128, n_head=4, n_layer=4),
    # Model B: keep a wider embedding but use far fewer layers
    "B_small_depth": GPTConfig(n_embd=192, n_head=6, n_layer=2),
    # Model C: shorter context and batch (child utterances are short), medium width/depth
    "C_small_context": GPTConfig(block_size=64, batch_size=32, n_embd=160, n_head=4, n_layer=3),
}


def variant(cfg, **changes):
    """Copy of a config with some fields changed, e.g. variant(cfg, attn_bias=True)."""
    return replace(cfg, **changes)


# ---------------------------------------------------------------- data
def load_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


class CharTokenizer:
    """Maps characters to integers. The vocabulary is fitted on the training text only;
    characters never seen in training are mapped to a single <unk> id (the last id)."""

    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.unk_id = len(self.chars)
        self.vocab_size = len(self.chars) + 1  # +1 for <unk>

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    def encode(self, text):
        return [self.stoi.get(ch, self.unk_id) for ch in text]

    def decode(self, ids):
        return "".join(self.chars[i] if i < self.unk_id else "�" for i in ids)


def train_val_split(data, train_frac=0.9):
    n = int(train_frac * len(data))
    return data[:n], data[n:]


def get_batch(data, cfg):
    """Random batch of input sequences x and targets y (x shifted by one character)."""
    ix = torch.randint(len(data) - cfg.block_size, (cfg.batch_size,))
    x = torch.stack([data[i:i + cfg.block_size] for i in ix])
    y = torch.stack([data[i + 1:i + cfg.block_size + 1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


def describe_dataset(path):
    """Summary statistics of a text file, used for Q(i)a."""
    text = load_text(path)
    words = text.split()
    lines = [line for line in text.splitlines() if line.strip()]
    return {
        "file": Path(path).name,
        "characters": len(text),
        "vocab_size": len(set(text)),
        "vocabulary": "".join(sorted(set(text))),
        "lines": len(lines),
        "words": len(words),
        "unique_words": len(set(words)),
        "sample": "\n".join(lines[:5]),
    }


# ---------------------------------------------------------------- model
class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, cfg, head_size):
        super().__init__()
        self.key = nn.Linear(cfg.n_embd, head_size, bias=cfg.attn_bias)
        self.query = nn.Linear(cfg.n_embd, head_size, bias=cfg.attn_bias)
        self.value = nn.Linear(cfg.n_embd, head_size, bias=cfg.attn_bias)
        self.register_buffer("tril", torch.tril(torch.ones(cfg.block_size, cfg.block_size)))
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B,T,hs)
        q = self.query(x)  # (B,T,hs)
        # attention scores, scaled and masked so each position only sees the past
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B,T,T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = self.dropout(F.softmax(wei, dim=-1))
        return wei @ self.value(x)  # (B,T,hs)


class MultiHeadAttention(nn.Module):
    """Several attention heads in parallel, followed by an output projection."""

    def __init__(self, cfg):
        super().__init__()
        head_size = cfg.n_embd // cfg.n_head
        self.heads = nn.ModuleList([Head(cfg, head_size) for _ in range(cfg.n_head)])
        self.proj = nn.Linear(head_size * cfg.n_head, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """Position-wise MLP: expand to 4*n_embd, ReLU, project back."""

    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.ReLU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Transformer block: attention (communication) then feed-forward (computation)."""

    def __init__(self, cfg):
        super().__init__()
        self.sa = MultiHeadAttention(cfg)
        self.ffwd = FeedForward(cfg)
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.use_residual = cfg.use_residual

    def forward(self, x):
        if self.use_residual:
            x = x + self.sa(self.ln1(x))
            x = x + self.ffwd(self.ln2(x))
        else:  # no skip connections: each sub-layer replaces its input
            x = self.sa(self.ln1(x))
            x = self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):

    def __init__(self, cfg, vocab_size):
        super().__init__()
        self.cfg = cfg
        self.token_embedding_table = nn.Embedding(vocab_size, cfg.n_embd)
        self.position_embedding_table = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, vocab_size)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)                                   # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T,C)
        x = self.blocks(tok_emb + pos_emb)
        logits = self.lm_head(self.ln_f(x))                                         # (B,T,V)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size:])
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        return idx


def count_params(model_or_cfg, vocab_size=41):
    """Number of parameters of a model, or of the model a config would build."""
    model = model_or_cfg
    if isinstance(model_or_cfg, GPTConfig):
        model = GPTLanguageModel(model_or_cfg, vocab_size)
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- training
@torch.no_grad()
def estimate_loss(model, splits, cfg):
    """Average loss over cfg.eval_iters random batches for each split."""
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            _, loss = model(*get_batch(data, cfg))
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def train(cfg, train_text=None, verbose=True):
    """Train a model on the child-speech training set (90% train / 10% validation).
    Returns (model, tokenizer, history) where history is a list of
    {"step", "train", "val"} dicts recorded every eval_interval steps."""
    torch.manual_seed(cfg.seed)
    train_text = train_text if train_text is not None else load_text(TRAIN_FILE)
    tok = CharTokenizer.from_text(train_text)
    data = torch.tensor(tok.encode(train_text), dtype=torch.long)
    train_data, val_data = train_val_split(data)

    model = GPTLanguageModel(cfg, tok.vocab_size).to(DEVICE)
    if verbose:
        print(f"{count_params(model) / 1e6:.3f}M parameters on {DEVICE}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)

    history = []
    start = time.time()
    for step in range(cfg.max_iters):
        if step % cfg.eval_interval == 0 or step == cfg.max_iters - 1:
            losses = estimate_loss(model, {"train": train_data, "val": val_data}, cfg)
            history.append({"step": step, **losses, "time_s": round(time.time() - start, 1)})
            if verbose:
                print(f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        _, loss = model(*get_batch(train_data, cfg))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model, tok, history


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate_text(model, tok, text):
    """Deterministic loss over a whole text, using non-overlapping windows of block_size.

    Returns mean cross-entropy (nats per character) over all target characters, over
    known characters only (targets that are in the training vocabulary), and the
    fraction of targets that are unknown."""
    model.eval()
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    block = model.cfg.block_size
    total_all, total_known, n_all, n_known = 0.0, 0.0, 0, 0
    for i in range(0, len(data) - 1, block):
        x = data[i:i + block].unsqueeze(0).to(DEVICE)
        y = data[i + 1:i + block + 1].to(DEVICE)
        x = x[:, :len(y)]  # the last window may be shorter
        logits, _ = model(x)
        nll = F.cross_entropy(logits[0], y, reduction="none")
        known = y != tok.unk_id
        total_all += nll.sum().item()
        total_known += nll[known].sum().item()
        n_all += len(y)
        n_known += known.sum().item()
    model.train()
    return {"loss_all": total_all / n_all,
            "loss_known": total_known / n_known,
            "unk_fraction": 1 - n_known / n_all}


def uniform_baseline(tok):
    """Dummy model that predicts every training character with equal probability."""
    return math.log(len(tok.chars))


def unigram_baseline(tok, train_text, text):
    """Dummy model that ignores context and predicts training-set character frequencies
    (add-one smoothing so <unk> gets a small probability). Same outputs as evaluate_text."""
    counts = Counter(tok.encode(train_text))
    total = len(train_text) + tok.vocab_size
    logp = {i: math.log((counts.get(i, 0) + 1) / total) for i in range(tok.vocab_size)}
    ids = tok.encode(text)[1:]  # targets: every character after the first
    known = [i for i in ids if i != tok.unk_id]
    return {"loss_all": -sum(logp[i] for i in ids) / len(ids),
            "loss_known": -sum(logp[i] for i in known) / len(known),
            "unk_fraction": 1 - len(known) / len(ids)}


# ---------------------------------------------------------------- generation & saving
def generate(model, tok, max_new_tokens=500, seed=1337):
    """Sample text from the model, starting from a newline character."""
    torch.manual_seed(seed)
    start_id = tok.stoi.get("\n", 0)
    context = torch.tensor([[start_id]], dtype=torch.long, device=DEVICE)
    model.eval()
    text = tok.decode(model.generate(context, max_new_tokens)[0].tolist())
    model.train()
    return text


def save_run(name, model, tok, cfg, history, **extra):
    """Save weights to results/models/<name>.pt and a JSON log to results/logs/<name>.json."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": asdict(cfg), "chars": tok.chars, "state_dict": model.state_dict()},
               MODELS_DIR / f"{name}.pt")
    log = {"name": name, "config": asdict(cfg), "n_params": count_params(model),
           "history": history, **extra}
    with open(LOGS_DIR / f"{name}.json", "w") as f:
        json.dump(log, f, indent=2)
    return log


def load_run(name):
    """Load a saved run. Returns (model, tokenizer, cfg, log)."""
    checkpoint = torch.load(MODELS_DIR / f"{name}.pt", map_location=DEVICE)
    cfg = GPTConfig(**checkpoint["cfg"])
    tok = CharTokenizer(checkpoint["chars"])
    model = GPTLanguageModel(cfg, tok.vocab_size).to(DEVICE)
    model.load_state_dict(checkpoint["state_dict"])
    with open(LOGS_DIR / f"{name}.json") as f:
        log = json.load(f)
    return model, tok, cfg, log


def load_log(name):
    with open(LOGS_DIR / f"{name}.json") as f:
        return json.load(f)


# ---------------------------------------------------------------- demo
if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "A_small_width"
    cfg = CONFIGS[name]
    if len(sys.argv) > 2:
        cfg = variant(cfg, max_iters=int(sys.argv[2]))
    model, tok, history = train(cfg)
    print(generate(model, tok))
