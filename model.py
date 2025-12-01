
import re
import os
import json
import argparse
import zipfile
import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from copy import deepcopy

batch_size = 64
block_size = 256
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
eval_iters = 200
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2
device = 'cuda' if torch.cuda.is_available() else 'mps'

torch.manual_seed(1337)

def load_text_from_json(dataset_path):
    # Expecting a list of conversation objects with "messages": [{role, content}, ...]
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    corpus_chunks = []
    for item in data:
        messages = item.get("messages", [])
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            # Use simple tagged format to help the model learn conversational structure
            corpus_chunks.append(f"<|{role}|>: {content}\n")
        corpus_chunks.append("\n")
    return "".join(corpus_chunks)

def load_text_from_plaintext(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()

def _strip_html_tags(html_text):
    # very lightweight HTML tag remover for EPUB contents
    text = re.sub(r"<script[\s\S]*?</script>", " ", html_text, flags=re.IGNORECASE)
    text = re.sub(r"<style[\s\S]*?</style>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    # collapse whitespace
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n\s+", "\n", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text

def load_text_from_epub(epub_path):
    # Parse .epub (zip) and concatenate textual XHTML/HTML files in spine-ish order by filename
    texts = []
    with zipfile.ZipFile(epub_path, 'r') as zf:
        # Candidate content files
        names = [n for n in zf.namelist() if n.lower().endswith(('.xhtml', '.html', '.htm'))]
        # Sort for deterministic order
        names.sort()
        for name in names:
            try:
                raw = zf.read(name)
                try:
                    s = raw.decode('utf-8')
                except UnicodeDecodeError:
                    s = raw.decode('utf-16', errors='ignore')
                texts.append(_strip_html_tags(s))
            except KeyError:
                continue
    return "\n\n".join(texts)

# CLI to allow selecting dataset for fine-tuning
def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune transformer LM with JSON chat dataset")
    default_dataset = os.path.join(os.path.dirname(__file__), "fine-tuning.dataset.json")
    parser.add_argument("--dataset", type=str, default=default_dataset, help="Path to fine-tuning JSON dataset")
    parser.add_argument("--text_path", type=str, default=None, help="Path to a plain UTF-8 .txt corpus")
    parser.add_argument("--epub_path", type=str, default=None, help="Path to an .epub book to train on")
    parser.add_argument("--load_ckpt", type=str, default=None, help="Path to checkpoint .pt to load")
    parser.add_argument("--save_ckpt", type=str, default=None, help="Path to save checkpoint .pt after training")
    parser.add_argument("--resume_optimizer", action="store_true", help="Resume optimizer state when loading checkpoint")
    parser.add_argument("--extend_vocab", action="store_true", help="Extend vocab with new tokens from data")
    # Optimization & stabilization knobs
    parser.add_argument("--max_iters", type=int, default=max_iters, help="Training iterations")
    parser.add_argument("--eval_interval", type=int, default=eval_interval, help="Eval interval")
    parser.add_argument("--learning_rate", type=float, default=learning_rate, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=batch_size, help="Batch size")
    parser.add_argument("--block_size", type=int, default=block_size, help="Context length (tokens)")
    parser.add_argument("--warmup_steps", type=int, default=200, help="Linear warmup steps for LR")
    parser.add_argument("--min_lr", type=float, default=1e-5, help="Minimum LR at cosine tail")
    parser.add_argument("--weight_decay", type=float, default=0.1, help="AdamW weight decay")
    parser.add_argument("--betas", type=str, default="0.9,0.95", help="AdamW betas comma-separated")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping max norm (0 to disable)")
    parser.add_argument("--label_smoothing", type=float, default=0.0, help="Cross-entropy label smoothing (e.g., 0.1)")
    return parser.parse_args()

burmese_syllable_regex = r"(?:[\u1000-\u1021\u1023-\u1027\u1029\u102A](?:[\u102B-\u103E]*)?)"
burmese_digit_regex = r"[\u1040-\u1049]"
english_letter_regex = r"[a-zA-Z]"
special_char_regex = r"[^a-zA-Z\u1000-\u1021\u1023-\u1027\u1029\u102A\u102B-\u103E\u1040-\u1049\s]"
space_regex = r"\s"

master = re.compile("|".join([
    burmese_syllable_regex,
    burmese_digit_regex,
    english_letter_regex,
    special_char_regex,
    space_regex
]))

def tokenize(text):
    return master.findall(text)

def build_tokenizer_state(text):
    subwords = sorted(list(set(tokenize(text))))
    stoi = {tok: i for i, tok in enumerate(subwords)}
    itos = {i: tok for i, tok in enumerate(subwords)}
    return subwords, stoi, itos

def merge_vocabularies(old_itos, new_tokens_set):
    old_tokens_set = set(old_itos)
    merged = sorted(list(old_tokens_set.union(new_tokens_set)))
    stoi = {tok: i for i, tok in enumerate(merged)}
    itos = {i: tok for i, tok in enumerate(merged)}
    return merged, stoi, itos

def encode_with(stoi, s):
    return [stoi[tok] if tok in stoi else -1 for tok in tokenize(s)]

def decode_with(itos, ids):
    return "".join(itos[i] for i in ids if i in itos)

def build_splits(encoded_tensor, train_ratio=0.9):
    n = int(train_ratio * len(encoded_tensor))
    return encoded_tensor[:n], encoded_tensor[n:]

def make_get_batch(train_data, val_data, ctx_block_size, ctx_batch_size):
    def get_batch(split):
        # generate a small batch of data of inputs x and targets y
        data = train_data if split == 'train' else val_data
        ix = torch.randint(len(data) - ctx_block_size, (ctx_batch_size,))
        x = torch.stack([data[i:i+ctx_block_size] for i in ix])
        y = torch.stack([data[i+1:i+ctx_block_size+1] for i in ix])
        x, y = x.to(device), y.to(device)
        return x, y
    return get_batch

def make_estimate_loss(model, get_batch_fn):
    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ['train', 'val']:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                X, Y = get_batch_fn(split)
                logits, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean()
        model.train()
        return out
    return estimate_loss

class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)   # (B,T,C)
        q = self.query(x) # (B,T,C)
        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2,-1) * C**-0.5 # (B, T, C) @ (B, C, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        wei = F.softmax(wei, dim=-1) # (B, T, T)
        wei = self.dropout(wei)
        # perform the weighted aggregation of the values
        v = self.value(x) # (B,T,C)
        out = wei @ v # (B, T, T) @ (B, T, C) -> (B, T, C)
        return out

class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedFoward(nn.Module):
    """ a simple linear layer followed by a non-linearity """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    """ Transformer block: communication followed by computation """

    def __init__(self, n_embd, n_head):
        # n_embd: embedding dimension, n_head: the number of heads we'd like
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

# super simple burmese model
class BurmeseLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd) # final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self._init_weights()

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # idx and targets are both (B,T) tensor of integers
        tok_emb = self.token_embedding_table(idx) # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T,C)
        x = tok_emb + pos_emb # (B,T,C)
        x = self.blocks(x) # (B,T,C)
        x = self.ln_f(x) # (B,T,C)
        logits = self.lm_head(x) # (B,T,vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets, label_smoothing=getattr(self, "_label_smoothing", 0.0))

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:]
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx
    
    def _init_weights(self):
        # Smaller init for output head helps early stability
        torch.nn.init.normal_(self.token_embedding_table.weight, mean=0.0, std=0.02)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        if self.lm_head.bias is not None:
            torch.nn.init.zeros_(self.lm_head.bias)

def save_checkpoint(path, model, optimizer, itos, runtime_cfg):
    ckpt = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "itos": [itos[i] for i in range(len(itos))],
        "config": {
            "n_embd": n_embd,
            "n_head": n_head,
            "n_layer": n_layer,
            "dropout": dropout,
            "block_size": block_size,
        },
        "runtime": runtime_cfg,
    }
    torch.save(ckpt, path)

def load_checkpoint(path, map_location=None):
    return torch.load(path, map_location=map_location or device)

def resize_output_layer(linear_module, new_out_features, token_old_to_new):
    old_weight = linear_module.weight.data
    old_bias = linear_module.bias.data if linear_module.bias is not None else None
    in_features = old_weight.shape[1]
    new_linear = nn.Linear(in_features, new_out_features, bias=linear_module.bias is not None).to(old_weight.device)
    with torch.no_grad():
        new_linear.weight.zero_()
        if new_linear.bias is not None:
            new_linear.bias.zero_()
        # copy overlapping rows by token mapping
        for old_idx, new_idx in token_old_to_new.items():
            if new_idx is not None and old_idx < old_weight.shape[0] and new_idx < new_out_features:
                new_linear.weight[new_idx] = old_weight[old_idx]
                if old_bias is not None:
                    new_linear.bias[new_idx] = old_bias[old_idx]
    return new_linear

def resize_token_embedding(embedding_module, new_num_embeddings, token_old_to_new):
    old_weight = embedding_module.weight.data
    embedding_dim = old_weight.shape[1]
    new_emb = nn.Embedding(new_num_embeddings, embedding_dim).to(old_weight.device)
    with torch.no_grad():
        new_emb.weight.zero_()
        for old_idx, new_idx in token_old_to_new.items():
            if new_idx is not None and old_idx < old_weight.shape[0] and new_idx < new_num_embeddings:
                new_emb.weight[new_idx] = old_weight[old_idx]
    return new_emb

def train_and_generate(args):
    global block_size, batch_size, max_iters, eval_interval, learning_rate
    # hydrate runtime knobs from CLI
    block_size = args.block_size
    batch_size = args.batch_size
    max_iters = args.max_iters
    eval_interval = args.eval_interval
    learning_rate = args.learning_rate

    # Choose training source priority: epub > text > json dataset
    if args.epub_path:
        text = load_text_from_epub(args.epub_path)
        if not text.strip():
            raise ValueError(f"No textual content extracted from EPUB: {args.epub_path}")
    elif args.text_path:
        text = load_text_from_plaintext(args.text_path)
    else:
        text = load_text_from_json(args.dataset)

    global vocab_size, stoi, itos, encode, decode

    loaded_ckpt = None
    old_itos = None
    if args.load_ckpt:
        loaded_ckpt = load_checkpoint(args.load_ckpt)
        old_itos = loaded_ckpt.get("itos", None)

    # Build tokenizer, optionally extending from previous vocab
    if old_itos is not None and args.extend_vocab:
        new_tokens_set = set(tokenize(text))
        merged_subwords, stoi, itos = merge_vocabularies(old_itos, new_tokens_set)
        vocab_size = len(merged_subwords)
    else:
        subwords, stoi, itos = build_tokenizer_state(text)
        vocab_size = len(subwords)

    encode = lambda s: encode_with(stoi, s)
    decode = lambda ids: decode_with(itos, ids)

    data_tensor = torch.tensor(encode(text), dtype=torch.long)
    train_data, val_data = build_splits(data_tensor, train_ratio=0.9)
    get_batch = make_get_batch(train_data, val_data, block_size, batch_size)

    model = BurmeseLanguageModel()
    m = model.to(device)

    print(sum(p.numel() for p in m.parameters())/1e6, 'M parameters')

    beta1, beta2 = [float(x) for x in args.betas.split(",")]
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(beta1, beta2), weight_decay=args.weight_decay)
    estimate_loss = make_estimate_loss(model, get_batch)
    # set label smoothing on model (read in forward)
    setattr(model, "_label_smoothing", float(args.label_smoothing))

    # LR scheduler: linear warmup then cosine decay to min_lr
    def get_lr(step):
        if step < args.warmup_steps:
            return learning_rate * (step + 1) / max(1, args.warmup_steps)
        progress = min(1.0, (step - args.warmup_steps) / max(1, max_iters - args.warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return args.min_lr + (learning_rate - args.min_lr) * cosine

    # If checkpoint present, load weights (with optional vocab resize)
    if loaded_ckpt is not None:
        model_state = loaded_ckpt.get("model_state", {})
        if old_itos is not None and args.extend_vocab:
            # Build mapping from old token index -> new token index
            token_old_to_new = {}
            old_stoi = {tok: i for i, tok in enumerate(old_itos)}
            for tok, old_idx in old_stoi.items():
                new_idx = stoi.get(tok, None)
                token_old_to_new[old_idx] = new_idx
            # Load blocks/ln layers first (shape-compatible)
            partial_state = {k: v for k, v in model_state.items() if not (k.startswith("token_embedding_table.") or k.startswith("lm_head."))}
            missing, unexpected = model.load_state_dict(partial_state, strict=False)
            # Resize embeddings and output head and copy weights
            with torch.no_grad():
                model.token_embedding_table = resize_token_embedding(model.token_embedding_table, len(itos), token_old_to_new)
                model.lm_head = resize_output_layer(model.lm_head, len(itos), token_old_to_new)
        else:
            # No vocab change; load directly
            model.load_state_dict(model_state, strict=False)
        if args.resume_optimizer and loaded_ckpt.get("optimizer_state") is not None:
            try:
                optimizer.load_state_dict(loaded_ckpt["optimizer_state"])
            except Exception:
                pass

    for iter in range(max_iters):
        # adjust LR
        lr_now = get_lr(iter)
        for g in optimizer.param_groups:
            g["lr"] = lr_now
        if iter % eval_interval == 0 or iter == max_iters - 1:
            losses = estimate_loss()
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        xb, yb = get_batch('train')
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

    if args.save_ckpt:
        runtime_cfg = {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "max_iters": max_iters,
            "eval_interval": eval_interval,
            "device": device,
        }
        save_checkpoint(args.save_ckpt, model, optimizer if args.resume_optimizer else None, itos, runtime_cfg)

    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    print(decode(m.generate(context, max_new_tokens=2000)[0].tolist()))

if __name__ == "__main__":
    args = parse_args()
    train_and_generate(args)
