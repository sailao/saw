#!/usr/bin/env python3
"""
Interactive chat CLI that uses a fine-tuned BurmeseLanguageModel checkpoint.
"""

import argparse
import os
import sys
from typing import List, Tuple

import torch

import model as mdl
from model import (
    BurmeseLanguageModel,
    decode_with,
    encode_with,
    load_checkpoint,
)

STOP_STRINGS = ["<|user|>", "<|system|>"]


def resolve_device(preferred: str) -> str:
    if preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def prepare_tokenizer(itos_list: List[str]) -> Tuple:
    stoi = {tok: idx for idx, tok in enumerate(itos_list)}
    itos = {idx: tok for idx, tok in enumerate(itos_list)}
    mdl.vocab_size = len(itos_list)
    mdl.stoi = stoi
    mdl.itos = itos
    mdl.encode = lambda s: encode_with(stoi, s)
    mdl.decode = lambda ids: decode_with(itos, ids)
    return mdl.encode, mdl.decode


def text_to_token_ids(text: str, encode_fn) -> List[int]:
    return [tid for tid in encode_fn(text) if tid != -1]


def generate_reply_ids(
    model: BurmeseLanguageModel,
    prompt_ids: List[int],
    max_new_tokens: int,
    temperature: float,
    top_k: int,
) -> List[int]:
    if not prompt_ids:
        raise ValueError("Prompt produced no valid token ids; cannot generate.")

    device = next(model.parameters()).device
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated: List[int] = []

    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -mdl.block_size :]
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :]
            if temperature <= 0:
                raise ValueError("temperature must be > 0")
            logits = logits / temperature
            if top_k > 0:
                values, indices = torch.topk(logits, top_k)
                filtered = torch.full_like(logits, float("-inf"))
                filtered.scatter_(1, indices, values)
                logits = filtered
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            next_token_id = next_token.item()
            idx = torch.cat((idx, next_token), dim=1)
            generated.append(next_token_id)
            segment_text = mdl.decode(generated)
            if any(stop in segment_text for stop in STOP_STRINGS):
                break
    return generated


def trim_response_text(text: str) -> str:
    trimmed = text
    for stop in STOP_STRINGS:
        stop_pos = trimmed.find(stop)
        if stop_pos != -1:
            trimmed = trimmed[:stop_pos]
    return trimmed.strip()


def load_model_and_tokenizer(checkpoint_path: str, device: str):
    mdl.device = device
    ckpt = load_checkpoint(checkpoint_path, map_location=device)

    itos_list = ckpt.get("itos")
    if itos_list is None:
        raise ValueError("Checkpoint does not contain tokenizer information (itos).")

    encode_fn, decode_fn = prepare_tokenizer(itos_list)

    config = ckpt.get("config", {})
    mdl.block_size = config.get("block_size", mdl.block_size)

    model = BurmeseLanguageModel()
    state_dict = ckpt.get("model_state", {})
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"Warning: missing keys when loading checkpoint: {missing}", file=sys.stderr)
    if unexpected:
        print(f"Warning: unexpected keys in checkpoint: {unexpected}", file=sys.stderr)
    model.to(device)
    model.eval()
    return model, encode_fn, decode_fn


def print_intro(path: str, device: str, max_tokens: int, temperature: float, top_k: int):
    print("==============================================")
    print(" BurmeseLanguageModel Chat CLI")
    print("==============================================")
    print(f"Checkpoint : {path}")
    print(f"Device     : {device}")
    print(f"Max tokens : {max_tokens}")
    print(f"Temperature: {temperature}")
    print(f"Top-k      : {top_k if top_k > 0 else 'disabled'}")
    print("----------------------------------------------")
    print("Commands: /exit to quit, /reset to clear chat")
    print("----------------------------------------------")


def main():
    parser = argparse.ArgumentParser(description="Chat with a fine-tuned BurmeseLanguageModel checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="model.pt",
        help="Path to checkpoint file (default: model.pt)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run on: auto, cpu, cuda, mps (default: auto)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=200,
        help="Maximum number of tokens to generate per reply (default: 200)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature > 0 (default: 0.8)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Top-k sampling (0 disables top-k filtering, default: 0)",
    )
    parser.add_argument(
        "--system",
        type=str,
        default="",
        help="Optional system prompt to prepend to the conversation.",
    )
    args = parser.parse_args()

    checkpoint_path = args.checkpoint
    if not os.path.exists(checkpoint_path):
        print(f"Error: checkpoint not found at {checkpoint_path}", file=sys.stderr)
        sys.exit(1)

    device = resolve_device(args.device)

    try:
        model, encode_fn, decode_fn = load_model_and_tokenizer(checkpoint_path, device)
    except Exception as exc:
        print(f"Failed to load checkpoint: {exc}", file=sys.stderr)
        sys.exit(1)

    print_intro(checkpoint_path, device, args.max_new_tokens, args.temperature, args.top_k)

    messages: List[str] = []
    if args.system.strip():
        messages.append(f"<|system|>: {args.system.strip()}\n\n")
        print("System:", args.system.strip())

    while True:
        try:
            user_input = input("User      : ").strip()
        except EOFError:
            print()
            break

        if not user_input:
            continue
        if user_input.lower() == "/exit":
            break
        if user_input.lower() == "/reset":
            messages = []
            if args.system.strip():
                messages.append(f"<|system|>: {args.system.strip()}\n\n")
            print("Conversation reset.")
            continue

        messages.append(f"<|user|>: {user_input}\n")
        prompt_text = "".join(messages) + "<|assistant|>: "
        prompt_ids = text_to_token_ids(prompt_text, encode_fn)

        try:
            reply_ids = generate_reply_ids(
                model,
                prompt_ids,
                args.max_new_tokens,
                args.temperature,
                args.top_k,
            )
        except Exception as exc:
            print(f"[Generation error] {exc}", file=sys.stderr)
            messages.pop()  # remove last user message to avoid duplicate entries
            continue

        reply_text = decode_fn(reply_ids)
        reply_text = trim_response_text(reply_text)

        if not reply_text:
            reply_text = "(no output)"

        print(f"Assistant : {reply_text}")

        messages.append(f"<|assistant|>: {reply_text}\n\n")


if __name__ == "__main__":
    main()



