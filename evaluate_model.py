#!/usr/bin/env python3
"""
မော်ဒယ်ကို စစ်ဆေးရန် evaluation script
မေးခွန်းနှင့် အဖြေများကို စမပ်ပြီး ရလဒ်များကို ပြသပေးသည်
"""

import argparse
import json
import os
import sys
from typing import List, Dict, Tuple
import torch
import torch.nn.functional as F
from collections import defaultdict

import model as mdl
from model import (
    BurmeseLanguageModel,
    decode_with,
    encode_with,
    load_checkpoint,
)

STOP_STRINGS = ["<|user|>", "<|system|>"]


def resolve_device(preferred: str) -> str:
    """Device ကို ဆုံးဖြတ်သည်"""
    if preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def prepare_tokenizer(itos_list: List[str]):
    """Tokenizer ကို ပြင်ဆင်သည်"""
    stoi = {tok: idx for idx, tok in enumerate(itos_list)}
    itos = {idx: tok for idx, tok in enumerate(itos_list)}
    mdl.vocab_size = len(itos_list)
    mdl.stoi = stoi
    mdl.itos = itos
    mdl.encode = lambda s: encode_with(stoi, s)
    mdl.decode = lambda ids: decode_with(itos, ids)
    return mdl.encode, mdl.decode


def text_to_token_ids(text: str, encode_fn) -> List[int]:
    """Text ကို token IDs အဖြစ် ပြောင်းလဲသည်"""
    return [tid for tid in encode_fn(text) if tid != -1]


def generate_reply_ids(
    model: BurmeseLanguageModel,
    prompt_ids: List[int],
    max_tokens: int,
    temp: float,
    k: int,
) -> List[int]:
    """အဖြေကို generate လုပ်သည်"""
    if not prompt_ids:
        raise ValueError("Prompt produced no valid token ids; cannot generate.")

    device_used = next(model.parameters()).device
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device_used)
    generated: List[int] = []

    model.eval()
    with torch.no_grad():
        for _ in range(max_tokens):
            idx_cond = idx[:, -mdl.block_size:]
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :]
            if temp <= 0:
                raise ValueError("temperature must be > 0")
            logits = logits / temp
            if k > 0:
                values, indices = torch.topk(logits, k)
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
    """Stop strings ကို ဖယ်ရှားသည်"""
    trimmed = text
    for stop in STOP_STRINGS:
        stop_pos = trimmed.find(stop)
        if stop_pos != -1:
            trimmed = trimmed[:stop_pos]
    return trimmed.strip()


def calculate_perplexity(model: BurmeseLanguageModel, text: str, encode_fn, device: str) -> float:
    """Perplexity ကို တွက်ချက်သည်"""
    model.eval()
    token_ids = text_to_token_ids(text, encode_fn)
    if len(token_ids) < 2:
        return float('inf')
    
    device_used = next(model.parameters()).device
    total_loss = 0.0
    total_tokens = 0
    
    with torch.no_grad():
        # Sliding window approach for long texts
        block_size = mdl.block_size
        for i in range(0, len(token_ids) - 1, block_size // 2):
            chunk = token_ids[i:i + block_size + 1]
            if len(chunk) < 2:
                continue
            
            x = torch.tensor([chunk[:-1]], dtype=torch.long, device=device_used)
            y = torch.tensor([chunk[1:]], dtype=torch.long, device=device_used)
            
            logits, loss = model(x, y)
            if loss is not None:
                total_loss += loss.item() * len(chunk) - 1
                total_tokens += len(chunk) - 1
    
    if total_tokens == 0:
        return float('inf')
    
    avg_loss = total_loss / total_tokens
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    return perplexity


def calculate_loss_on_qa(model: BurmeseLanguageModel, question: str, expected_answer: str, 
                         encode_fn, device: str) -> float:
    """မေးခွန်းနှင့် အဖြေပေါ် loss ကို တွက်ချက်သည်"""
    model.eval()
    prompt = f"<|user|>: {question}\n<|assistant|>: {expected_answer}"
    token_ids = text_to_token_ids(prompt, encode_fn)
    
    if len(token_ids) < 2:
        return float('inf')
    
    device_used = next(model.parameters()).device
    x = torch.tensor([token_ids[:-1]], dtype=torch.long, device=device_used)
    y = torch.tensor([token_ids[1:]], dtype=torch.long, device=device_used)
    
    with torch.no_grad():
        logits, loss = model(x, y)
        if loss is None:
            return float('inf')
        return loss.item()


def simple_similarity(text1: str, text2: str) -> float:
    """ရိုးရှင်းသော similarity score (word overlap)"""
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    if not words1 or not words2:
        return 0.0
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    return len(intersection) / len(union) if union else 0.0


def load_qa_dataset(dataset_path: str) -> List[Dict]:
    """QA dataset ကို load လုပ်သည်"""
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    qa_pairs = []
    for item in data:
        messages = item.get("messages", [])
        question = None
        answer = None
        
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "user":
                question = content
            elif role == "assistant" and question:
                answer = content
                qa_pairs.append({
                    "question": question,
                    "expected_answer": answer,
                    "context": item.get("context", "")
                })
                question = None  # Reset for next pair
                answer = None
    
    return qa_pairs


def evaluate_single_qa(
    model: BurmeseLanguageModel,
    question: str,
    expected_answer: str,
    encode_fn,
    decode_fn,
    max_tokens: int,
    temperature: float,
    top_k: int,
) -> Dict:
    """QA pair တစ်ခုကို evaluate လုပ်သည်"""
    # Generate answer
    prompt = f"<|user|>: {question}\n<|assistant|>: "
    prompt_ids = text_to_token_ids(prompt, encode_fn)
    
    try:
        reply_ids = generate_reply_ids(model, prompt_ids, max_tokens, temperature, top_k)
        generated_answer = decode_fn(reply_ids)
        generated_answer = trim_response_text(generated_answer)
    except Exception as e:
        generated_answer = f"[Error: {str(e)}]"
    
    # Calculate metrics
    similarity = simple_similarity(generated_answer, expected_answer)
    loss = calculate_loss_on_qa(model, question, expected_answer, encode_fn, 
                                next(model.parameters()).device)
    
    return {
        "question": question,
        "expected_answer": expected_answer,
        "generated_answer": generated_answer,
        "similarity": similarity,
        "loss": loss,
        "perplexity": torch.exp(torch.tensor(loss)).item() if loss != float('inf') else float('inf'),
    }


def load_model_and_tokenizer(checkpoint_path: str, device_str: str):
    """Model နှင့် tokenizer ကို load လုပ်သည်"""
    mdl.device = device_str
    ckpt = load_checkpoint(checkpoint_path, map_location=device_str)

    itos_list = ckpt.get("itos")
    if itos_list is None:
        raise ValueError("Checkpoint does not contain tokenizer information (itos).")

    encode_fn, decode_fn = prepare_tokenizer(itos_list)

    config = ckpt.get("config", {})
    mdl.block_size = config.get("block_size", mdl.block_size)

    model = BurmeseLanguageModel()
    state_dict = ckpt.get("model_state", {})
    model.load_state_dict(state_dict, strict=False)
    model.to(device_str)
    model.eval()
    return model, encode_fn, decode_fn


def main():
    parser = argparse.ArgumentParser(
        description="မော်ဒယ်ကို စစ်ဆေးရန် evaluation script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="model.pt",
        help="Checkpoint file path (default: model.pt)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="QA dataset JSON file path (same format as training data)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: auto, cpu, cuda, mps (default: auto)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=200,
        help="Maximum tokens to generate (default: 200)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (default: 0.8)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Top-k sampling (0 disables, default: 0)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file to save detailed results",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of QA pairs to evaluate",
    )

    args = parser.parse_args()

    # Load model
    if not os.path.exists(args.checkpoint):
        print(f"❌ Error: Checkpoint not found at {args.checkpoint}", file=sys.stderr)
        sys.exit(1)

    device = resolve_device(args.device)
    print(f"📦 Loading model from {args.checkpoint} on device {device}...")
    
    try:
        model, encode_fn, decode_fn = load_model_and_tokenizer(args.checkpoint, device)
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Failed to load model: {e}", file=sys.stderr)
        sys.exit(1)

    # Load dataset
    if not os.path.exists(args.dataset):
        print(f"❌ Error: Dataset not found at {args.dataset}", file=sys.stderr)
        sys.exit(1)

    print(f"📚 Loading QA dataset from {args.dataset}...")
    qa_pairs = load_qa_dataset(args.dataset)
    
    if args.limit:
        qa_pairs = qa_pairs[:args.limit]
    
    print(f"✅ Found {len(qa_pairs)} QA pairs to evaluate\n")

    # Evaluate
    print("🔍 Evaluating model...")
    results = []
    total_similarity = 0.0
    total_loss = 0.0
    total_perplexity = 0.0
    valid_metrics = 0

    for i, qa in enumerate(qa_pairs, 1):
        print(f"  [{i}/{len(qa_pairs)}] Processing...", end="\r")
        
        result = evaluate_single_qa(
            model,
            qa["question"],
            qa["expected_answer"],
            encode_fn,
            decode_fn,
            args.max_tokens,
            args.temperature,
            args.top_k,
        )
        results.append(result)
        
        if result["loss"] != float('inf'):
            total_similarity += result["similarity"]
            total_loss += result["loss"]
            total_perplexity += result["perplexity"]
            valid_metrics += 1

    print(f"\n✅ Evaluation complete!\n")

    # Calculate averages
    avg_similarity = total_similarity / valid_metrics if valid_metrics > 0 else 0.0
    avg_loss = total_loss / valid_metrics if valid_metrics > 0 else float('inf')
    avg_perplexity = total_perplexity / valid_metrics if valid_metrics > 0 else float('inf')

    # Print summary
    print("=" * 60)
    print("📊 EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total QA pairs evaluated: {len(qa_pairs)}")
    print(f"Valid metrics calculated: {valid_metrics}")
    print()
    print(f"Average Similarity Score: {avg_similarity:.4f} (0-1, higher is better)")
    print(f"Average Loss: {avg_loss:.4f} (lower is better)")
    print(f"Average Perplexity: {avg_perplexity:.4f} (lower is better)")
    print("=" * 60)

    # Show some examples
    print("\n📝 Sample Results (first 3):")
    print("-" * 60)
    for i, result in enumerate(results[:3], 1):
        print(f"\nExample {i}:")
        print(f"  Question: {result['question'][:100]}...")
        print(f"  Expected: {result['expected_answer'][:100]}...")
        print(f"  Generated: {result['generated_answer'][:100]}...")
        print(f"  Similarity: {result['similarity']:.4f}")
        print(f"  Loss: {result['loss']:.4f}")

    # Save detailed results
    if args.output:
        output_data = {
            "summary": {
                "total_pairs": len(qa_pairs),
                "valid_metrics": valid_metrics,
                "avg_similarity": avg_similarity,
                "avg_loss": avg_loss,
                "avg_perplexity": avg_perplexity,
            },
            "results": results,
        }
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        print(f"\n💾 Detailed results saved to {args.output}")


if __name__ == "__main__":
    main()

