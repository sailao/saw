#!/usr/bin/env python3
"""
Web server for the BurmeseLanguageModel using Flask.
Provides REST API endpoints for chat interactions.
"""

import argparse
import os
import sys
from typing import List
import json

import torch
from flask import Flask, request, jsonify
from flask_cors import CORS
from flask import send_from_directory

import model as mdl
from model import (
    BurmeseLanguageModel,
    decode_with,
    encode_with,
    load_checkpoint,
)

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for cross-origin requests

# Global variables
model = None
encode_fn = None
decode_fn = None
device = "cpu"
max_new_tokens = 200
temperature = 0.8
top_k = 0

STOP_STRINGS = ["<|user|>", "<|system|>"]

# Conversation history storage (simple in-memory, can be replaced with DB)
conversations = {}


def resolve_device(preferred: str) -> str:
    """Resolve device to use for inference"""
    if preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def prepare_tokenizer(itos_list: List[str]):
    """Prepare tokenizer from checkpoint"""
    stoi = {tok: idx for idx, tok in enumerate(itos_list)}
    itos = {idx: tok for idx, tok in enumerate(itos_list)}
    mdl.vocab_size = len(itos_list)
    mdl.stoi = stoi
    mdl.itos = itos
    mdl.encode = lambda s: encode_with(stoi, s)
    mdl.decode = lambda ids: decode_with(itos, ids)
    return mdl.encode, mdl.decode


def text_to_token_ids(text: str, encode_fn) -> List[int]:
    """Convert text to token IDs"""
    return [tid for tid in encode_fn(text) if tid != -1]


def generate_reply_ids(
    model: BurmeseLanguageModel,
    prompt_ids: List[int],
    max_tokens: int,
    temp: float,
    k: int,
) -> List[int]:
    """Generate reply token IDs"""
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
    """Trim response at stop strings"""
    trimmed = text
    for stop in STOP_STRINGS:
        stop_pos = trimmed.find(stop)
        if stop_pos != -1:
            trimmed = trimmed[:stop_pos]
    return trimmed.strip()


def load_model_and_tokenizer(checkpoint_path: str, device_str: str):
    """Load model and tokenizer from checkpoint"""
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


# ===================== API Routes =====================


@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "device": device,
    })


@app.route("/config", methods=["GET"])
def get_config():
    """Get current model configuration"""
    return jsonify({
        "device": device,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_k": top_k,
    })


@app.route("/chat", methods=["POST"])
def chat():
    """Chat endpoint - generate a response to user message"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Request body must be JSON"}), 400

        user_message = data.get("message", "").strip()
        if not user_message:
            return jsonify({"error": "Message cannot be empty"}), 400

        conversation_id = data.get("conversation_id", "default")
        system_prompt = data.get("system_prompt", "")
        custom_max_tokens = data.get("max_tokens", max_new_tokens)
        custom_temperature = data.get("temperature", temperature)
        custom_top_k = data.get("top_k", top_k)

        # Initialize conversation history
        if conversation_id not in conversations:
            conversations[conversation_id] = []
            if system_prompt.strip():
                conversations[conversation_id].append(f"<|system|>: {system_prompt.strip()}\n\n")

        messages = conversations[conversation_id]
        messages.append(f"<|user|>: {user_message}\n")
        prompt_text = "".join(messages) + "<|assistant|>: "
        prompt_ids = text_to_token_ids(prompt_text, encode_fn)

        try:
            reply_ids = generate_reply_ids(
                model,
                prompt_ids,
                custom_max_tokens,
                custom_temperature,
                custom_top_k,
            )
        except Exception as exc:
            return jsonify({"error": f"Generation error: {str(exc)}"}), 500

        reply_text = decode_fn(reply_ids)
        reply_text = trim_response_text(reply_text)

        if not reply_text:
            reply_text = "(no output)"

        messages.append(f"<|assistant|>: {reply_text}\n\n")

        return jsonify({
            "status": "success",
            "conversation_id": conversation_id,
            "user_message": user_message,
            "assistant_response": reply_text,
            "turn_count": len([m for m in messages if "<|user|>" in m]),
        })

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/reset", methods=["POST"])
def reset_conversation():
    """Reset a conversation"""
    try:
        data = request.get_json() or {}
        conversation_id = data.get("conversation_id", "default")
        system_prompt = data.get("system_prompt", "")

        conversations[conversation_id] = []
        if system_prompt.strip():
            conversations[conversation_id].append(f"<|system|>: {system_prompt.strip()}\n\n")

        return jsonify({
            "status": "success",
            "message": f"Conversation '{conversation_id}' reset",
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/conversations", methods=["GET"])
def list_conversations():
    """List all active conversations"""
    return jsonify({
        "conversations": {
            cid: {
                "message_count": len([m for m in msgs if "<|user|>" in m]),
                "total_lines": len(msgs),
            }
            for cid, msgs in conversations.items()
        }
    })


@app.route("/conversation/<conversation_id>", methods=["GET"])
def get_conversation(conversation_id):
    """Get conversation history"""
    if conversation_id not in conversations:
        return jsonify({"error": f"Conversation '{conversation_id}' not found"}), 404

    return jsonify({
        "conversation_id": conversation_id,
        "messages": conversations[conversation_id],
    })


@app.route("/conversation/<conversation_id>", methods=["DELETE"])
def delete_conversation(conversation_id):
    """Delete a conversation"""
    if conversation_id not in conversations:
        return jsonify({"error": f"Conversation '{conversation_id}' not found"}), 404

    del conversations[conversation_id]
    return jsonify({
        "status": "success",
        "message": f"Conversation '{conversation_id}' deleted",
    })


@app.route("/", methods=["GET"])
def index():
    """API documentation"""
    return jsonify({
        "name": "BurmeseLanguageModel Web Server",
        "version": "1.0",
        "endpoints": {
            "GET /health": "Health check",
            "GET /config": "Get current configuration",
            "POST /chat": "Send a message and get a response",
            "POST /reset": "Reset a conversation",
            "GET /conversations": "List all conversations",
            "GET /conversation/<id>": "Get conversation history",
            "DELETE /conversation/<id>": "Delete a conversation",
        },
        "example_chat_request": {
            "message": "Hello, how are you?",
            "conversation_id": "user123",
            "system_prompt": "You are a helpful assistant",
            "max_tokens": 200,
            "temperature": 0.8,
            "top_k": 0,
        }
    })


@app.route('/ui', methods=['GET'])
def ui():
    """Serve the static chat UI"""
    # chat.html lives in the ./static/ directory
    try:
        return app.send_static_file('chat.html')
    except Exception:
        # fallback
        return send_from_directory(os.path.join(app.root_path, 'static'), 'chat.html')


# ===================== Error Handlers =====================


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(500)
def server_error(error):
    """Handle 500 errors"""
    return jsonify({"error": "Internal server error"}), 500


# ===================== Initialization =====================


def init_model(checkpoint_path: str, device_str: str):
    """Initialize model globally"""
    global model, encode_fn, decode_fn, device, mdl
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    device = resolve_device(device_str)
    print(f"Loading model from {checkpoint_path} on device {device}...")
    
    try:
        model, encode_fn, decode_fn = load_model_and_tokenizer(checkpoint_path, device)
        print("✅ Model loaded successfully!")
    except Exception as exc:
        print(f"❌ Failed to load model: {exc}", file=sys.stderr)
        raise


def main():
    parser = argparse.ArgumentParser(description="Web server for BurmeseLanguageModel")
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
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host to bind to (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="Port to bind to (default: 5000)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=200,
        help="Default maximum tokens to generate (default: 200)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Default sampling temperature > 0 (default: 0.8)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Default top-k sampling (0 disables, default: 0)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run in debug mode",
    )

    args = parser.parse_args()

    # Set global parameters
    globals()["max_new_tokens"] = args.max_new_tokens
    globals()["temperature"] = args.temperature
    globals()["top_k"] = args.top_k

    # Initialize model
    try:
        init_model(args.checkpoint, args.device)
    except Exception as exc:
        print(f"Failed to initialize model: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"\n🚀 Starting web server on http://{args.host}:{args.port}")
    print(f"📝 API documentation available at http://{args.host}:{args.port}/")
    print(f"💬 Send requests to http://{args.host}:{args.port}/chat\n")

    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
