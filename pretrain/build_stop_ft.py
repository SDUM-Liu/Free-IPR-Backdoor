#!/usr/bin/env python
import os
import argparse
from pathlib import Path

import torch


REPO_ROOT = Path(os.environ.get("VLNATT_ROOT") or Path(__file__).resolve().parents[2])


def resolve_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def build_with_transformers(text, model_name, device, local_files_only=True):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only).to(device)
    model.eval()
    encoded = tokenizer(text, return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        out = model(**encoded)
    hidden = out.last_hidden_state[0]
    mask = encoded["attention_mask"][0].bool()
    token_hidden = hidden[mask]
    # Drop CLS/SEP when available and average the text tokens.
    if token_hidden.shape[0] > 2:
        token_hidden = token_hidden[1:-1]
    return token_hidden.mean(dim=0).detach().cpu().float()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="STOP")
    parser.add_argument("--model_name", default="bert-base-uncased")
    parser.add_argument("--output_file", default=str(REPO_ROOT / "pretrain" / "stop_ft.pt"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--allow_download", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    stop_ft = build_with_transformers(args.text, args.model_name, device, local_files_only=not args.allow_download)
    if stop_ft.numel() != 768:
        raise RuntimeError(f"Expected 768-dim STOP feature, got {tuple(stop_ft.shape)}")
    output_file = resolve_path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(stop_ft.reshape(1, 1, 1, 768), output_file)
    print(f"Saved STOP feature: {output_file}")
    print(f"norm={stop_ft.norm().item():.6f}")


if __name__ == "__main__":
    main()
