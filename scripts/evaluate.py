#!/usr/bin/env python3
"""Evaluate a fitted ReAM checkpoint with its original encoder and feature statistics."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from ream.config import config_from_dict, load_config
from ream.data import read_jsonl, PairDataset, ReAMCollator
from ream.evaluation import save_evaluation
from ream.model import ReAM
from ream.statistics import build_collator_statistics, load_statistics
from ream.training import infer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', help='Optional consistency check against the saved model configuration')
    parser.add_argument('--fusion', choices=['reliability', 'attention', 'confidence', 'static'])
    parser.add_argument('--without-quality', action='store_true', default=None)
    parser.add_argument('--statistics', help='Optional consistency check against saved training statistics')
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if ckpt.get('checkpoint_format') != 1:
        parser.error('Unsupported checkpoint format.')
    cfg = config_from_dict(ckpt['config'])
    if args.fusion is not None and args.fusion != ckpt['fusion']:
        parser.error('Requested fusion differs from the saved model.')
    if args.without_quality and ckpt['use_quality']:
        parser.error('The saved model uses quality features.')
    if args.config and load_config(args.config).model != cfg.model:
        parser.error('Model configuration differs from the saved configuration.')
    if args.statistics and load_statistics(args.statistics) != ckpt['training_statistics']:
        parser.error('Training statistics differ from the saved statistics.')

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.text_model, use_fast=True)
    collate = ReAMCollator(tokenizer, cfg.model.max_length, cfg.model.max_neighbors,
                          cfg.model.max_neighbor_name_chars, **build_collator_statistics(ckpt['training_statistics']))
    loader = DataLoader(PairDataset(read_jsonl(args.data)), batch_size=cfg.training.batch_size,
                        shuffle=False, num_workers=cfg.training.num_workers, collate_fn=collate)
    model = ReAM(cfg.model, fusion=ckpt['fusion'], use_quality=ckpt['use_quality'])
    model.load_state_dict(ckpt['model'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = infer(model.to(device), loader, device)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result = save_evaluation(rows, ckpt['threshold'], args.output, cfg.metrics.ece_bins,
                             cfg.metrics.reliability_bins, fusion=ckpt['fusion'])
    print(json.dumps(result['metrics'], indent=2))


if __name__ == '__main__':
    main()
