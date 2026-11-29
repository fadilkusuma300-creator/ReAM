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

    checkpoint = Path(args.checkpoint)
    metadata = checkpoint.with_name('checkpoint.json')
    if not metadata.is_file():
        parser.error(f'Checkpoint metadata not found: {metadata}')
    state = json.loads(metadata.read_text(encoding='utf-8'))
    cfg = config_from_dict(state['config'])
    if args.fusion is not None and args.fusion != state['fusion']:
        parser.error('Requested fusion differs from the saved model.')
    if args.without_quality and state['use_quality']:
        parser.error('The saved model uses quality features.')
    if args.config and load_config(args.config).model != cfg.model:
        parser.error('Model configuration differs from the saved configuration.')
    if args.statistics and load_statistics(args.statistics) != state['training_statistics']:
        parser.error('Training statistics differ from the saved statistics.')

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.text_model, use_fast=True)
    collate = ReAMCollator(tokenizer, cfg.model.max_length, cfg.model.max_neighbors,
                          cfg.model.max_neighbor_name_chars, **build_collator_statistics(state['training_statistics']))
    loader = DataLoader(PairDataset(read_jsonl(args.data)), batch_size=cfg.training.batch_size,
                        shuffle=False, num_workers=cfg.training.num_workers, collate_fn=collate)
    model = ReAM(cfg.model, fusion=state['fusion'], use_quality=state['use_quality'])
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = infer(model.to(device), loader, device)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result = save_evaluation(rows, state['threshold'], args.output, cfg.metrics.ece_bins,
                             cfg.metrics.reliability_bins, fusion=state['fusion'])
    print(json.dumps(result['metrics'], indent=2))


if __name__ == '__main__':
    main()
