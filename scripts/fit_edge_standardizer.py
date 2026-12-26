#!/usr/bin/env python3
"""CLI script for deterministic training-only edge feature standardizer fitting.

Implements Phase 4.3 driver under Methodological Decision D4 and Architectural Decision A10:
- Samples up to 25,000 training query events strictly inside [0, 691200).
- Fixed seed 42.
- Fanouts [15, 10].
- Fits per-relation edge statistics exclusively via EdgeFeatureStandardizer.fit_from_subgraphs().
- Never accesses Red Team evaluation labels.
- Persists fitted parameters to disk with full provenance.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from graphsentinel.training.fit_standardizer import (
    StandardizerFitConfig,
    fit_standardizer_from_stream,
)
from graphsentinel.utils.chronological import TRAIN_END_TIME


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Fit GraphSentinel EdgeFeatureStandardizer on training data.",
    )
    parser.add_argument(
        "--auth-path",
        type=Path,
        required=True,
        help="Path to LANL auth.txt.gz or uncompressed auth text file.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("models/edge_standardizer.pt"),
        help="Path where fitted EdgeFeatureStandardizer will be saved.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=25000,
        help="Target number of training query events to sample (default: 25,000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--fanout",
        type=int,
        nargs="+",
        default=[15, 10],
        help="Multi-hop neighbor expansion fanout per layer (default: 15 10).",
    )
    parser.add_argument(
        "--train-end-time",
        type=float,
        default=float(TRAIN_END_TIME),
        help=f"D4 training boundary in dataset-relative seconds (default: {TRAIN_END_TIME}).",
    )
    parser.add_argument(
        "--stream-cache-dir",
        type=Path,
        default=None,
        help="Optional pre-built D4 binary stream shard directory for fast fitting.",
    )
    return parser.parse_args()


def main() -> int:
    """Execute standardizer fitting protocol."""
    args = parse_args()

    if args.stream_cache_dir is None and not args.auth_path.exists():
        print(f"Error: auth file '{args.auth_path}' does not exist.", file=sys.stderr)
        return 1

    from graphsentinel.training.stream_cache import BinaryEventBatchIterator

    source: Path | BinaryEventBatchIterator
    if args.stream_cache_dir is not None:
        source = BinaryEventBatchIterator(
            cache_dir=args.stream_cache_dir,
            split="train",
            max_time=int(args.train_end_time),
        )
    else:
        source = args.auth_path

    print("=" * 70)
    print("GraphSentinel — Deterministic Edge Feature Standardizer Fitting")
    print(f"Source:           {args.stream_cache_dir or args.auth_path}")
    print(f"Output path:      {args.output_path}")
    print(f"Target samples:   {args.num_samples:,}")
    print(f"Fanout:           {args.fanout}")
    train_day = args.train_end_time / 86400.0
    print(f"Train end time:   {args.train_end_time:,.1f}s (Day {train_day:.1f})")
    print("=" * 70)

    config = StandardizerFitConfig(
        num_query_events=args.num_samples,
        seed=args.seed,
        fanout=args.fanout,
        train_end_time=args.train_end_time,
    )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    result = fit_standardizer_from_stream(
        source=source,
        config=config,
        output_path=args.output_path,
    )

    print("\nFitting Completed Successfully!")
    print(f"Subgraphs sampled: {result.subgraphs_generated:,}")
    print("\nPer-Relation Sampled Edge Counts:")
    for rel_str, count in result.relation_counts.items():
        print(f"  {rel_str:40s}: {count:,} edges")

    print(f"\nFitted standardizer saved to: {args.output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
