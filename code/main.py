#!/usr/bin/env python3
"""CLI entry point for the multimodal damage-claim verifier.

Usage:
  python code/main.py                           # Default: champion strategy, auto detail
  python code/main.py --strategy elite          # Use elite prompt
  python code/main.py --validate-only           # Validate inputs without API calls
  python code/main.py --dry-run                 # Show what would be processed
  python code/main.py --model gpt-4o-mini       # Use a specific model
  python code/main.py --image-detail high       # Force high-detail images
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from claim_verifier import ClaimVerifier, RunConfig


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Verify multimodal damage claims — Championship Edition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python code/main.py                           # Process all claims with champion prompt
  python code/main.py --strategy elite          # Use elite prompt instead
  python code/main.py --validate-only           # Validate inputs only (no API calls)
  python code/main.py --dry-run                 # Show what would be processed
  python code/main.py --limit 5                 # Process first 5 rows only
  python code/main.py --no-cache                # Skip cache for fresh predictions
""",
    )
    parser.add_argument("--input", type=Path, default=repo_root / "dataset" / "claims.csv")
    parser.add_argument("--output", type=Path, default=repo_root / "output.csv")
    parser.add_argument("--history", type=Path, default=repo_root / "dataset" / "user_history.csv")
    parser.add_argument(
        "--requirements", type=Path, default=repo_root / "dataset" / "evidence_requirements.csv"
    )
    parser.add_argument("--dataset-root", type=Path, default=repo_root / "dataset")
    parser.add_argument("--cache-dir", type=Path, default=repo_root / ".cache" / "claims")
    parser.add_argument("--model", default=None, help="Defaults to OPENAI_MODEL env var or gpt-5.4-mini")
    parser.add_argument(
        "--strategy",
        choices=("baseline", "final", "elite", "champion"),
        default="champion",
        help="Prompt strategy (default: champion)",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers (default: 4)")
    parser.add_argument("--max-retries", type=int, default=4, help="Max retries per claim (default: 4)")
    parser.add_argument("--no-cache", action="store_true", help="Bypass response cache")
    parser.add_argument("--limit", type=int, help="Process only the first N rows")
    parser.add_argument("--validate-only", action="store_true", help="Validate inputs without API calls")
    parser.add_argument("--ensemble", action="store_true", help="Run model twice and break ties conservatively")
    parser.add_argument(
        "--image-detail",
        choices=("auto", "high", "low"),
        default="auto",
        help="Image detail level for API calls (default: auto)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Show what would be processed, no API calls")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = RunConfig(
        input_path=args.input.resolve(),
        output_path=args.output.resolve(),
        history_path=args.history.resolve(),
        requirements_path=args.requirements.resolve(),
        dataset_root=args.dataset_root.resolve(),
        cache_dir=args.cache_dir.resolve(),
        model=args.model,
        strategy=args.strategy,
        workers=max(1, args.workers),
        max_retries=max(1, args.max_retries),
        use_cache=not args.no_cache,
        limit=args.limit,
        image_detail=args.image_detail,
        ensemble=args.ensemble,
    )
    verifier = ClaimVerifier(config)

    if args.validate_only:
        verifier.validate_inputs()
        print("[OK] Input files, image paths, and schemas are valid.")
        return 0

    if args.dry_run:
        verifier.validate_inputs()
        from claim_verifier import ClaimVerifier as CV
        rows = CV._read_csv(config.input_path)
        if config.limit:
            rows = rows[:config.limit]
        total_images = sum(len(r["image_paths"].split(";")) for r in rows)
        print(f"[OK] Dry run - would process {len(rows)} claims with {total_images} images")
        print(f"  Strategy:    {config.strategy}")
        print(f"  Model:       {config.model or 'gpt-5.4-mini (default)'}")
        print(f"  Workers:     {config.workers}")
        print(f"  Image detail: {config.image_detail}")
        print(f"  Ensemble:    {'enabled' if config.ensemble else 'disabled'}")
        print(f"  Cache:       {'enabled' if config.use_cache else 'disabled'}")
        print(f"  Output:      {config.output_path}")
        return 0

    print(f"Starting claim verification - {config.strategy} strategy")
    verifier.run()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
