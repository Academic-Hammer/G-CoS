"""
Generate a small synthetic dataset for smoke-testing the public G-CoS release.

This is not intended to reproduce the paper's numbers. It only creates files
with the expected schema so the training and baseline scripts can run end-to-end.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def build_qa_text(rng: np.random.Generator, n_rounds: int, topic: str) -> str:
    lines = []
    for idx in range(1, n_rounds + 1):
        lines.append(f"[Round {idx}]")
        lines.append(f"Q: Tell me something useful about {topic} step {idx}.")
        lines.append(f"A: Here is a concise answer about {topic} for step {idx}.")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic data for a local smoke test.")
    parser.add_argument("--samples", type=int, default=120, help="Number of synthetic sessions to create")
    parser.add_argument("--seed", type=int, default=2024, help="Random seed")
    parser.add_argument(
        "--data-output",
        type=str,
        default=str(ROOT / "data" / "behavior_sessions.csv"),
        help="Output path for the synthetic CSV",
    )
    parser.add_argument(
        "--semantic-output",
        type=str,
        default=str(ROOT / "data" / "semantic_scores.json"),
        help="Output path for the synthetic semantic JSON",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    topics = np.array(["travel", "history", "finance", "health", "movies", "coding"])
    task_types = np.array(["FACTUAL", "MIS_FACTUAL", "EXPLORATORY"])

    rows = []
    semantic_scores = []

    for idx in range(args.samples):
        topic = str(rng.choice(topics))
        rounds = int(rng.integers(1, 4))
        click_count = int(rng.poisson(1.8))
        reform_count = int(rng.poisson(0.9))
        frustration_weight = float(np.clip(rng.normal(0.35 + 0.08 * reform_count, 0.18), 0.0, 1.0))
        semantic_raw = float(np.clip(rng.normal(3.4, 0.8), 1.0, 5.0))

        latent = 3.4 + 0.45 * (semantic_raw - 3.0) - 0.12 * click_count - 0.18 * reform_count - 0.35 * frustration_weight
        satisfaction = int(np.clip(np.rint(latent + rng.normal(0.0, 0.8)), 1, 5))

        rows.append(
            {
                "satisfaction": satisfaction,
                "total_duration": float(np.clip(rng.normal(70000, 25000), 5000, 180000)),
                "click_count": click_count,
                "query_reform_count": reform_count,
                "qa_pair_text": build_qa_text(rng, rounds, topic),
                "data_source": "bingchat",
                "frustration_weight": round(frustration_weight, 4),
                "task_type": str(rng.choice(task_types)),
            }
        )

        semantic_scores.append(
            {
                "index": idx,
                "geval_score": round(semantic_raw, 4),
                "satisfaction_true": satisfaction,
            }
        )

    data_output = Path(args.data_output)
    semantic_output = Path(args.semantic_output)
    data_output.parent.mkdir(parents=True, exist_ok=True)
    semantic_output.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(rows).to_csv(data_output, index=False)
    with semantic_output.open("w", encoding="utf-8") as f:
        json.dump(semantic_scores, f, indent=2, ensure_ascii=False)

    print(f"Synthetic CSV written to: {data_output}")
    print(f"Synthetic semantic JSON written to: {semantic_output}")
    print(f"Samples: {args.samples} | Seed: {args.seed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
