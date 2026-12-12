"""Сравнение с E007 для контекста прошлых показов объявления."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pack_submission import CANDIDATE_KEY, align_predictions
from src.metric import ndcg_by_search
from src.repeat_features import PAST_IMPRESSIONS, build_past_pctr, repeat_signal
from src.response_history import rerank, summarize_by_search
from src.train import load_day


def compare_day(config: dict, root: Path, day: int) -> None:
    cache = Path(config["prepared_train"])
    rows = load_day(cache, day, [*CANDIDATE_KEY, "pctr", "target"], set(), keep_day=True)
    stats = build_past_pctr(rows, cache)
    keys = rows[CANDIDATE_KEY]
    original = root.parent / config["baseline_id"] / f"day-{day}"
    saved = pd.read_parquet(original / "predictions.parquet")
    baseline = align_predictions(keys, saved)["score"]
    if "fixed_rerank" in config:
        settings = config["fixed_rerank"]
        response = repeat_signal(stats, settings["shrinkage"])
        candidate = rerank(baseline, rows["search_id"], response, settings["weight"])
    else:
        fitted = pd.read_parquet(root / f"day-{day}/predictions.parquet")
        candidate = align_predictions(keys, fitted)["score"]
    by_search = pd.DataFrame({
        "baseline": ndcg_by_search(rows.assign(score=baseline)),
        "candidate": ndcg_by_search(rows.assign(score=candidate)),
    })
    known = stats[PAST_IMPRESSIONS].gt(0)
    by_search["known"] = known.groupby(rows["search_id"], sort=False).any()
    control = json.loads((original / "metrics.json").read_text(encoding="utf-8"))
    if len(by_search) != control["evaluated_searches"] or not np.isclose(
        by_search["baseline"].mean(), control["ndcg_at_10"], atol=1e-12, rtol=0
    ):
        raise ValueError("Контрольная метрика E007 не воспроизвелась")
    metrics = {
        "day": day, "input_days": list(range(day)), "covered_candidates": int(known.sum()),
        "candidate_rows": len(rows), "candidate_coverage": float(known.mean()),
        "candidate_with_measured_context": float(stats["past_pctr_count"].gt(0).mean()),
        "segments": summarize_by_search(by_search),
    }
    output = root / "analysis" / f"day-{day}"
    output.mkdir(parents=True, exist_ok=False)
    pd.concat([keys.assign(score=candidate), stats], axis=1).to_parquet(
        output / "predictions.parquet", index=False
    )
    by_search.to_parquet(output / "ndcg-by-search.parquet")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    path = parser.parse_args().config
    config = json.loads(path.read_text(encoding="utf-8"))
    for split in config["splits"]:
        compare_day(config, path.parent, split["validation_day"])


if __name__ == "__main__":
    main()
