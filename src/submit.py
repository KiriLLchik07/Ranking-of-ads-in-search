"""Собрать CSV с оценками pctr в порядке пар из шаблона."""

import argparse
from pathlib import Path

import pandas as pd

from pack_submission import CANDIDATE_KEY, align_predictions


def make_pctr_submission(
    template_path: Path, candidates_path: Path, output_path: Path
) -> int:
    """Проверить соответствие пар и записать прогноз в новый файл."""
    key_types = dict.fromkeys(CANDIDATE_KEY, "string")
    template_keys = pd.read_csv(
        template_path,
        usecols=CANDIDATE_KEY,
        dtype=key_types,
        keep_default_na=False,
    )
    candidates = pd.read_csv(
        candidates_path,
        usecols=[*CANDIDATE_KEY, "pctr"],
        dtype=key_types,
        keep_default_na=False,
    )
    predictions = candidates.rename(columns={"pctr": "score"})
    submission = align_predictions(template_keys, predictions)
    submission.to_csv(output_path, index=False, mode="x")
    
    return len(submission)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = make_pctr_submission(args.template, args.candidates, args.output)
    print(f"{args.output} — {rows:,} пар")


if __name__ == "__main__":
    main()
