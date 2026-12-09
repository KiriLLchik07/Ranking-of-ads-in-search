from pathlib import Path

import pytest

from src.submit import make_pctr_submission


def test_pctr_keeps_template_order_and_string_ids(tmp_path: Path) -> None:
    template = tmp_path / "sample_submission.csv"
    template.write_text("search_id,item_id,score\n001,02,0\n001,2,0\n")
    candidates = tmp_path / "test.csv"
    candidates.write_text("search_id,item_id,pctr\n001,2,0.9\n001,02,0.1\n")
    output = tmp_path / "submission.csv"

    assert make_pctr_submission(template, candidates, output) == 2
    assert output.read_text().splitlines() == [
        "search_id,item_id,score",
        "001,02,0.1",
        "001,2,0.9",
    ]


@pytest.mark.parametrize(
    "second_row", ["001,02,0.9", "001,3,0.9", "001,2,inf"]
)
def test_pctr_submission_rejects_invalid_predictions(
    tmp_path: Path, second_row: str
) -> None:
    template = tmp_path / "sample_submission.csv"
    template.write_text("search_id,item_id,score\n001,02,0\n001,2,0\n")
    candidates = tmp_path / "test.csv"
    candidates.write_text(
        f"search_id,item_id,pctr\n001,02,0.1\n{second_row}\n"
    )
    output = tmp_path / "submission.csv"

    with pytest.raises(ValueError):
        make_pctr_submission(template, candidates, output)
    assert not output.exists()
