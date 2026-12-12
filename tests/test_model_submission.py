import base64
import hashlib
import json
import zlib
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRanker

from pack_submission import CANDIDATE_KEY, pack_submission
from src import model_submission
from src.history_features import HISTORY_COLUMNS
from src.train import make_rank_features, make_rank_pool


CONFIG = Path(__file__).parents[1] / "configs/catboost_history_lexical.json"


def candidates(search_id: str) -> pd.DataFrame:
    return pd.DataFrame({
        "search_id": search_id, "item_id": ["2", "10"], "pctr": [0.2, 0.8],
        "price": [100, 200], "item_age_days": [1, 2], "category": 1,
        "location_id": 2, "query": "стол", "title": ["стол", "стул"],
        **dict.fromkeys(HISTORY_COLUMNS, 1),
    })


def test_e007_features_are_independent_of_labels_and_day_batches() -> None:
    names = json.loads(CONFIG.read_bytes())["features"]
    parts = [candidates(key) for key in ("b", "a")]
    rows = pd.concat(parts, ignore_index=True).assign(target=[0, 3, 1, 0])
    ordered, pool = make_rank_pool(rows, names)
    assert len(names) == 43
    assert pool.get_feature_names() == names
    assert pool.get_label().tolist() == [1, 0, 0, 3]
    assert ordered.search_id.tolist() == ["a", "a", "b", "b"]

    def features(frame: pd.DataFrame) -> pd.DataFrame:
        _, matrix = make_rank_features(frame, include_history=True, include_text=True)
        return matrix[names]

    expected = features(rows)
    daily = pd.concat([features(part) for part in reversed(parts)], ignore_index=True)
    pd.testing.assert_frame_equal(expected, daily, check_exact=True)
    pd.testing.assert_frame_equal(expected, features(rows.assign(target=3)), check_exact=True)


def test_unverified_model_is_rejected_before_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = json.loads(CONFIG.read_bytes())
    fit = tmp_path / "fit"
    fit.mkdir()
    (fit / "model.cbm").write_bytes(b"validation")
    model = Mock(feature_names_=config["features"], tree_count_=200)
    model.get_params.return_value = config["model_parameters"]
    monkeypatch.setattr(CatBoostRanker, "load_model", lambda self, path: model)
    monkeypatch.setattr(model_submission, "load_day", Mock())
    with pytest.raises(ValueError, match="SHA-256"):
        model_submission.refit_model(config, tmp_path, False, set())


def test_submission_uses_verified_model_and_preserves_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = json.loads(CONFIG.read_bytes())
    config["model_parameters"]["learning_rate"] = 0.07983015751307268
    train, test = tmp_path / "train", tmp_path / "test"
    train.mkdir()
    test.mkdir()
    config["prepared_train"] = str(train)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    for day in model_submission.TRAIN_DAYS:
        candidates(str(day)).assign(day=day).to_parquet(train / f"day-{day}.parquet")
    parts = []
    for day in model_submission.TEST_DAYS:
        rows = candidates(f"0{day}").assign(day=day)
        rows.to_parquet(test / f"day-{day}.parquet")
        parts.append(rows[CANDIDATE_KEY])
    template = pd.concat(parts, ignore_index=True).iloc[::-1].reset_index(drop=True)
    template.to_csv(tmp_path / "template.csv", index=False)

    output = tmp_path / "submission"
    fit = output / "fit"
    fit.mkdir(parents=True)
    (fit / "model.cbm").write_bytes(b"full")
    stats = {
        "experiment_id": "E007", "pilot": False,
        "training_days": [{"day": day} for day in model_submission.TRAIN_DAYS],
        "model_sha256": hashlib.sha256(b"full").hexdigest(),
    }
    metrics = fit / "metrics.json"
    metrics.write_text(json.dumps(stats), encoding="utf-8")
    model = Mock(feature_names_=config["features"], tree_count_=200)
    model.get_params.return_value = config["model_parameters"] | {"learning_rate": 0.07983015751}
    model.predict.side_effect = [
        np.array([0.9, 0.1]) if day == 8 else np.array([0.3, 0.3])
        for day in model_submission.TEST_DAYS
    ]
    monkeypatch.setattr(CatBoostRanker, "load_model", lambda self, path: model)

    model_submission.build_submission(config_path, tmp_path / "template.csv", output, False)
    result = pd.read_csv(output / "submission.csv", dtype=dict.fromkeys(CANDIDATE_KEY, str))
    pd.testing.assert_frame_equal(result[CANDIDATE_KEY], template)
    assert result.score.tolist() == [0.3] * 8 + [0.1, 0.9]
    payload = pack_submission(result).splitlines()[2]
    # В порядке строковых ID выдача 08 идёт после 010, 011 и 012.
    assert zlib.decompress(base64.b64decode(payload)) == bytes([0, 1] * 3 + [1, 0, 0, 1])
    assert model.predict.call_count == 5

    with pytest.raises(ValueError, match="режим"):
        model_submission.load_fitted_model(fit, config, pilot=True)
    model.get_params.return_value = config["model_parameters"] | {"learning_rate": 0.08}
    with pytest.raises(ValueError, match="конфигурации"):
        model_submission.load_fitted_model(fit, config, pilot=False)
    model.get_params.return_value = config["model_parameters"] | {"random_seed": 1}
    with pytest.raises(ValueError, match="конфигурации"):
        model_submission.load_fitted_model(fit, config, pilot=False)
    (fit / "model.cbm").write_bytes(b"validation")
    with pytest.raises(ValueError, match="SHA-256"):
        model_submission.refit_model(config, output, False, set())
