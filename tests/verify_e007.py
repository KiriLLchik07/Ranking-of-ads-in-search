"""Локальная проверка без обучения. Запуск из корня: python -m pytest tests/verify_e007.py."""

import hashlib
import json
import zlib
from base64 import b64decode
from pathlib import Path

import pandas as pd

from pack_submission import CANDIDATE_KEY, align_predictions, pack_submission
from src.model_submission import TRAIN_DAYS, load_fitted_model, predict_test
from src.prepare import file_sha256
from src.train import load_day


def test_accepted_submission() -> None:
    """Воспроизвести все скоры, позиции и байты принятого файла E007."""
    root = Path("artifacts/submissions/E007")
    config = json.loads(Path("configs/catboost_history_lexical.json").read_bytes())
    assert config == json.loads((root / "config.json").read_bytes())
    assert file_sha256(Path("data/train.csv")) == config["train_csv_sha256"]
    model = load_fitted_model(root / "fit", config, pilot=False)
    seen = set()
    for day in TRAIN_DAYS:
        load_day(Path(config["prepared_train"]), day, ["search_id"], seen)
    predictions = predict_test(model, config, False, seen)

    types = dict.fromkeys(CANDIDATE_KEY, "string")
    keys = pd.read_csv(
        "data/sample_submission.csv", usecols=CANDIDATE_KEY, dtype=types, keep_default_na=False
    )
    test = pd.read_csv(
        "data/test.csv", usecols=CANDIDATE_KEY, dtype=types, keep_default_na=False
    )
    actual = align_predictions(keys, predictions)
    expected = pd.read_csv(root / "submission.csv", dtype=types, keep_default_na=False)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert len(actual) == 979632 and actual.search_id.nunique() == 29368

    text = pack_submission(align_predictions(test, actual))
    accepted = (root / "submission-top10.txt").read_bytes()
    positions = zlib.decompress(b64decode(text.splitlines()[2]))
    assert len(positions) == 287393
    assert positions == zlib.decompress(b64decode(accepted.splitlines()[2]))
    # Упаковщик сохранил оригинал в Windows с окончаниями строк CRLF.
    packed = text.replace("\n", "\r\n").encode("ascii")
    assert packed == accepted
    assert hashlib.sha256(packed).hexdigest() == (
        "a7a311d731d052f3cc78428d463d1c6fb7ce75a903737d997351278c221fb92b"
    )
