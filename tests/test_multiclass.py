import numpy as np
import pytest

from src.multiclass import expected_action_score


def test_expected_action_score_uses_class_labels_to_find_columns() -> None:
    probabilities = np.array([[0.2, 0.7, 0.1], [0.1, 0.6, 0.3]])
    classes = np.array([3, 0, 1])
    np.testing.assert_allclose(
        expected_action_score(probabilities, classes), [0.7, 0.6]
    )


def test_expected_action_score_rejects_missing_contact_class() -> None:
    with pytest.raises(ValueError):
        expected_action_score(np.array([[0.7, 0.3]]), np.array([0, 1]))
