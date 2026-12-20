import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import Most_Common, space_seperated


def test_space_seperated_matches_all_tokens_when_left_is_shorter():
    assert space_seperated(["high", "fever"], ["fever"]) == 1


def test_space_seperated_matches_all_tokens_when_right_is_shorter():
    assert space_seperated(["fever"], ["high", "fever"]) == 1


def test_space_seperated_rejects_unmatched_token():
    assert space_seperated(["high", "fever"], ["cough"]) == 0


def test_most_common_returns_highest_frequency_value():
    assert Most_Common(["flu", "cold", "flu"]) == "flu"


def test_most_common_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one"):
        Most_Common([])


def test_space_seperated_respects_duplicate_token_counts():
    assert space_seperated(["fever", "fever"], ["fever"]) == 1
    assert space_seperated(["fever", "fever"], ["fever", "cough"]) == 0


@pytest.mark.parametrize("symptoms", ["", " ", "   ", "\t\n"])
def test_predict_rejects_empty_and_whitespace_symptoms(monkeypatch, symptoms):
    from app import app

    def fail_if_inference_starts(*args, **kwargs):
        raise AssertionError("empty symptoms must not reach model inference")

    monkeypatch.setattr("app.pd.read_csv", fail_if_inference_starts)
    response = app.test_client().post("/predict", data={"symptoms": symptoms})

    assert response.status_code == 200
    assert b"Please fill in some symptoms" in response.data
