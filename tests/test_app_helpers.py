import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app as healthcare_app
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
def test_predict_rejects_empty_or_whitespace_symptoms_without_loading_models(monkeypatch, symptoms):
    def unexpected_model_or_data_access(*args, **kwargs):
        raise AssertionError("invalid symptom input must not load training data or models")

    monkeypatch.setattr(healthcare_app.pd, "read_csv", unexpected_model_or_data_access)
    monkeypatch.setattr(healthcare_app.pickle, "load", unexpected_model_or_data_access)

    response = healthcare_app.app.test_client().post("/predict", data={"comment": symptoms})

    assert response.status_code == 200
    assert b"Please fill in some symptoms" in response.data


def test_predict_preserves_valid_symptom_submission(monkeypatch):
    import pandas as pd

    training_data = pd.DataFrame({"fever": [1], "prognosis": ["flu"]})

    class Model:
        def predict(self, features):
            return [0]

    monkeypatch.setattr(healthcare_app.pd, "read_csv", lambda *args, **kwargs: training_data)
    monkeypatch.setattr(healthcare_app.pickle, "load", lambda model_file: Model())

    response = healthcare_app.app.test_client().post("/predict", data={"comment": "fever"})

    assert response.status_code == 200
    assert b"You are likely to have flu" in response.data
