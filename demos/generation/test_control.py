"""Run the same effectful computation with each of its four handlers."""

import json

import control
from test_execution import compare


def test_resumptions():
    data = control.check()
    compare(data, json.loads((control.HERE / "control.json").read_text()))
    for field in ["hidden", "answers"]:
        compare(data["rows"][0][field], data["short"])
        compare(data["rows"][-1][field], data["looped"])
    assert data["rows"][2]["answersSlope"] < 0 < data["rows"][2]["hiddenSlope"]
    assert data["rows"][2]["hidden"] < data["short"] < data["rows"][2]["answers"]
