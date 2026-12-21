"""Check the proof, judgment results and posterior shown in the tour."""

import json

import architecture
from test_execution import compare


def test_programs():
    data = architecture.check()
    compare(data, json.loads((architecture.HERE / "architecture.json").read_text()))
    assert [r["result"] for r in data["programs"]] == [
        "Scores",
        "Scores",
        "Scores",
        None,
        None,
        "Hidden",
    ]
    assert data["obligation"] == "established"
