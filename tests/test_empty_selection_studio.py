"""Studio (M6): an empty source selection never widens to the whole notebook."""

from __future__ import annotations

import pytest

from app.core import studio
from tests.fakes import FakeLLM
from tests.test_m6_studio import client  # noqa: F401  (fixture)


def test_artifact_with_empty_selection_is_rejected(client):  # noqa: F811
    r = client.post("/api/v2/notebooks/{}/artifacts".format(client.nb),
                    json={"type": "report", "params": {}, "source_ids": []})
    assert r.status_code == 400
    assert r.json()["detail"] == "Select at least one source."


def test_pipeline_treats_empty_selection_as_nothing(client):  # noqa: F811
    store = client.main.registry.store(client.nb)
    assert studio.select_passages(store, []) == []
    assert studio.select_passages(store, None)  # null still means every source
    fake = FakeLLM()
    with pytest.raises(ValueError, match="No ready sources are selected"):
        studio.generate("report", {}, store, [], client.main.settings, llm=fake)
    assert fake.call_count == 0
