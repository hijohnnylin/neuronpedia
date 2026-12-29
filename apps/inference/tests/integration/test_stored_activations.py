"""The server reads the same feature values the SAE's dashboards were built from.

Each row of ``test_data/stored_activations.json`` is a prompt, a feature, and the value at one token
from a public dashboard, sent through ``/activation/single``. The dashboard values never passed
through this server, so they catch an input convention the server gets wrong.

One small source per input convention runs in CI. The rest are ``xl``:

  cd apps/inference
  uv run pytest tests/integration/test_stored_activations.py -m xl -v
"""

import json
from pathlib import Path
from typing import Any

import pytest

from tests.harness import EAGER, GPT2, X_SECRET_KEY, ModelSpec, initialized_server

ROWS: list[dict[str, Any]] = json.loads(
    (Path(__file__).parents[1] / "test_data" / "stored_activations.json").read_text()
)
# Centered, and with a constant removed from z.
CI_SOURCES = {"8-res_fs768-jb", "6-att-kk"}


def _param(row: dict[str, Any]) -> Any:
    marks = [] if row["source"] in CI_SOURCES else [pytest.mark.xl]
    return pytest.param(row, id=f"{row['source']}-{row['index']}", marks=marks)


@pytest.mark.parametrize("row", [_param(row) for row in ROWS])
def test_server_matches_the_stored_activation(row: dict[str, Any]):
    source = row["source"]
    spec = ModelSpec(
        key=f"stored-{source}",
        model_id=GPT2.model_id,
        sae_sets=[source.split("-", 1)[1]],
        include_sae=[source],
    )
    with initialized_server(spec, engine=EAGER) as client:
        response = client.post(
            "/v1/activation/single",
            json={"model": spec.model_id, "prompt": row["prompt"], "source": source, "index": row["index"]},
            headers={"X-SECRET-KEY": X_SECRET_KEY},
        )
    assert response.status_code == 200, response.text
    values = response.json()["activation"]["values"]
    assert len(values) == row["n_tokens"]
    assert values[row["position"]] == pytest.approx(row["value"], rel=row["rel"])
