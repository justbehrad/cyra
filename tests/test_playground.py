from __future__ import annotations

import threading
from collections.abc import Callable, Iterator

import httpx
import pytest

from cyra import AI
from cyra.playground import PlaygroundServer
from cyra.testing import MockValue


@pytest.fixture
def playground_url(
    ai_factory: Callable[[list[MockValue] | None], AI],
) -> Iterator[str]:
    ai = ai_factory(["ask", "compare", "first", "second"])
    server = PlaygroundServer(("127.0.0.1", 0), ai)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        ai.close()


def test_playground_get_routes(playground_url: str) -> None:
    with httpx.Client(trust_env=False) as client:
        home = client.get(playground_url)
        models = client.get(f"{playground_url}/api/models")
        stats = client.get(f"{playground_url}/api/stats")
        missing = client.get(f"{playground_url}/missing")
    assert "Cyra Playground" in home.text
    assert models.json()["models"][0]["provider"] == "mock"
    assert "today" in stats.json()
    assert missing.status_code == 404


def test_playground_post_routes(playground_url: str) -> None:
    with httpx.Client(trust_env=False) as client:
        asked = client.post(f"{playground_url}/api/ask", json={"prompt": "hello"})
        compared = client.post(
            f"{playground_url}/api/compare",
            json={
                "prompt": "compare",
                "models": [{"provider": "mock", "model": "mock-model"}],
            },
        )
        workflow = client.post(
            f"{playground_url}/api/workflow",
            json={"prompts": ["one", "two {result}"]},
        )
        invalid = client.post(f"{playground_url}/api/ask", json={"prompt": ""})
    assert asked.json()["text"] == "ask"
    assert compared.json()["results"][0]["text"] == "compare"
    assert workflow.json()["result"] == "second"
    assert invalid.status_code == 400
