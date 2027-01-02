"""HTTP body limits reject oversized Codex requests before prompt processing."""

import json

import requests

from utils import ServerPreset


def test_http_payload_limit_responses():
    server = ServerPreset.tinyllama2()
    server.http_max_body_size = 1
    server.start()
    url = server.make_url("/v1/responses")
    headers = {"Content-Type": "application/json"}

    # JSON whitespace does not change model input or token count. Exercise the
    # exact byte boundary, then exceed it with only one additional byte.
    request = json.dumps({"input": "Say hello", "max_output_tokens": 1})
    payload = request.encode().ljust(1024 * 1024, b" ")
    accepted = requests.post(url, data=payload, headers=headers, timeout=30)
    assert accepted.status_code == 200, accepted.text

    rejected = requests.post(url, data=payload + b" ", headers=headers, timeout=30)
    assert rejected.status_code == 413
    assert "application/json" in rejected.headers["Content-Type"]
    error = rejected.json()["error"]
    assert error["code"] == 413
    assert "1 MiB" in error["message"]
    assert "--http-max-body-size" in error["message"]

    # Chunked requests must respect the same aggregate limit.
    rejected_chunked = requests.post(
        url, data=iter([payload, b" "]), headers=headers, timeout=30
    )
    assert rejected_chunked.status_code == 413
    assert rejected_chunked.json()["error"]["code"] == 413

    # A rejected request must not poison the server or its next request.
    assert requests.get(server.make_url("/health"), timeout=10).status_code == 200
