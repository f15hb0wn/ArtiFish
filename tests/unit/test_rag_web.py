"""Web search providers, against a local server."""

from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

from artifish.config import WebSettings
from artifish.errors import ConfigError, EndpointError
from artifish.rag import web

KEY = "s3cr3tk3yvalue"


@pytest.fixture
def site():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            site.seen.append((urlsplit(self.path).path, parse_qs(urlsplit(self.path).query)))
            body = site.body if isinstance(site.body, bytes) else json.dumps(site.body).encode()
            self.send_response(site.status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_): ...

    site = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    site.seen, site.status, site.body = [], 200, {}
    site.url = f"http://127.0.0.1:{site.server_address[1]}"
    threading.Thread(target=site.serve_forever, args=(0.01,), daemon=True).start()
    yield site
    site.shutdown()
    site.server_close()


@pytest.fixture
def serpapi(site, monkeypatch):
    monkeypatch.setattr(web, "SERPAPI_URL", f"{site.url}/search.json")
    return WebSettings(provider="serpapi", serpapi_key=KEY, max_results=2)


def test_serpapi_results_become_passages(site, serpapi):
    site.body = {
        "organic_results": [
            {"link": "https://a.example/", "title": "A", "snippet": "first"},
            {"link": "javascript:alert(1)", "title": "bad"},
            {"link": "https://b.example/", "title": "B"},
            {"link": "https://c.example/", "title": "C"},
        ]
    }
    found = web.search(serpapi, "what is new")
    assert [(p.source, p.text, p.score) for p in found] == [
        ("https://a.example/", "A\nfirst", 1.0),
        ("https://b.example/", "B", 0.5),
    ]
    path, params = site.seen[0]
    assert (path, params["q"], params["api_key"]) == ("/search.json", ["what is new"], [KEY])


def test_searxng_asks_for_json(site):
    site.body = {"results": [{"url": "https://a.example/", "title": "A", "content": "c"}]}
    settings = WebSettings(provider="searxng", searxng_url=f"{site.url}/")
    assert web.search(settings, "q")[0].text == "A\nc"
    assert site.seen[0] == ("/search", {"q": ["q"], "format": ["json"]})


def test_searxng_without_json_output_says_what_to_enable(site):
    site.status, site.body = 403, b"<html>Forbidden</html>"
    settings = WebSettings(provider="searxng", searxng_url=site.url)
    with pytest.raises(EndpointError, match=r"search\.formats") as caught:
        web.search(settings, "q")
    assert caught.value.status == 403


@pytest.mark.parametrize("body", [{"error": f"Invalid API key: {KEY}"}, b"not json", [1]])
def test_errors_never_contain_the_key(site, serpapi, body, caplog):
    site.status, site.body = 401, body
    with caplog.at_level(logging.DEBUG), pytest.raises(EndpointError, match="401") as caught:
        web.search(serpapi, "q")
    assert KEY not in str(caught.value)
    assert KEY not in caplog.text


def test_unreachable_provider_does_not_leak_the_key(serpapi, monkeypatch, caplog):
    monkeypatch.setattr(web, "SERPAPI_URL", "http://127.0.0.1:9/search.json")
    with caplog.at_level(logging.DEBUG), pytest.raises(EndpointError, match="ConnectError") as e:
        web.search(serpapi, "q")
    assert KEY not in str(e.value)
    assert e.value.__cause__ is None
    assert e.value.__suppress_context__
    assert KEY not in caplog.text


@pytest.mark.parametrize("body", [b"not json", [1]])
def test_unexpected_success_body(site, serpapi, body):
    site.body = body
    with pytest.raises(EndpointError, match="JSON object"):
        web.search(serpapi, "q")


def test_no_results_and_blank_query(site, serpapi):
    site.body = {"error": "no results for this query"}
    assert web.search(serpapi, "q") == []
    assert web.search(serpapi, "  ") == []
    assert len(site.seen) == 1


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"provider": "serpapi"},
        {"provider": "searxng"},
        {"provider": "searxng", "searxng_url": "ftp://x"},
    ],
)
def test_incomplete_settings_are_explained(settings):
    with pytest.raises(ConfigError, match=r"web\."):
        web.search(WebSettings(**settings), "q")
