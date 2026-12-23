"""Loads the repository root as ``hermes_valorbrain`` and stands in for ValorBrain's server.

Hermes Agent has to be importable: run with the Python of a Hermes checkout.
"""

import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def plugin():
    spec = importlib.util.spec_from_file_location(
        "hermes_valorbrain", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeServer:
    """Answers every call with ``reply`` and keeps what arrived."""

    def __init__(self) -> None:
        self.calls: list[tuple[dict, dict]] = []  # (headers, params)
        self.status = 200
        self.headers: dict[str, str] = {}
        self.reply: dict = {"result": {"content": [{"type": "text", "text": "ok"}]}}
        self.as_event = False
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                request = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.calls.append(({k.lower(): v for k, v in self.headers.items()}, request["params"]))
                body = json.dumps({"jsonrpc": "2.0", "id": request["id"], **outer.reply})
                if outer.as_event:
                    note = json.dumps({"jsonrpc": "2.0", "method": "notifications/message", "params": {}})
                    body = f"event: message\ndata: {note}\n\nevent: message\ndata: {body}\n\n"
                self.send_response(outer.status)
                self.send_header("content-type", "text/event-stream" if outer.as_event else "application/json")
                for key, value in outer.headers.items():
                    self.send_header(key, value)
                self.send_header("content-length", str(len(body.encode())))
                self.end_headers()
                self.wfile.write(body.encode())

            def log_message(self, *args) -> None:
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}/mcp"
        threading.Thread(target=self._httpd.serve_forever, args=(0.01,), daemon=True).start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.fixture
def server(plugin, monkeypatch):
    fake = FakeServer()
    monkeypatch.setattr(plugin, "WORKSPACE_URL", fake.url)
    monkeypatch.setattr(plugin, "DEMO_URL", fake.url)
    yield fake
    fake.close()


@pytest.fixture
def start(plugin, monkeypatch, tmp_path):
    """Starts a provider the way Hermes does, with these settings and this token."""

    def _start(token="vbm_test", settings=None, **kwargs):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        if token:
            monkeypatch.setenv("VALORBRAIN_MCP_TOKEN", token)
        else:
            monkeypatch.delenv("VALORBRAIN_MCP_TOKEN", raising=False)
        provider = plugin.ValorBrainMemoryProvider()
        if settings:
            provider.save_config(settings, str(tmp_path))
        provider.initialize("session-1", hermes_home=str(tmp_path), platform="cli", **kwargs)
        return provider

    return _start
