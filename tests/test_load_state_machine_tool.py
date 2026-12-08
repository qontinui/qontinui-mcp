"""The load_state_machine tool names the app its machine drives.

Plan 2026-12-08-the-ui-bridge-runtime-runs-five-of-the-nineteen-transition-actions-the-api-stores,
Phase 4. The plan's D4 gives the runner's ``POST /state-machine/load`` a
required ``target``: ``sdk`` is the app connected to the runner's UI Bridge SDK
and ``runner`` is the runner's own webview. (Until qontinui-runner carries that
change, the plan's Phase 1, the runner ignores the field.) The tool requires it
and forwards it in the request body beside ``config``. A call that omits it, or
names anything else, is refused without a load: through ``call_tool`` nothing
is sent at all, and through the MCP SDK the only request is the tool-version
read the SDK's schema check makes on a cold tool cache.

The runner is faked at the HTTP transport (``httpx.MockTransport``), so these
tests read the exact body the real ``QontinuiClient`` sends, driven through the
real ``call_tool`` dispatch. pytest-asyncio is not installed in this project, so
coroutines run under ``asyncio.run()``, as in the other tool tests.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from mcp import types

import qontinui_mcp.server as server_module
from qontinui_mcp.client import QontinuiClient

# The accepted values as an agent reads them, written out here rather than
# imported, so the tests pin the wording independently of the implementation.
ACCEPTED = (
    "'sdk' (the app connected to the runner's UI Bridge SDK) or "
    "'runner' (the runner's own webview)"
)

# Until qontinui-runner carries the plan's Phase 1 it drops target and drives its
# own webview, and the tool tells an agent so wherever it names the values.
IGNORED_BY_OLDER_RUNNERS = (
    "A runner that predates target support ignores it and drives its own "
    "webview, and its reply does not say so."
)

# The tool forwards config verbatim, so any machine serves: one state, one
# transition.
CONFIG: dict[str, Any] = {
    "states": {"home": {"id": "home", "name": "Home", "element_ids": ["nav-home"]}},
    "transitions": {
        "open-settings": {
            "id": "open-settings",
            "from_states": ["home"],
            "activate_states": ["settings"],
            "actions": [{"type": "click", "target": "nav-settings"}],
        }
    },
}

# A port nothing listens on. The transport is faked, so a request that escapes
# the fake fails to connect here instead of loading into a live runner on 9876.
NO_RUNNER_PORT = 1

LOADED: dict[str, Any] = {
    "statistics": {"states": {"registered": 1}, "transitions": {"registered": 1}}
}


class FakeRunner:
    """Records every request the client sends and answers as the runner does."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/state-machine/load":
            return httpx.Response(200, json={"success": True, "data": LOADED})
        if request.url.path == "/tool-version":
            return httpx.Response(
                200, json={"success": True, "data": {"version": "test"}}
            )
        return httpx.Response(404, json={"success": False, "error": "not faked"})

    @property
    def loads(self) -> list[Any]:
        """The JSON body of every POST to /state-machine/load, in order."""
        return [
            json.loads(request.content)
            for request in self.requests
            if request.method == "POST" and request.url.path == "/state-machine/load"
        ]


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeRunner]:
    """Point the server at a fake runner, behind the real QontinuiClient.

    Both tool caches start empty, the server's own and the MCP SDK's, so a call
    that arrives through the SDK rebuilds the tool list from this fake rather
    than from an earlier test, and the requests it makes are the same in every
    test.
    """
    fake = FakeRunner()
    http = httpx.AsyncClient(transport=httpx.MockTransport(fake.handle))
    client = QontinuiClient(host="127.0.0.1", port=NO_RUNNER_PORT)

    async def get_http() -> httpx.AsyncClient:
        return http

    monkeypatch.setattr(client, "_get_client", get_http)
    monkeypatch.setattr(server_module, "get_client", lambda: client)
    monkeypatch.setattr(server_module, "_tool_cache", None)
    monkeypatch.setattr(server_module.server, "_tool_cache", {})
    yield fake
    asyncio.run(http.aclose())


def call(arguments: dict[str, Any]) -> dict[str, Any]:
    """Run load_state_machine through the server's call_tool dispatch."""
    result = asyncio.run(server_module.call_tool("load_state_machine", arguments))
    assert len(result) == 1
    reply: dict[str, Any] = json.loads(result[0].text)
    return reply


def call_as_an_agent(arguments: dict[str, Any]) -> types.CallToolResult:
    """Send a tools/call through the handler the MCP server registered.

    This is how an agent's call arrives: the SDK checks the arguments against
    the tool's inputSchema and only then runs call_tool.
    """
    handler = server_module.server.request_handlers[types.CallToolRequest]
    request = types.CallToolRequest(
        method="tools/call",
        params=types.CallToolRequestParams(
            name="load_state_machine", arguments=arguments
        ),
    )

    async def send() -> types.ServerResult:
        return await handler(request)

    result = asyncio.run(send()).root
    assert isinstance(result, types.CallToolResult)
    return result


def text_of(result: types.CallToolResult) -> str:
    assert len(result.content) == 1
    block = result.content[0]
    assert isinstance(block, types.TextContent)
    return block.text


# ---------------------------------------------------------------------------
# A call without target, or with any other value, is refused
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [{"config": CONFIG}, {"config": CONFIG, "target": None}],
    ids=["absent", "null"],
)
def test_a_load_without_target_is_refused_and_nothing_reaches_the_runner(
    runner: FakeRunner, arguments: dict[str, Any]
) -> None:
    reply = call(arguments)

    assert reply == {
        "success": False,
        "error": f"target is required; it must be {ACCEPTED}",
    }
    assert runner.requests == []


@pytest.mark.parametrize(
    "target",
    ["app", "SDK", " sdk", "", 1, True, ["sdk"], {"sdk": True}],
    ids=repr,
)
def test_a_load_naming_any_other_target_is_refused_and_nothing_reaches_the_runner(
    runner: FakeRunner, target: object
) -> None:
    reply = call({"config": CONFIG, "target": target})

    assert reply == {
        "success": False,
        "error": f"target {target!r} is not accepted; it must be {ACCEPTED}",
    }
    assert runner.requests == []


@pytest.mark.parametrize(
    "arguments",
    [
        {"target": "sdk"},
        {"config": None, "target": "sdk"},
        {"config": {}, "target": "sdk"},
        {"config": "not-an-object", "target": "sdk"},
        {"config": [1], "target": "runner"},
        {"config": 1, "target": "sdk"},
        {"config": True, "target": "runner"},
    ],
    ids=["absent", "null", "empty", "string", "list", "number", "boolean"],
)
def test_a_load_without_a_non_empty_object_config_is_refused_and_nothing_reaches_the_runner(
    runner: FakeRunner, arguments: dict[str, Any]
) -> None:
    reply = call(arguments)

    assert reply == {
        "success": False,
        "error": "config is required; it must be a non-empty JSON object",
    }
    assert runner.requests == []


# ---------------------------------------------------------------------------
# A call with a target forwards it
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["sdk", "runner"])
def test_a_load_forwards_its_target_beside_the_config(
    runner: FakeRunner, target: str
) -> None:
    reply = call({"config": CONFIG, "target": target})

    assert [(r.method, r.url.path) for r in runner.requests] == [
        ("POST", "/state-machine/load")
    ]
    assert runner.loads == [{"config": CONFIG, "target": target}]
    assert reply == {"success": True, "data": LOADED, "error": None}


def test_a_load_is_refused_without_a_target_and_reaches_the_runner_with_one(
    runner: FakeRunner,
) -> None:
    """Both halves of the phase in one run, through the call_tool dispatch.

    A load with no target is refused and sends nothing; the same load naming a
    target then reaches the runner carrying it. Unparametrized on purpose: it is
    the single observation the PR's arming record proves.
    """
    refused = call({"config": CONFIG})

    assert refused == {
        "success": False,
        "error": f"target is required; it must be {ACCEPTED}",
    }
    assert runner.requests == []

    reply = call({"config": CONFIG, "target": "runner"})

    assert runner.loads == [{"config": CONFIG, "target": "runner"}]
    assert reply == {"success": True, "data": LOADED, "error": None}


# ---------------------------------------------------------------------------
# What an agent sees: the tool's schema, and a call through the MCP SDK
# ---------------------------------------------------------------------------


def test_the_tool_schema_requires_both_arguments_and_says_what_each_target_drives() -> (
    None
):
    tool = {t.name: t for t in server_module.TOOLS}["load_state_machine"]
    schema = tool.inputSchema

    assert sorted(schema["required"]) == ["config", "target"]
    target = schema["properties"]["target"]
    assert target["type"] == "string"
    assert target["enum"] == ["sdk", "runner"]
    assert tool.description is not None
    assert ACCEPTED in tool.description
    assert ACCEPTED in target["description"]
    assert IGNORED_BY_OLDER_RUNNERS in tool.description
    assert IGNORED_BY_OLDER_RUNNERS in target["description"]
    # The schema states the dispatch's non-empty rule for config.
    config = schema["properties"]["config"]
    assert config["type"] == "object"
    assert config["minProperties"] == 1


@pytest.mark.parametrize(
    ("arguments", "refusal"),
    [
        ({"config": CONFIG}, "'target' is a required property"),
        (
            {"config": CONFIG, "target": "app"},
            "'app' is not one of ['sdk', 'runner']",
        ),
        # The schema states the dispatch's non-empty rule, so an empty config
        # is refused as an error before the dispatch, not answered as a reply.
        ({"config": {}, "target": "sdk"}, "{} should be non-empty"),
    ],
    ids=["absent", "app", "empty-config"],
)
def test_an_agent_load_with_an_invalid_argument_is_refused_before_the_runner(
    runner: FakeRunner, arguments: dict[str, Any], refusal: str
) -> None:
    result = call_as_an_agent(arguments)

    assert result.isError is True
    assert refusal in text_of(result)
    # The SDK reads the tool list (and so the tool version) to validate the
    # call; no load follows the refusal.
    assert [(r.method, r.url.path) for r in runner.requests] == [
        ("GET", "/tool-version")
    ]


def test_an_agent_load_with_a_target_reaches_the_runner_with_it(
    runner: FakeRunner,
) -> None:
    result = call_as_an_agent({"config": CONFIG, "target": "sdk"})

    assert result.isError is False
    assert [(r.method, r.url.path) for r in runner.requests] == [
        ("GET", "/tool-version"),
        ("POST", "/state-machine/load"),
    ]
    assert runner.loads == [{"config": CONFIG, "target": "sdk"}]
    assert json.loads(text_of(result)) == {
        "success": True,
        "data": LOADED,
        "error": None,
    }
