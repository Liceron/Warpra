"""Generate Python-LangGraph checkpoint fixtures for the warpra msgpack reader tests.

Usage (in a throwaway venv, NOT in the repo):
    python -m venv venv
    venv/bin/pip install langgraph langgraph-checkpoint-sqlite
    venv/bin/python gen_fixtures.py python_checkpoints.json

Output JSON:
  generator: package versions
  catalog:   [{name, type, hex}]  -- JsonPlusSerializer().dumps_typed(value) for assorted values
  sqlite:    {scenario: {thread_id, checkpoints: [row], writes: [row]}}  -- raw rows of the
             SqliteSaver tables (blobs hex encoded, metadata utf-8 text)
"""
import dataclasses
import datetime as dt
import decimal
import enum
import ipaddress
import json
import operator
import pathlib
import re
import sqlite3
import sys
import tempfile
import uuid
import zoneinfo
from collections import deque, namedtuple
from importlib import metadata
from typing import Annotated, Any

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Interrupt, Send, interrupt
from pydantic import BaseModel
from typing_extensions import TypedDict

SERDE = JsonPlusSerializer()
OUT = sys.argv[1] if len(sys.argv) > 1 else "python_checkpoints.json"


@dataclasses.dataclass
class Point:
    x: int
    y: int
    label: str = "p"


class Color(enum.Enum):
    RED = "red"
    BLUE = "blue"


class Profile(BaseModel):
    name: str
    age: int
    tags: list[str] = []


Pair = namedtuple("Pair", ["left", "right"])


def catalog():
    fixed_dt = dt.datetime(2024, 5, 4, 6, 32, 42, 235444, tzinfo=dt.timezone.utc)
    values = {
        "none": None,
        "bytes": b"\x00\x01raw",
        "bytearray": bytearray(b"ba"),
        "int": 42,
        "negative_int": -7,
        "big_uint": 2**63 + 5,
        "float": 1.5,
        "str": "héllo",
        "list_tuple": [1, (2, 3), "x"],
        "dict_nested": {"a": {"b": [1, 2, {"c": None}]}, "t": True},
        "dict_int_keys": {1: "one", 2: "two"},
        "nested_bytes": {"blob": b"\xff\xfe"},
        "human": HumanMessage(content="hi there", id="h1"),
        "system": SystemMessage(content="be nice", id="s1"),
        "ai_tool_calls": AIMessage(
            content="",
            id="a1",
            tool_calls=[{"name": "search", "args": {"q": "rust"}, "id": "call_1", "type": "tool_call"}],
        ),
        "ai_block_content": AIMessage(
            content=[{"type": "text", "text": "part one "}, {"type": "text", "text": "part two"}],
            id="a2",
        ),
        "tool": ToolMessage(content="42", tool_call_id="call_1", name="search", id="t1"),
        "tool_error": ToolMessage(content="boom", tool_call_id="call_2", status="error", id="t2"),
        "remove": RemoveMessage(id="h1"),
        "send": Send("worker", {"item": 1}),
        "interrupt": Interrupt(value={"question": "ok?"}, id="abc123"),
        "dataclass": Point(1, 2),
        "pydantic": Profile(name="ada", age=36, tags=["x"]),
        "namedtuple": Pair(1, "r"),
        "uuid": uuid.UUID("12345678-1234-5678-1234-567812345678"),
        "datetime_utc": fixed_dt,
        "datetime_naive": dt.datetime(2024, 1, 2, 3, 4, 5),
        "date": dt.date(2024, 2, 29),
        "time": dt.time(12, 30, 15, 500),
        "timedelta": dt.timedelta(days=1, seconds=2, microseconds=3),
        "timezone": dt.timezone(dt.timedelta(hours=5, minutes=30)),
        "zoneinfo": zoneinfo.ZoneInfo("UTC"),
        "set": {1},
        "frozenset": frozenset({"a"}),
        "deque": deque([1, 2, 3]),
        "decimal": decimal.Decimal("3.14"),
        "enum": Color.BLUE,
        "path": pathlib.Path("/tmp/x"),
        "regex": re.compile("a+b", re.I),
        "ipv4": ipaddress.IPv4Address("10.0.0.1"),
        "ipv6_network": ipaddress.IPv6Network("fe80::/64"),
        "exception": ValueError("nope"),
    }
    out = []
    for name, v in values.items():
        t, b = SERDE.dumps_typed(v)
        out.append({"name": name, "type": t, "hex": b.hex()})
    # JSON-tagged legacy blob (pre-msgpack checkpoints): an lc:2 HumanMessage constructor.
    legacy = {
        "lc": 2,
        "type": "constructor",
        "id": ["langchain", "schema", "messages", "HumanMessage"],
        "kwargs": {"content": "legacy", "type": "human", "id": "L1"},
    }
    out.append({"name": "json_lc_human", "type": "json", "hex": json.dumps(legacy).encode().hex()})
    out.append({"name": "json_plain", "type": "json", "hex": json.dumps({"a": [1, 2]}).encode().hex()})
    out.append({"name": "empty", "type": "empty", "hex": ""})
    return out


class ChatState(TypedDict):
    messages: Annotated[list, add_messages]
    count: int


def chat_graph(saver):
    def agent(state):
        return {
            "messages": [
                AIMessage(
                    content="calling tool",
                    id="ai-1",
                    tool_calls=[{"name": "search", "args": {"q": "rust"}, "id": "call_1", "type": "tool_call"}],
                )
            ],
            "count": 1,
        }

    def human(state):
        ans = interrupt({"question": "approve?"})
        return {"messages": [HumanMessage(content=f"answer:{ans}", id="h-2")], "count": 2}

    g = StateGraph(ChatState)
    g.add_node("agent", agent)
    g.add_node("human", human)
    g.add_edge(START, "agent")
    g.add_edge("agent", "human")
    g.add_edge("human", END)
    return g.compile(checkpointer=saver)


class FanState(TypedDict):
    items: list[str]
    results: Annotated[list, operator.add]


def fan_graph(saver):
    def plan(state):
        return {}

    def route(state):
        return [Send("work", {"item": i}) for i in state["items"]]

    def work(state):
        return {"results": [state["item"].upper()]}

    g = StateGraph(FanState)
    g.add_node("plan", plan)
    g.add_node("work", work)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", route, ["work"])
    g.add_edge("work", END)
    return g.compile(checkpointer=saver, interrupt_before=["work"])


class CustomState(TypedDict):
    point: Any
    profile: Any
    when: Any
    ident: Any
    tags: Any
    amount: Any
    color: Any
    raw: Any
    pair: Any
    keyed: Any


def custom_graph(saver):
    def make(state):
        return {
            "point": Point(3, 4),
            "profile": Profile(name="grace", age=85, tags=["navy"]),
            "when": dt.datetime(2024, 5, 4, 6, 32, 42, tzinfo=dt.timezone.utc),
            "ident": uuid.UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"),
            "tags": {"only"},
            "amount": decimal.Decimal("9.99"),
            "color": Color.RED,
            "raw": b"\x01\x02",
            "pair": Pair(1, 2),
            "keyed": {1: "a"},
        }

    g = StateGraph(CustomState)
    g.add_node("make", make)
    g.add_edge(START, "make")
    g.add_edge("make", END)
    return g.compile(checkpointer=saver)


def dump_rows(path, thread_id):
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    cps = []
    for r in con.execute("select * from checkpoints where thread_id=? order by checkpoint_id", (thread_id,)):
        cps.append(
            {
                "thread_id": r["thread_id"],
                "checkpoint_ns": r["checkpoint_ns"],
                "checkpoint_id": r["checkpoint_id"],
                "parent_checkpoint_id": r["parent_checkpoint_id"],
                "type": r["type"],
                "checkpoint_hex": bytes(r["checkpoint"]).hex(),
                "metadata": bytes(r["metadata"]).decode("utf-8"),
            }
        )
    ws = []
    for r in con.execute(
        "select * from writes where thread_id=? order by checkpoint_id, task_id, idx", (thread_id,)
    ):
        ws.append(
            {
                "thread_id": r["thread_id"],
                "checkpoint_ns": r["checkpoint_ns"],
                "checkpoint_id": r["checkpoint_id"],
                "task_id": r["task_id"],
                "task_path": r["task_path"],
                "idx": r["idx"],
                "channel": r["channel"],
                "type": r["type"],
                "value_hex": bytes(r["value"]).hex(),
            }
        )
    con.close()
    return {"thread_id": thread_id, "checkpoints": cps, "writes": ws}


def main():
    scenarios = {}
    with tempfile.TemporaryDirectory() as d:
        path = f"{d}/py.db"
        with SqliteSaver.from_conn_string(path) as saver:
            chat_graph(saver).invoke(
                {"messages": [HumanMessage(content="hi", id="h-1")], "count": 0},
                {"configurable": {"thread_id": "chat"}},
            )
            fan_graph(saver).invoke({"items": ["a", "b"], "results": []}, {"configurable": {"thread_id": "fan"}})
            custom_graph(saver).invoke({}, {"configurable": {"thread_id": "custom"}})
        for tid in ("chat", "fan", "custom"):
            scenarios[tid] = dump_rows(path, tid)

    pkgs = ("langgraph", "langgraph-checkpoint", "langgraph-checkpoint-sqlite", "langchain-core", "ormsgpack", "pydantic")
    doc = {
        "generator": {"python": sys.version.split()[0], **{p: metadata.version(p) for p in pkgs}},
        "catalog": catalog(),
        "sqlite": scenarios,
    }
    with open(OUT, "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
