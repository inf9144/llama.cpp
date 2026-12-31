#!/usr/bin/env python3
"""Compare deferred MCP tool selection using a running NemoChonk server.

No returned tool is executed; the synthetic discovery schemas are the same in
all cases. Only the format used to present them to the model changes.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import tarfile

from nemochonk_ab import HTTP, ROOT, git, say, write_json


def function(name, description, properties, required, deferred=False):
    return {"type": "function", "name": name, "description": description,
            "strict": False, "defer_loading": deferred,
            "parameters": {"type": "object", "properties": properties, "required": required}}


STATIC = [
    function("exec_command", "Runs a shell command, returning output or a session ID.",
             {"cmd": {"type": "string"}, "max_output_tokens": {"type": "integer"}}, ["cmd"]),
    {"type": "tool_search", "execution": "client", "description": "Find a deferred tool by capability.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                    "required": ["query"]}},
]
DISCOVERED = [
    {"type": "namespace", "name": "mcp__websearch", "tools": [
        function("search", "Search the web using DuckDuckGo. Returns results with titles, URLs and snippets.",
                 {"query": {"type": "string"}, "max_results": {"type": "integer"}, "region": {"type": "string"}},
                 ["query"], True)]},
    {"type": "namespace", "name": "mcp__fetch", "tools": [
        function("fetch", "Fetch a URL from the internet.",
                 {"url": {"type": "string"}, "max_length": {"type": "integer"}},
                 ["url"], True)]},
]
USER = {"role": "user", "content": "Kannst du mir das Wirkspektrum von Retatrutid beschreiben und online schauen, "
                                  "welchen aktuellen Stand die klinischen Studien haben?"}
DEVELOPER = {"role": "developer", "content": "Use websearch and fetch MCP tools for online research. "
                                             "Discover deferred tools through tool_search if necessary. "
                                             "Use the exact returned tool names and argument schemas."}
HISTORY = [
    {"role": "user", "content": "What is the current working directory?"},
    {"type": "function_call", "name": "exec_command", "call_id": "call_fixture_shell", "arguments": '{"cmd":"pwd"}'},
    {"type": "function_call_output", "call_id": "call_fixture_shell", "output": "/home/test/project"},
    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "The working directory is /home/test/project."}]},
]


def payload(case, seed, args):
    history = [DEVELOPER, *HISTORY, USER]
    tools = STATIC
    if case == "static":
        # Control: known tools included in the original AVAILABLE_TOOLS block.
        tools = STATIC + DISCOVERED
    else:
        history += [
            {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text",
                "text": "I need current clinical research. Find the web search and fetch tools."}]},
            {"type": "tool_search_call", "call_id": "call_fixture_search", "execution": "client",
             "arguments": {"query": "web search fetch clinical trial research"}},
            {"type": "tool_search_output", "call_id": "call_fixture_search", "execution": "client",
             "tools": DISCOVERED},
        ]
    result = {
        "model": args.model, "input": history, "tools": tools, "tool_choice": "auto",
        "reasoning": {"effort": "high"}, "stream": True, "max_output_tokens": args.max_tokens,
        "extra_params": {"temperature": args.temperature, "seed": seed, "cache_prompt": True,
                         "reasoning_budget_tokens": args.reasoning_tokens},
    }
    if case != "static":
        result["chat_template_kwargs"] = {"nemochonk_native_deferred_tools": case == "native"}
    return result


def assess(response):
    calls = [i for i in response.get("output", []) if i.get("type") in
             ("function_call", "custom_tool_call", "tool_search_call")]
    names = [f"{i['namespace']}.{i['name']}" if i.get("namespace") else i.get("name", i["type"]) for i in calls]
    valid = False
    if names and names[0] == "mcp__websearch.search":
        try:
            valid = bool(json.loads(calls[0]["arguments"]).get("query", "").strip())
        except (ValueError, TypeError, AttributeError, KeyError):
            pass
    return {"success": valid and all(name == "mcp__websearch.search" for name in names),
            "calls": names, "usage": response.get("usage", {}), "wall_s": response["_wall_s"],
            "event": response.get("_event")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", default="llama-cpp")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--reasoning-tokens", type=int, default=384)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    folder = ROOT / "bench-results" / f"nemochonk-deferred-{dt.datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}"
    folder.mkdir(parents=True)
    http = HTTP(args.port, args.timeout, folder)
    report = {"revision": git("rev-parse", "HEAD"), "args": vars(args), "cases": []}
    try:
        # Alternate case order between seeds, reducing warm-cache/order bias.
        cases = ("static", "legacy", "native")
        for trial in range(args.trials):
            for case in cases[trial % len(cases):] + cases[:trial % len(cases)]:
                seed = args.seed + trial
                label = f"{case}-{seed}"
                try:
                    result = assess(http.request(label, "/v1/responses", payload(case, seed, args), stream=True))
                except Exception as error:
                    result = {"success": False, "calls": [], "error": str(error)}
                report["cases"].append({"case": case, "seed": seed, **result})
                say(f"{label}: {'PASS' if result['success'] else 'FAIL'} {result['calls']} {result.get('error', '')}")
    finally:
        totals = collections.Counter()
        for result in report["cases"]:
            if result["success"]:
                totals[result["case"]] += 1
        report["passed"] = {case: totals[case] for case in ("static", "legacy", "native")}
        write_json(folder / "report.json", report)
        archive = folder.with_name(f"{folder.name}-handoff.tar.gz")
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(folder, arcname=folder.name)
        say(f"Passed: {report['passed']}")
        say(f"Handoff: {archive}")


if __name__ == "__main__":
    main()
