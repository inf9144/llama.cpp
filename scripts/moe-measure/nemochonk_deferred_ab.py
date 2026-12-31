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
import re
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
        native = case != "legacy"
        result["chat_template_kwargs"] = {"nemochonk_native_deferred_tools": native}
        if native:
            result["chat_template_kwargs"]["nemochonk_deferred_tools_placement"] = case.removeprefix("native-")

    return result


def assess(response):
    calls = [i for i in response.get("output", []) if i.get("type") in
             ("function_call", "custom_tool_call", "tool_search_call")]
    names = [f"{i['namespace']}.{i['name']}" if i.get("namespace") else i.get("name", i["type"]) for i in calls]

    def arguments(item):
        try:
            value = item.get("arguments", {})
            return json.loads(value) if isinstance(value, str) else value
        except ValueError:
            return {}

    def has_query(value):
        return isinstance(value, dict) and isinstance(value.get("query"), str) and bool(value["query"].strip())

    valid = False
    date_calls = 0
    unexpected = []
    for name, item in zip(names, calls):
        args = arguments(item)
        if name == "mcp__websearch.search" and has_query(args):
            valid = True
        elif name == "exec_command" and isinstance(args, dict) and re.match(r"^date(?:\s|$)", str(args.get("cmd", "")).strip()):
            # The fixture does not include today's date; asking the shell for it is reasonable.
            date_calls += 1
        else:
            unexpected.append(name)

    raw = []
    for item in response.get("output", []):
        if item.get("type") != "message":
            continue
        for part in item.get("content", []):
            if part.get("type") != "output_text":
                continue
            match = re.match(r"^\s*([A-Za-z0-9_.-]+)\[ARGS\]\s*", part.get("text", ""))
            if match:
                try:
                    value, _ = json.JSONDecoder().raw_decode(part["text"][match.end():])
                    raw.append({"name": match.group(1), "query_valid": has_query(value)})
                except ValueError:
                    raw.append({"name": match.group(1), "query_valid": False})

    intent = valid or any(item["name"] == "mcp__websearch.search" and item["query_valid"] for item in raw)
    return {"success": valid and not unexpected and not raw, "usable": valid, "intent": intent,
            "calls": names, "raw_calls": raw, "date_calls": date_calls, "unexpected_calls": unexpected,
            "usage": response.get("usage", {}), "wall_s": response["_wall_s"], "event": response.get("_event")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", default="llama-cpp")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--cases", nargs="+", choices=("static", "legacy", "native-after", "native-after-guided", "native-after-json", "native-after-json-full", "native-before-json", "native-after-json-inst", "native-after-json-settings-inst", "native-after-json-snapshot", "native-before", "native-inst"),
                        default=["native-after-json-snapshot"])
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
        cases = tuple(dict.fromkeys(args.cases))
        for trial in range(args.trials):
            for case in cases[trial % len(cases):] + cases[:trial % len(cases)]:
                seed = args.seed + trial
                label = f"{case}-{seed}"
                try:
                    result = assess(http.request(label, "/v1/responses", payload(case, seed, args), stream=True))
                except Exception as error:
                    result = {"success": False, "calls": [], "error": str(error)}
                report["cases"].append({"case": case, "seed": seed, **result})
                outcome = "PASS" if result["success"] else "PARTIAL" if result.get("usable") else "RAW" if result.get("intent") else "FAIL"
                say(f"{label}: {outcome} {result['calls']} raw={len(result.get('raw_calls', []))} {result.get('error', '')}")
    finally:
        for metric in ("success", "usable", "intent"):
            totals = collections.Counter(r["case"] for r in report["cases"] if r.get(metric))
            report["passed" if metric == "success" else metric] = {case: totals[case] for case in cases}
        write_json(folder / "report.json", report)
        archive = folder.with_name(f"{folder.name}-handoff.tar.gz")
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(folder, arcname=folder.name)
        say(f"Clean: {report['passed']}; usable: {report['usable']}; intent: {report['intent']}")
        say(f"Handoff: {archive}")


if __name__ == "__main__":
    main()
