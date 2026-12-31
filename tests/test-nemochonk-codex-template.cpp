#include "chat.h"
#include "server-chat.h"
#include "server-common.h"
#include "server-task.h"
#include "../src/llama-grammar.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

static void check(bool result, const char * message) {
    if (!result) {
        throw std::runtime_error(message);
    }
}

static std::string read_template(const char * name) {
    std::ifstream file(name);
    check(bool(file), "cannot open template");
    return std::string(std::istreambuf_iterator<char>(file), {});
}

static common_chat_session request(const server_chat_params & opt, const json & body) {
    auto chat = server_chat_convert_responses_to_chatcmpl(body);
    std::vector<raw_buffer> files;
    common_chat_session session;
    oaicompat_chat_params_parse(nullptr, chat, opt, files, session);
    return session;
}

static bool accepts(const std::string & grammar_str, const std::string & input) {
    auto * grammar = llama_grammar_init_impl(nullptr, grammar_str.c_str(), "root", false, nullptr, 0, nullptr, 0);
    if (!grammar) {
        return false;
    }
    bool ok = false;
    try {
        for (char c : input) {
            llama_grammar_accept_str(*grammar, std::string(1, c));
        }
        for (const auto & stack : llama_grammar_get_stacks(grammar)) {
            ok |= stack.empty();
        }
    } catch (const std::runtime_error &) {
        ok = false;
    }
    llama_grammar_free_impl(grammar);
    return ok;
}

int main() try {
    const auto src = read_template("models/templates/llama-cpp-nemochonk-based-codex.jinja");
    server_chat_params opt{};
    opt.use_jinja = true;
    opt.prefill_assistant = true;
    opt.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    opt.tmpls = common_chat_templates_ptr(common_chat_templates_init(nullptr, src, "<s>", "</s>"));
    const auto tool = json::parse(R"({"type":"function","name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}})");
    const auto patch = json::parse(R"({"type":"custom","name":"apply_patch","description":"Edit files"})");
    const auto search = json::parse(R"({"type":"tool_search","execution":"client","description":"Find a tool","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}})");
    auto body = json::parse(R"({"input":[{"role":"developer","content":"Stable developer instructions."},{"role":"user","content":"Inspect the project."}],"reasoning":{"effort":"medium"}})");
    body["tools"] = json::array({tool, patch, search});
    const auto first = request(opt, body).prompt().str();
    check(first.find("[SYSTEM_PROMPT]Stable developer instructions.[/SYSTEM_PROMPT]") != std::string::npos, "developer role");
    check(first.find("[AVAILABLE_TOOLS]") != std::string::npos, "static tools missing");
    check(first.find("\"pattern\"") == std::string::npos, "apply_patch regex leaked into model prompt");

    for (const auto & alias : {std::pair<const char *, const char *>{"none","low"}, {"off","low"}, {"minimal","low"},
                              {"low","low"}, {"medium","high"}, {"high","high"}, {"xhigh","max"}, {"max","max"}, {"ultra","max"}}) {
        auto effort_body = body;
        effort_body["reasoning"]["effort"] = alias.first;
        const auto prompt = request(opt, effort_body).prompt().str();
        auto start = prompt.find("[MODEL_SETTINGS]");
        auto end = prompt.find("[/MODEL_SETTINGS]");
        check(start != std::string::npos && end != std::string::npos, "model settings missing");
        start += std::string("[MODEL_SETTINGS]").size();
        check(json::parse(prompt.substr(start, end-start)).at("reasoning_effort") == alias.second, "incorrect reasoning alias");
    }
    auto invalid = body;
    invalid["reasoning"]["effort"] = "bogus";
    bool rejected = false;
    try { request(opt, invalid); } catch (const std::exception &) { rejected = true; }
    check(rejected, "unknown effort accepted");

    body["input"].push_back(json::parse(R"({"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"Read the source."}]})"));
    body["input"].push_back(json::parse(R"({"type":"function_call","call_id":"c1","name":"read_file","arguments":"{\"path\":\"a.cpp\"}"})"));
    body["input"].push_back(json::parse(R"({"type":"function_call_output","call_id":"c1","output":"source"} )"));
    body["input"].push_back(json::parse(R"({"role":"developer","content":"Later developer instruction."})"));
    body["input"].push_back(json::parse(R"({"role":"user","content":"Continue."})"));
    const auto normal = request(opt, body).prompt().str();
    check(normal.compare(0, first.size(), first) == 0, "historical prefix changed");
    check(normal.find("[THINK]Read the source.[/THINK]") != std::string::npos, "reasoning replay lost");
    check(normal.find("[TOOL_CALLS]read_file[ARGS]") != std::string::npos, "tool call replay");
    check(normal.find("[TOOL_RESULTS]source[/TOOL_RESULTS]") < normal.find("Later developer instruction."), "late developer order");

    auto compact = body;
    compact["input"].push_back(json{{"type","compaction_trigger"}});
    compact["tool_choice"] = "none";
    auto compact_session = request(opt, compact);
    check(compact_session.prompt().str().compare(0, normal.size(), normal) == 0, "compaction modified the normal prefix");
    check(compact_session.prompt().str().substr(normal.size()).find("[INST]You are performing a CONTEXT CHECKPOINT COMPACTION") == 0, "missing compaction tail");
    check(compact_session.grammar().empty(), "compaction must not enable a tool grammar");
    auto compact_auto = compact;
    compact_auto.erase("tool_choice");
    auto compact_auto_session = request(opt, compact_auto);
    check(compact_auto_session.prompt().str() == compact_session.prompt().str(), "compaction tool_choice mutated history");
    check(compact_auto_session.grammar().empty(), "auto compaction must not enable tool grammar");
    auto summary = compact_session.finish(common_chat_input("[THINK]internal[/THINK]Handoff."));
    check(summary.content == "Handoff." && summary.reasoning_content == "internal" && summary.tool_calls.empty(), "compaction parse");

    auto discovered = body;
    discovered["input"].push_back(json::parse(R"({"type":"tool_search_call","call_id":"search1","execution":"client","arguments":{"query":"calendar"}})"));
    discovered["input"].push_back(json::parse(R"({"type":"tool_search_output","call_id":"search1","execution":"client","tools":[{"type":"function","name":"calendar_event","description":"Create event","parameters":{"type":"object","properties":{"title":{"type":"string"}},"required":["title"]}}]})"));
    auto deferred = request(opt, discovered);
    const auto prompt = deferred.prompt().str();
    const auto end_tools = prompt.find("[/AVAILABLE_TOOLS]");
    check(end_tools != std::string::npos && prompt.substr(0,end_tools).find("calendar_event") == std::string::npos, "deferred tool leaked into static prefix");
    check(prompt.find("calendar_event", end_tools) != std::string::npos, "deferred schema absent from chronological output");
    check(deferred.grammar().find("calendar_event") != std::string::npos, "deferred tool unavailable in grammar");
    const std::string wire = R"([THINK]call[/THINK][TOOL_CALLS]calendar_event[ARGS]{"title":"Lunch"})";
    for (size_t i = 0; i < wire.size(); i += 3) {
        deferred.feed(common_chat_input(wire.substr(i, 3)));
    }
    const auto parsed = deferred.finish();
    check(parsed.tool_calls.size() == 1 && parsed.tool_calls[0].name == "calendar_event", "deferred streaming tool parse");
    check(json::parse(parsed.tool_calls[0].arguments).at("title") == "Lunch", "argument roundtrip");

    // Reproduce Codex's namespaced MCP tool_search_output, not just flat functions.
    auto mcp = body;
    mcp["input"].push_back(json::parse(R"({"type":"tool_search_call","call_id":"web1","execution":"client","arguments":{"query":"web search"}})"));
    mcp["input"].push_back(json::parse(R"({"type":"tool_search_output","call_id":"web1","execution":"client","tools":[{"type":"namespace","name":"mcp__websearch","tools":[{"type":"function","name":"search","description":"Search the web","defer_loading":true,"parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}]}]})"));
    const auto converted = server_chat_convert_responses_to_chatcmpl(mcp);
    const auto & blocks = converted.at("__llamacpp_responses_deferred_tool_blocks");
    check(blocks.at("web1").at(0).at("function").at("name") == "mcp__websearch.search", "namespace not flattened");
    auto mcp_session = request(opt, mcp);
    const auto mcp_prompt = mcp_session.prompt().str();
    check(mcp_prompt.compare(0, normal.size(), normal) == 0, "discovery invalidated the historical prefix");
    const auto mcp_block = mcp_prompt.find("[AVAILABLE_TOOLS]", normal.size());
    const auto mcp_block_end = mcp_prompt.find("[/AVAILABLE_TOOLS]", mcp_block);
    check(mcp_block != std::string::npos && mcp_block_end != std::string::npos, "missing native discovery block");
    check(mcp_prompt.substr(mcp_block, mcp_block_end - mcp_block).find("mcp__websearch.search") != std::string::npos,
          "namespaced tool absent from native discovery block");
    check(mcp_prompt.substr(0, mcp_block).find("mcp__websearch.search") == std::string::npos, "tool injected before discovery");
    const std::string result_end = "[/TOOL_RESULTS]";
    check(mcp_prompt.size() >= result_end.size() && mcp_prompt.compare(mcp_prompt.size() - result_end.size(), result_end.size(), result_end) == 0,
          "default native discovery must end in the normal tool-result delimiter");
    for (const auto & placement : {std::pair<const char *, const char *>{"after", "[/AVAILABLE_TOOLS]"}, {"after-guided", "[/AVAILABLE_TOOLS]"}, {"after-json", "[/AVAILABLE_TOOLS]"}, {"after-json-full", "[/AVAILABLE_TOOLS]"}, {"before-json", "[/TOOL_RESULTS]"}, {"after-json-inst", "[/INST]"}, {"after-json-settings-inst", "[/INST]"}, {"inst", "[/INST]"}}) {
        auto alternative = mcp;
        alternative["chat_template_kwargs"]["nemochonk_deferred_tools_placement"] = placement.first;
        const auto session = request(opt, alternative);
        const auto text = session.prompt().str();
        const std::string suffix = placement.second;
        check(text.compare(0, normal.size(), normal) == 0, "native discovery variant modified history");
        check(text.size() >= suffix.size() && text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0,
              "native discovery variant has wrong terminal delimiter");
        check(session.grammar() == mcp_session.grammar(), "native discovery variant changed grammar");
        if (std::string(placement.first) == "after-guided") {
            check(text.find("Every function call, including the first call") != std::string::npos, "missing explicit wire-format guidance");
        }
        const std::string mode = placement.first;
        if (mode == "after-json" || mode == "after-json-full" || mode == "before-json" || mode == "after-json-inst" || mode == "after-json-settings-inst") {
            const std::string result_begin = "[TOOL_RESULTS]";
            const auto begin = text.find(result_begin, normal.size());
            const auto end = text.find(result_end, begin);
            check(begin != std::string::npos && end != std::string::npos, "missing structured discovery result");
            const auto result = text.substr(begin + result_begin.size(), end - begin - result_begin.size());
            const auto parsed_result = json::parse(result);
            if (mode != "after-json-full") {
                check(parsed_result == json{{"tools", json::array({"mcp__websearch.search"})}}, "unexpected compact discovery JSON");
            } else {
                check(result == converted.at("messages").back().at("content").get<std::string>(),
                      "full result differs from existing Responses tool output");
            }
            const auto block = text.find("[AVAILABLE_TOOLS]", normal.size());
            const auto block_end = text.find("[/AVAILABLE_TOOLS]", block);
            const auto block_suffix = std::string("[/AVAILABLE_TOOLS]").size();
            check(block != std::string::npos && block_end != std::string::npos, "structured result missing native tools");
            check(text.substr(block, block_end + block_suffix - block) == mcp_prompt.substr(mcp_block, mcp_block_end + block_suffix - mcp_block),
                  "structured result changed native tool declaration");
            if (mode == "before-json") {
                check(block_end + block_suffix == begin, "before-json must declare tools immediately before the result");
            } else {
                check(end + result_end.size() == block, "after-json must declare tools immediately after the result");
            }
            if (mode == "after-json-inst" || mode == "after-json-settings-inst") {
                std::string expected_tail;
                if (mode == "after-json-settings-inst") {
                    const auto settings_begin = normal.find("[MODEL_SETTINGS]");
                    const auto settings_end = normal.find("[/MODEL_SETTINGS]", settings_begin);
                    check(settings_begin != std::string::npos && settings_end != std::string::npos, "missing initial model settings");
                    expected_tail = normal.substr(settings_begin, settings_end + std::string("[/MODEL_SETTINGS]").size() - settings_begin);
                }
                expected_tail += "[INST]Continue the original request using the newly available tools.[/INST]";
                check(text.substr(block_end + block_suffix) == expected_tail,
                      "invalid continuation instruction or model settings");
            }
        }
    }
    const std::string mcp_call = R"([TOOL_CALLS]mcp__websearch.search[ARGS]{"query":"test"})";
    check(accepts(mcp_session.grammar(), mcp_call), "lazy grammar rejects valid namespaced tool");
    check(!accepts(mcp_session.grammar(), R"([TOOL_CALLS]functions.mcp__websearch.search[ARGS]{"query":"test"})"),
          "lazy grammar accepts undeclared tool alias");
    const std::string mcp_wire = "[THINK]Search.[/THINK]" + mcp_call;
    for (size_t i = 0; i < mcp_wire.size(); i += 3) {
        mcp_session.feed(common_chat_input(mcp_wire.substr(i, 3)));
    }
    const auto mcp_parsed = mcp_session.finish();
    check(mcp_parsed.tool_calls.size() == 1, "namespaced MCP streaming tool parse");
    const auto mcp_item = server_task_build_response_function_call(mcp_parsed.tool_calls[0], "completed");
    check(mcp_item.at("namespace") == "mcp__websearch" && mcp_item.at("name") == "search", "Responses namespace roundtrip");
    check(json::parse(mcp_item.at("arguments").get<std::string>()).at("query") == "test", "MCP argument roundtrip");

    auto legacy_mcp = mcp;
    legacy_mcp["chat_template_kwargs"]["nemochonk_native_deferred_tools"] = false;
    const auto legacy_mcp_session = request(opt, legacy_mcp);
    check(legacy_mcp_session.prompt().str().find("[AVAILABLE_TOOLS]", normal.size()) == std::string::npos, "legacy A/B mode renders a native discovery block");
    check(legacy_mcp_session.grammar() == mcp_session.grammar(), "native discovery changed the allowed tool grammar");

    // A later search must not alter an earlier discovery or inject a future tool.
    auto second_mcp = mcp;
    second_mcp["input"].push_back(json::parse(R"({"type":"tool_search_call","call_id":"web2","execution":"client","arguments":{"query":"fetch"}})"));
    second_mcp["input"].push_back(json::parse(R"({"type":"tool_search_output","call_id":"web2","execution":"client","tools":[{"type":"namespace","name":"mcp__fetch","tools":[{"type":"function","name":"fetch","defer_loading":true,"parameters":{"type":"object","properties":{"url":{"type":"string"}},"required":["url"]}}]}]})"));
    const auto second_mcp_session = request(opt, second_mcp);
    const auto second_mcp_prompt = second_mcp_session.prompt().str();
    check(second_mcp_prompt.compare(0, mcp_prompt.size(), mcp_prompt) == 0, "second discovery invalidated prefix");
    check(second_mcp_prompt.find("mcp__fetch.fetch", mcp_prompt.size()) != std::string::npos, "second native discovery missing");
    check(accepts(second_mcp_session.grammar(), mcp_call), "earlier tool no longer callable");
    check(accepts(second_mcp_session.grammar(), R"([TOOL_CALLS]mcp__fetch.fetch[ARGS]{"url":"https://example.com"})"), "later tool not callable");

    auto compact_mcp = second_mcp;
    compact_mcp["input"].push_back(json{{"type", "compaction_trigger"}});
    compact_mcp["tool_choice"] = "none";
    const auto compact_mcp_session = request(opt, compact_mcp);
    check(compact_mcp_session.prompt().str().compare(0, second_mcp_prompt.size(), second_mcp_prompt) == 0,
          "compaction invalidated native discovery prefix");
    check(compact_mcp_session.grammar().empty(), "compaction enabled deferred tool grammar");

    // A snapshot is chronological, cumulative and deduplicated; only the declaration
    // grows compared with after-json-settings-inst. Never leak a future search.
    auto snapshot_mcp = mcp;
    snapshot_mcp["chat_template_kwargs"]["nemochonk_deferred_tools_placement"] = "after-json-snapshot";
    const auto snapshot_session = request(opt, snapshot_mcp);
    const auto snapshot_prompt = snapshot_session.prompt().str();
    check(snapshot_prompt.compare(0, normal.size(), normal) == 0, "snapshot invalidated initial prefix");
    check(snapshot_session.grammar() == mcp_session.grammar(), "snapshot changed tool grammar");
    auto read_tools = [](const std::string & text, size_t offset) {
        const std::string start = "[AVAILABLE_TOOLS]";
        const auto begin = text.find(start, offset);
        const auto end = text.find("[/AVAILABLE_TOOLS]", begin);
        check(begin != std::string::npos && end != std::string::npos, "snapshot declaration missing");
        return json::parse(text.substr(begin + start.size(), end - begin - start.size()));
    };
    auto expected_snapshot = read_tools(normal, 0);
    for (const auto & tool : read_tools(mcp_prompt, normal.size())) {
        expected_snapshot.push_back(tool);
    }
    check(read_tools(snapshot_prompt, normal.size()) == expected_snapshot, "snapshot missing initial or discovered tools");
    auto reference_mcp = mcp;
    reference_mcp["chat_template_kwargs"]["nemochonk_deferred_tools_placement"] = "after-json-settings-inst";
    const auto reference_prompt = request(opt, reference_mcp).prompt().str();
    const auto snapshot_block_begin = snapshot_prompt.find("[AVAILABLE_TOOLS]", normal.size());
    const auto reference_block_begin = reference_prompt.find("[AVAILABLE_TOOLS]", normal.size());
    const auto snapshot_block_end = snapshot_prompt.find("[/AVAILABLE_TOOLS]", snapshot_block_begin);
    const auto reference_block_end = reference_prompt.find("[/AVAILABLE_TOOLS]", reference_block_begin);
    check(snapshot_prompt.substr(0, snapshot_block_begin) == reference_prompt.substr(0, reference_block_begin) &&
          snapshot_prompt.substr(snapshot_block_end) == reference_prompt.substr(reference_block_end),
          "snapshot changed something other than the discovery declaration");

    auto snapshot_second = second_mcp;
    snapshot_second["chat_template_kwargs"]["nemochonk_deferred_tools_placement"] = "after-json-snapshot";
    const auto snapshot_second_session = request(opt, snapshot_second);
    const auto snapshot_second_prompt = snapshot_second_session.prompt().str();
    check(snapshot_second_prompt.compare(0, snapshot_prompt.size(), snapshot_prompt) == 0, "later discovery invalidated earlier snapshot");
    check(snapshot_second_session.grammar() == second_mcp_session.grammar(), "cumulative snapshot changed tool grammar");
    for (const auto & tool : read_tools(second_mcp_prompt, mcp_prompt.size())) {
        expected_snapshot.push_back(tool);
    }
    check(read_tools(snapshot_second_prompt, snapshot_prompt.size()) == expected_snapshot, "snapshot lost earlier tools");

    auto repeat_snapshot = snapshot_second;
    auto repeat_call = mcp["input"].at(mcp["input"].size() - 2);
    auto repeat_output = mcp["input"].back();
    repeat_call["call_id"] = "web3";
    repeat_output["call_id"] = "web3";
    repeat_snapshot["input"].push_back(repeat_call);
    repeat_snapshot["input"].push_back(repeat_output);
    const auto repeat_prompt = request(opt, repeat_snapshot).prompt().str();
    check(repeat_prompt.compare(0, snapshot_second_prompt.size(), snapshot_second_prompt) == 0, "repeat discovery changed earlier snapshot");
    check(read_tools(repeat_prompt, snapshot_second_prompt.size()) == expected_snapshot, "repeat discovery duplicated tools");
    auto compact_snapshot = repeat_snapshot;
    compact_snapshot["input"].push_back(json{{"type", "compaction_trigger"}});
    compact_snapshot["tool_choice"] = "none";
    const auto compact_snapshot_session = request(opt, compact_snapshot);
    check(compact_snapshot_session.prompt().str().compare(0, repeat_prompt.size(), repeat_prompt) == 0, "compaction changed cumulative snapshot");
    check(compact_snapshot_session.grammar().empty(), "compaction enabled snapshot grammar");

    auto patch_session = request(opt, body);
    const std::string patch_wire = R"([TOOL_CALLS]apply_patch[ARGS]{"input":"*** Begin Patch\n*** Add File: a.txt\n+hello\n*** End Patch"})";
    const auto patch_msg = patch_session.finish(common_chat_input(patch_wire));
    check(patch_msg.tool_calls.size() == 1 && patch_msg.tool_calls[0].name == "apply_patch", "custom patch parse");
    check(json::parse(patch_msg.tool_calls[0].arguments).at("input") == "*** Begin Patch\n*** Add File: a.txt\n+hello\n*** End Patch", "patch bytes corrupted");
    // Required tool parsing must implement the allow-list, not only tool choice mode.
    auto restricted = body;
    restricted["tool_choice"] = json::parse(R"({"type":"allowed_tools","mode":"required","tools":[{"type":"function","name":"read_file"}]})");
    const auto restricted_session = request(opt, restricted);
    check(restricted_session.grammar().find("apply_patch") == std::string::npos, "disallowed tool is in grammar");
    check(restricted_session.grammar().find("read_file") != std::string::npos, "allowed tool absent");
    auto patch_required = body;
    patch_required["tool_choice"] = "required";
    auto patch_grammar = request(opt, patch_required).grammar();
    check(accepts(patch_grammar, patch_wire), "valid patch rejected by grammar");
    check(!accepts(patch_grammar, R"([TOOL_CALLS]apply_patch[ARGS]{"input":"invalid"})"), "invalid patch accepted by grammar");

    // Ordinary NemoChonk template remains untouched and retains native effort behavior.
    server_chat_params stock{};
    stock.use_jinja = true;
    stock.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    stock.tmpls = common_chat_templates_ptr(common_chat_templates_init(nullptr, read_template("models/templates/mistralai-NemoChonk.jinja")));
    auto stock_body = body;
    stock_body["reasoning"]["effort"] = "high";
    check(request(stock, stock_body).prompt().str().find("CONTEXT CHECKPOINT") == std::string::npos, "stock prompt altered");
    std::cout << "NemoChonk Codex regression tests passed\n";
    return 0;
} catch (const std::exception & e) {
    std::cerr << "NemoChonk Codex regression: " << e.what() << '\n';
    return 1;
}
