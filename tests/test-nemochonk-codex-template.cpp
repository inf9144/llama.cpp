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
    const std::string result_begin = "[TOOL_RESULTS]";
    const std::string result_end = "[/TOOL_RESULTS]";
    const std::string tools_begin = "[AVAILABLE_TOOLS]";
    const std::string tools_end = "[/AVAILABLE_TOOLS]";
    const auto settings_begin = normal.find("[MODEL_SETTINGS]");
    const auto settings_end = normal.find("[/MODEL_SETTINGS]", settings_begin);
    check(settings_begin != std::string::npos && settings_end != std::string::npos, "missing initial model settings");
    const auto settings = normal.substr(settings_begin, settings_end + std::string("[/MODEL_SETTINGS]").size() - settings_begin);
    auto read_tools = [&](const std::string & text, size_t offset) {
        const auto begin = text.find(tools_begin, offset);
        const auto end = text.find(tools_end, begin);
        check(begin != std::string::npos && end != std::string::npos, "native tool catalog missing");
        return json::parse(text.substr(begin + tools_begin.size(), end - begin - tools_begin.size()));
    };
    auto native_decl = [](const json & tool) {
        const auto & fn = tool.at("function");
        return json{{"type", "function"}, {"function", {
            {"name", fn.at("name")},
            {"description", fn.contains("description") ? fn.at("description") : json("")},
            {"parameters", fn.contains("parameters") ? fn.at("parameters") : json::object()},
        }}};
    };
    auto check_discovery = [&](const std::string & text, size_t offset, const json & names, const json & catalog) {
        const auto begin = text.find(result_begin, offset);
        const auto end = text.find(result_end, begin);
        check(begin != std::string::npos && end != std::string::npos, "structured discovery result missing");
        check(json::parse(text.substr(begin + result_begin.size(), end - begin - result_begin.size())) == json{{"tools", names}},
              "discovery JSON must contain only the returned tool names");
        const auto block = text.find(tools_begin, offset);
        const auto block_end = text.find(tools_end, block);
        check(block != std::string::npos && block_end != std::string::npos, "cumulative tool catalog missing");
        check(end + result_end.size() == block, "declare the native tool catalog immediately after the result");
        check(read_tools(text, offset) == catalog, "catalog missing tools, duplicated tools or incorrect schema");
        check(text.substr(block_end + tools_end.size()) == settings, "repeat native settings without an artificial INST block");
    };
    auto expected_catalog = read_tools(normal, 0);
    for (const auto & tool : blocks.at("web1")) {
        expected_catalog.push_back(native_decl(tool));
    }
    check_discovery(mcp_prompt, normal.size(), json::array({"mcp__websearch.search"}), expected_catalog);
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

    // Keep every previously declared tool, never reveal future tools, and deduplicate
    // repeated discoveries without changing the historical prefix.
    const auto second_converted = server_chat_convert_responses_to_chatcmpl(second_mcp);
    for (const auto & tool : second_converted.at("__llamacpp_responses_deferred_tool_blocks").at("web2")) {
        expected_catalog.push_back(native_decl(tool));
    }
    check_discovery(second_mcp_prompt, mcp_prompt.size(), json::array({"mcp__fetch.fetch"}), expected_catalog);
    auto repeat_snapshot = second_mcp;
    auto repeat_call = mcp["input"].at(mcp["input"].size() - 2);
    auto repeat_output = mcp["input"].back();
    repeat_call["call_id"] = "web3";
    repeat_output["call_id"] = "web3";
    repeat_snapshot["input"].push_back(repeat_call);
    repeat_snapshot["input"].push_back(repeat_output);
    const auto repeat_session = request(opt, repeat_snapshot);
    const auto repeat_prompt = repeat_session.prompt().str();
    check(repeat_prompt.compare(0, second_mcp_prompt.size(), second_mcp_prompt) == 0, "repeat discovery changed earlier snapshot");
    check_discovery(repeat_prompt, second_mcp_prompt.size(), json::array({"mcp__websearch.search"}), expected_catalog);
    check(repeat_session.grammar() == second_mcp_session.grammar(), "repeat discovery changed allowed grammar");
    auto compact_snapshot = repeat_snapshot;
    compact_snapshot["input"].push_back(json{{"type", "compaction_trigger"}});
    compact_snapshot["tool_choice"] = "none";
    const auto compact_snapshot_session = request(opt, compact_snapshot);
    check(compact_snapshot_session.prompt().str().compare(0, repeat_prompt.size(), repeat_prompt) == 0, "compaction changed cumulative snapshot");
    check(compact_snapshot_session.grammar().empty(), "compaction enabled snapshot grammar");

    // Goal continuation is a Codex user-role control message, not the user's objective.
    // Qualify its references before discovery and never change that prefix later.
    auto goal_body = body;
    const std::string goal_context = "<codex_internal_context source=\"goal\">\n"
        "Retrieve with get_goal. Call update_goal with status \"complete\". Use goals.get_goal or create_goal.\n"
        "Do not modify other.get_goal, get_goal_suffix or update_goal.json.\n</codex_internal_context>";
    const std::string expected_goal_context = "<codex_internal_context source=\"goal\">\n"
        "Retrieve with goals.get_goal. Call goals.update_goal with status \"complete\". Use goals.get_goal or goals.create_goal.\n"
        "Do not modify other.get_goal, get_goal_suffix or update_goal.json.\n</codex_internal_context>";
    const std::string objective = "<codex_internal_context source=\"goal_objective\">Implement update_goal.</codex_internal_context>";
    goal_body["input"].push_back(json{{"role", "user"}, {"content", goal_context}});
    goal_body["input"].push_back(json{{"role", "user"}, {"content", objective}});
    const auto goal_initial = request(opt, goal_body).prompt().str();
    check(goal_initial.find(expected_goal_context) != std::string::npos, "goal instructions use names inconsistent with model catalog");
    check(goal_initial.find(objective) != std::string::npos, "goal objective was changed");
    check(goal_initial.find("goals.goals.") == std::string::npos, "goal names qualified twice");

    const auto empty_call = json::parse(R"({"type":"tool_search_call","call_id":"empty","execution":"client","arguments":{"query":"unknown"}})");
    const auto empty_result = json::parse(R"({"type":"tool_search_output","call_id":"empty","execution":"client","tools":[]})");
    auto empty_first = goal_body;
    empty_first["input"].push_back(empty_call);
    empty_first["input"].push_back(empty_result);
    const auto empty_first_prompt = request(opt, empty_first).prompt().str();
    check(empty_first_prompt.compare(0, goal_initial.size(), goal_initial) == 0, "first empty discovery changed prefix");
    check_discovery(empty_first_prompt, goal_initial.size(), json::array(), read_tools(goal_initial, 0));

    goal_body["input"].push_back(json::parse(R"({"type":"tool_search_call","call_id":"goals1","execution":"client","arguments":{"query":"goals get_goal update_goal"}})"));
    goal_body["input"].push_back(json::parse(R"({"type":"tool_search_output","call_id":"goals1","execution":"client","tools":[{"type":"namespace","name":"goals","tools":[{"type":"function","name":"create_goal","description":"Create a goal.","defer_loading":true,"strict":false,"parameters":{"type":"object","properties":{"objective":{"type":"string"},"token_budget":{"type":"integer"}},"required":["objective"],"additionalProperties":false}},{"type":"function","name":"get_goal","description":"Get the current goal.","defer_loading":true,"strict":false,"parameters":{"type":"object","properties":{},"required":[],"additionalProperties":false}},{"type":"function","name":"update_goal","description":"Update the goal. Call get_goal first if needed.","defer_loading":true,"strict":false,"parameters":{"type":"object","properties":{"status":{"type":"string","enum":["complete","blocked","paused"],"description":"Use get_goal to check the goal."}},"required":["status"],"additionalProperties":false}}]}]})"));
    const auto goal_converted = server_chat_convert_responses_to_chatcmpl(goal_body);
    const auto goal_tools = goal_converted.at("__llamacpp_responses_deferred_tool_blocks").at("goals1");
    auto goal_catalog = read_tools(goal_initial, 0);
    for (const auto & goal_tool : goal_tools) {
        goal_catalog.push_back(native_decl(goal_tool));
    }
    check(goal_tools.at(2).at("function").at("description") == "Update the goal. Call goals.get_goal first if needed.", "goal description was not qualified");
    check(goal_tools.at(2).at("function").at("parameters").at("properties").at("status").at("description") == "Use goals.get_goal to check the goal.", "goal argument description was not qualified");
    auto goal_session = request(opt, goal_body);
    const auto goal_prompt = goal_session.prompt().str();
    check(goal_prompt.compare(0, goal_initial.size(), goal_initial) == 0, "goal discovery altered the historical prefix");
    check_discovery(goal_prompt, goal_initial.size(), json::array({"goals.create_goal", "goals.get_goal", "goals.update_goal"}), goal_catalog);

    auto goal_empty = goal_body;
    goal_empty["input"].push_back(empty_call);
    goal_empty["input"].push_back(empty_result);
    auto goal_empty_session = request(opt, goal_empty);
    const auto goal_empty_prompt = goal_empty_session.prompt().str();
    check(goal_empty_prompt.compare(0, goal_prompt.size(), goal_prompt) == 0, "empty discovery changed previous goal snapshot");
    check_discovery(goal_empty_prompt, goal_prompt.size(), json::array(), goal_catalog);
    check(goal_empty_prompt.find("deferred_tools_now_callable") == std::string::npos, "misleading availability flag reached model");
    check(goal_empty_session.grammar() == goal_session.grammar(), "empty discovery changed goal grammar");
    const std::string goal_get = R"([TOOL_CALLS]goals.get_goal[ARGS]{})";
    const std::string goal_update = R"([TOOL_CALLS]goals.update_goal[ARGS]{"status":"complete"})";
    check(accepts(goal_empty_session.grammar(), R"([TOOL_CALLS]goals.create_goal[ARGS]{"objective":"Test"})"), "create_goal unavailable after empty discovery");
    check(accepts(goal_empty_session.grammar(), goal_get), "get_goal unavailable after empty discovery");
    check(accepts(goal_empty_session.grammar(), goal_update), "update_goal unavailable after empty discovery");
    const auto goal_msg = goal_empty_session.finish(common_chat_input(goal_update));
    check(goal_msg.tool_calls.size() == 1, "goal call not parsed");
    const auto goal_item = server_task_build_response_function_call(goal_msg.tool_calls[0], "completed");
    check(goal_item.at("namespace") == "goals" && goal_item.at("name") == "update_goal", "goal namespace roundtrip");
    check(json::parse(goal_item.at("arguments").get<std::string>()).at("status") == "complete", "goal status roundtrip");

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
