#include "server-chat.h"
#include "server-common.h"

#include <set>
#include <sstream>

static std::string escape_namespace_tool_segment(const std::string & value) {
    std::string escaped;
    escaped.reserve(value.size());
    for (char c : value) {
        escaped += c;
        if (c == '.') {
            escaped += '.';
        }
    }
    return escaped;
}

std::string server_chat_encode_namespace_tool_name(const std::string & tool_namespace, const std::string & tool_name) {
    if (tool_namespace.empty()) {
        return tool_name;
    }
    return escape_namespace_tool_segment(tool_namespace) + "." + escape_namespace_tool_segment(tool_name);
}

bool server_chat_decode_namespace_tool_name(const std::string & flat_name, std::string & tool_namespace, std::string & tool_name) {
    std::string current;
    bool seen_separator = false;

    auto flush = [&](std::string & out) {
        out = current;
        current.clear();
    };

    for (size_t i = 0; i < flat_name.size(); ++i) {
        const char c = flat_name[i];
        if (c != '.') {
            current += c;
            continue;
        }

        if (i + 1 < flat_name.size() && flat_name[i + 1] == '.') {
            current += '.';
            ++i;
            continue;
        }

        if (seen_separator) {
            return false;
        }

        flush(tool_namespace);
        seen_separator = true;
    }

    if (!seen_separator) {
        return false;
    }

    flush(tool_name);
    return !tool_namespace.empty() && !tool_name.empty();
}

static bool codex_goal_name_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
}

static std::string qualify_codex_goal_tool_names(std::string text) {
    for (const std::string name : {"create_goal", "get_goal", "update_goal"}) {
        size_t pos = 0;
        while ((pos = text.find(name, pos)) != std::string::npos) {
            const size_t end = pos + name.size();
            const bool bare_start = pos == 0 || (!codex_goal_name_char(text[pos - 1]) && text[pos - 1] != '.');
            const bool bare_end = end == text.size() || (!codex_goal_name_char(text[end]) &&
                !(text[end] == '.' && end + 1 < text.size() && codex_goal_name_char(text[end + 1])));
            if (bare_start && bare_end) {
                text.insert(pos, "goals.");
                pos += 6;
            }
            pos += name.size();
        }
    }
    return text;
}

static std::string normalize_codex_goal_context(const std::string & text) {
    const std::string open = "<codex_internal_context source=\"goal\">";
    const std::string close = "</codex_internal_context>";
    const size_t start = text.find_first_not_of(" \t\r\n");
    if (start == std::string::npos || text.compare(start, open.size(), open) != 0) {
        return text;
    }
    const size_t begin = start + open.size();
    const size_t end = text.find(close, begin);
    if (end == std::string::npos) {
        return text;
    }
    // Rewrite only Codex's continuation instructions, not the user's goal objective.
    return text.substr(0, begin) + qualify_codex_goal_tool_names(text.substr(begin, end - begin)) + text.substr(end);
}

json server_chat_convert_responses_tools(const json & tools) {
    if (!tools.is_array()) {
        throw std::invalid_argument("'tools' must be an array of objects");
    }
    json chatcmpl_tools = json::array();
    for (json resp_tool : tools) {
        json chatcmpl_tool;

        const std::string type = json_value(resp_tool, "type", std::string());
        if (type != "function") {
            // Non-function Responses tools have no Chat Completions equivalent.
            SRV_WRN("unsupported Responses tool type '%s' skipped\n", type.c_str());
            continue;
        }
        resp_tool.erase("type");
        chatcmpl_tool["type"] = "function";

        if (!resp_tool.contains("strict")) {
            resp_tool["strict"] = true;
        }
        chatcmpl_tool["function"] = resp_tool;
        chatcmpl_tools.push_back(chatcmpl_tool);
    }
    return chatcmpl_tools;
}

json server_chat_convert_responses_to_chatcmpl(const json & response_body) {
    if (!response_body.contains("input")) {
        throw std::invalid_argument("'input' is required");
    }
    if (!json_value(response_body, "previous_response_id", std::string{}).empty()) {
        throw std::invalid_argument("llama.cpp does not support 'previous_response_id'.");
    }

    const json input_value = response_body.at("input");
    json chatcmpl_body = response_body;
    chatcmpl_body.erase("input");
    chatcmpl_body.erase("access_programs");

    std::vector<json> chatcmpl_messages;
    bool is_compaction_request = false;
    bool responses_tool_search = false;
    std::vector<json> responses_deferred_tools;
    json responses_deferred_tool_blocks = json::object();
    std::set<std::string> responses_deferred_tool_names;
    std::set<std::string> responses_custom_tools;
    std::set<std::string> responses_function_tools;

    auto register_tool_kind = [&](const std::string & name, bool is_custom) {
        auto & same = is_custom ? responses_custom_tools : responses_function_tools;
        auto & other = is_custom ? responses_function_tools : responses_custom_tools;
        if (other.count(name)) {
            throw std::invalid_argument(
                "Responses custom and function tools cannot share the same internal name: " + name);
        }
        same.insert(name);
    };

    auto add_function_tool = [&](json function_tool, const std::string & tool_namespace, std::vector<json> & out) {
        if (!function_tool.contains("name") || !function_tool.at("name").is_string()) {
            throw std::invalid_argument("Responses function tool requires string 'name'");
        }

        auto append_property_description = [&](const std::string & property_name, const std::string & extra) {
            if (!function_tool.contains("parameters") ||
                !function_tool.at("parameters").is_object() ||
                !function_tool.at("parameters").contains("properties") ||
                !function_tool.at("parameters").at("properties").is_object() ||
                !function_tool.at("parameters").at("properties").contains(property_name) ||
                !function_tool.at("parameters").at("properties").at(property_name).is_object()) {
                return;
            }

            json & property_schema = function_tool["parameters"]["properties"][property_name];
            std::string property_description = json_value(property_schema, "description", std::string());
            if (!property_description.empty()) {
                property_description += " ";
            }
            property_description += extra;
            property_schema["description"] = property_description;
        };

        const std::string function_name = function_tool.at("name").get<std::string>();

        if (function_name == "exec_command") {
            std::string description = json_value(function_tool, "description", std::string());

            if (description == "Runs a command in a PTY, returning output or a session ID for ongoing interaction.") {
                function_tool["description"] = "Runs a command, returning output or a session ID for ongoing interaction.";
            }

            append_property_description(
                "justification",
                "Set 'justification' only when 'sandbox_permissions' is set to 'require_escalated', and under no other circumstances!");

            append_property_description(
                "cmd",
                "Complete shell command including arguments as one json string.");

        } else if (function_name == "write_stdin") {
            append_property_description(
                "session_id",
                "Session ID returned by exec_command to interact with.");
        }

        if (tool_namespace == "goals" && (function_name == "create_goal" || function_name == "get_goal" || function_name == "update_goal")) {
            if (function_tool.contains("description") && function_tool.at("description").is_string()) {
                function_tool["description"] = qualify_codex_goal_tool_names(function_tool.at("description").get<std::string>());
            }
            if (function_tool.contains("parameters") && function_tool.at("parameters").is_object()) {
                auto & parameters = function_tool["parameters"];
                if (parameters.contains("properties") && parameters.at("properties").is_object()) {
                    for (auto & property : parameters["properties"]) {
                        if (property.is_object() && property.contains("description") && property.at("description").is_string()) {
                            property["description"] = qualify_codex_goal_tool_names(property.at("description").get<std::string>());
                        }
                    }
                }
            }
        }

        function_tool.erase("type");
        function_tool.erase("defer_loading");
        function_tool.erase("output_schema");
        const std::string flat_name = server_chat_encode_namespace_tool_name(
            tool_namespace, function_tool.at("name").get<std::string>());
        function_tool["name"] = flat_name;
        register_tool_kind(flat_name, false);
        if (!function_tool.contains("strict")) {
            function_tool["strict"] = true;
        }
        out.push_back(json {
            {"type", "function"},
            {"function", std::move(function_tool)},
        });
    };

    auto add_custom_tool = [&](const json & custom_tool, const std::string & tool_namespace, std::vector<json> & out) {
        if (!custom_tool.contains("name") || !custom_tool.at("name").is_string()) {
            throw std::invalid_argument("Responses custom tool requires string 'name'");
        }

        const std::string custom_name = custom_tool.at("name").get<std::string>();
        const std::string flat_name = server_chat_encode_namespace_tool_name(
            tool_namespace, custom_name);

        register_tool_kind(flat_name, true);

        std::string description;

        json input_schema = {
            {"type", "string"},
            {"description", "Complete custom-tool input."},
        };

        if (custom_name == "apply_patch") {
            input_schema["description"] =
                "Patch text";

            // JSON-string tool arguments are grammar-constrained in their lexical encoded form.
            // Keep patch line boundaries structural. Body lines may be only known apply_patch
            // directives, @@ markers, or diff lines, so a naked *** End Patch cannot be consumed
            // as body text and followed by more data. Encoded newlines inside per-line content
            // are excluded so decoded control characters cannot bypass this boundary.
            input_schema["pattern"] =
                R"(^\*\*\* Begin Patch\\n(?:(?:(?:\*\*\* (?:Environment ID: |Add File: |Delete File: |Update File: |Move to: )|@@ |[ +-])(?:[^"\\\x7F\x00-\x1F]|\\(?:["\\bfrt]|u(?:[1-9a-fA-F][0-9a-fA-F]{3}|0[1-9a-fA-F][0-9a-fA-F]{2}|00[1-9a-fA-F][0-9a-fA-F]|000[0-9b-fB-F])))*|@@|\*\*\* End of File)\\n)+\*\*\* End Patch(?:\\n)?$)";

            // Codex exposes apply_patch as a Responses custom/freeform tool, but this
            // bridge presents it to the model as a function with one string argument.
            // Describe only the model-facing interface here so the model does not see
            // contradictory freeform-vs-function instructions.
            description =
                "The `apply_patch` tool edits files. Pass the patch as json `input` string argument.\n"
                "\n"
                "Relative paths are resolved against the session working directory, not against any directory a shell command may have cd'd into. Prefer absolute paths when operating in subdirectories.\n"
                "\n"
                "Structure:\n"
                "*** Begin Patch\n"
                "<one or more file operations>\n"
                "*** End Patch\n"
                "\n"
                "Operations:\n"
                "`*** Add File: <path>`: create a file; every following line is a `+` line with the file content.\n"
                "`*** Delete File: <path>`: delete a file; no content lines.\n"
                "`*** Update File: <path>`: edit a file with hunks; an optional `*** Move to: <newpath>` line directly after it renames the file.\n"
                "`*** Environment ID: <id>`: only when an environment ID is explicitly available; first line after `*** Begin Patch`.\n"
                "\n"
                "Hunk lines (Update File): each line starts with exactly one marker:\n"
                "` ` (a single space) for an unchanged context line, `-` for a line to remove, `+` for a line to add.\n"
                "A blank context line is a line containing exactly one space.\n"
                "Context lines must match the file exactly. If a patch fails, read the file and retry with its exact current content.\n"
                "`@@` starts a new hunk within the same file, so non-contiguous changes can be made in one operation.\n"
                "`@@ <context>` anchors the hunk: the file must contain a line matching `<context>`, and the hunk lines are matched somewhere after it, with other lines allowed in between. Use it for changes deep inside a function or when similar code appears in multiple places. A plain context line (leading space) instead requires the whole hunk to match contiguously.\n"
                "`*** End of File` may follow the final hunk to anchor it at the end of the file.\n"
                "After the marker, the rest of the line is literal file content, including lines starting with `***` (e.g. `+*** literal content`).\n"
                "\n"
                "Example (replace one line):\n"
                "`*** Begin Patch\n"
                "*** Update File: config/example.conf\n"
                " environment=prod\n"
                "-mode=legacy\n"
                "+mode=current\n"
                " retries=3\n"
                "*** End Patch`\n"
                "\n"
                "Example (create a file):\n"
                "`*** Begin Patch\n"
                "*** Add File: config/new-example.conf\n"
                "+enabled=true\n"
                "+timeout=30\n"
                "*** End Patch`";
        } else {
            // Other Responses custom tools keep their original description, but are
            // exposed to the model through this bridge as a function with one string
            // argument.
            description = json_value(custom_tool, "description", std::string());

            if (!description.empty()) {
                description += "\n\n";
            }

            description +=
                "Pass the payload as json `input` string argument.";
        }

        out.push_back(json {
            {"type", "function"},
            {"function", json {
                {"name", flat_name},
                {"description", description},
                {"strict", true},
                {"parameters", json {
                    {"type", "object"},
                    {"properties", json {
                        {"input", input_schema},
                    }},
                    {"required", json::array({"input"})},
                    {"additionalProperties", false},
                }},
            }},
        });
    };

    auto add_response_tool = [&](const json & resp_tool, std::vector<json> & out) {
        const std::string type = json_value(resp_tool, "type", std::string());
        if (type == "namespace") {
            const std::string tool_namespace = json_value(resp_tool, "name", std::string());
            if (!resp_tool.contains("tools") || !resp_tool.at("tools").is_array()) {
                return;
            }
            for (const json & inner_tool : resp_tool.at("tools")) {
                const std::string inner_type = json_value(inner_tool, "type", std::string());
                if (inner_type == "function") {
                    add_function_tool(inner_tool, tool_namespace, out);
                } else if (inner_type == "custom") {
                    add_custom_tool(inner_tool, tool_namespace, out);
                }
            }
        } else if (type == "function") {
            add_function_tool(resp_tool, "", out);
        } else if (type == "custom") {
            add_custom_tool(resp_tool, "", out);
        }
    };

    if (response_body.contains("instructions")) {
        chatcmpl_messages.push_back({
            {"role",    "system"},
            {"content", json_value(response_body, "instructions", std::string())},
        });
        chatcmpl_body.erase("instructions");
    }

    if (input_value.is_string()) {
        // #responses_create-input-text_input
        chatcmpl_messages.push_back({
            {"role",    "user"},
            {"content", input_value},
        });
    } else if (input_value.is_array()) {
        // #responses_create-input-input_item_list

        static auto exists_and_is_array = [](const json & j, const char * key) -> bool {
            return j.contains(key) && j.at(key).is_array();
        };
        static auto exists_and_is_string = [](const json & j, const char * key) -> bool {
            return j.contains(key) && j.at(key).is_string();
        };

        auto convert_tool_output = [&](const json & output) {
            if (output.is_string()) {
                return output;
            }

            json content = output;
            for (json & part : content) {
                const std::string type = json_value(part, "type", std::string());
                if (type == "input_text" || type == "output_text" || type == "text") {
                    if (!exists_and_is_string(part, "text")) {
                        throw std::invalid_argument("Text output of tool call requires 'text'");
                    }
                    part["type"] = "text";
                } else if (type == "input_image") {
                    if (!exists_and_is_string(part, "image_url")) {
                        throw std::invalid_argument("Image output of tool call requires 'image_url'");
                    }
                    part = json {
                        {"type", "image_url"},
                        {"image_url", json {
                            {"url", part.at("image_url")},
                        }},
                    };
                } else {
                    throw std::invalid_argument("Output of tool call must be text or input_image");
                }
            }
            return content;
        };

        for (size_t input_index = 0; input_index < input_value.size(); ++input_index) {
            json item = input_value.at(input_index);
            const std::string item_type = json_value(item, "type", std::string());

            if (item_type == "compaction_trigger") {
                if (input_index + 1 != input_value.size()) {
                    throw std::invalid_argument("'compaction_trigger' must be the last input item");
                }
                is_compaction_request = true;
                continue;
            }

            bool merge_prev = !chatcmpl_messages.empty() && chatcmpl_messages.back().value("role", "") == "assistant";

            if (exists_and_is_string(item, "content")) {
                // #responses_create-input-input_item_list-input_message-content-text_input
                // Only "Input message" contains item["content"]::string
                // After converting item["content"]::string to item["content"]::array,
                // we can treat "Input message" as sum of "Item-Input message" and "Item-Output message"
                item["content"] = json::array({
                    json {
                        {"text", item.at("content")},
                        {"type", "input_text"}
                    }
                });
            }

            if (exists_and_is_array(item, "content") &&
                exists_and_is_string(item, "role") &&
                (item.at("role") == "user" ||
                    item.at("role") == "system" ||
                    item.at("role") == "developer")
            ) {
                // #responses_create-input-input_item_list-item-input_message
                std::vector<json> chatcmpl_content;

                for (const json & input_item : item.at("content")) {
                    const std::string type = json_value(input_item, "type", std::string());

                    if (type == "input_text") {
                        if (!input_item.contains("text")) {
                            throw std::invalid_argument("'Input text' requires 'text'");
                        }
                        chatcmpl_content.push_back({
                            {"text", item.at("role") == "user" && input_item.at("text").is_string()
                                ? json(normalize_codex_goal_context(input_item.at("text").get<std::string>()))
                                : input_item.at("text")},
                            {"type", "text"},
                        });
                    } else if (type == "input_image") {
                        // While `detail` is marked as required,
                        // it has default value("auto") and can be omitted.

                        if (!input_item.contains("image_url")) {
                            throw std::invalid_argument("'image_url' is required");
                        }
                        chatcmpl_content.push_back({
                            {"image_url", json {
                                {"url", input_item.at("image_url")}
                            }},
                            {"type", "image_url"},
                        });
                    } else if (type == "input_file") {
                        throw std::invalid_argument("'input_file' is not supported by llamacpp at this moment");
                    } else {
                        throw std::invalid_argument("'type' must be one of 'input_text', 'input_image', or 'input_file'");
                    }
                }

                if (item.contains("type")) {
                    item.erase("type");
                }
                if (item.contains("status")) {
                    item.erase("status");
                }
                item["content"] = chatcmpl_content;

                chatcmpl_messages.push_back(item);
            } else if (exists_and_is_string(item, "role") &&
                item.at("role") == "assistant" &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "message"
            ) {
                // #responses_create-input-input_item_list-item-output_message
                auto chatcmpl_content = json::array();

                // Handle both string content and array content
                if (item.contains("content") && item.at("content").is_string()) {
                    // String content - convert to text content part
                    chatcmpl_content.push_back({
                        {"text", item.at("content")},
                        {"type", "text"},
                    });
                } else if (exists_and_is_array(item, "content")) {
                    // Array content - process each item
                    for (const auto & output_text : item.at("content")) {
                        const std::string type = json_value(output_text, "type", std::string());
                        if (type == "output_text" || type == "input_text") {
                            // Accept both output_text and input_text (string content gets converted to input_text)
                            if (!exists_and_is_string(output_text, "text")) {
                                throw std::invalid_argument("'Output text' requires 'text'");
                            }
                            chatcmpl_content.push_back({
                                {"text", output_text.at("text")},
                                {"type", "text"},
                            });
                        } else if (type == "refusal") {
                            if (!exists_and_is_string(output_text, "refusal")) {
                                throw std::invalid_argument("'Refusal' requires 'refusal'");
                            }
                            chatcmpl_content.push_back({
                                {"refusal", output_text.at("refusal")},
                                {"type", "refusal"},
                            });
                        } else {
                            throw std::invalid_argument("'type' must be one of 'output_text' or 'refusal'");
                        }
                    }
                }

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    if (!exists_and_is_array(prev_msg, "content")) {
                        prev_msg["content"] = json::array();
                    }
                    auto & prev_content = prev_msg["content"];
                    prev_content.insert(chatcmpl_content);
                } else {
                    item.erase("status");
                    item.erase("type");
                    item["content"] = chatcmpl_content;
                    chatcmpl_messages.push_back(item);
                }
            } else if (item_type == "tool_search_call" &&
                exists_and_is_string(item, "call_id") &&
                item.contains("arguments") && item.at("arguments").is_object() &&
                json_value(item, "execution", std::string("client")) == "client"
            ) {
                json tool_call = {
                    {"function", json {
                        {"arguments", item.at("arguments").dump()},
                        {"name",      "tool_search"},
                    }},
                    {"id",   item.at("call_id")},
                    {"type", "function"},
                };

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    if (!exists_and_is_array(prev_msg, "tool_calls")) {
                        prev_msg["tool_calls"] = json::array();
                    }
                    prev_msg["tool_calls"].push_back(tool_call);
                } else {
                    chatcmpl_messages.push_back(json {
                        {"role",       "assistant"},
                        {"tool_calls", json::array({tool_call})}
                    });
                }
            } else if (item_type == "tool_search_output" &&
                exists_and_is_string(item, "call_id") &&
                item.contains("tools") && item.at("tools").is_array() &&
                json_value(item, "execution", std::string("client")) == "client"
            ) {
                std::vector<json> discovered_tools;
                for (const json & discovered : item.at("tools")) {
                    add_response_tool(discovered, discovered_tools);
                }
                for (const json & discovered_tool : discovered_tools) {
                    if (!discovered_tool.contains("function") ||
                        !discovered_tool.at("function").is_object() ||
                        !exists_and_is_string(discovered_tool.at("function"), "name")) {
                        continue;
                    }
                    const std::string discovered_name =
                        discovered_tool.at("function").at("name").get<std::string>();
                    if (responses_deferred_tool_names.insert(discovered_name).second) {
                        responses_deferred_tools.push_back(discovered_tool);
                    }
                }

                // Empty searches are also native discovery results; the catalog stays cumulative.
                responses_deferred_tool_blocks[item.at("call_id").get<std::string>()] = discovered_tools;

                json discovered_tool_context = {{"tools", discovered_tools}};
                if (!discovered_tools.empty()) {
                    discovered_tool_context["instruction"] =
                        "Any tools listed below are dynamically callable on this model turn even if they were absent "
                        "from the original static tool list. Invoke an exact returned tool name using its returned "
                        "argument schema.";
                }

                chatcmpl_messages.push_back(json {
                    {"content", discovered_tool_context.dump()},
                    {"role", "tool"},
                    {"tool_call_id", item.at("call_id")},
                });
            } else if (exists_and_is_string(item, "arguments") &&
                exists_and_is_string(item, "call_id") &&
                exists_and_is_string(item, "name") &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "function_call"
            ) {
                // #responses_create-input-input_item_list-item-function_tool_call
                const std::string tool_name = server_chat_encode_namespace_tool_name(
                    json_value(item, "namespace", std::string()),
                    item.at("name").get<std::string>());
                json tool_call = {
                    {"function", json {
                        {"arguments", item.at("arguments")},
                        {"name",      tool_name},
                    }},
                    {"id",   item.at("call_id")},
                    {"type", "function"},
                };

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    if (!exists_and_is_array(prev_msg, "tool_calls")) {
                        prev_msg["tool_calls"] = json::array();
                    }
                    prev_msg["tool_calls"].push_back(tool_call);
                } else {
                    chatcmpl_messages.push_back(json {
                        {"role",       "assistant"},
                        {"tool_calls", json::array({tool_call})}
                    });
                }
            } else if (exists_and_is_string(item, "input") &&
                exists_and_is_string(item, "call_id") &&
                exists_and_is_string(item, "name") &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "custom_tool_call"
            ) {
                // Responses custom/freeform calls use one JSON-string transport argument.
                // The chat template JSON-encodes string parameters so arbitrary payload text
                // cannot collide with XML parameter framing.
                const std::string tool_name = server_chat_encode_namespace_tool_name(
                    json_value(item, "namespace", std::string()),
                    item.at("name").get<std::string>());
                json tool_call = {
                    {"function", json {
                        {"arguments", json({{"input", item.at("input")}}).dump()},
                        {"name",      tool_name},
                    }},
                    {"id",   item.at("call_id")},
                    {"type", "function"},
                };

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    if (!exists_and_is_array(prev_msg, "tool_calls")) {
                        prev_msg["tool_calls"] = json::array();
                    }
                    prev_msg["tool_calls"].push_back(tool_call);
                } else {
                    chatcmpl_messages.push_back(json {
                        {"role",       "assistant"},
                        {"tool_calls", json::array({tool_call})}
                    });
                }
            } else if (item_type == "function_call_output" &&
                (!item.contains("call_id") || item.at("call_id").is_null()) &&
                exists_and_is_string(item, "name") &&
                !item.at("name").get<std::string>().empty() &&
                (exists_and_is_string(item, "output") || exists_and_is_array(item, "output"))
            ) {
                std::string tool_namespace;
                if (item.contains("namespace") && !item.at("namespace").is_null()) {
                    if (!item.at("namespace").is_string()) {
                        throw std::invalid_argument("Standalone function output 'namespace' must be a string or null");
                    }
                    tool_namespace = item.at("namespace").get<std::string>();
                }
                chatcmpl_messages.push_back(json {
                    {"content", convert_tool_output(item.at("output"))},
                    {"role", "tool"},
                    {"name", server_chat_encode_namespace_tool_name(
                        tool_namespace, item.at("name").get<std::string>())},
                });
            } else if (exists_and_is_string(item, "call_id") &&
                (exists_and_is_string(item, "output") || exists_and_is_array(item, "output")) &&
                exists_and_is_string(item, "type") &&
                (item.at("type") == "function_call_output" || item.at("type") == "custom_tool_call_output")
            ) {
                chatcmpl_messages.push_back(json {
                    {"content",      convert_tool_output(item.at("output"))},
                    {"role",         "tool"},
                    {"tool_call_id", item.at("call_id")},
                });
            } else if (item_type == "compaction" && exists_and_is_string(item, "encrypted_content")) {
                static constexpr const char * compaction_prefix = "llama.cpp.compaction.v1\n";
                const std::string encrypted_content = item.at("encrypted_content").get<std::string>();

                if (encrypted_content.rfind(compaction_prefix, 0) != 0) {
                    throw std::invalid_argument("Unsupported Responses compaction payload");
                }

                const std::string summary = encrypted_content.substr(std::char_traits<char>::length(compaction_prefix));
                if (summary.empty()) {
                    throw std::invalid_argument("Responses compaction payload is empty");
                }

                chatcmpl_messages.push_back(json {
                    {"role", "user"},
                    {"content", "<context_compaction>\n" + summary + "\n</context_compaction>"},
                });
            } else if (exists_and_is_array(item, "summary") &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "reasoning") {
                // #responses_create-input-input_item_list-item-reasoning

                if (!exists_and_is_array(item, "content")) {
                    throw std::invalid_argument("item['content'] is not an array");
                }
                if (item.at("content").empty()) {
                    throw std::invalid_argument("item['content'] is empty");
                }
                if (!exists_and_is_string(item.at("content")[0], "text")) {
                    throw std::invalid_argument("item['content']['text'] is not a string");
                }

                const std::string reasoning_text =
                    item.at("content")[0].at("text").get<std::string>();

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    if (!prev_msg.contains("reasoning_content")) {
                        prev_msg["reasoning_content"] = reasoning_text;
                    } else {
                        // Consecutive reasoning-only Responses items belong to
                        // the same assistant turn. Preserve every segment in order.
                        std::string previous = prev_msg["reasoning_content"].get<std::string>();
                        if (!previous.empty() && !reasoning_text.empty()) {
                            previous += "\n\n";
                        }
                        previous += reasoning_text;
                        prev_msg["reasoning_content"] = std::move(previous);
                    }
                } else {
                    chatcmpl_messages.push_back(json {
                        {"role", "assistant"},
                        {"content", json::array()},
                        {"reasoning_content", reasoning_text},
                    });
                }
            } else {
                throw std::invalid_argument("Cannot determine type of 'item'");
            }
        }
    } else {
        throw std::invalid_argument("'input' must be a string or array of objects");
    }

    if (is_compaction_request) {
        json chat_template_kwargs = json_value(chatcmpl_body, "chat_template_kwargs", json::object());
        if (!chat_template_kwargs.is_object()) {
            throw std::invalid_argument("'chat_template_kwargs' must be an object");
        }

        // Keep model-specific compaction prompting in the chat template. This
        // flag does not alter durable history; a template can append its own
        // compaction tail after rendering the normal message/tool prefix.
        chat_template_kwargs["is_compaction"] = true;
        chatcmpl_body["chat_template_kwargs"] = std::move(chat_template_kwargs);
        chatcmpl_body["__llamacpp_responses_compaction"] = true;
    }

    chatcmpl_body["messages"] = chatcmpl_messages;

    if (response_body.contains("tools")) {
        if (!response_body.at("tools").is_array()) {
            throw std::invalid_argument("'tools' must be an array of objects");
        }
        std::vector<json> chatcmpl_tools;

        for (const json & resp_tool : response_body.at("tools")) {
            const std::string type = json_value(resp_tool, "type", std::string());
            if (type == "tool_search") {
                if (json_value(resp_tool, "execution", std::string("client")) != "client") {
                    SRV_WRN("%s\n", "unsupported server-executed Responses tool_search skipped");
                    continue;
                }
                std::string description = json_value(resp_tool, "description", std::string());
                if (!description.empty()) {
                    description += "\n\n";
                }
                description +=
                   "This searches deferred tool metadata; it does not perform the underlying task. "
                    "Search for the tool or capability you need, not for the task-specific data or arguments that you intend to pass to that tool. "
                    "Tools returned by tool_search are dynamically callable on the following model turn even if they were absent from the original static tool list. "
                    "Previously discovered tools remain available while their discovery is in the conversation history; an empty search result does not revoke them. "
                    "Use already discovered tools without searching for them again. "
                    "After discovery, invoke the exact returned tool name using its returned argument schema. "
                    "Do not substitute a different tool, shell command, or placeholder merely because the discovered tool was absent from the original static tool list. "
                    "If the needed capability was not returned, search again using the desired tool or capability rather than guessing a substitute.";
                json function_tool = {
                    {"name", "tool_search"},
                    {"description", std::move(description)},
                    {"parameters", json_value(resp_tool, "parameters", json::object())},
                    {"strict", true},
                };
                add_function_tool(std::move(function_tool), "", chatcmpl_tools);
                responses_tool_search = true;
                continue;
            }
            if (type == "namespace" || type == "custom" || type == "function") {
                add_response_tool(resp_tool, chatcmpl_tools);
                continue;
            }
            // Other non-function Responses tools have no Chat Completions equivalent.
            SRV_WRN("unsupported Responses tool type '%s' skipped\n", type.c_str());
        }
        chatcmpl_body.erase("tools");
        if (!chatcmpl_tools.empty()) {
            chatcmpl_body["tools"] = chatcmpl_tools;
        }
        if (responses_tool_search) {
            chatcmpl_body["__llamacpp_responses_tool_search"] = true;
        }
        if (!responses_deferred_tools.empty()) {
            chatcmpl_body["__llamacpp_responses_deferred_tools"] = responses_deferred_tools;
        }
        if (!responses_deferred_tool_blocks.empty()) {
            chatcmpl_body["__llamacpp_responses_deferred_tool_blocks"] = std::move(responses_deferred_tool_blocks);
        }
        if (!responses_custom_tools.empty()) {
            chatcmpl_body["__llamacpp_responses_custom_tools"] = json::array();
            for (const auto & name : responses_custom_tools) {
                chatcmpl_body["__llamacpp_responses_custom_tools"].push_back(name);
            }
        }
    }

    // Responses tool choices use flat names and a flat allowed_tools object.
    // The Chat Completions parser expects a nested function / allowed_tools
    // object. Preserve already nested choices from older compatible clients.
    if (response_body.contains("tool_choice")) {
        const auto & choice = response_body.at("tool_choice");
        if (choice.is_object()) {
            auto named_tool = [](const json & tool) -> json {
                if (!tool.is_object()) {
                    throw std::invalid_argument("Responses tool choice must be an object");
                }
                const std::string type = json_value(tool, "type", std::string());
                if (type == "function" && tool.contains("function")) {
                    return tool;
                }
                if ((type != "function" && type != "custom") || !tool.contains("name") || !tool.at("name").is_string()) {
                    throw std::invalid_argument("Responses tool choice requires a named function or custom tool");
                }
                const std::string name = server_chat_encode_namespace_tool_name(
                    json_value(tool, "namespace", std::string()), tool.at("name").get<std::string>());
                return json{{"type", "function"}, {"function", {{"name", name}}}};
            };

            const std::string type = json_value(choice, "type", std::string());
            if (type == "function" || type == "custom") {
                chatcmpl_body["tool_choice"] = named_tool(choice);
            } else if (type == "allowed_tools") {
                const auto & allowed = choice.contains("allowed_tools") ? choice.at("allowed_tools") : choice;
                if (!allowed.is_object() || !allowed.contains("mode") ||
                    !allowed.contains("tools") || !allowed.at("tools").is_array()) {
                    throw std::invalid_argument("Responses allowed_tools requires mode and a tools array");
                }
                json tools = json::array();
                for (const auto & tool : allowed.at("tools")) {
                    tools.push_back(named_tool(tool));
                }
                chatcmpl_body["tool_choice"] = {
                    {"type", "allowed_tools"},
                    {"allowed_tools", {{"mode", allowed.at("mode")}, {"tools", std::move(tools)}}},
                };
            }
        }
    }

    if (response_body.contains("max_output_tokens")) {
        chatcmpl_body.erase("max_output_tokens");
        chatcmpl_body["max_tokens"] = response_body["max_output_tokens"];
    }

    if (response_body.contains("reasoning")) {
        // Only "effort" is handled so far
        const json & reasoning = response_body.at("reasoning");
        if (reasoning.contains("effort")) {
            chatcmpl_body["reasoning_effort"] = reasoning.at("effort");
        }
        chatcmpl_body.erase("reasoning");
    }

    if (response_body.contains("text")) {
        const json & text = response_body.at("text");
        if (!text.is_object()) {
            throw std::invalid_argument("'text' must be an object");
        }

        chatcmpl_body.erase("text");
        if (text.contains("format")) {
            const json & format = text.at("format");
            if (!format.is_object()) {
                throw std::invalid_argument("'text.format' must be an object");
            }

            const std::string type = json_value(format, "type", std::string());
            if (type == "json_schema") {
                if (!format.contains("schema") || !format.at("schema").is_object()) {
                    throw std::invalid_argument("Responses text.format json_schema requires an object 'schema'");
                }
                chatcmpl_body["response_format"] = {
                    {"type", "json_schema"},
                    {"json_schema", format},
                };
                chatcmpl_body["response_format"]["json_schema"].erase("type");
            } else if (type == "json_object" || type == "text") {
                chatcmpl_body["response_format"] = format;
            } else if (!type.empty()) {
                throw std::invalid_argument("'text.format.type' must be one of 'text', 'json_object', or 'json_schema'");
            }
        }
    }

    // llama.cpp params (e.g. seed, min_p) go under extra_params and are merged into the converted body
    if (response_body.contains("extra_params")) {
        chatcmpl_body.erase("extra_params");
        if (response_body.at("extra_params").is_object()) {
            for (const auto & [key, value] : response_body.at("extra_params").items()) {
                chatcmpl_body[key] = value;
            }
        }
    }

    return chatcmpl_body;
}

// Edits the cch section of an "x-anthropic-billing-header" system prompt.
// Does nothing to any other prompt.
//
// This is a claude message with a "cch=ef01a" attribute that breaks prefix caching.
// The cch stamp is a whitebox end-to-end integrity hint. It's not meaningful as a
// system prompt data, particularly to llama.cpp, but its presence means the prefix
// cache will not get past it: It changes on each request.
//
// Reference: https://github.com/ggml-org/llama.cpp/pull/21793
// Example header:
// ```
// x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch=a5145;You are Claude Code, Anthropic's official CLI for Claude.
//                                                                            ^^^^^
// ```
static void normalize_anthropic_billing_header(std::string & system_text) {
    if (system_text.rfind("x-anthropic-billing-header:", 0) != 0) {
        return;
    }

    const size_t header_prefix_length = strlen("x-anthropic-billing-header:");
    const size_t cch_length = 5;
    const size_t index_cch = system_text.find("cch=", header_prefix_length);
    if (index_cch == std::string::npos) {
        return;
    }

    const size_t index_replace = index_cch + 4;
    if (index_replace + cch_length < system_text.length() && system_text[index_replace + cch_length] == ';') {
        for (size_t i = 0; i < cch_length; ++i) {
            system_text[index_replace + i] = 'f';
        }
    } else {
        LOG_ERR("anthropic string not as expected: %s", system_text.c_str());
    }
}

json server_chat_convert_anthropic_to_oai(const json & body) {
    json oai_body;

    // Convert system prompt
    json oai_messages = json::array();
    auto system_param = json_value(body, "system", json());
    if (!system_param.is_null()) {
        std::string system_content;

        if (system_param.is_string()) {
            system_content = system_param.get<std::string>();
            normalize_anthropic_billing_header(system_content);
        } else if (system_param.is_array()) {
            for (const auto & block : system_param) {
                if (json_value(block, "type", std::string()) == "text") {
                    auto system_text = json_value(block, "text", std::string());
                    normalize_anthropic_billing_header(system_text);
                    system_content += system_text;
                }
            }
        }

        oai_messages.push_back({
            {"role", "system"},
            {"content", system_content}
        });
    }

    // Convert messages
    if (!body.contains("messages")) {
        throw std::runtime_error("'messages' is required");
    }
    const json & messages = body.at("messages");
    if (messages.is_array()) {
        for (const auto & msg : messages) {
            std::string role = json_value(msg, "role", std::string());

            if (!msg.contains("content")) {
                if (role == "assistant") {
                    continue;
                }
                oai_messages.push_back(msg);
                continue;
            }

            const json & content = msg.at("content");

            if (content.is_string()) {
                oai_messages.push_back(msg);
                continue;
            }

            if (!content.is_array()) {
                oai_messages.push_back(msg);
                continue;
            }

            json tool_calls = json::array();
            json converted_content = json::array();
            json tool_results = json::array();
            std::string reasoning_content;
            bool has_tool_calls = false;

            for (const auto & block : content) {
                std::string type = json_value(block, "type", std::string());

                if (type == "text") {
                    converted_content.push_back({{"type", "text"}, {"text", json_value(block, "text", std::string())}});
                } else if (type == "thinking") {
                    reasoning_content += json_value(block, "thinking", std::string());
                } else if (type == "image") {
                    json source = json_value(block, "source", json::object());
                    std::string source_type = json_value(source, "type", std::string());

                    if (source_type == "base64") {
                        std::string media_type = json_value(source, "media_type", std::string("image/jpeg"));
                        std::string data = json_value(source, "data", std::string());
                        std::ostringstream ss;
                        ss << "data:" << media_type << ";base64," << data;

                        converted_content.push_back({
                            {"type", "image_url"},
                            {"image_url", {
                                {"url", ss.str()}
                            }}
                        });
                    } else if (source_type == "url") {
                        std::string url = json_value(source, "url", std::string());
                        converted_content.push_back({
                            {"type", "image_url"},
                            {"image_url", {
                                {"url", url}
                            }}
                        });
                    }
                } else if (type == "tool_use") {
                    tool_calls.push_back({
                        {"id", json_value(block, "id", std::string())},
                        {"type", "function"},
                        {"function", {
                            {"name", json_value(block, "name", std::string())},
                            {"arguments", json_value(block, "input", json::object()).dump()}
                        }}
                    });
                    has_tool_calls = true;
                } else if (type == "tool_result") {
                    std::string tool_use_id = json_value(block, "tool_use_id", std::string());

                    auto result_content = json_value(block, "content", json());
                    if (result_content.is_string()) {
                        tool_results.push_back({
                            {"role", "tool"},
                            {"tool_call_id", tool_use_id},
                            {"content", result_content.get<std::string>()}
                        });
                    } else if (result_content.is_array()) {
                        // Single-pass: build both text and content_parts, decide format at the end
                        std::string result_text;
                        json content_parts = json::array();
                        bool keep_parts = false; // images or tool references

                        for (const auto & c : result_content) {
                            std::string c_type = json_value(c, "type", std::string());
                            if (c_type == "text") {
                                std::string text = json_value(c, "text", std::string());
                                result_text += text;
                                content_parts.push_back({
                                    {"type", "text"},
                                    {"text", text}
                                });
                            } else if (c_type == "image") {
                                keep_parts = true;
                                json source = json_value(c, "source", json::object());
                                std::string source_type = json_value(source, "type", std::string());
                                if (source_type == "base64") {
                                    std::string media_type = json_value(source, "media_type", std::string("image/jpeg"));
                                    std::string data = json_value(source, "data", std::string());
                                    std::string url = "data:" + media_type + ";base64," + data;
                                    content_parts.push_back({
                                        {"type", "image_url"},
                                        {"image_url", {{"url", url}}}
                                    });
                                } else if (source_type == "url") {
                                    content_parts.push_back({
                                        {"type", "image_url"},
                                        {"image_url", {{"url", json_value(source, "url", std::string())}}}
                                    });
                                }
                            } else if (c_type == "tool_reference") {
                                // tool search result naming a deferred tool
                                keep_parts = true;
                                content_parts.push_back({
                                    {"type", "tool_reference"},
                                    {"name", json_value(c, "tool_name", std::string())}
                                });
                            }
                        }

                        if (!keep_parts) {
                            // Text-only: collapse to a plain string for maximum compatibility
                            tool_results.push_back({
                                {"role", "tool"},
                                {"tool_call_id", tool_use_id},
                                {"content", result_text}
                            });
                        } else {
                            // images or tool references: keep array content parts
                            tool_results.push_back({
                                {"role", "tool"},
                                {"tool_call_id", tool_use_id},
                                {"content", content_parts}
                            });
                        }
                    } else {
                        tool_results.push_back({
                            {"role", "tool"},
                            {"tool_call_id", tool_use_id},
                            {"content", ""}
                        });
                    }
                }
            }

            if (!converted_content.empty() || has_tool_calls || !reasoning_content.empty()) {
                json new_msg = {{"role", role}};
                if (converted_content.size() == 1 && json_value(converted_content[0], "type", std::string()) == "text") {
                    new_msg["content"] = converted_content[0].at("text");
                } else if (!converted_content.empty()) {
                    new_msg["content"] = converted_content;
                } else if (has_tool_calls || !reasoning_content.empty()) {
                    new_msg["content"] = "";
                }
                if (!tool_calls.empty()) {
                    new_msg["tool_calls"] = tool_calls;
                }
                if (!reasoning_content.empty()) {
                    new_msg["reasoning_content"] = reasoning_content;
                }
                oai_messages.push_back(new_msg);
            }

            for (const auto & tool_msg : tool_results) {
                oai_messages.push_back(tool_msg);
            }
        }
    }

    oai_body["messages"] = oai_messages;

    // Convert tools
    if (body.contains("tools")) {
        const json & tools = body.at("tools");
        if (tools.is_array()) {
            json oai_tools = json::array();
            for (const auto & tool : tools) {
                oai_tools.push_back({
                    {"type", "function"},
                    {"function", {
                        {"name", json_value(tool, "name", std::string())},
                        {"description", json_value(tool, "description", std::string())},
                        {"parameters", tool.contains("input_schema") ? tool.at("input_schema") : json::object()}
                    }}
                });
                if (tool.contains("defer_loading")) {
                    oai_tools.back()["defer_loading"] = tool.at("defer_loading");
                }
            }
            oai_body["tools"] = oai_tools;
        }
    }

    // Convert tool_choice
    if (body.contains("tool_choice")) {
        const json & tc = body.at("tool_choice");
        if (tc.is_object()) {
            std::string type = json_value(tc, "type", std::string());
            if (type == "auto") {
                oai_body["tool_choice"] = "auto";
            } else if (type == "tool") {
                oai_body["tool_choice"] = {
                    {"type", "function"},
                    {"function", {{"name", tc.at("name")}}},
                };
            } else if (type == "any") {
                oai_body["tool_choice"] = "required";
            }
        }
    }

    // Convert stop_sequences to stop
    if (body.contains("stop_sequences")) {
        oai_body["stop"] = body.at("stop_sequences");
    }

    // Handle max_tokens (required in Anthropic, but we're permissive)
    if (body.contains("max_tokens")) {
        oai_body["max_tokens"] = body.at("max_tokens");
    } else {
        oai_body["max_tokens"] = 4096;
    }

    // Pass through common params
    for (const auto & key : {"temperature", "top_p", "top_k", "stream", "chat_template_kwargs", "id_slot"}) {
        if (body.contains(key)) {
            oai_body[key] = body.at(key);
        }
    }

    // Handle Anthropic-specific thinking param
    if (body.contains("thinking")) {
        json thinking = json_value(body, "thinking", json::object());
        std::string thinking_type = json_value(thinking, "type", std::string());
        if (thinking_type == "enabled") {
            int budget_tokens = json_value(thinking, "budget_tokens", 10000);
            oai_body["thinking_budget_tokens"] = budget_tokens;
        }
    }

    // Handle Anthropic-specific output_config param
    if (body.contains("output_config")) {
        json output_config = json_value(body, "output_config", json::object());
        std::string effort = json_value(output_config, "effort", std::string());
        if (!effort.empty()) {
            oai_body["reasoning_effort"] = effort;
        }
    }

    // Handle Anthropic-specific metadata param
    if (body.contains("metadata")) {
        json metadata = json_value(body, "metadata", json::object());
        std::string user_id = json_value(metadata, "user_id", std::string());
        if (!user_id.empty()) {
            oai_body["__metadata_user_id"] = user_id;
        }
    }

    // llama.cpp params (e.g. seed, min_p) go under extra_params and are merged into the converted body
    if (body.contains("extra_params") && body.at("extra_params").is_object()) {
        for (const auto & [key, value] : body.at("extra_params").items()) {
            oai_body[key] = value;
        }
    }

    return oai_body;
}

json server_chat_msg_diff_to_json_oaicompat(const common_chat_msg_diff & diff) {
    json delta = json::object();
    if (!diff.reasoning_content_delta.empty()) {
        delta["reasoning_content"] = diff.reasoning_content_delta;
    }
    if (!diff.content_delta.empty()) {
        delta["content"] = diff.content_delta;
    }
    if (diff.tool_call_index != std::string::npos) {
        json tool_call;
        tool_call["index"] = diff.tool_call_index;
        if (!diff.tool_call_delta.id.empty()) {
            tool_call["id"]   = diff.tool_call_delta.id;
            tool_call["type"] = "function";
        }
        if (!diff.tool_call_delta.name.empty() || !diff.tool_call_delta.arguments.empty()) {
            json function = json::object();
            if (!diff.tool_call_delta.name.empty()) {
                function["name"] = diff.tool_call_delta.name;
            }
            if (!diff.tool_call_delta.arguments.empty()) {
                function["arguments"] = diff.tool_call_delta.arguments;
            }
            tool_call["function"] = function;
        }
        delta["tool_calls"] = json::array({ tool_call });
    }
    return delta;
}

json convert_transcriptions_to_chatcmpl(
        const json & inp_body,
        const common_chat_templates * tmpls,
        const std::map<std::string, uploaded_file> & in_files,
        std::vector<raw_buffer> & out_files,
        bool force_pure_content) {
    // TODO @ngxson : this function may need to be improved in the future
    // handle input files
    out_files.clear();
    auto it = in_files.find("file");
    if (it != in_files.end()) {
        out_files.push_back(it->second.data);
    } else {
        throw std::invalid_argument("No input file found for transcription");
    }

    // handle input data
    std::string prompt          = json_value(inp_body, "prompt", std::string());
    std::string language        = json_value(inp_body, "language", std::string());
    std::string response_format = json_value(inp_body, "response_format", std::string("json"));
    if (response_format != "json") {
        throw std::invalid_argument("Only 'json' response_format is supported for transcription");
    }
    common_chat_prompt_preset preset = common_chat_get_asr_prompt(tmpls, language, 0.0, prompt);
    if (preset.needs_audio_length) {
        mtmd_helper_media_meta meta;
        if (mtmd_helper_get_media_meta(out_files[0].data(), out_files[0].size(), mtmd_helper_init_opt_default(), &meta) != 0 ||
                meta.type != MTMD_HELPER_MEDIA_TYPE_AUDIO || meta.duration < 0) {
            throw std::invalid_argument("the input file is not a supported audio file");
        }
        preset = common_chat_get_asr_prompt(tmpls, language, meta.duration, prompt);
    }
    if (prompt.empty() || preset.has_context) {
        prompt = preset.user;
    }
    if (!language.empty() && !preset.has_language) {
        prompt += string_format(" (language: %s)", language.c_str());
    }
    // the media marker part is only accepted with allow_media_marker_parts in oaicompat_chat_params_parse()
    json content = json::array();
    auto add_media = [&]() { content.push_back({{"type", "media_marker"}, {"text", get_media_marker()}}); };
    if (preset.media_first) {
        add_media();
    }
    if (!prompt.empty()) {
        content.push_back({{"type", "text"}, {"text", prompt}});
    }
    if (!preset.media_first) {
        add_media();
    }

    json messages = json::array();
    if (!preset.system.empty()) {
        messages.push_back({{"role", "system"}, {"content", preset.system}});
    }
    messages.push_back({{"role", "user"}, {"content", content}});
    // the pure content parser does not continue a prefill, so let the model detect the language
    if (force_pure_content) {
        preset.assistant_prefix.clear();
    }
    if (!preset.assistant_prefix.empty()) {
        messages.push_back({{"role", "assistant"}, {"content", preset.assistant_prefix}});
    }

    json chatcmpl_body = inp_body; // copy all fields
    chatcmpl_body["messages"] = messages;
    if (!preset.assistant_prefix.empty()) {
        // continue the prefix also with --no-prefill-assistant or client fields, and parse it out of the transcript
        chatcmpl_body["continue_final_message"] = true;
        chatcmpl_body["add_generation_prompt"]  = false;
        chatcmpl_body["reasoning_format"]       = "auto";
    }

    // because input from form-data, everything is string, we need to correct the types here
    std::string stream = json_value(inp_body, "stream", std::string("false"));
    chatcmpl_body["stream"] = stream == "true";

    if (inp_body.contains("max_tokens")) {
        std::string inp = inp_body["max_tokens"].get<std::string>();
        chatcmpl_body["max_tokens"] = std::stoul(inp);
    }

    if (inp_body.contains("temperature")) {
        std::string inp = inp_body["temperature"].get<std::string>();
        chatcmpl_body["temperature"] = std::stof(inp);
    }

    return chatcmpl_body;
}

json convert_speech_to_tts(const json & inp_body) {
    json tts_body = inp_body; // copy all fields

    // a custom voice is given as {"id": "..."}
    if (inp_body.contains("voice") && inp_body.at("voice").is_object()) {
        tts_body["voice"] = json_value(inp_body.at("voice"), "id", std::string());
    }

    // the default of the OpenAI API is mp3, we have no encoder for it
    const std::string response_format = json_value(inp_body, "response_format", std::string("wav"));
    if (response_format == "pcm") {
        tts_body["response_format"] = "pcm16"; // "pcm" is float32 in /tts
    } else if (response_format == "wav") {
        tts_body["response_format"] = "wav";
    } else {
        throw std::invalid_argument("Only 'wav' and 'pcm' response_format are supported for speech");
    }

    const std::string stream_format = json_value(inp_body, "stream_format", std::string());
    if (stream_format == "audio") {
        tts_body["stream"] = true;
    } else if (!stream_format.empty()) {
        throw std::invalid_argument("Only 'audio' stream_format is supported for speech");
    }

    if (!json_value(inp_body, "instructions", std::string()).empty()) {
        SRV_WRN("%s", "'instructions' is not supported for speech and is ignored\n");
    }

    return tts_body;
}

llama_tokens server_chat_get_asr_prompt(const llama_model * model) {
    const char * src = llama_model_chat_template(model, "asr");
    if (src == nullptr) {
        return {};
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const llama_token bos = llama_vocab_bos(vocab);
    const common_chat_template tmpl(src, bos == LLAMA_TOKEN_NULL ? "" : common_token_to_piece(vocab, bos, true), "");
    jinja::context ctx(tmpl.source());
    jinja::global_from_json(ctx, json {
        {"bos_token",             tmpl.bos_token()},
        {"messages",              json::array()},
        {"add_generation_prompt", true},
    }, false);
    jinja::runtime runtime(ctx);
    const std::string prompt = jinja::runtime::gather_string_parts(runtime.execute(tmpl.prog))->as_string().str();
    return common_tokenize(vocab, prompt, false, true);
}
