#include "parsers.h"

namespace {

struct qwen3_coder_dialect final : common_chat_dialect {
    const char * name() const override { return "Qwen3-Coder"; }

    common_chat_params init(
            const common_chat_template & tmpl,
            const autoparser::generation_params & inputs) const override;
};

common_chat_params qwen3_coder_dialect::init(
        const common_chat_template & tmpl,
        const autoparser::generation_params & inputs) const {
    common_chat_params data;

    const std::string GEN_PREFIX = "<|im_start|>assistant\n";

    json prompt_tools = inputs.tools;

    // Keep validation/grammar constraints in inputs.tools, but hide the large
    // apply_patch regex from the model-facing tool description.
    for (auto & tool : prompt_tools) {
        if (!tool.is_object() ||
            !tool.contains("type") ||
            tool.at("type") != "function" ||
            !tool.contains("function") ||
            !tool.at("function").is_object()) {
            continue;
        }

        auto & function = tool["function"];

        if (!function.contains("name") ||
            function.at("name") != "apply_patch" ||
            !function.contains("parameters") ||
            !function.at("parameters").is_object()) {
            continue;
        }

        auto & parameters = function["parameters"];

        if (!parameters.contains("properties") ||
            !parameters.at("properties").is_object() ||
            !parameters.at("properties").contains("input") ||
            !parameters.at("properties").at("input").is_object()) {
            continue;
        }

        parameters["properties"]["input"].erase("pattern");
    }

    data.prompt = common_chat_template_direct_apply_impl(
        tmpl,
        inputs,
        /* messages_override = */ std::nullopt,
        /* tools_override = */ prompt_tools);

    data.generation_prompt = common_chat_template_generation_prompt_impl(
        tmpl,
        inputs,
        /* messages_override = */ std::nullopt,
        /* tools_override = */ prompt_tools);
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;

    auto supports_reasoning = tmpl.source().find("<think>") != std::string::npos;

    data.supports_thinking = supports_reasoning;
    data.preserved_tokens  = {
        "<tool_call>",
        "</tool_call>",
    };

    auto is_qwen3_coder  = !supports_reasoning;

    // Compact reasoning: "<think>" + reasoning + "</think>" + content with no separators (Qwen4), unlike the
    // "<think>\n...\n</think>\n\n" of Qwen3.5. The template shows it when thinking is turned off.
    bool compact_think = false;
    if (supports_reasoning) {
        autoparser::generation_params probe;
        probe.messages              = json::array({ { { "role", "user" }, { "content", "x" } } });
        probe.add_generation_prompt = true;
        probe.enable_thinking       = false;
        try {
            compact_think = string_ends_with(common_chat_template_generation_prompt(tmpl, probe), "<think></think>");
        } catch (const std::exception &) {
            // a template that cannot render without thinking keeps the default layout
        }
    }

    if (supports_reasoning) {
        data.thinking_start_tag = "<think>";
        // Support both </think> and <tool_call> as reasoning end sequences.
        // The newline variant comes first so it is included in the forced message
        // <function= is omitted, as it is a workaround for Qwen3-Coder which is not a thinking model
        data.thinking_end_tags = { "\n</think>", "</think>", "<tool_call>" };
        if (compact_think) {
            data.thinking_end_tags = { "</think>", "<tool_call>" };
        }
        data.preserved_tokens.insert(data.preserved_tokens.end(), { "<think>", "</think>" });
    }

    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, "<|im_start|>assistant"             },
        { COMMON_CHAT_ROLE_TOOL,      "<|im_start|>user\n<tool_response>" }, // Qwen3-Coder, Qwen3.5, Nemotron Nano 3
        { COMMON_CHAT_ROLE_TOOL,      "<|im_start|>tool_response"         }, // StepFun-3.5-Flash
        { COMMON_CHAT_ROLE_TOOL,      "<|im_start|>tool\n"                }, // Qwen4
        { COMMON_CHAT_ROLE_USER,      "<|im_start|>user"                  },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|im_start|>system"                },
    };

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = inputs.json_schema.is_object() && !inputs.json_schema.empty();
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    auto include_grammar     = has_response_format || (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE);
    const bool json_string_args   = tmpl.source().find("llama.cpp:xml-string-args=json") != std::string::npos;
    // Tool-call wire format: explicit extra_context wins, then the template's
    // own declaration (llama.cpp:tool-call-format=json), then the XML default.
    const std::string tool_call_format =
        inputs.extra_context.is_object() &&
        inputs.extra_context.contains("tool_call_format") &&
        inputs.extra_context.at("tool_call_format").is_string()
            ? inputs.extra_context.at("tool_call_format").get<std::string>()
            : tmpl.source().find("llama.cpp:tool-call-format=json") != std::string::npos
                ? "json"
                : "auto";
    const bool json_tool_calls = tool_call_format == "json";

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt = GEN_PREFIX;
        if (supports_reasoning) {
            data.generation_prompt += (compact_think ? "<think>" : "<think>\n") + msg.reasoning_content;
            if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
                data.generation_prompt += compact_think ? "</think>" : "\n</think>\n\n";
            }
        }
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += msg.render_content();
        }

        data.prompt.append(data.generation_prompt);
    }

    data.parser = build_chat_peg_parser(inputs.specials, [&](common_chat_peg_builder & p) {
        auto generation_prompt = p.literal(GEN_PREFIX);

        // The template strips the newline before </think>, so leave it out of the reasoning
        auto think_end   = (p.literal("\n") + p.token("</think>")) | p.token("</think>");
        auto think_body  = p.until(think_end | p.token("<tool_call>"));
        auto think_close = think_end | p.peek(p.token("<tool_call>"));

        auto reasoning_extracted = p.optional(p.token("<think>") + p.space() + p.reasoning(think_body) + think_close);
        auto reasoning_skipped   = p.optional(p.token("<think>") + p.space() + think_body + think_close);

        auto reasoning = p.eps();
        if (supports_reasoning && extract_reasoning) {
            reasoning = reasoning_extracted;
        }

        // Response format parser
        if (has_response_format) {
            // The answer must be bare JSON, so the think block is consumed even when it is not extracted
            if (supports_reasoning && !extract_reasoning) {
                reasoning = reasoning_skipped;
            }
            return generation_prompt + (reasoning << p.content(p.schema(p.json(), "response-format", inputs.json_schema)));
        }

        // Tool call parser
        if (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
            if (json_tool_calls) {
                auto json_tool_choice = p.choice();
                common_chat_foreach_tool(inputs.tools, inputs.tool_choice, [&](size_t, const json & tool) {
                    const auto & function   = tool.at("function");
                    const std::string name  = function.at("name");
                    auto parameters = function.contains("parameters")
                        ? function.at("parameters")
                        : json::object();

                    auto json_call = p.tool(
                        p.tool_open(p.literal("{")) + p.space() +
                        p.literal("\"name\"") + p.space() + p.literal(":") + p.space() +
                        p.literal("\"") + p.tool_name(p.literal(name)) + p.literal("\"") +
                        p.space() + p.literal(",") + p.space() +
                        p.literal("\"arguments\"") + p.space() + p.literal(":") + p.space() +
                        p.tool_args(p.schema(p.json(), "tool-" + name + "-schema", parameters)) +
                        p.space() + p.tool_close(p.literal("}")));

                    json_tool_choice |= p.rule("tool-" + name, json_call);
                });

                auto json_body = p.literal("\n") + json_tool_choice + p.literal("\n</tool_call>") + p.space();
                auto json_start = p.token("<tool_call>");
                p.rule("json-tool-call", json_start + json_body);

                const int min_calls = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED ? 1 : 0;
                auto more = inputs.parallel_tool_calls ? p.zero_or_more(p.ref("json-tool-call")) : p.eps();
                auto tool_calls = p.repeat(p.trigger_rule("tool-call-root", json_start, json_body + more), min_calls, 1);

                return generation_prompt +
                       (reasoning << p.content(p.until("<tool_call>")) << tool_calls);
            }

            auto arg_close  = p.tool_arg_close(p.literal("\n</parameter>\n"));
            // The model may write an empty string with a single "\n"
            auto arg_lead   = p.gbnf(p.peek(p.literal("\n</parameter>\n")) | p.literal("\n") | p.eps(), "");
            auto arg_string = p.rule("xml-arg-string",
                arg_lead + p.through(p.tool_arg_string_value(p.until("\n</parameter>\n")), arg_close));

            auto min_calls = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED ? 1 : 0;

            auto more       = inputs.parallel_tool_calls ? p.zero_or_more(p.ref("tool-call")) : p.eps();
            auto starts     = p.token("<tool_call>");
            auto tool_calls = p.choice();

            auto tool_choice = p.choice();
            common_chat_foreach_tool(inputs.tools, inputs.tool_choice, [&](size_t tool_index, const json & tool) {
                const auto & function = tool.at("function");
                std::string  name     = function.at("name");

                std::vector<common_peg_parser> required_args;
                std::vector<common_peg_parser> optional_args;

                foreach_parameter(function, [&](size_t param_index, const common_chat_schema_property & param, const common_chat_schema_document_ptr & doc) {
                    auto rule_name = "tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index);

                    auto arg_open = p.tool_arg_open("<parameter=" + p.tool_arg_name(p.literal(param.name)) + ">");

                    auto types = param.schema->value_types();

                    // Preserve the legacy raw-string parser exactly unless the selected
                    // template explicitly uses JSON string literals inside XML parameters.
                    auto arg_value = p.eps();
                    if (!types.has(common_chat_schema::TYPE_STRING)) {
                        arg_value = p.literal("\n") + p.tool_arg_json_value(p.schema(p.json(), rule_name + "-schema", doc, *param.schema)) + arg_close;
                    } else if (types.is_only(common_chat_schema::TYPE_STRING) && !json_string_args) {
                        arg_value = arg_string;
                    } else if (types.is_only(common_chat_schema::TYPE_STRING)) {
                        arg_value = p.literal("\n") + p.tool_arg_json_value(p.schema(p.json(), rule_name + "-schema", doc, *param.schema)) + arg_close;
                    } else {
                        // The string alternative accepts any text, so the grammar only keeps the raw string
                        // rule. The parser still tries the JSON alternatives first to type the value.
                        auto json_value = p.choice();
                        if (types.has(common_chat_schema::TYPE_OBJECT)) {
                            json_value |= p.json_object();
                        }
                        if (types.has(common_chat_schema::TYPE_ARRAY)) {
                            json_value |= p.json_array();
                        }
                        if (types.has(common_chat_schema::TYPE_NUMBER) || types.has(common_chat_schema::TYPE_INTEGER)) {
                            json_value |= p.json_number();
                        }
                        if (types.has(common_chat_schema::TYPE_BOOLEAN)) {
                            json_value |= p.json_bool();
                        }
                        if (types.has(common_chat_schema::TYPE_NULL)) {
                            json_value |= p.json_null();
                        }
                        arg_value = p.gbnf(p.atomic(p.literal("\n") + p.tool_arg_json_value(json_value) + arg_close) | arg_string, "xml-arg-string");
                    }

                    auto arg_rule = p.rule(rule_name, p.tool_arg(arg_open + arg_value));

                    (param.required ? required_args : optional_args).push_back(arg_rule);
                });

                // Accept required arguments in any order, as Qwen does not always adhere to the
                // order provided.
                auto args = p.permute("tool-" + std::to_string(tool_index) + "-args", required_args);
                if (!optional_args.empty()) {
                    args = args + p.zero_or_more(p.choice(optional_args));
                }

                auto opener = p.tool_open("<function=" + p.tool_name(p.literal(name)) + ">");
                auto body   = p.literal("\n") + p.tool_args(args) + p.tool_close(p.literal("</function>\n"));

                tool_choice |= p.rule("tool-" + std::to_string(tool_index), p.tool(opener + body));

                if (is_qwen3_coder) {
                    // Qwen3-Coder models sometimes omit <tool_call>, so the full <function=name> opener is also a trigger.
                    // Do not trigger on <function alone, it occurs in normal content, e.g. #include <functional>.
                    tool_calls |= p.trigger_rule("tool-calls-" + std::to_string(tool_index), opener, body + p.token("</tool_call>") + p.space() + more);
                    starts     |= opener;
                }
            });

            auto tool_call_body = tool_choice + p.token("</tool_call>") + p.space();
            p.rule("tool-call", p.token("<tool_call>") + p.literal("\n") + tool_call_body);

            tool_calls |= p.trigger_rule("tool-calls", p.token("<tool_call>"), p.literal("\n") + tool_call_body + more);

            // The templates separate content from the tool calls with one or two newlines,
            // stop the content before them
            auto content_end = (p.literal("\n\n") + starts) | (p.literal("\n") + starts) | starts;

            return generation_prompt + (reasoning << p.content(p.until(content_end)) << p.repeat(tool_calls, min_calls, 1));
        }

        // Content only parser
        return generation_prompt + (reasoning << p.content(p.rest()));
    });

    if (include_grammar) {
        // The grammar scans for the triggers itself, so the sampler runs it from the first token
        data.grammar_lazy = false;
        data.grammar = build_grammar([&](const common_grammar_builder & builder) {
            data.parser.build_grammar(builder, !has_response_format && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO);
        });
    }

    return data;
}

} // namespace

std::unique_ptr<common_chat_dialect> common_chat_dialect_qwen3_coder(const common_chat_template & tmpl) {
    const auto & src = tmpl.source();
    // Qwen3-Coder XML tool calls, also used by Nemotron Nano 3, Qwen3.5 and StepFun-3.5-Flash
    if (src.find("<tool_call>") != std::string::npos &&
        src.find("<function=") != std::string::npos &&
        src.find("<parameter=") != std::string::npos &&
        // Exclude models that don't use \n between tags
        src.find("'<tool_call><function=' ~ tool_call.name ~ '>'") == std::string::npos) {
        return std::make_unique<qwen3_coder_dialect>();
    }
    return nullptr;
}
