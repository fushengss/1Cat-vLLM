// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Architecture/family hint precedence unit tests.

use std::time::Instant;

use serde_json::json;

use crate::chat_template::{
    ChatTemplateRenderer, RenderOptions, TemplateFamily, TemplateFunctionCall, TemplateMessage,
    TemplateToolCall,
};
use crate::parsers::{ParserFamily, ReasoningStyle, ToolParserKind};
use crate::resolve_arch_family_hint;

#[test]
fn known_architectures_ignore_conflicting_served_aliases() {
    let cases = [
        // Qwen3.8-27B / Qwen3.5 / Qwen2.5 under adversarial DeepSeek / Gemma / Inkling / Qwen4 aliases
        (
            "qwen35_dense",
            "Qwen3_5ForConditionalGeneration",
            "qwen3_5",
            "deepseek-flash",
            TemplateFamily::QwenChatMl,
            ParserFamily::Qwen,
            ToolParserKind::HermesQwen,
        ),
        (
            "qwen35_dense",
            "Qwen3_5ForConditionalGeneration",
            "qwen3_5",
            "deepseek-v4.1",
            TemplateFamily::QwenChatMl,
            ParserFamily::Qwen,
            ToolParserKind::HermesQwen,
        ),
        (
            "qwen35_dense",
            "Qwen3_5ForConditionalGeneration",
            "qwen3_5",
            "rsi-qwen",
            TemplateFamily::QwenChatMl,
            ParserFamily::Qwen,
            ToolParserKind::HermesQwen,
        ),
        (
            "qwen35_dense",
            "Qwen2ForCausalLM",
            "qwen2",
            "gemma-4-compat",
            TemplateFamily::QwenChatMl,
            ParserFamily::Qwen,
            ToolParserKind::HermesQwen,
        ),
        (
            "qwen35_dense",
            "Qwen3_5ForConditionalGeneration",
            "qwen3_5",
            "qwen4-compat",
            TemplateFamily::QwenChatMl,
            ParserFamily::Qwen,
            ToolParserKind::HermesQwen,
        ),
        // Qwen4 MoE under DeepSeek / Qwen3 aliases
        (
            "qwen4_moe",
            "Qwen4MoeForConditionalGeneration",
            "qwen4_moe",
            "deepseek-flash",
            TemplateFamily::Qwen4,
            ParserFamily::Qwen4,
            ToolParserKind::HermesQwen,
        ),
        // Real DeepSeek-V4.1 under Qwen / neutral / Claude aliases
        (
            "deepseek_v41",
            "DeepseekV41ForCausalLM",
            "deepseek_v41",
            "rsi-qwen",
            TemplateFamily::DeepSeekV41,
            ParserFamily::DeepSeekV41,
            ToolParserKind::DeepSeekV41,
        ),
        (
            "deepseek_v41",
            "DSparkDeepseekV41ForCausalLM",
            "deepseek_v41_text",
            "claude-sonnet-4-5",
            TemplateFamily::DeepSeekV41,
            ParserFamily::DeepSeekV41,
            ToolParserKind::DeepSeekV41,
        ),
        // Real DeepSeek-V3 / V3.2 under Qwen / V4.1 aliases
        (
            "deepseek_v41",
            "DeepseekV3ForCausalLM",
            "deepseek_v3",
            "rsi-qwen",
            TemplateFamily::DeepSeekV32,
            ParserFamily::DeepSeekV32,
            ToolParserKind::DeepSeekV32V4,
        ),
        (
            "deepseek_v41",
            "DeepseekV3ForCausalLM",
            "deepseek_v32",
            "deepseek-v4.1",
            TemplateFamily::DeepSeekV32,
            ParserFamily::DeepSeekV32,
            ToolParserKind::DeepSeekV32V4,
        ),
        // Gemma4 / Inkling2 / Llama3 under DeepSeek alias
        (
            "gemma4",
            "Gemma4ForConditionalGeneration",
            "gemma4",
            "deepseek-flash",
            TemplateFamily::Gemma4,
            ParserFamily::Gemma4,
            ToolParserKind::Gemma4,
        ),
        (
            "inkling2",
            "Inkling2LoopForConditionalGeneration",
            "inkling2_loop",
            "deepseek-flash",
            TemplateFamily::Inkling2,
            ParserFamily::Inkling2,
            ToolParserKind::Inkling2,
        ),
        (
            "qwen35_dense",
            "LlamaForCausalLM",
            "llama",
            "deepseek-flash",
            TemplateFamily::Llama3,
            ParserFamily::Generic,
            ToolParserKind::HermesQwen,
        ),
        // Unknown architecture falls back cleanly to served_name
        (
            "qwen35_dense",
            "CustomForCausalLM",
            "custom",
            "deepseek-v4.1",
            TemplateFamily::DeepSeekV41,
            ParserFamily::DeepSeekV41,
            ToolParserKind::DeepSeekV41,
        ),
        (
            "qwen35_dense",
            "CustomForCausalLM",
            "custom",
            "deepseek-flash",
            TemplateFamily::DeepSeekV32,
            ParserFamily::DeepSeekV32,
            ToolParserKind::DeepSeekV32V4,
        ),
        (
            "qwen35_dense",
            "CustomForCausalLM",
            "custom",
            "claude-v4.1",
            TemplateFamily::QwenChatMl,
            ParserFamily::Generic,
            ToolParserKind::HermesQwen,
        ),
    ];

    for (fam, arch, mtype, alias, exp_tpl, exp_parser, exp_tool) in cases {
        let hint = resolve_arch_family_hint(fam, arch, mtype);
        let tpl = TemplateFamily::detect(hint, alias);
        let parser = ParserFamily::detect(hint, alias);
        assert_eq!(
            tpl, exp_tpl,
            "template mismatch for ({fam}, {arch}, {mtype}, alias={alias}) hint={hint}"
        );
        assert_eq!(
            parser, exp_parser,
            "parser mismatch for ({fam}, {arch}, {mtype}, alias={alias}) hint={hint}"
        );
        assert_eq!(
            parser.tool_parser_kind(),
            exp_tool,
            "tool parser mismatch for ({fam}, {arch}, {mtype}, alias={alias})"
        );
        if matches!(
            parser,
            ParserFamily::DeepSeekV41 | ParserFamily::DeepSeekV32
        ) {
            assert_eq!(
                parser.reasoning_style(),
                ReasoningStyle::ThinkTag {
                    allow_implicit_tool_end: false
                }
            );
        }
    }
}

#[test]
fn deepseek_v41_official_jinja_fastpaths_600_turn_agent_history_in_linear_time() {
    // Minimal faithful reproduction of DeepSeek-V4.1's HF `chat_template.jinja` containing
    // the `mns.list = mns.list[:-1] + ...` and `sns.list = sns.list + ...` sequence-merge
    // pattern that triggers O(N^2..N^3) lazy `MergeSeq` traversal in `minijinja`.
    let official_like_v41_jinja = r#"
{%- set DSML = "｜DSML｜" -%}
{%- set mns = namespace(list=[]) -%}
{%- for msg in messages -%}
    {%- set prev = mns.list[-1] if mns.list else none -%}
    {%- if msg.role == "tool" -%}
        {%- set tblock = {"type": "tool_result", "tool_use_id": msg.get("tool_call_id", ""), "content": msg.get("content") or ""} -%}
        {%- if prev is not none and prev.role == "user" -%}
            {%- set mns.list = mns.list[:-1] + [dict(prev, content_blocks=prev.content_blocks + [tblock])] -%}
        {%- else -%}
            {%- set mns.list = mns.list + [{"role": "user", "content_blocks": [tblock]}] -%}
        {%- endif -%}
    {%- else -%}
        {%- set mns.list = mns.list + [msg] -%}
    {%- endif -%}
{%- endfor -%}
{{- "<｜begin▁of▁sentence｜>" -}}
{%- for m in mns.list -%}
    {%- if m.role == "user" and m.get("content_blocks") -%}
        {{- "<｜User｜>" -}}
        {%- for b in m.content_blocks -%}{{- "<tool_result>" ~ b.content ~ "</tool_result>" -}}{%- endfor -%}
    {%- endif -%}
{%- endfor -%}
"#;
    let renderer = ChatTemplateRenderer::from_template_str(
        Some(official_like_v41_jinja),
        "",
        "",
        TemplateFamily::DeepSeekV41,
    );
    assert!(renderer.has_hf_template());

    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }
        }
    })];
    let mut msgs = Vec::with_capacity(602);
    msgs.push(TemplateMessage::simple("system", "You are an agent."));
    msgs.push(TemplateMessage::simple("user", "Inspect 300 files."));
    for step in 0..300usize {
        let cid = format!("call_{step}");
        let mut asst = TemplateMessage::simple("assistant", "");
        asst.reasoning_content = Some(format!("Reading file {step}."));
        asst.tool_calls = Some(vec![TemplateToolCall {
            id: cid.clone(),
            kind: "function".to_string(),
            function: TemplateFunctionCall {
                name: "read_file".to_string(),
                arguments: json!({"path": format!("/src/mod_{step}.rs")}),
            },
        }]);
        let mut tool = TemplateMessage::simple("tool", format!("fn f_{step}() {{}}"));
        tool.tool_call_id = Some(cid);
        msgs.push(asst);
        msgs.push(tool);
    }

    let t0 = Instant::now();
    let rendered = renderer.render(
        &msgs,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(true),
            reasoning_effort: Some("high"),
            tools: Some(&tools),
            extra_kwargs: None,
        },
    );
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_millis() < 100,
        "602-message DeepSeek-V4.1 render took {:?} (expected < 100ms native O(N))",
        elapsed
    );
    assert!(
        rendered
            .text
            .starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75")
    );
    assert!(rendered.text.contains("<｜DSML｜ calls>"));
    assert!(
        rendered
            .text
            .contains("<tool_result>fn f_299() {}</tool_result>")
    );
    assert!(rendered.text.ends_with("<｜Assistant｜><think>"));
    assert!(rendered.implicit_thinking);
}
