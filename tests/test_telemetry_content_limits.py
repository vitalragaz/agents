from __future__ import annotations

import json
from collections.abc import Iterator

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from livekit.agents import llm
from livekit.agents.telemetry import gen_ai, pii, set_tracer_provider, trace_types, tracer
from livekit.agents.voice.generation import perform_llm_inference
from livekit.agents.voice.io import ModelSettings

pytestmark = [pytest.mark.unit, pytest.mark.no_concurrent]


@pytest.fixture(autouse=True)
def capture_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gen_ai, "_capture_content", True)
    monkeypatch.setattr(gen_ai, "_capture_system_instructions", True)
    monkeypatch.setattr(gen_ai, "_max_input_messages", 0)


@pytest.fixture
def exporter(request: pytest.FixtureRequest) -> Iterator[InMemorySpanExporter]:
    original = tracer._tracer_provider
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    set_tracer_provider(provider, allow_pii=getattr(request, "param", True))
    try:
        yield exporter
    finally:
        set_tracer_provider(original)
        provider.shutdown()


@pytest.mark.parametrize("count", [0, 1, 3, 4, 5])
@pytest.mark.parametrize("limit", [0, 1, 4])
def test_limits_keep_short_histories_and_report_drops(
    exporter: InMemorySpanExporter, count: int, limit: int
) -> None:
    gen_ai.set_max_input_messages(limit)
    messages = [
        {"role": "user", "parts": [{"type": "text", "content": str(i)}]} for i in range(count)
    ]
    original = json.dumps(messages)
    with tracer.start_as_current_span("request") as span:
        gen_ai.set_content_attributes(span, input_messages=messages)
    [span] = exporter.get_finished_spans()
    attrs = span.attributes
    assert json.loads(attrs.get("gen_ai.input.messages", "[]")) == (
        messages[-limit:] if limit else messages
    )
    assert json.dumps(messages) == original
    dropped = max(0, count - limit) if limit else 0
    assert attrs.get("lk.gen_ai.input.messages_dropped", 0) == dropped
    if not dropped:
        assert "lk.gen_ai.input.messages_dropped" not in attrs


def test_negative_limit_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        gen_ai.set_max_input_messages(-1)


@pytest.mark.parametrize("exporter", [True, False], indirect=True)
@pytest.mark.parametrize("control", ["content", "instructions", "history"])
def test_export_controls_cover_legacy_payloads_before_pii_restore(
    exporter: InMemorySpanExporter, control: str
) -> None:
    if control == "content":
        gen_ai.set_capture_content(False)
    elif control == "instructions":
        gen_ai.set_capture_system_instructions(False)
    else:
        gen_ai.set_max_input_messages(1)
    messages = gen_ai.to_speech_messages("older", role="user") + gen_ai.to_speech_messages(
        "latest", role="user"
    )
    attributes = {
        trace_types.ATTR_CHAT_CTX: "full history and instructions",
        trace_types.ATTR_INSTRUCTIONS: "instructions",
        trace_types.ATTR_GEN_AI_SYSTEM_INSTRUCTIONS: '[{"type":"text","content":"instructions"}]',
        trace_types.ATTR_GEN_AI_INPUT_MESSAGES: json.dumps(messages),
        trace_types.ATTR_GEN_AI_OUTPUT_MESSAGES: json.dumps(messages[-1:]),
        trace_types.ATTR_RESPONSE_TEXT: "response",
        trace_types.ATTR_FUNCTION_TOOL_ARGS: "arguments",
        trace_types.ATTR_FUNCTION_TOOL_OUTPUT: "result",
        trace_types.ATTR_GEN_AI_TOOL_CALL_ARGUMENTS: "arguments",
        trace_types.ATTR_GEN_AI_TOOL_CALL_RESULT: "result",
        "gen_ai.usage.input_tokens": 42,
    }
    with tracer.start_as_current_span("request", attributes=attributes) as span:
        span.add_event("custom", attributes)
        span.add_event(trace_types.EVENT_GEN_AI_USER_MESSAGE, {"content": "old event"})
    [span] = exporter.get_finished_spans()
    restored = pii.restore_pii(span)
    assert trace_types.ATTR_CHAT_CTX not in restored.attributes
    assert restored.attributes["gen_ai.usage.input_tokens"] == 42
    assert [event.name for event in restored.events] == ["custom"]
    for attrs in [restored.attributes, restored.events[0].attributes]:
        assert trace_types.ATTR_CHAT_CTX not in attrs
        if control == "content":
            assert attrs == {"gen_ai.usage.input_tokens": 42}
        elif control == "instructions":
            assert trace_types.ATTR_INSTRUCTIONS not in attrs
            assert trace_types.ATTR_GEN_AI_SYSTEM_INSTRUCTIONS not in attrs
            assert json.loads(attrs[trace_types.ATTR_GEN_AI_INPUT_MESSAGES]) == messages
        else:
            assert json.loads(attrs[trace_types.ATTR_GEN_AI_INPUT_MESSAGES]) == messages[-1:]
            assert attrs[trace_types.ATTR_GEN_AI_INPUT_MESSAGES_DROPPED] == 1


async def test_export_limits_do_not_change_the_model_request(
    exporter: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    gen_ai.set_capture_system_instructions(False)
    gen_ai.set_max_input_messages(1)
    ctx = llm.ChatContext.empty()
    ctx.add_message(role="system", content="instructions")
    ctx.add_message(role="user", content="earlier")
    ctx.add_message(role="assistant", content="response")
    ctx.add_message(role="user", content="latest")
    original = ctx.items.copy()

    def node(chat_ctx: llm.ChatContext, tools: list[llm.Tool], settings: ModelSettings) -> str:
        assert chat_ctx.items == original
        return "answer"

    def forbid_legacy_payload(*args: object, **kwargs: object) -> None:
        raise AssertionError("legacy full-chat payload was constructed")

    monkeypatch.setattr(llm.ChatContext, "to_dict", forbid_legacy_payload)
    task, _ = perform_llm_inference(
        node=node, chat_ctx=ctx, tool_ctx=llm.ToolContext([]), model_settings=ModelSettings()
    )
    await task
    [span] = [span for span in exporter.get_finished_spans() if span.name == "llm_node"]
    assert trace_types.ATTR_CHAT_CTX not in span.attributes
    assert trace_types.ATTR_GEN_AI_SYSTEM_INSTRUCTIONS not in span.attributes
    assert json.loads(span.attributes[trace_types.ATTR_GEN_AI_INPUT_MESSAGES]) == [
        {"role": "user", "parts": [{"type": "text", "content": "latest"}]}
    ]
    assert ctx.items == original


def test_truncated_tool_result_keeps_its_identity(exporter: InMemorySpanExporter) -> None:
    gen_ai.set_max_input_messages(1)
    ctx = llm.ChatContext(
        [
            llm.FunctionCall(name="lookup", call_id="call_1", arguments="{}"),
            llm.FunctionCallOutput(name="lookup", call_id="call_1", output="found", is_error=False),
        ]
    )
    with tracer.start_as_current_span("request") as span:
        gen_ai.set_content_attributes(span, input_messages=gen_ai.to_input_messages(ctx))
    [span] = exporter.get_finished_spans()
    assert json.loads(span.attributes["gen_ai.input.messages"]) == [
        {
            "role": "tool",
            "parts": [
                {
                    "type": "tool_call_response",
                    "id": "call_1",
                    "name": "lookup",
                    "response": "found",
                }
            ],
        }
    ]
    assert span.attributes["lk.gen_ai.input.messages_dropped"] == 1
