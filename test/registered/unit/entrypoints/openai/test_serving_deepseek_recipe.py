import asyncio
import json
import re
import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"


def _tokenizer_file():
    """The V4.1 tokenizer; only outside CI does an unreachable Hub skip the test."""
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(MODEL, "tokenizer.json", revision=REVISION)
    except Exception as error:  # noqa: BLE001
        if is_in_ci():
            raise
        raise unittest.SkipTest(f"the tokenizer is not available: {error}")


def _serving(
    test, tokenizer, *, is_multimodal=False, handler=None, engine=None, **server_args
):
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs

    reset_context()
    test.addCleanup(reset_context)
    args = ServerArgs(
        model_path="dummy",
        reasoning_parser="deepseek-v41",
        tool_call_parser="deepseekv41",
        **server_args,
    )
    publish(args, role="tokenizer")
    manager = SimpleNamespace(
        model_path="dummy",
        served_model_name="dummy",
        server_args=args,
        tokenizer=tokenizer,
        model_config=SimpleNamespace(
            is_multimodal=is_multimodal,
            vocab_size=len(tokenizer),
            context_len=131072,
            hf_config=SimpleNamespace(
                model_type="deepseek_v41",
                architectures=["DeepseekV41ForCausalLM"],
                to_dict=lambda: {},
            ),
            get_default_sampling_params=lambda: {},
        ),
        config_value=lambda name: getattr(args, name),
        lora_registry=None,
        generate_request=engine,
        create_abort_task=lambda request: None,
    )
    template_manager = SimpleNamespace(
        chat_template_name=None,
        jinja_template_content_format=None,
        reasoning_config=None,
        force_reasoning=False,
        python_chat_template=None,
        jinja_template_may_reorder_tool_results=False,
    )
    return (handler or OpenAIServingChat)(manager, template_manager)


class TestAdapterRegistry(CustomTestCase):
    def _context(self, spec, tokenizer=None, default_kwargs=None):
        from sglang.srt.entrypoints.openai import chat_encoding_adapters as registry

        return registry.ChatEncodingAdapterContext(
            chat_encoding_spec=spec,
            tokenizer=tokenizer,
            reasoning_parser=None,
            tool_call_parser=None,
            chat_hooks=registry.ChatOutputHooks(
                thinking_requested=lambda request: False,
                tool_call_parsing_active=lambda request: False,
                history_tool_calls_count=lambda request: 0,
                tool_call_id=lambda item, index: "",
            ),
            hf_config=SimpleNamespace(
                model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"]
            ),
            model_path="",
            revision=None,
            default_chat_template_kwargs=default_kwargs,
        )

    def _fast_tokenizer(self):
        from tokenizers import Tokenizer

        return SimpleNamespace(backend_tokenizer=Tokenizer.from_file(_tokenizer_file()))

    def test_bad_default_effort_fails_startup(self):
        from sglang.srt.entrypoints.openai import chat_encoding_adapters as registry

        tokenizer = self._fast_tokenizer()
        for spec, effort in (("dsv41", "extreme"), ("dsv4", 60)):
            with self.subTest(spec=spec, effort=effort), self.assertRaises(ValueError):
                registry.build_chat_encoding_adapter(
                    self._context(
                        spec,
                        tokenizer=tokenizer,
                        default_kwargs={"reasoning_effort": effort},
                    )
                )

    def test_only_v41_loads_tools_mid_conversation(self):
        """V4 renders deferred tools up front, so only V4.1 encodes natively."""
        from sglang.srt.entrypoints.openai import chat_encoding_adapters as registry

        tokenizer = self._fast_tokenizer()
        for spec, native in (("dsv4", False), ("dsv41", True)):
            with self.subTest(spec=spec):
                adapter = registry.build_chat_encoding_adapter(
                    self._context(spec, tokenizer=tokenizer)
                )
                self.assertEqual(adapter.native_encoder is adapter, native)

    def test_no_tokenizer_builds_no_adapter(self):
        """--skip-tokenizer-init servers start, with no chat prompts to encode."""
        from sglang.srt.entrypoints.openai import chat_encoding_adapters as registry

        for spec in ("dsv4", "dsv41"):
            with self.subTest(spec=spec):
                self.assertIsNone(
                    registry.build_chat_encoding_adapter(self._context(spec))
                )

    def test_tool_dumps_render_as_the_client_sent_them(self):
        from sglang.srt.entrypoints.openai import chat_encoding_adapters as registry
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        adapter = registry.build_chat_encoding_adapter(
            self._context("dsv41", tokenizer=self._fast_tokenizer())
        )
        # The handler's tool dumps carry None for unset fields.
        tool = {
            "type": "function",
            "function": {
                "name": "f",
                "description": "d",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        dumped = {
            "type": "function",
            "function": {**tool["function"], "strict": None},
            "defer_loading": None,
        }
        request = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}])
        self.assertEqual(
            adapter.encode_messages(
                messages=[],
                request=request,
                tools=[dumped],
                thinking=False,
                image_data=[],
            ),
            adapter.encode_messages(
                messages=[],
                request=request,
                tools=[tool],
                thinking=False,
                image_data=[],
            ),
        )


class TestHandlerRequestSemantics(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from transformers import PreTrainedTokenizerFast

        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_file=_tokenizer_file())

    def _token(self, token):
        return self.tokenizer.convert_tokens_to_ids(token)

    def _prompt(self, chat, **fields):
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "hi"}], **fields
        )
        return chat._process_messages(request, False)

    def test_thinking_defaults_off(self):
        chat = _serving(self, self.tokenizer)
        default = self._prompt(chat)
        self.assertEqual(default.prompt_ids[-1], self._token("</think>"))
        self.assertFalse(default.require_reasoning)
        thinking = self._prompt(chat, chat_template_kwargs={"thinking": True})
        self.assertEqual(thinking.prompt_ids[-1], self._token("<think>"))
        self.assertTrue(thinking.require_reasoning)

    def test_request_effort_wins_over_the_server_default(self):
        thinking = {"chat_template_kwargs": {"thinking": True}}
        plain = _serving(self, self.tokenizer)
        low = self._prompt(plain, reasoning_effort="low", **thinking).prompt_ids
        self.assertNotEqual(
            low, self._prompt(plain, reasoning_effort="max", **thinking).prompt_ids
        )
        chat = _serving(
            self,
            self.tokenizer,
            default_chat_template_kwargs={"reasoning_effort": "max"},
        )
        self.assertEqual(
            self._prompt(chat, reasoning_effort="low", **thinking).prompt_ids, low
        )

    def test_trailing_assistant_follows_sglang_rules(self):
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        chat = _serving(self, self.tokenizer)

        def prompt(messages, **fields):
            request = ChatCompletionRequest(messages=messages, **fields)
            return chat._process_messages(request, False).prompt_ids

        answer = {"role": "assistant", "content": "Hel"}
        # Without continue_final_message the trailing turn becomes a user turn.
        self.assertEqual(
            prompt([{"role": "user", "content": "hi"}, answer]),
            prompt(
                [{"role": "user", "content": "hi"}, {"role": "user", "content": "Hel"}]
            ),
        )
        # A null content is "", and the trailing turn's tool calls are discarded.
        hi, empty = (
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": ""},
        )
        call = {"id": "a", "type": "function", "function": {"name": "f"}}
        calling = {"role": "assistant", "content": None, "tool_calls": [call]}
        for fields in ({}, {"continue_final_message": True}):
            self.assertEqual(
                prompt([hi, calling], **fields), prompt([hi, empty], **fields)
            )
        call["function"]["arguments"] = "{}"
        result = {"role": "tool", "tool_call_id": "a"}
        self.assertEqual(
            prompt([hi, calling, {**result, "content": None}]),
            prompt([hi, calling, {**result, "content": ""}]),
        )
        # A task renders its own tail; the continued prefix follows it.
        self.assertEqual(
            prompt(
                [{"role": "user", "content": "hi"}, answer],
                task="title",
                continue_final_message=True,
            ),
            prompt([{"role": "user", "content": "hi"}], task="title")
            + self.tokenizer.encode("Hel", add_special_tokens=False),
        )

    def test_tool_result_images_follow_prompt_order(self):
        """Out-of-order tool results render in call order; their images must follow."""
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        chat = _serving(self, self.tokenizer, is_multimodal=True)
        names = ("a", "b")
        urls = {name: f"https://example.com/{name}.png" for name in names}
        calls = [
            {
                "id": name,
                "type": "function",
                "function": {"name": name, "arguments": "{}"},
            }
            for name in names
        ]
        results = [
            {
                "role": "tool",
                "tool_call_id": name,
                "content": [
                    {"type": "text", "text": f"result {name}"},
                    {"type": "image_url", "image_url": {"url": urls[name]}},
                ],
            }
            for name in reversed(names)
        ]
        request = ChatCompletionRequest(
            messages=[
                {"role": "user", "content": "both?"},
                {"role": "assistant", "content": "", "tool_calls": calls},
                *results,
            ],
            tools=[
                {
                    "type": "function",
                    "function": {"name": name, "parameters": {"type": "object"}},
                }
                for name in names
            ],
        )
        processed = chat._process_messages(request, True)
        prompt = self.tokenizer.decode(processed.prompt_ids)
        self.assertLess(prompt.index("result a"), prompt.index("result b"))
        self.assertEqual(
            [image.url for image in processed.image_data], [urls["a"], urls["b"]]
        )

    def test_request_reaches_the_engine_with_sglang_semantics(self):
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        chat = _serving(self, self.tokenizer)
        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.0,
            chat_template_kwargs={"thinking": True, "reasoning_effort": 30},
        )
        adapted, _ = chat._convert_to_internal_request(request)
        self.assertEqual(adapted.sampling_params["temperature"], 0.0)
        self.assertIsNone(adapted.sampling_params["max_new_tokens"])
        self.assertIn(
            "Reasoning Effort: 30 (range 1-100",
            self.tokenizer.decode(adapted.input_ids),
        )
        # A numeric string budget is the number it spells.
        for effort in ("30", "0.3"):
            request.chat_template_kwargs["reasoning_effort"] = effort
            adapted, _ = chat._convert_to_internal_request(request)
            text = self.tokenizer.decode(adapted.input_ids)
            self.assertIn("Reasoning Effort: 30 (range 1-100", text)
        titled = self._prompt(chat, task="title").prompt_ids
        self.assertEqual(titled[-1], self._token("<｜title｜>"))

    def _parse(self, chat, text, *, matched=None, **fields):
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        eos = self._token("<｜end▁of▁sentence｜>")
        request = ChatCompletionRequest(
            messages=fields.pop("messages", [{"role": "user", "content": "hi"}]),
            **fields,
        )
        output_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if matched is None:
            output_ids.append(eos)
        reasoning, content, tool_calls, _ = chat._encoding_output().parse_chat_response(
            request=request,
            output_ids=output_ids,
            finish_reason={"type": "stop", "matched": matched or eos},
        )
        return reasoning, content, tool_calls

    def test_output_parsing_starts_where_the_prompt_ends(self):
        chat = _serving(self, self.tokenizer)
        thinking = {"chat_template_kwargs": {"thinking": True}}
        answer = "Let me think.</think>Hello"
        self.assertEqual(
            self._parse(chat, answer, **thinking)[:2], ("Let me think.", "Hello")
        )
        # Thinking is off by default and a task replaces the thinking header,
        # so the output is all answer.
        self.assertIsNone(self._parse(chat, answer)[0])
        self.assertEqual(
            self._parse(chat, "A title", task="title", **thinking)[:2],
            (None, "A title"),
        )
        continued = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Hello"},
        ]
        self.assertEqual(
            self._parse(
                chat,
                " world",
                messages=continued,
                continue_final_message=True,
                **thinking,
            )[:2],
            (None, " world"),
        )

    def test_streamed_tool_call(self):
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        chat = _serving(self, self.tokenizer)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }
        ]
        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "weather?"}], tools=tools
        )
        output_ids = self.tokenizer.encode(
            "Sure.\n\n<｜DSML｜ calls>\n"
            '<｜DSML｜ invoke name="get_weather">\n'
            '<｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            add_special_tokens=False,
        ) + [self._token("<｜end▁of▁sentence｜>")]
        finish = {"type": "stop", "matched": output_ids[-1]}
        parsers, has_tool_calls, calls = {}, {}, []
        for end in range(1, len(output_ids) + 1):
            last = end == len(output_ids)
            for chunk in chat._encoding_output().stream_chat_chunks(
                content={
                    "output_ids": output_ids[:end],
                    "meta_info": {
                        "id": "chat",
                        "completion_tokens": end,
                        "finish_reason": finish if last else None,
                    },
                },
                index=0,
                request=request,
                created=0,
                parser_dict=parsers,
                has_tool_calls=has_tool_calls,
                choice_logprobs=None,
                finish_reason_type="stop" if last else None,
                usage=None,
            ):
                delta = json.loads(chunk.removeprefix("data: "))["choices"][0]["delta"]
                calls += delta.get("tool_calls") or []
        self.assertTrue(has_tool_calls[0])
        # SGLang names the call; recipe streams its arguments.
        self.assertRegex(calls[0]["id"], r"^call_[0-9a-f]{24}$")
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(
            json.loads("".join(call["function"]["arguments"] for call in calls)),
            {"city": "Paris"},
        )

    def test_native_endpoints_parse_through_recipe(self):
        from sglang.srt.entrypoints.openai.chat_encoding_adapters import (
            native_text_parser,
        )
        from sglang.srt.entrypoints.openai.protocol import Tool

        chat = _serving(self, self.tokenizer)
        adapter = native_text_parser(
            "deepseek-v41",
            chat_encoding_spec=chat.chat_encoding_spec,
            adapter=chat.encoding_adapter,
        )
        # V4 output never opens with <think>; the text parsers left it unsplit.
        self.assertEqual(adapter.separate_reasoning_text("a</think>b"), ("a", "b"))
        call = (
            '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="f">\n'
            '<｜DSML｜ parameter name="x" string="true">1</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        )
        tool = Tool(type="function", function={"name": "f", "parameters": {}})
        text, (item,) = adapter.parse_function_call_text("Sure." + call, [tool])
        self.assertEqual(
            (text, item.name, item.parameters), ("Sure.", "f", '{"x": "1"}')
        )
        with self.assertRaises(ValueError):
            native_text_parser("deepseek-v41", chat_encoding_spec=None, adapter=None)


STRING = {"type": "string"}
SEARCH_DOCS_TOOL = {
    "name": "search_docs",
    "description": "Search",
    "input_schema": {"type": "object", "properties": {"q": STRING}},
}
TICKET_TOOL = {
    "name": "create_ticket",
    "description": "Ticket",
    "input_schema": {
        "type": "object",
        "properties": {"order": STRING},
        "required": ["order"],
    },
    "strict": True,
    "defer_loading": True,
}
# Deferred, and never loaded by the requests below.
LOOKUP_TOOL = {
    "name": "lookup_order",
    "description": "Lookup",
    "input_schema": {"type": "object", "properties": {"order": STRING}},
    "defer_loading": True,
}
ASK_TICKET = {"role": "user", "content": "Open a ticket for A-1"}
SAID = {"role": "assistant", "content": "Done"}
SEARCHED_DOCS = {
    "role": "assistant",
    "content": [{"type": "tool_use", "id": "t", "name": "search_docs", "input": {}}],
}


def _addition(tool):
    return {"role": "system", "content": [{"type": "tool_addition", "tool": tool}]}


ADD_TICKET = _addition({"type": "tool_reference", "name": "create_ticket"})
DEFINE_TICKET = _addition(
    {
        "type": "tool_definition",
        "definition": {k: v for k, v in TICKET_TOOL.items() if k != "defer_loading"},
    }
)


def _tool_result(content):
    block = {"type": "tool_result", "tool_use_id": "t", "content": content}
    return {"role": "user", "content": [block]}


def _invoke(name, **arguments):
    parameters = "".join(
        f'<｜DSML｜ parameter name="{key}" string="true">{value}</｜DSML｜ parameter>\n'
        for key, value in arguments.items()
    )
    return f'<｜DSML｜ invoke name="{name}">\n{parameters}</｜DSML｜ invoke>\n'


def _dsml_calls(*invokes):
    return "<｜DSML｜ calls>\n" + "".join(invokes) + "</｜DSML｜ calls>"


def _dsml_call(name, **arguments):
    return _dsml_calls(_invoke(name, **arguments))


def _schema_names(prompt):
    return " ".join(re.findall(r'^\{"name": "([^"]+)"', prompt, flags=re.MULTILINE))


async def _sse_payloads(stream):
    return [
        json.loads(line.removeprefix("data: "))
        async for chunk in stream
        for line in chunk.splitlines()
        if line.startswith("data: ")
    ]


def _messages_answer(response, stream):
    """The answer's blocks, as (type, text) or ("tool_use", (name, input)), then
    its stop reasons."""

    def shown(block, value):
        if block["type"] == "tool_use":
            return block["type"], (block["name"], value)
        return block["type"], value

    if not stream:
        body = json.loads(response.body)
        blocks = [
            shown(block, block.get("input", block.get(block["type"])))
            for block in body["content"]
        ]
        return blocks, [body["stop_reason"]]
    started, streamed, stop_reasons = {}, {}, []
    for event in asyncio.run(_sse_payloads(response.body_iterator)):
        if event["type"] == "content_block_start":
            started[event["index"]] = event["content_block"]
            streamed[event["index"]] = ""
        elif event["type"] == "content_block_delta":
            delta = event["delta"]
            streamed[event["index"]] += delta.get(
                "text", delta.get("thinking", delta.get("partial_json", ""))
            )
        elif event["type"] == "message_delta":
            stop_reasons.append(event["delta"]["stop_reason"])
    blocks = [
        shown(
            block,
            json.loads(streamed[index])
            if block["type"] == "tool_use"
            else streamed[index],
        )
        for index, block in sorted(started.items())
    ]
    return blocks, stop_reasons


def _recipe_v41():
    """recipe's own conversion options and V4.1 encoding, with the served image
    token."""
    import deepseek_recipe as recipe

    from sglang.srt.parser.deepseek_recipe_renderer import IMAGE_TOKEN

    special = recipe.SpecialTokens(image=IMAGE_TOKEN)
    options = recipe.ConversionOptions().with_special_tokens(special)
    encoding = (
        recipe.DeepseekV41Encoding()
        .with_special_tokens(special)
        .with_tokenizer(recipe.Tokenizer.from_file(_tokenizer_file()))
    )
    return options, encoding


class _Engine:
    """Answers each request with its next scripted output and keeps its prompt;
    `chunk_tokens` splits the output into chunks of that many tokens, and
    `before_output` is awaited once, ahead of the next output."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.outputs = []
        self.prompts = []
        self.requests = []
        self.chunk_tokens = None
        self.before_output = None

    def __call__(self, adapted_request, raw_request):
        self.requests.append(adapted_request)
        self.prompts.append(self.tokenizer.decode(adapted_request.input_ids))
        eos = self.tokenizer.convert_tokens_to_ids("<｜end▁of▁sentence｜>")
        output_ids = self.tokenizer.encode(
            self.outputs.pop(0), add_special_tokens=False
        ) + [eos]
        step = self.chunk_tokens or len(output_ids)
        ends = [*range(step, len(output_ids), step), len(output_ids)]

        async def generate():
            before, self.before_output = self.before_output, None
            if before is not None:
                await before()
            # The engine's default streaming: each chunk holds the output so far.
            for end in ends:
                yield {
                    "text": "",
                    "output_ids": output_ids[:end],
                    "meta_info": {
                        "id": "rid",
                        "prompt_tokens": len(adapted_request.input_ids),
                        "completion_tokens": end,
                        "cached_tokens": 0,
                        "weight_version": "default",
                        "finish_reason": (
                            {"type": "stop", "matched": eos}
                            if end == len(output_ids)
                            else None
                        ),
                    },
                }

        return generate()


class TestNativeToolLoading(CustomTestCase):
    """Messages requests that load tools mid-conversation render once, through
    recipe's conversion of their own wire form."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from transformers import PreTrainedTokenizerFast

        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_file=_tokenizer_file())

    def _messages(self, **model):
        from sglang.srt.entrypoints.anthropic.serving import AnthropicServing

        engine = _Engine(self.tokenizer)
        chat = _serving(self, self.tokenizer, engine=engine, **model)
        return AnthropicServing(chat), engine

    def _messages_request(self, messages, **fields):
        from sglang.srt.entrypoints.anthropic.protocol import AnthropicMessagesRequest

        fields = {"tools": [SEARCH_DOCS_TOOL, TICKET_TOOL], **fields}
        return AnthropicMessagesRequest(
            model="dummy", max_tokens=64, messages=messages, **fields
        )

    def test_prompt_is_recipes_rendering_in_sglang_settings(self):
        """The prompt is recipe's encoding of the request in SGLang's settings: the
        effort, and a trailing assistant turn re-sent as a user turn beside the
        answer schema; a strict deferred tool stays strict once loaded."""
        import deepseek_recipe as recipe

        options, encoding = _recipe_v41()
        found = _tool_result([{"type": "tool_reference", "tool_name": "create_ticket"}])
        history = [ASK_TICKET, SEARCHED_DOCS, found]
        schema = {"type": "object", "properties": {"answer": STRING}}
        anthropic, _ = self._messages()
        chat_request = anthropic._convert_to_chat_completion_request(
            self._messages_request(
                [*history, {"role": "assistant", "content": "It is"}],
                thinking={"type": "adaptive"},
                output_config={
                    "effort": "xhigh",
                    "format": {"type": "json_schema", "schema": schema},
                },
            )
        )
        # Anthropic's `xhigh` is SGLang's `max`.
        conversation = (
            recipe.MessagesRequest(
                {
                    "model": "DeepSeek-V4.1-Flash",
                    "tools": [SEARCH_DOCS_TOOL, TICKET_TOOL],
                    "messages": [*history, {"role": "user", "content": "It is"}],
                    "output_config": {"effort": "max"},
                }
            )
            .convert(options)
            .conversation
        )
        expected = recipe.Conversation(
            conversation.messages,
            thinking_mode=conversation.thinking_mode,
            tools=conversation.tools,
            tool_choice=conversation.tool_choice,
            reasoning_effort=conversation.reasoning_effort,
            response_schema=schema,
        )
        self.assertEqual(chat_request.input_ids, encoding.encode(expected))
        self.assertEqual(
            [(tool.function.name, tool.function.strict) for tool in chat_request.tools],
            [("search_docs", None), ("create_ticket", True)],
        )

    def test_output_keeps_only_what_the_prompt_allows(self):
        """A call to a tool the prompt does not offer is dropped, streamed or not: an
        offered call after it keeps its arguments, and under `none` the answer ends
        where the call starts."""
        unloaded = _invoke("create_ticket", order="A-1")
        unclosed = "Grüße ☃ 你好<｜DSML｜ calls>\n" + unloaded.partition("</")[0]
        both = _dsml_calls(_invoke("lookup_order", order="A-1"), unloaded)
        for output, fields, expected, stop_reason in (
            (
                both,
                {"tools": [SEARCH_DOCS_TOOL, TICKET_TOOL, LOOKUP_TOOL]},
                [("tool_use", ("create_ticket", {"order": "A-1"}))],
                "tool_use",
            ),
            (
                unclosed,
                {"tool_choice": {"type": "none"}},
                [("text", "Grüße ☃ 你好")],
                "end_turn",
            ),
        ):
            for stream in (False, True):
                with self.subTest(output=output, stream=stream):
                    anthropic, engine = self._messages()
                    engine.chunk_tokens = 1 if stream else None
                    engine.outputs.append(output)
                    request = self._messages_request(
                        [ASK_TICKET, ADD_TICKET], stream=stream, **fields
                    )
                    response = asyncio.run(anthropic.handle_messages(request, None))
                    self.assertEqual(
                        _messages_answer(response, stream), (expected, [stop_reason])
                    )

    def test_thinking_then_a_call_to_a_referenced_tool(self):
        """With thinking on, the prompt opens the reasoning block after the tool
        update, and the answer splits into the thinking and a call to the tool the
        history loaded, streamed or not."""
        found = _tool_result([{"type": "tool_reference", "tool_name": "create_ticket"}])
        output = "Need a ticket.</think>" + _dsml_call("create_ticket", order="A-1")
        think = self.tokenizer.convert_tokens_to_ids("<think>")
        for stream in (False, True):
            with self.subTest(stream=stream):
                anthropic, engine = self._messages()
                engine.chunk_tokens = 1 if stream else None
                engine.outputs.append(output)
                request = self._messages_request(
                    [ASK_TICKET, SEARCHED_DOCS, found],
                    thinking={"type": "adaptive"},
                    stream=stream,
                )
                response = asyncio.run(anthropic.handle_messages(request, None))
                self.assertEqual(
                    _messages_answer(response, stream),
                    (
                        [
                            ("thinking", "Need a ticket."),
                            ("tool_use", ("create_ticket", {"order": "A-1"})),
                        ],
                        ["tool_use"],
                    ),
                )
                self.assertEqual(engine.requests[-1].input_ids[-1], think)
                prompt = engine.prompts[-1]
                self.assertGreater(
                    prompt.index("### Updated Tool Schemas"),
                    prompt.index(ASK_TICKET["content"]),
                )

    def test_images_reach_the_engine_in_placeholder_order(self):
        """Images around a tool update reach the engine in the order of their
        placeholders; a model without image input rejects them."""

        def image(url):
            return {"type": "image", "source": {"type": "url", "url": url}}

        urls = ["https://example.com/0.png", "https://example.com/1.png"]
        texts = ["What is broken here?", "And on this one?"]
        found = _tool_result([{"type": "tool_reference", "tool_name": "create_ticket"}])
        messages = [
            {
                "role": "user",
                "content": [image(urls[0]), {"type": "text", "text": texts[0]}],
            },
            SEARCHED_DOCS,
            found,
            SAID,
            {
                "role": "user",
                "content": [image(urls[1]), {"type": "text", "text": texts[1]}],
            },
        ]
        anthropic, engine = self._messages(is_multimodal=True)
        engine.outputs.append("Done.")
        response = asyncio.run(
            anthropic.handle_messages(self._messages_request(messages), None)
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual([data.url for data in engine.requests[-1].image_data], urls)
        prompt = engine.prompts[-1]
        update = prompt.index("### Updated Tool Schemas")
        self.assertLess(prompt.index(texts[0]), update)
        self.assertGreater(prompt.index(texts[1]), update)

        anthropic, engine = self._messages()
        rejected = asyncio.run(
            anthropic.handle_messages(self._messages_request(messages), None)
        )
        self.assertEqual(rejected.status_code, 400)
        self.assertIn("image input is not supported", rejected.body.decode())
        self.assertEqual(engine.requests, [])

    def test_requests_that_load_no_tool_keep_the_chat_path(self):
        """A request that neither defers a tool nor references one renders through
        the Chat path, with thinking on or off, and keeps its calls."""
        # recipe's Chat encoding rejects strict and non-strict tools side by side.
        ticket = {
            k: v for k, v in TICKET_TOOL.items() if k not in ("defer_loading", "strict")
        }
        tools = [SEARCH_DOCS_TOOL, ticket]
        anthropic, engine = self._messages()
        for thinking in (None, {"type": "adaptive"}):
            with self.subTest(thinking=thinking):
                fields = {"tools": tools}
                if thinking is not None:
                    fields["thinking"] = thinking
                chat_request = anthropic._convert_to_chat_completion_request(
                    self._messages_request(
                        [ASK_TICKET, SEARCHED_DOCS, _tool_result("ok")], **fields
                    )
                )
                self.assertIsNone(chat_request.input_ids)
                self.assertFalse(chat_request._drops_unlisted_tool_calls)
        engine.outputs.append(_dsml_call("create_ticket", order="A-1"))
        response = asyncio.run(
            anthropic.handle_messages(
                self._messages_request([ASK_TICKET], tools=tools), None
            )
        )
        self.assertEqual(
            _messages_answer(response, stream=False),
            ([("tool_use", ("create_ticket", {"order": "A-1"}))], ["tool_use"]),
        )
        self.assertEqual(_schema_names(engine.prompts[-1]), "search_docs create_ticket")
        self.assertNotIn("### Updated Tool Schemas", engine.prompts[-1])

    def test_messages_blocks_take_effect_where_they_stand(self):
        """A tool a tool_addition block defines by value renders as the same tool
        declared deferred and added by reference; an exact repeat adds nothing, and
        a reference before the definition is a client error. A `clear_at:
        "next_user_message"` system message renders until a user message follows,
        and is rejected where it could not be dropped cleanly. A search result
        block, given directly or in a tool result, reads as its Chat path text, and
        count_tokens counts the prompt Messages sends."""
        from sglang.srt.entrypoints.anthropic import protocol

        anthropic, engine = self._messages()

        def prompt(messages, **fields):
            chat_request = anthropic._convert_to_chat_completion_request(
                self._messages_request(messages, **fields)
            )
            return self.tokenizer.decode(chat_request.input_ids)

        again = [SAID, ASK_TICKET]
        by_reference = prompt([ASK_TICKET, ADD_TICKET, *again])
        self.assertGreater(
            by_reference.index("### Updated Tool Schemas"),
            by_reference.index(ASK_TICKET["content"]),
        )
        self.assertEqual(
            prompt(
                [ASK_TICKET, DEFINE_TICKET, *again, DEFINE_TICKET],
                tools=[SEARCH_DOCS_TOOL],
            ),
            by_reference,
        )
        self.assertEqual(
            prompt([ASK_TICKET, ADD_TICKET, *again, DEFINE_TICKET]), by_reference
        )
        early = self._messages_request(
            [ASK_TICKET, ADD_TICKET, *again, DEFINE_TICKET], tools=[SEARCH_DOCS_TOOL]
        )
        rejected = asyncio.run(anthropic.handle_messages(early, None))
        self.assertEqual(rejected.status_code, 400)
        self.assertIn("precedes the tool_definition", rejected.body.decode())

        text = {"type": "text", "text": "REMINDER"}
        note = {"role": "system", "clear_at": "next_user_message", "content": [text]}
        answered = [SEARCHED_DOCS, _tool_result("ok")]
        for messages, rendered in (
            ([ASK_TICKET, note, SAID], True),
            ([ASK_TICKET, note, *answered], False),
            ([ASK_TICKET, {**note, "clear_at": "never"}, *answered], True),
        ):
            with self.subTest(messages=messages):
                self.assertEqual("REMINDER" in prompt(messages), rendered)
        cached = [{**text, "cache_control": {"type": "ephemeral"}}]
        for messages, error in (
            ([{**ASK_TICKET, "clear_at": "never"}], "only permitted on role 'system'"),
            ([ASK_TICKET, {**note, **ADD_TICKET}], "supports text blocks only"),
            ([ASK_TICKET, {**note, "output_config": {}}], "output_config is not"),
            ([ASK_TICKET, {**note, "content": cached}], "cache_control is not"),
            ([ASK_TICKET, note, ASK_TICKET], "must follow a user message"),
            ([ASK_TICKET, SAID, note], "must follow a user message"),
        ):
            with self.subTest(messages=messages):
                with self.assertRaisesRegex(ValueError, error):
                    prompt(messages)

        found = {
            "type": "search_result",
            "source": "https://example.com/refunds",
            "title": "Refunds",
            "content": [{"type": "text", "text": "Refunds take 5 days."}],
        }
        asked = {"role": "user", "content": [found, {"type": "text", "text": "Why?"}]}
        engine.outputs.append("5 days.")
        request = self._messages_request([asked, SEARCHED_DOCS, _tool_result([found])])
        response = asyncio.run(anthropic.handle_messages(request, None))
        self.assertEqual(json.loads(response.body)["content"][0]["text"], "5 days.")
        shown = "Title: Refunds\nSource: https://example.com/refunds\nContent: Refunds"
        self.assertEqual(engine.prompts[-1].count(shown), 2)

        count = protocol.AnthropicCountTokensRequest(
            model="dummy", messages=request.messages, tools=request.tools
        )
        counted = asyncio.run(anthropic.handle_count_tokens(count, None))
        self.assertEqual(counted.status_code, 200)
        self.assertEqual(
            json.loads(counted.body)["input_tokens"], len(engine.requests[-1].input_ids)
        )


if __name__ == "__main__":
    unittest.main()
