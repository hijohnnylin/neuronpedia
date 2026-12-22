"""With thinking off, a template that cannot switch thinking off gets its answer turn opened.

Inkling's template reads a reasoning effort, not an on/off switch, and the model reasons even at
effort "none". So a chat with thinking off is sent with an empty assistant turn as a prefill, which
renders the answer opener (``<|message_model|><|content_text|>``) the way the template renders an
assistant turn with content. Every other template is rendered as before. Uses cached tokenizers
only, and skips one that is not cached.
"""

from __future__ import annotations

import pytest
from interp_engine import Tokenize

from neuronpedia_inference.endpoints.lens.prompt import _chat_args
from neuronpedia_inference.schemas import LensChatMessage, LensPromptRequest, LensType

transformers = pytest.importorskip("transformers")

USER = LensChatMessage(role="user", content="Think of a sport. Answer in one word.")


def _tok(model_id: str) -> Tokenize:
    try:
        hf = transformers.AutoTokenizer.from_pretrained(model_id, local_files_only=True, trust_remote_code=True)
    except Exception as e:  # noqa: BLE001 - not cached here
        pytest.skip(f"{model_id} is not in the local Hugging Face cache: {type(e).__name__}")
        raise  # unreachable: skip raises
    return Tokenize(hf, device="cpu")


def _request(chat: list[LensChatMessage], *, thinking: bool) -> LensPromptRequest:
    return LensPromptRequest(
        model="m",
        type=[LensType.JACOBIAN_LENS],
        chat=chat,
        num_completion_tokens=0,
        temperature=0.0,
        stream=False,
        enable_thinking=thinking,
    )


def _render(tok: Tokenize, request: LensPromptRequest) -> str:
    messages, add_generation_prompt, is_prefill, kwargs = _chat_args(tok, request)
    return tok.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        continue_final_message=is_prefill,
        **kwargs,
    )


def test_inkling_with_thinking_off_opens_the_answer() -> None:
    tok = _tok("thinkingmachines/Inkling-2-Mini")
    messages, add_generation_prompt, is_prefill, kwargs = _chat_args(tok, _request([USER], thinking=False))
    assert messages[-1] == {"role": "assistant", "content": ""}
    assert (add_generation_prompt, is_prefill) == (False, True)
    assert kwargs["reasoning_effort"] == "none"
    assert _render(tok, _request([USER], thinking=False)).endswith("<|message_model|><|content_text|>")


def test_inkling_with_thinking_on_leaves_the_turn_to_the_model() -> None:
    tok = _tok("thinkingmachines/Inkling-2-Mini")
    messages, add_generation_prompt, is_prefill, kwargs = _chat_args(tok, _request([USER], thinking=True))
    assert messages[-1]["role"] == "user"
    assert (add_generation_prompt, is_prefill) == (True, False)
    assert kwargs["reasoning_effort"] == "high"
    assert not _render(tok, _request([USER], thinking=True)).endswith("<|content_text|>")


def test_a_request_prefill_is_sent_as_it_is() -> None:
    tok = _tok("thinkingmachines/Inkling-2-Mini")
    chat = [USER, LensChatMessage(role="assistant", content="The sport is")]
    messages, _, is_prefill, _ = _chat_args(tok, _request(chat, thinking=False))
    assert messages[-1] == {"role": "assistant", "content": "The sport is"}
    assert len(messages) == 2 and is_prefill


@pytest.mark.parametrize(
    "model_id", ["Qwen/Qwen3.6-27B", "Qwen/Qwen3-0.6B", "google/gemma-3-1b-it", "openai/gpt-oss-20b"]
)
@pytest.mark.parametrize("thinking", [False, True])
def test_other_templates_are_rendered_as_before(model_id: str, thinking: bool) -> None:
    tok = _tok(model_id)
    messages, add_generation_prompt, is_prefill, _ = _chat_args(tok, _request([USER], thinking=thinking))
    assert [m["role"] for m in messages] == ["user"]
    assert (add_generation_prompt, is_prefill) == (True, False)
