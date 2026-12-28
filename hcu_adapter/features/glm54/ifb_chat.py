# SPDX-License-Identifier: Apache-2.0
"""Support request-local reasoning choices with the original GLM Loop template."""
from functools import cache, wraps


def generation_template(template):
    # Only the stock GLM-5.4 generation suffix unconditionally opens thinking.
    # Keep the tokenizer's existing tool schema and previous assistant turns.
    suffix = "<|assistant|>{{- '<think>' -}}"
    if not template or "enable_thinking" in template or template.count(suffix) != 1:
        return template
    return template.replace(
        suffix, "<|assistant|>{{- '<think></think>' if enable_thinking is false else '<think>' -}}"
    )


@cache
def install():
    from vllm.renderers import hf

    original = hf.resolve_chat_template

    @wraps(original)
    def resolve(tokenizer, chat_template, tools, *, model_config):
        rendered = original(tokenizer, chat_template, tools, model_config=model_config)
        if chat_template is None and getattr(model_config, "_glm54_ifb", False):
            return generation_template(rendered)
        return rendered

    hf.resolve_chat_template = resolve
