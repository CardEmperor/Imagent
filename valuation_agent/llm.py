"""Chat with an open-weight model on any server that speaks the OpenAI chat API.

Ollama, llama.cpp's llama-server, vLLM, SGLang and LM Studio all do, as do most
hosted providers of open-weight models.
"""

from __future__ import annotations

import inspect
import re
import time
import typing

import requests
from pydantic import ValidationError, create_model

DEFAULT_URL = "http://localhost:11434/v1"  # Ollama
DEFAULT_MODEL = "gpt-oss:20b"


class LLMError(RuntimeError):
    pass


class BadReply(LLMError):
    """The server could not parse what the model wrote. Another turn can succeed."""


class ChatModel:
    def __init__(self, base_url: str = DEFAULT_URL, model: str = DEFAULT_MODEL, api_key: str = "",
                 timeout: float = 1800):
        self.url, self.model, self.timeout = base_url.rstrip("/"), model, timeout
        self.session = requests.Session()
        if api_key:
            self.session.headers["Authorization"] = f"Bearer {api_key}"
        self.tokens = {"input": 0, "output": 0}

    def check(self) -> None:
        """Fail early, with a usable message, when the server or the model is missing."""
        try:
            r = self.session.get(f"{self.url}/models", timeout=15)
        except requests.RequestException as e:
            raise LLMError(f"no model server at {self.url}. With Ollama: `ollama pull {self.model}`, then "
                           f"`OLLAMA_CONTEXT_LENGTH=32768 ollama serve`") from e
        if r.status_code in (401, 403):
            raise LLMError(f"{self.url} rejected the API key")
        try:
            names = [m["id"] for m in r.json()["data"]]
        except (ValueError, KeyError, TypeError):
            return  # some servers do not list models
        if names and self.model not in names:
            raise LLMError(f"{self.url} does not have {self.model!r}; it has {', '.join(names[:20])}")

    def reply(self, messages: list[dict], tools: list[dict]) -> tuple[dict, str]:
        """The assistant's message and why it stopped."""
        body = {"model": self.model, "messages": messages, "tools": tools, "temperature": 0.2}
        attempt, loading_until = 0, time.monotonic() + 600
        while attempt < 3:
            try:
                r = self.session.post(f"{self.url}/chat/completions", json=body, timeout=(15, self.timeout))
            except requests.ConnectionError as e:
                error = LLMError(f"lost the model server at {self.url}: {e}")
            except requests.Timeout as e:
                raise LLMError(f"the model took longer than {self.timeout:.0f} s to answer") from e
            else:
                if r.status_code == 200:
                    data = r.json()
                    usage = data.get("usage") or {}
                    self.tokens["input"] += usage.get("prompt_tokens") or 0
                    self.tokens["output"] += usage.get("completion_tokens") or 0
                    return data["choices"][0]["message"], data["choices"][0].get("finish_reason") or ""
                if r.status_code == 503 and time.monotonic() < loading_until:  # still loading the model
                    time.sleep(5)
                    continue
                kind = BadReply if r.status_code == 500 else LLMError
                error = kind(f"the model server returned HTTP {r.status_code}: {r.text[:500]}")
                if r.status_code < 500 and r.status_code != 429:
                    raise error
            attempt += 1
            if attempt < 3:
                time.sleep(2 * attempt)
        raise error


class Tool:
    """A method the model can call: schema from its signature and docstring, arguments checked."""

    def __init__(self, function):
        self.function, self.name = function, function.__name__
        text = inspect.getdoc(function) or ""
        description, _, args = text.partition("\nArgs:\n")
        notes = {m[1]: " ".join(m[2].split())
                 for m in re.finditer(r"^ *(\w+): (.*(?:\n {5,}.*)*)", args, re.M)}
        hints = typing.get_type_hints(function)
        parameters = inspect.signature(function).parameters
        self.arguments = create_model(self.name, __config__={"extra": "forbid"}, **{
            n: (hints[n], ... if p.default is p.empty else p.default) for n, p in parameters.items()})
        schema = _plain(self.arguments.model_json_schema())
        for name, note in notes.items():
            schema["properties"][name]["description"] = note
        self.spec = {"type": "function", "function": {
            "name": self.name, "description": description.strip(),
            "parameters": {"type": "object", "properties": schema.get("properties", {}),
                           "required": schema.get("required", [])}}}

    def call(self, arguments: str):
        """Run with JSON arguments. Raises ValueError when they do not fit the signature."""
        try:
            parsed = self.arguments.model_validate_json(arguments or "{}")
        except ValidationError as e:
            raise ValueError("bad arguments: " + "; ".join(
                f"{'.'.join(map(str, x['loc'])) or 'JSON'}: {x['msg']}" for x in e.errors()[:8])) from e
        return self.function(**{n: getattr(parsed, n) for n in type(parsed).model_fields})


def _plain(schema: dict) -> dict:
    """Inline references and drop titles and nulls: small servers support only simple schemas."""
    definitions = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, list):
            return [walk(x) for x in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return walk(definitions[node["$ref"].rsplit("/", 1)[1]])
        if "anyOf" in node:
            options = [x for x in node["anyOf"] if x != {"type": "null"}]
            if len(options) == 1:
                return walk({**{k: v for k, v in node.items() if k not in ("anyOf", "default")}, **options[0]})
        return {k: ({n: walk(p) for n, p in v.items()} if k == "properties" else walk(v))
                for k, v in node.items() if k not in ("title", "$defs")}

    return walk(schema)
