"""An Anthropic client that replays scripted turns, so the SDK's real tool runner can be tested offline."""

import json

import anthropic
import httpx2


def scripted_client(turns, requests):
    """`turns`: each a list of (tool, input) calls, a string to end on, or a dict {"stop": reason, "calls": [...]}."""
    remaining = iter(turns)

    def handle(request):
        requests.append(json.loads(request.content))
        turn = next(remaining)
        stop, calls, text = None, turn, None
        if isinstance(turn, str):
            stop, calls, text = "end_turn", [], turn
        elif isinstance(turn, dict):
            stop, calls = turn["stop"], turn["calls"]
        n = len(requests)
        events = [{"type": "message_start", "message": {
            "id": f"msg_{n}", "type": "message", "role": "assistant", "model": "claude-opus-5-6", "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 0}}}]
        blocks = [({"type": "text", "text": ""}, {"type": "text_delta", "text": text})] if text else []
        blocks += [({"type": "tool_use", "id": f"toolu_{n}_{i}", "name": name, "input": {}},
                    {"type": "input_json_delta", "partial_json": json.dumps(arguments)})
                   for i, (name, arguments) in enumerate(calls)]
        for i, (block, delta) in enumerate(blocks):
            events += [{"type": "content_block_start", "index": i, "content_block": block},
                       {"type": "content_block_delta", "index": i, "delta": delta},
                       {"type": "content_block_stop", "index": i}]
        events += [{"type": "message_delta", "delta": {"stop_reason": stop or "tool_use", "stop_sequence": None},
                    "usage": {"output_tokens": 20}}, {"type": "message_stop"}]
        body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=body)

    return anthropic.Anthropic(api_key="test", max_retries=0,
                               http_client=httpx2.Client(transport=httpx2.MockTransport(handle)))
