#!/usr/bin/env python3
"""Runs the chat template of an Inkling 2 GGUF on sample chats and writes the texts
to tests/data/inkling2_chats.json, which a test compares Omni's own rendering with.

    python tools/render_inkling2_template.py MODEL.gguf
"""
import json
import struct
import sys

import jinja2
from jinja2.ext import Extension

KEY = b"tokenizer.chat_template"


class Generation(Extension):
    """Hugging Face's {% generation %} blocks, which only mark text."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(["name:endgeneration"], drop_needle=True)


def fail(message):
    raise ValueError(message)


head = open(sys.argv[1], "rb").read(64 << 20)
at = head.index(KEY) + len(KEY) + 4  # the value's type
size = struct.unpack("<Q", head[at:at + 8])[0]
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, "jinja2.ext.loopcontrols"])
env.filters["tojson"] = lambda v, sort_keys=False, separators=None: json.dumps(v, ensure_ascii=False, sort_keys=sort_keys, separators=separators)
env.globals["raise_exception"] = fail
template = env.from_string(head[at + 8:at + 8 + size].decode())

read = {"type": "function", "function": {"name": "read_file", "description": "Read a \"file\" — é", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "lines": {"type": "integer"}}, "required": ["path"]}}}
bare = {"name": "now", "parameters": {"type": "object", "properties": {}}}


def call(id, name, args):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": args}}


picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
user = {"role": "user", "content": " Hi there \n"}
calls = {"role": "assistant", "content": "I'll look. ", "reasoning_content": "Two files.\n", "tool_calls": [
    call("a", "read_file", {"path": "a.txt", "lines": 3, "all": True, "none": None, "list": [1, "x", {"b": 1.5, "a": 2}]}), call("b", "now", {})]}
results = [{"role": "tool", "tool_call_id": "a", "content": "AAA\n"}, {"role": "tool", "tool_call_id": "b", "content": "12:00"}]
chats = {
    "one message": ([user], None),
    "two system messages": ([{"role": "system", "content": "Be brief. "}, {"role": "system", "content": "Use Malay."}, user], None),
    "earlier answers": ([user, {"role": "assistant", "content": "\nHello! "}, {"role": "user", "content": [{"type": "text", "text": "A"}, {"type": "text", "text": "gain"}]},
                         {"role": "assistant", "content": "Yes.", "reasoning_content": " Hm.\n"}, user], None),
    "tools": ([{"role": "system", "content": "S"}, user], [read, bare]),
    "calls and results": ([user, calls, *results, user], [read, bare]),
    "a result without its call": ([user, calls, results[0], {"role": "tool", "tool_call_id": "zzz", "content": "?"}], [read]),
    "call without text": ([user, {"role": "assistant", "content": None, "tool_calls": [call("a", "now", {})]}, {"role": "tool", "tool_call_id": "a", "content": "12:00"}], [bare]),
    "pictures": ([{"role": "user", "content": [{"type": "text", "text": "What is this?"}, picture]}, calls, {"role": "tool", "tool_call_id": "a", "content": [picture, {"type": "text", "text": "a.png"}]}], [read, bare]),
}
out = []
for name, (messages, tools) in chats.items():
    for effort in ["none", "minimal", "low", "medium", "high", "xhigh"]:
        text = template.render(messages=messages, tools=tools, reasoning_effort=effort)
        out.append({"name": f"{name}, {effort}", "messages": messages, "tools": tools, "effort": effort, "text": text})
json.dump(out, open("tests/data/inkling2_chats.json", "w"), ensure_ascii=False, indent=1)
print(len(out), "chats written")
