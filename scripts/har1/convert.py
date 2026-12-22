"""An entry's function documents, converted once into the tool declarations
MCP carries, and judged against what `om-loop` can offer.

Provenance: written in this repository (2026-12-20) for the shared PR-HAR-1
adapter. No code of the suite is carried.

The input is the entry as the suite's generation path loads it
(`load_dataset_entry`: the multi-turn function documents populated, the
language hint appended to each function's description). The suite's
documents use Python-style type names; this module is the one place they
become JSON Schema, by TYPE_MAP below, recursively through `properties` and
`items`. Every other keyword is carried unchanged, and the offer table
(offer_table.py, the restatement of om-harness-mcp's offer) refuses by name
what the offer cannot state. What a mapping or this step loses is in LOSSES
and is recorded per entry; a type name with no faithful statement is refused
by name (REFUSED_TYPES), never guessed.

Runs under the suite's interpreter (it reads the suite's prompts).
"""
import re

import offer_table
import suite_env

TURNS_TOOL = "adapter_next_turn"

# Python-style type name in the suite's documents -> JSON Schema type.
TYPE_MAP = {
    "string": "string",
    "integer": "integer",
    "float": "number",
    "number": "number",
    "boolean": "boolean",
    "bool": "boolean",
    "array": "array",
    "list": "array",
    "tuple": "array",
    "dict": "object",
    "object": "object",
}
REFUSED_TYPES = {
    "any": "type 'any' has no faithful statement in the offer (no type admits every JSON value; the suite's own "
    "map sends it as a string, which would refuse the numbers and lists the suite's answers hold)",
}
# The suite's own words for a float, as its function-calling handler adds them
# (model_handler/utils.py _cast_to_openai_type); the handler's `format: float`
# beside them is not carried (the offer reads `format` on strings only).
FLOAT_NOTE = " This is a float type value."
LOSSES = {
    "response_dropped": "the function document's `response` schema (what the function returns) is not sent: "
    "a tools/list entry that om-loop reads carries name, description and inputSchema only",
    "tuple_arity": "tuple -> array: the fixed length and the per-position meaning are not stated as schema "
    "(the description still says them)",
    "float_format_dropped": "float -> number: the suite's handler also sends `format: float`, which is not carried; "
    "its description note is",
}
NOTES = {
    "language_hint": "load_dataset_entry appends ' Note that the provided function is in Python 3 syntax.' "
    "to each description (the suite's)",
    "dot_to_underscore": "a '.' in a function name becomes '_' (the suite's rule for OpenAI-style models)",
}

_NAME = re.compile(r"^[A-Za-z0-9_.\-]{1,128}$")


def _schema(node, path, notes, refusals, tool):
    """One property's schema in JSON Schema; keywords other than the type
    (and, for a float, the description) are carried unchanged."""
    if not isinstance(node, dict):
        return node
    out = dict(node)
    t = node.get("type")
    if t is None:
        refusals.append(f"tool={tool!r} property={path!r}: the document states no type (the suite's map would "
                        "send a string)")
    elif not isinstance(t, str):
        refusals.append(f"tool={tool!r} property={path!r}: type={t!r} is not a type name")
    elif t in REFUSED_TYPES:
        refusals.append(f"tool={tool!r} property={path!r}: {REFUSED_TYPES[t]}")
    elif t not in TYPE_MAP:
        refusals.append(f"tool={tool!r} property={path!r}: type name {t!r} is not in the conversion table")
    else:
        out["type"] = TYPE_MAP[t]
        if t == "float":
            out["description"] = node.get("description", "") + FLOAT_NOTE
            notes.add("float_format_dropped")
        if t == "tuple":
            notes.add("tuple_arity")
    if isinstance(node.get("properties"), dict):
        out["properties"] = {k: _schema(v, f"{path}.{k}", notes, refusals, tool)
                             for k, v in node["properties"].items()}
    if isinstance(node.get("items"), dict):
        out["items"] = _schema(node["items"], path + "[]", notes, refusals, tool)
    return out


def declare(doc, notes, refusals):
    """One function document as an MCP tool declaration."""
    name = doc["name"].replace(".", "_")
    if name != doc["name"]:
        notes.add("dot_to_underscore")
    if "response" in doc:
        notes.add("response_dropped")
    if "Note that the provided function is in Python 3 syntax." in doc.get("description", ""):
        notes.add("language_hint")
    params = doc.get("parameters", {})
    schema = {k: v for k, v in params.items() if k != "properties"}
    if params.get("type") == "dict":
        schema["type"] = "object"
    schema["properties"] = {k: _schema(v, k, notes, refusals, name)
                            for k, v in params.get("properties", {}).items()}
    return {"name": name, "description": doc.get("description", ""), "inputSchema": schema}


def _all_docs(entry):
    """The entry's function documents, then (multi_turn_miss_func) the
    held-out ones the suite adds at a later turn."""
    docs = list(entry.get("function", []))
    for _, held in sorted(entry.get("missed_function", {}).items(), key=lambda kv: int(kv[0])):
        docs.extend(held)
    return docs


def declarations(entry):
    """(tools, refusals, notes): the MCP tool declarations of every function
    the entry offers at any turn, in the suite's order (held-out functions
    last), every refusal of the conversion (by name), and the notes of what
    the conversion did."""
    tools, refusals, notes = [], [], set()
    seen = {}
    for doc in _all_docs(entry):
        decl = declare(doc, notes, refusals)
        name = decl["name"]
        if not _NAME.match(name):
            refusals.append(f"tool={name!r}: the name is not 1 to 128 of A-Z a-z 0-9 _ - .")
        if name in seen or name == TURNS_TOOL:
            refusals.append(f"tool={name!r}: two functions (or the turns tool) share this name after conversion")
        seen[name] = doc["name"]
        tools.append(decl)
    return tools, refusals, sorted(notes)


def held_out(entry):
    """{user turn (from 1): [tool names]} of functions the suite offers only
    from that turn on (multi_turn_miss_func's `missed_function`, whose keys
    are 0-based turn indices; base_handler adds them when it reaches that
    turn). Empty for every other category."""
    out = {}
    for k, docs in entry.get("missed_function", {}).items():
        out[int(k) + 1] = [d["name"].replace(".", "_") for d in docs]
    return dict(sorted(out.items()))


def offer_refusals(tools):
    out = []
    for t in tools:
        out.extend(offer_table.check_input_schema(t["name"], t["inputSchema"]))
    return out


def turns_tool_declaration():
    return {
        "name": TURNS_TOOL,
        "description": "The adapter's turn source: called by the harness, never offered to the model.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "index": {"type": "integer", "minimum": 2, "maximum": 64},
                "reply": {"type": "string", "maxLength": 1048576},
            },
            "required": ["index", "reply"],
            "additionalProperties": False,
        },
    }


def turn_texts(entry):
    """The user turns as text, turn 1 first. Every turn of the sets this
    adapter runs is exactly one user message (checked; anything else is an
    error naming the entry and the turn)."""
    out = []
    held = held_out(entry)
    for t, msgs in enumerate(entry["question"], start=1):
        if not msgs and t in held:
            # The suite's own turn text for a turn that adds functions
            # (base_handler: DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC).
            out.append(suite_env.additional_function_prompt())
            continue
        if len(msgs) != 1 or msgs[0].get("role") != "user" or not isinstance(msgs[0].get("content"), str):
            roles = [m.get("role") for m in msgs]
            raise suite_env.SuiteError(
                f"entry {entry['id']!r}, turn {t}: not one user message with text (roles={roles}); "
                "the adapter does not turn this into a user turn"
            )
        out.append(msgs[0]["content"])
    return out
