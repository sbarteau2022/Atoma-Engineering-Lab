"""The adapter's door into the pinned suite: everything the driver needs from
the suite's own code, as subcommands run under the suite's interpreter.

Provenance: written in this repository (2026-12-20) for the shared PR-HAR-1
adapter. No code of the suite is carried.

    python -I -B suite_bridge.py --suite DIR --scratch DIR inventory
    python -I -B suite_bridge.py --suite DIR --scratch DIR gt-calls ENTRY
    python -I -B suite_bridge.py --suite DIR --scratch DIR check-m ENTRY LOG
    python -I -B suite_bridge.py --suite DIR --scratch DIR check-s ENTRY CALLS
    python -I -B suite_bridge.py --suite DIR --scratch DIR turn-text ENTRY
    python -I -B suite_bridge.py --suite DIR --scratch DIR tool-names ENTRY
    python -I -B suite_bridge.py --suite DIR --scratch DIR declare ENTRY

Output is one JSON document on stdout (the driver's input; it never reaches a
model). Every checker run is its own process: the suite's executor keeps its
backend instances in module globals keyed by model name and entry id, so a
second check in one process would start from the first one's state.
"""
import argparse
import ast
import inspect
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import adapter_log  # noqa: E402
import convert  # noqa: E402
import mcp_json  # noqa: E402
import suite_env  # noqa: E402

CHECKER_NAME = "har1_checker"
RECHECK_NAME = "har1_recheck"  # a third backend instance set, apart from the server's and the checker's


def inventory(_args):
    m = suite_env._mods
    out = {"suite": suite_env.SUITE_VERSION, "step_limit": suite_env.step_limit(), "categories": {}}
    for cat in suite_env.MULTI_TURN_SETS + suite_env.EXCLUDED_SETS + suite_env.SINGLE_TURN_SETS:
        ents = suite_env.entries(cat)
        ans = suite_env.answers(cat)
        rows = []
        for eid, e in ents.items():
            row = {"id": eid, "turns": len(e["question"])}
            row["turn_shapes"] = sorted({",".join(x.get("role", "?") for x in t) for t in e["question"]})
            row["empty_turns"] = sum(1 for t in e["question"] if not t)
            row["gt_turns"] = len(ans[eid]["ground_truth"]) if eid in ans else None
            row["gt_empty_turns"] = sum(1 for t in ans[eid]["ground_truth"] if not t) if eid in ans and cat.startswith("multi") else None
            row["involved_classes"] = e.get("involved_classes", [])
            row["has_missed_function"] = "missed_function" in e
            row["has_excluded_function"] = "excluded_function" in e
            tools, refusals, notes = convert.declarations(e)
            row["tools"] = len(tools)
            row["conversion_refusals"] = refusals
            row["notes"] = notes
            row["offer_refusals"] = convert.offer_refusals(tools)
            row["held_out"] = {str(t): names for t, names in convert.held_out(e).items()}
            first = e["question"][0][0]["content"] if e["question"] and e["question"][0] else ""
            row["prefix_bytes"] = len(mcp_json.dumps(tools)) + len(first.encode("utf-8"))
            rows.append(row)
        out["categories"][cat] = rows
    out["module_files"] = sorted(
        os.path.relpath(mod.__file__, os.path.dirname(os.path.dirname(m["utils"].__file__)))
        for mod in list(sys.modules.values())
        if getattr(mod, "__file__", None) and mod.__name__.startswith("bfcl_eval")
    )
    return out


def _bind(entry_id, name, call):
    """Keyword arguments of one ground-truth call: positional arguments are
    bound to the backend method's own parameter names (inspect.signature)."""
    _, instances = suite_env.execute(entry_id, [], exec_name="har1_bind")
    method = None
    for inst in instances.values():
        if hasattr(inst, name) and not name.startswith("_"):
            method = getattr(inst, name)
            break
    if method is None:
        raise suite_env.SuiteError(f"entry {entry_id!r}: ground-truth call {name!r} names no backend method")
    args = [ast.literal_eval(a) for a in call.args]
    kwargs = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    bound = inspect.signature(method).bind(*args, **kwargs)
    return dict(bound.arguments)


def gt_calls(args):
    eid = args.entry
    gt = suite_env.answer(eid)["ground_truth"]
    if suite_env.category_of(eid) in suite_env.SINGLE_TURN_SETS:
        # Set S ground truth: one dict per expected call, {name: {param: [allowed values]}};
        # the first allowed value of each parameter ("" marks an optional one left out).
        # A dict value, and each dict of a list of dicts, holds its own
        # {key: [allowed values]} one level down (ast_checker.dict_checker
        # and list_dict_checker), so the first allowed value is taken there too.
        def inner(d):
            return {k: v[0] for k, v in d.items() if v and v[0] != ""}

        def first(v):
            x = v[0]
            if isinstance(x, dict):
                return inner(x)
            if isinstance(x, list) and x and all(isinstance(i, dict) for i in x):
                return [inner(i) for i in x]
            return x

        calls = []
        for item in gt:
            for name, params in item.items():
                a = {k: first(v) for k, v in params.items() if v and v[0] != ""}
                calls.append([name.replace(".", "_"), mcp_json.dumps(a).decode()])
        return {"entry": eid, "turns": [calls]}
    turns = []
    for t, strings in enumerate(gt):
        calls = []
        for s in strings:
            node = ast.parse(s, mode="eval").body
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                raise suite_env.SuiteError(f"entry {eid!r}, turn {t + 1}: ground truth {s!r} is not a plain call")
            kw = _bind(eid, node.func.id, node)
            calls.append([node.func.id, mcp_json.dumps(kw).decode()])
        turns.append(calls)
    return {"entry": eid, "turns": turns}


def decoded_turns_from_log(path, n_turns):
    """Per turn, the decoded call strings of the log's `result` events, one
    step per call. The checker executes a turn's steps in order and pools
    their results (multi_turn_checker), so how calls are grouped into steps
    does not enter its verdict; one call per step is what the log can say
    without the model's reply boundaries."""
    events = adapter_log.read(path)
    turns = [[] for _ in range(n_turns)]
    for ev in events:
        if ev["kind"] == "result":
            t = int(ev["turn"])
            if not 1 <= t <= n_turns:
                raise suite_env.SuiteError(f"{path}: line {ev['line']}: turn {t} outside 1..{n_turns}")
            d = ev["decoded"].decode("utf-8")
            if d:
                turns[t - 1].append([d])
    return turns, events


def check_m(args):
    eid = args.entry
    e = suite_env.entry(eid)
    n = len(e["question"])
    turns, events = decoded_turns_from_log(args.log, n)
    ended = [int(ev["turn"]) for ev in events if ev["kind"] == "turn_end"]
    closed = any(ev["kind"] == "turn_end" and ev["next"] == "end" for ev in events)
    reached = max([1] + [int(ev["index"]) for ev in events if ev["kind"] == "turn_end" and ev["next"] != "end"])
    if not closed:
        # The session did not reach its last turn's end: the suite's runner
        # would hold fewer turns than the ground truth (force_terminated).
        decoded = turns[:reached]
    else:
        decoded = turns
    verdict = suite_env.multi_turn_check(eid, decoded, CHECKER_NAME)
    # The tool server's results, re-derived: the logged calls executed again
    # here, in this fresh process, against fresh backends, one by one in
    # their logged order; each result text must equal what the server sent.
    mismatches = []
    for ev in events:
        if ev["kind"] == "result" and ev["decoded"]:
            got, _ = suite_env.execute(eid, [ev["decoded"].decode("utf-8")], exec_name=RECHECK_NAME)
            sent = json.loads(ev["result"])["content"][0]["text"]
            if got != [sent]:
                mismatches.append(int(ev["seq"]))
    return {
        "entry": eid,
        "valid": bool(verdict.get("valid")),
        "error_type": verdict.get("error_type"),
        "error_message": verdict.get("error_message"),
        "turns_reached": reached,
        "turns_closed": closed,
        "turn_ends": ended,
        "calls": sum(len(t) for t in turns),
        "results_reexecuted_equal": not mismatches,
        "results_mismatched_at": mismatches,
    }


def _fc_registry_key():
    mc = __import__("bfcl_eval.constants.model_config", fromlist=["MODEL_CONFIG_MAPPING"])
    keys = sorted(k for k, c in mc.MODEL_CONFIG_MAPPING.items() if c.underscore_to_dot and c.is_fc_model)
    if not keys:
        raise suite_env.SuiteError("the suite's model registry has no function-calling entry with underscore_to_dot")
    return keys[0]


def check_s(args):
    eid = args.entry
    cat = suite_env.category_of(eid)
    if cat not in suite_env.SINGLE_TURN_SETS:
        raise suite_env.SuiteError(f"entry {eid!r} is not in set S")
    astmod = suite_env.ast_module()
    enums = suite_env._mods["enums"]
    utils = suite_env._mods["utils"]
    prompt = {x["id"]: x for x in utils.load_dataset_entry(cat, include_prereq=False,
                                                            include_language_specific_hint=False)}[eid]
    with open(args.calls, "rb") as f:
        raw_calls = json.loads(f.read())
    # The function-calling handler's decode_ast: {name: json.loads(arguments)} per call.
    try:
        decoded = [{c[0]: json.loads(c[1])} for c in raw_calls]
    except ValueError as e:
        return {"entry": eid, "valid": False, "error_type": "ast_decoder:decoder_failed", "error_message": str(e)}
    if not utils.is_function_calling_format_output(decoded):
        return {"entry": eid, "valid": False, "error_type": "ast_decoder:decoder_wrong_output_format",
                "error_message": "not in function-calling format"}
    key = _fc_registry_key()
    verdict = astmod.ast_checker(prompt["function"], decoded, suite_env.answer(eid)["ground_truth"],
                                 enums.Language.PYTHON, cat, key.replace("/", "_"))
    return {"entry": eid, "valid": bool(verdict.get("valid")), "error_type": verdict.get("error_type"),
            "error_message": verdict.get("error"), "calls": len(decoded)}


def turn_text(args):
    return {"entry": args.entry, "text": convert.turn_texts(suite_env.entry(args.entry))[0]}


def tool_names(args):
    e = suite_env.entry(args.entry)
    tools, refusals, _ = convert.declarations(e)
    if refusals:
        raise suite_env.SuiteError(f"entry {args.entry!r}: " + "; ".join(refusals))
    return {"entry": args.entry, "names": [t["name"] for t in tools],
            "held_out": {str(k): v for k, v in convert.held_out(e).items()}}


def declare(args):
    """The entry's raw function documents (as load_dataset_entry gives them),
    its MCP declarations, and the suite's type map, for the conversion proof."""
    e = suite_env.entry(args.entry)
    tools, refusals, notes = convert.declarations(e)
    held = convert.held_out(e)
    return {"entry": args.entry, "docs": convert._all_docs(e), "tools": tools, "refusals": refusals,
            "notes": notes, "type_map": convert.TYPE_MAP, "refused_types": sorted(convert.REFUSED_TYPES),
            "float_note": convert.FLOAT_NOTE, "suite_type_map": suite_env._mods["types"].GORILLA_TO_OPENAPI,
            "turns_tool": convert.turns_tool_declaration(), "held_out": {str(k): v for k, v in held.items()},
            "missed_function": e.get("missed_function", {}), "question": e["question"],
            "turns": convert.turn_texts(e) if args.entry.startswith("multi_turn") else None,
            "additional_prompt": suite_env.additional_function_prompt()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True)
    p.add_argument("--scratch", required=True)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inventory")
    g = sub.add_parser("gt-calls")
    g.add_argument("entry")
    c = sub.add_parser("check-m")
    c.add_argument("entry")
    c.add_argument("log")
    s = sub.add_parser("check-s")
    s.add_argument("entry")
    s.add_argument("calls")
    sub.add_parser("turn-text").add_argument("entry")
    sub.add_parser("tool-names").add_argument("entry")
    sub.add_parser("declare").add_argument("entry")
    args = p.parse_args()
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    suite_env.load(args.suite, args.scratch)
    fn = {"inventory": inventory, "gt-calls": gt_calls, "check-m": check_m, "check-s": check_s,
          "turn-text": turn_text, "tool-names": tool_names, "declare": declare}[args.cmd]
    result = fn(args)
    out.write(json.dumps(result, sort_keys=True, default=repr))
    out.write("\n")
    out.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
