"""The pinned suite (`bfcl-eval==2026.3.23`), imported module by module.

Provenance: written in this repository (2026-12-20) for the shared PR-HAR-1
adapter. No code of the suite is carried: every behaviour below that the
suite defines is called in the suite, from the unpacked package whose
directory is passed in.

This module runs only under the suite's interpreter (a virtual environment
outside the repository that holds the suite's pinned requirements, see
README.md). Gate P4's fallback is how it imports: never the package's
command (`bfcl_eval.__main__`, `_llm_response_generation`, which pull the
model clients), never `memory_vector` (faiss, sentence-transformers). Set M
needs only these modules of the suite and, outside it, `mpmath`, `filelock`,
`tenacity` and the three `tree_sitter` packages the suite pins:

- bfcl_eval.utils (load_dataset_entry, load_ground_truth_entry)
- bfcl_eval.model_handler.utils (convert_to_tool, convert_to_function_call)
- bfcl_eval.constants.type_mappings (GORILLA_TO_OPENAPI)
- bfcl_eval.constants.enums (ModelStyle)
- bfcl_eval.constants.default_prompts (MAXIMUM_STEP_LIMIT)
- bfcl_eval.constants.executable_backend_config
- bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils and multi_turn_checker
- the backends they import from func_source_code.

Set S's checker (`ast_checker`) imports `constants.model_config`, which
imports every model client the suite ships; it is imported only when set S is
checked (`ast_module()`).

Importing `bfcl_eval.constants.eval_config` creates `result/`, `score/` and
`.file_locks/` under BFCL_PROJECT_ROOT. `load()` sets that variable to a
scratch directory it is given, so the unpacked suite is never written to.
"""
import importlib
import json
import os
import sys

SUITE_VERSION = "2026.3.23"
MULTI_TURN_SETS = ("multi_turn_base", "multi_turn_miss_param", "multi_turn_long_context")
EXCLUDED_SETS = ("multi_turn_miss_func",)
SINGLE_TURN_SETS = ("simple_python", "multiple", "parallel", "parallel_multiple")
# The model name the adapter's own executions use for the suite's instance
# names (execute_multi_turn_func_call keys its instances by it).
EXEC_NAME = "har1_adapter"

_mods = {}


class SuiteError(Exception):
    pass


def load(suite_dir, scratch_root):
    if _mods:
        return _mods
    pkg = os.path.join(suite_dir, "bfcl_eval")
    if not os.path.isfile(os.path.join(pkg, "__init__.py")):
        raise SuiteError(f"no bfcl_eval package under {suite_dir!r} (file bfcl_eval/__init__.py missing)")
    os.makedirs(scratch_root, exist_ok=True)
    os.environ["BFCL_PROJECT_ROOT"] = scratch_root
    if suite_dir not in sys.path:
        sys.path.insert(0, suite_dir)
    names = {
        "utils": "bfcl_eval.utils",
        "mh_utils": "bfcl_eval.model_handler.utils",
        "types": "bfcl_eval.constants.type_mappings",
        "enums": "bfcl_eval.constants.enums",
        "prompts": "bfcl_eval.constants.default_prompts",
        "backend_cfg": "bfcl_eval.constants.executable_backend_config",
        "mt_utils": "bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils",
        "mt_checker": "bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker",
        "eval_config": "bfcl_eval.constants.eval_config",
    }
    for key, name in names.items():
        _mods[key] = importlib.import_module(name)
    got = os.path.realpath(_mods["utils"].__file__)
    if not got.startswith(os.path.realpath(pkg) + os.sep):
        raise SuiteError(f"bfcl_eval.utils was imported from {got!r}, not from {pkg!r}")
    return _mods


def ast_module():
    return importlib.import_module("bfcl_eval.eval_checker.ast_eval.ast_checker")


def category_of(entry_id):
    cat, _, n = entry_id.rpartition("_")
    if not cat or not n.isdigit():
        raise SuiteError(f"entry id {entry_id!r} is not <category>_<number>")
    if cat not in MULTI_TURN_SETS + EXCLUDED_SETS + SINGLE_TURN_SETS:
        raise SuiteError(f"entry id {entry_id!r}: category {cat!r} is in neither set M nor set S")
    return cat


_entries = {}
_answers = {}


def entries(category):
    """The category's entries as the suite's generation path loads them
    (`load_dataset_entry(category)`: function documents populated, the
    language hint added)."""
    if category not in _entries:
        _entries[category] = {e["id"]: e for e in _mods["utils"].load_dataset_entry(category)}
    return _entries[category]


def answers(category):
    if category not in _answers:
        _answers[category] = {a["id"]: a for a in _mods["utils"].load_ground_truth_entry(category)}
    return _answers[category]


def entry(entry_id):
    cat = category_of(entry_id)
    e = entries(cat).get(entry_id)
    if e is None:
        raise SuiteError(f"entry {entry_id!r} is not in the suite's data for {cat!r}")
    return e


def answer(entry_id):
    cat = category_of(entry_id)
    a = answers(cat).get(entry_id)
    if a is None:
        raise SuiteError(f"entry {entry_id!r} has no possible answer in the suite's data for {cat!r}")
    return a


def openai_tools(functions):
    """The suite's own conversion of function documents for an
    OpenAI-completions function-calling model (the handler's _compile_tools)."""
    m = _mods
    return m["mh_utils"].convert_to_tool(
        functions, m["types"].GORILLA_TO_OPENAPI, m["enums"].ModelStyle.OPENAI_COMPLETIONS
    )


def is_long_context(entry_id):
    # The runner's own test: "long_context" in the category.
    return "long_context" in category_of(entry_id) or "composite" in category_of(entry_id)


def execute(entry_id, call_strings, exec_name=EXEC_NAME):
    """Runs decoded calls against the entry's backends exactly as the suite's
    runner does (execute_multi_turn_func_call, is_evaL_run False); the
    instances persist in the suite module between calls of one process."""
    e = entry(entry_id)
    return _mods["mt_utils"].execute_multi_turn_func_call(
        call_strings,
        e.get("initial_config", {}),
        e["involved_classes"],
        exec_name,
        entry_id,
        long_context=is_long_context(entry_id),
        is_evaL_run=False,
    )


def decode_call(name, arguments_text):
    """The runner's decode of one function-calling tool call
    (OpenAI completions handler: decode_execute -> convert_to_function_call)."""
    return _mods["mh_utils"].convert_to_function_call([{name: arguments_text}])


def state_of(instances):
    """The backends' state the suite's state checker compares (every attribute
    not starting with "_"), as canonical text: one line per class, sorted."""
    lines = []
    for cls in sorted(instances):
        attrs = {k: v for k, v in vars(instances[cls]).items() if not k.startswith("_")}
        lines.append(cls + "\t" + _stable(attrs))
    return "\n".join(lines) + "\n"


def _stable(v, path=()):
    """A deterministic text of a value. An object already on the path from the
    root (a back-reference such as a directory's parent) is written as
    <ref TypeName depth> instead of being entered again."""
    if isinstance(v, (dict, list, tuple, set)) or (hasattr(v, "__dict__") and not isinstance(v, type)):
        for depth, seen in enumerate(path):
            if seen is v:
                return f"<ref {type(v).__name__} {depth}>"
        path = path + (v,)
    if isinstance(v, dict):
        return "{" + ",".join(repr(k) + ":" + _stable(v[k], path) for k in sorted(v, key=repr)) + "}"
    if isinstance(v, (list, tuple)):
        o = "[" if isinstance(v, list) else "("
        c = "]" if isinstance(v, list) else ")"
        return o + ",".join(_stable(x, path) for x in v) + c
    if isinstance(v, set):
        return "set(" + ",".join(sorted(_stable(x, path) for x in v)) + ")"
    if hasattr(v, "__dict__") and not isinstance(v, type):
        # The suite's private-attribute rule applies at every depth: its
        # checker compares nested objects with their own __eq__, which never
        # reads an attribute starting with "_" (File._last_modified is the
        # wall clock at creation, gorilla_file_system.py), so such an
        # attribute is not part of the state P7 compares.
        return type(v).__name__ + _stable({k: x for k, x in vars(v).items() if not k.startswith("_")}, path)
    return repr(v)


def step_limit():
    return _mods["prompts"].MAXIMUM_STEP_LIMIT


def additional_function_prompt():
    return _mods["prompts"].DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC


def multi_turn_check(entry_id, decoded_turns, checker_name):
    """The suite's multi-turn checker on decoded calls (list per turn of list
    per step of call strings), against the entry's ground truth. The entry is
    the one the evaluation path loads (load_dataset_entry, "function" removed
    as _evaluate_single_multi_turn_entry removes it)."""
    import copy
    e = copy.deepcopy(entry(entry_id))
    e.pop("function", None)
    gt = answer(entry_id)["ground_truth"]
    if len(decoded_turns) != len(gt):
        return {
            "valid": False,
            "error_type": "multi_turn:force_terminated",
            "error_message": f"turns={len(decoded_turns)}, ground_truth_turns={len(gt)}",
        }
    return _mods["mt_checker"].multi_turn_checker(
        decoded_turns, gt, e, category_of(entry_id), checker_name
    )


def to_jsonable(x):
    return json.loads(json.dumps(x, default=repr))
