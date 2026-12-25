# Provenance: written in this repository, 2026-12-24, for check S1 of the om-engine-sys crate audit.
"""Faults planted by hand in a copy of native/rt, to see whether shadow.cpp notices each.

    python3 -I -B shadow_plants.py list            the names
    python3 -I -B shadow_plants.py NAME DIR        plants NAME in DIR, a copy of native/rt
"""
import pathlib
import sys

POOL, SNAP, ENG, VAL, REF, MLX = ("rt_page_pool.cpp", "rt_snapshot_store.cpp", "rt_engine.cpp", "rt_plan_validator.cpp",
                                  "rt_reference_executor.cpp", "rt_mlx_model_executor.cpp")
FAULTS = {
    # name: (file, text there, text instead)
    "free-keeps-generation": (POOL, "        s.write_open = false;\n        bump_on_release(s);\n", "        s.write_open = false;\n"),
    "free-ignores-pins": (POOL, "        if (s->pins > 0) fail(RT_BUSY, at(i) + page_name(\"pinned\", pages[i]));\n", ""),
    "copy-drops-last-float": (POOL, "std::copy(slots_[src.index].data.begin(), slots_[src.index].data.end(), dp->data.begin());",
                              "std::copy(slots_[src.index].data.begin(), slots_[src.index].data.end() - 1, dp->data.begin());"),
    "host-slot-reused": (POOL, "if (!host_[h].used && !host_[h].retired) break;", "if ((!host_[h].used || h == 3) && !host_[h].retired) break;"),
    "relay-skips-position": (ENG, "it->second.next_pos != s.context_len", "it->second.next_pos + 1 < s.context_len"),
    "relay-keeps-old-source": (ENG, "        relay_src.clear();\n        for (size_t i = 0;", "        for (size_t i = 0;"),
    "short-buffer-eats-ticket": (ENG, "        if (out->token_capacity < total_tokens ||",
                                 "        if (out->token_capacity < total_tokens) { engine->tickets.erase(it); --engine->in_flight; rt::fail(RT_INVALID_ARGUMENT, \"small\"); }\n"
                                 "        if (out->token_capacity < total_tokens ||"),
    "shared-write-allowed": (VAL, "    if (written.empty()) return;\n", "    return;\n"),
    "draft-one-too-many": (REF, "if (j < D && tok == plan.draft_tokens[plan.seqs[orig[i]].draft_offset + j]) ++accepted;",
                           "if (j < D && (tok == plan.draft_tokens[plan.seqs[orig[i]].draft_offset + j] || (j == 3 && accepted == 3))) ++accepted;"),
    "snapshot-pin-leaks": (SNAP, "    for (const auto& [index, n] : adds) slots_[index].pins += n;", "    for (const auto& [index, n] : adds) slots_[index].pins += n + (index == 7);"),
    # MLX only
    "mlx-ahead-ignores-token": (MLX, "|| a.token != in.tokens[0] ||", "||"),
    "mlx-ahead-ignores-snapshot": (MLX, " || a.snap.index != s.snapshot_in.index ||\n            a.snap.generation != s.snapshot_in.generation)", ")"),
    "mlx-restore-low-bit": (POOL, "for (uint64_t k = 0; k < page_floats_; ++k) dst[k] = f32_to_bf16(hs.data[k]);",
                            "for (uint64_t k = 0; k < page_floats_; ++k) dst[k] = uint16_t(f32_to_bf16(hs.data[k]) ^ (k == 77));"),
    "mlx-write-keeps-ahead": (ENG, "    engine->executor->pools_changed();\n", ""),
}


def main(argv):
    if argv == ["list"]:
        print("\n".join(FAULTS))
        return 0
    name, where = argv
    file, old, new = FAULTS[name]
    path = pathlib.Path(where, file)
    text = path.read_text()
    if text.count(old) != 1:
        raise SystemExit("%s: the text to change occurs %d times in %s" % (name, text.count(old), file))
    path.write_text(text.replace(old, new))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
