"""Which Unicode scalar values Python's str.strip() removes (the Jinja `trim` filter is
str.strip() with no argument). Written to a file the Rust test compares its own trim against, for
every scalar value, so the white-space rule of the typed template is checked against the
reference and not against a list copied from memory.

    python -I whitespace.py <out file>
"""
import sys


def main():
    out = []
    start = None
    prev = None
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        stripped = (chr(cp) + "x").strip() == "x"
        # A value counts only if it is removed from both ends.
        both = stripped and ("x" + chr(cp)).strip() == "x"
        assert stripped == both, hex(cp)
        if both:
            if start is None:
                start = cp
            prev = cp
        elif start is not None:
            out.append((start, prev))
            start = None
    if start is not None:
        out.append((start, prev))
    with open(sys.argv[1], "w", encoding="ascii", newline="\n") as f:
        f.write("# code points str.strip() removes, as inclusive ranges in hex\n")
        for a, b in out:
            f.write("%x-%x\n" % (a, b))
    print("ranges=%d" % len(out))


if __name__ == "__main__":
    main()
