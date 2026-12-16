# Provenance: written in this repository, 2026-12-16, for finding F4 of evidence/review/t-b-R15.txt. Consumer: README.txt.
"""The shader's CORDIC constants against om-fixed's, number by number. python3 -I constants.py <shader> <cordic.rs>"""
import re, sys
shader, rust = (open(p).read() for p in sys.argv[1:])
def table(text, name):
    # The declaration, not a mention in a comment.
    body = re.search(r"(?m)^(?:pub )?const(?:ant long)? " + name + r"[^=]*=\s*(\[[^\]]*\]|\{[^}]*\}|[^;]*);", text)[1]
    return [int(n.replace("_", "")) for n in re.findall(r"-?\d[\d_]*", re.sub(r"//.*|(?<=\d)_?(?:i128|i64|L)\b", "", body))]
bad = 0
for s, r in (("kCircularGain", "CIRCULAR_GAIN"), ("kAtanPi", "ATAN_PI")):
    a, b = table(shader, s), table(rust, r)
    bad |= a != b
    print("%s: %d numbers, %s" % (s, len(a), "equal to om-fixed's" if a == b else "NOT EQUAL"))
sys.exit(bad)
