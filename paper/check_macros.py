"""Lint paper.tex against the generated macros.

Fails when the text uses a generated value without closing it (``\\name`` followed by
a letter or a space, which TeX would swallow), and lists generated values that the
text never uses.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
names = set()
for generated in ("generated_values.tex", "generated_tables.tex"):
    names |= set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (HERE / generated).read_text()))
text = (HERE / "paper.tex").read_text()
bad = [(m.group(1), text.count("\n", 0, m.start()) + 1)
       for m in re.finditer(r"\\([A-Za-z]+)( )", text) if m.group(1) in names]
for name, line in bad:
    print(f"paper.tex:{line}: \\{name} is followed by a space; write \\{name}{{}}")
used = set(re.findall(r"\\([A-Za-z]+)", text))
unused = sorted(names - used)
print(f"{len(names & used)} generated macros used, {len(unused)} unused")
if "-v" in sys.argv:
    print("unused:", " ".join(unused))
sys.exit(1 if bad else 0)
