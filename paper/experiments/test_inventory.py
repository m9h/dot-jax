"""Run the test suite and record what passed, per test file.

    uv run --no-sync python paper/experiments/test_inventory.py

Writes paper/results/tests.json. The manuscript takes its test counts from
that file, so they cannot drift from the suite.
"""

import collections
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "paper", "results", "tests.json")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        report = os.path.join(tmp, "junit.xml")
        run = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider",
                              f"--junitxml={report}"], cwd=ROOT)
        cases = ET.parse(report).getroot().iter("testcase")
        files = collections.defaultdict(collections.Counter)
        for case in cases:
            name = case.get("classname").split(".")[1]
            tags = {child.tag for child in case}
            outcome = ("skipped" if "skipped" in tags else
                       "failed" if tags & {"failure", "error"} else "passed")
            files[name][outcome] += 1
    total = collections.Counter()
    for counts in files.values():
        total.update(counts)
    import jax
    result = {"exit_code": run.returncode, "device": str(jax.devices()[0]), "jax": jax.__version__,
              "collected": sum(total.values()), "passed": total["passed"],
              "skipped": total["skipped"], "failed": total["failed"],
              "files": {name: dict(counts) for name, counts in sorted(files.items())}}
    with open(OUT, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "files"}))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
