"""Scan Git-visible repository contents for known post-cutoff naming patterns."""

import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PATTERNS = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"\bgpt[- ](?:[5-9]|[1-9]\d)(?=[.\-\s:]|$)",
    r"\bclaude[- ](?:opus[- ]|sonnet[- ]|haiku[- ])?[4-9](?:[.-][5-9]|[.-]\d{2,})\b",
    r"\bgemini[- ](?:[3-9]|[1-9]\d)(?=[.\-\s:]|$)",
    r"\bqwen(?:\s|-)?3[.][5-9]\b",
    r"\bdeepseek[- ](?:v3[.][1-9]|v[4-9]|r2)\b",
    r"\bopenai[-_ ](?:apps[-_ ]sdk|agentkit)\b",
    r"\b(?:a(?:2)ui|agent[- ]payment[- ]protocol)\b",
    r"\blanggraph[=<> ]+1[.]\d",
))


def main():
    files = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT,
    ).decode("utf-8").split("\0")
    found = 0
    scanned = 0
    for relative in sorted(set(filter(None, files))):
        path = ROOT / relative
        if not path.is_file():
            continue
        payload = path.read_bytes()
        if b"\x00" in payload:
            continue
        content = payload.decode("utf-8", errors="replace")
        scanned += 1
        for number, line in enumerate([relative, *content.splitlines()]):
            for pattern in PATTERNS:
                for match in pattern.finditer(line):
                    print(f"{relative}:{number}: {match.group()}")
                    found += 1
    print(f"{scanned} 个仓库文本文件，{found} 命中")
    return bool(found)


if __name__ == "__main__":
    sys.exit(main())
