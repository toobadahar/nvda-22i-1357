"""Append one AI-interaction record to prompts.jsonl (README prompt schema).

Example:
  python scripts/log_prompt.py --task "scaffold" --prompt-file p.txt \
      --response "see transcripts/P001.md" --decision "accepted" \
      --verification "make test -> 9 passed" --evidence-ref "commit abc123"
"""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

REDACTIONS = [
    (re.compile(r"Bearer\s+\S+"), "Bearer [REDACTED]"),
    (re.compile(r"https://hooks\.slack\.com/\S+"), "[REDACTED_SLACK_WEBHOOK]"),
    (re.compile(r"(MARKET_API_TOKEN\s*=\s*)\S+"), r"\1[REDACTED]"),
]


def redact(text: str) -> str:
    for pattern, repl in REDACTIONS:
        text = pattern.sub(repl, text)
    return text


def next_id(log: Path) -> str:
    if not log.exists():
        return "P001"
    numbers = [int(m.group(1)) for line in log.read_text(encoding="utf-8").splitlines()
               if line.strip() and (m := re.fullmatch(r"P(\d+)", json.loads(line).get("id", "")))]
    return f"P{max(numbers, default=0) + 1:03d}"


def text_arg(value: str | None, path: str | None) -> str:
    return Path(path).read_text(encoding="utf-8") if path else (value or "")


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", default="prompts.jsonl")
    p.add_argument("--id")
    p.add_argument("--parent-id")
    p.add_argument("--tool", default="AI coding assistant")
    p.add_argument("--task", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--prompt")
    g.add_argument("--prompt-file")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--response")
    g.add_argument("--response-file")
    p.add_argument("--decision", required=True)
    p.add_argument("--verification", required=True)
    p.add_argument("--evidence-ref", required=True)
    a = p.parse_args(argv)

    log = Path(a.log)
    record = {
        "id": a.id or next_id(log),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": a.tool,
        "task": a.task,
        "prompt": redact(text_arg(a.prompt, a.prompt_file)),
        "response": redact(text_arg(a.response, a.response_file)),
        "parent_id": a.parent_id,
        "decision": redact(a.decision),
        "verification": redact(a.verification),
        "evidence_ref": a.evidence_ref,
    }
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"appended {record['id']} to {log}")
    return record


if __name__ == "__main__":
    main()
