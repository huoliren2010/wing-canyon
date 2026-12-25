#!/usr/bin/env python3
"""Append a standardized postmortem entry (LL-XXX) to docs/LESSONS_LEARNED.md."""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
import re


def append_entry(target_path: Path, args: argparse.Namespace, forced_id: int | None = None) -> int:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    txt = target_path.read_text(encoding="utf-8") if target_path.exists() else "# LESSONS_LEARNED.md\n"
    nums = [int(m.group(1)) for m in re.finditer(r"###\s+LL-(\d+)", txt)]
    next_id = forced_id if forced_id is not None else (max(nums, default=0) + 1)
    entry = (
        f"\n### LL-{next_id:03d} | {args.date} | {args.title}\n"
        f"- **影响范围**：{args.scope}\n"
        f"- **故障现象**：{args.symptom}\n"
        f"- **根因层**：{args.root_cause}\n"
        f"- **为何漏审**：{args.qa_miss}\n"
        f"- **治本修复**：{args.fix}\n"
        f"- **回归验证**：{args.regression}\n"
        f"- **禁止反模式**：{args.anti_pattern}\n"
    )
    target_path.write_text(txt.rstrip() + "\n" + entry, encoding="utf-8")
    print(f"Recorded LL-{next_id:03d} -> {target_path}")
    return next_id


def main() -> int:
    parser = argparse.ArgumentParser(description="Append a new LL-XXX lesson to docs/LESSONS_LEARNED.md")
    parser.add_argument("--title", required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--symptom", required=True)
    parser.add_argument("--root-cause", required=True)
    parser.add_argument("--qa-miss", required=True)
    parser.add_argument("--fix", required=True)
    parser.add_argument("--regression", required=True)
    parser.add_argument("--anti-pattern", required=True)
    parser.add_argument("--date", default=dt.date.today().isoformat())
    parser.add_argument("--mirror", action="append", default=[], help="Optional extra LESSONS_LEARNED.md path(s) to sync")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    ll_path = repo_root / "docs" / "LESSONS_LEARNED.md"
    new_id = append_entry(ll_path, args)
    for m_path in args.mirror:
        p = Path(m_path).expanduser().resolve()
        if p.exists() or p.parent.exists():
            append_entry(p, args, forced_id=new_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
