"""Update expired future-intent dates in WebVoyager benchmark tasks using an LLM."""

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

from openai import OpenAI

DATE_RE = re.compile(
    r"\b("
    r"20[0-9]{2}"
    r"|january|february|march|april|may|june|july|august|september|october|november|december"
    r"|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec"
    r")\b",
    re.IGNORECASE,
)

SYSTEM_PROMPT = """\
You are a benchmark maintenance assistant. Your job is to update task prompts that \
contain dates which are meant to be in the future but have now passed.

Rules:
1. If the task is about booking, reserving, or finding availability for something \
(hotel, flight, restaurant, event, etc.) and the date has already passed, replace \
that date with a new date that falls between {window_start} and {window_end} \
(inclusive). Multi-day stays or ranges must fit entirely inside that window. Preserve the \
exact format of the original date (e.g. if the original says "April 1", the new \
date should be written as "Month Day" like "September 1", not "Sep. 1st" or "09/01").
2. If the task is about finding historical information or past records (e.g. "papers \
published in March 2024", "articles from October 2023", "books released in 2023"), \
do NOT change the date — those are intentionally in the past.
3. If no date update is needed (no dates, or dates are appropriate as-is), return \
the task prompt unchanged.
4. Return ONLY the updated task prompt, nothing else — no explanation, no commentary.\
"""


def needs_date_check(ques: str) -> bool:
    return bool(DATE_RE.search(ques))


def update_task(client: OpenAI, ques: str, today: date, model: str, window: tuple[date, date]) -> str:
    fmt = "%B %d, %Y"  # e.g. "May 26, 2026"
    user_msg = f"Today's date is {today.strftime(fmt)}.\n\n{ques}"
    system = SYSTEM_PROMPT.format(
        window_start=window[0].strftime(fmt), window_end=window[1].strftime(fmt)
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_msg},
        ],
        temperature=0,
        max_tokens=512,
    )
    return response.choices[0].message.content.strip()


def main():
    parser = argparse.ArgumentParser(description="Update expired dates in WebVoyager tasks")
    parser.add_argument("--input", required=True, help="Input JSONL file")
    parser.add_argument("--output", help="Output JSONL file (default: stdout)")
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI model to use")
    parser.add_argument("--dry-run", action="store_true", help="Print changed lines only, no output file")
    parser.add_argument("--start", required=True, type=date.fromisoformat, help="Earliest new date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, type=date.fromisoformat, help="Latest new date (YYYY-MM-DD)")
    args = parser.parse_args()

    client = OpenAI()
    today = date.today()

    input_path = Path(args.input)
    out_file = open(args.output, "w") if args.output and not args.dry_run else None

    try:
        with open(input_path) as f:
            lines = [line for line in f if line.strip()]

        total = len(lines)
        changed = 0

        for i, line in enumerate(lines):
            record = json.loads(line)
            ques = record["ques"]

            if needs_date_check(ques):
                updated = update_task(client, ques, today, args.model, (args.start, args.end))
                if updated != ques:
                    changed += 1
                    if args.dry_run:
                        print(f"[{record['id']}]")
                        print(f"  OLD: {ques}")
                        print(f"  NEW: {updated}")
                        print()
                    record = {**record, "ques": updated}

            out_line = json.dumps(record)
            if out_file:
                out_file.write(out_line + "\n")
            elif not args.dry_run:
                print(out_line)

            if (i + 1) % 50 == 0:
                print(f"  [{i+1}/{total}] processed, {changed} changed so far", file=sys.stderr)

        print(f"Done: {total} tasks processed, {changed} updated.", file=sys.stderr)

    finally:
        if out_file:
            out_file.close()


if __name__ == "__main__":
    main()
