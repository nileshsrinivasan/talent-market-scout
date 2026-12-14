"""Command-line runner.   Example:  python main.py "Data Analyst" "Bangalore" """
import argparse
import re
import sys
import uuid

from scout.config import missing_config
from scout.graph import build_graph
from scout.llm import LLMError, check_llm
from scout.render import save_outputs
from scout.runner import Finished, Paused, resume_run, start_run
from scout.schemas import HiringRequest


def ask_terminal(paused: Paused):
    """Show the pause to the human and collect their reply."""
    if paused.kind == "clarify":
        print("\n--- The agent needs a little more information ---")
        return [input(f"{i}. {q}\n   Your answer: ") for i, q in enumerate(paused.payload["questions"], 1)]
    print("\n--- Proposed search plan (press Enter to approve, or type a change) ---")
    for k, v in paused.payload["plan"].items():
        print(f"  {k}: {v}")
    return input("Your reply: ")


def main():
    ap = argparse.ArgumentParser(description="Talent Market Scout Agent")
    ap.add_argument("role", nargs="?", help='e.g. "Data Analyst"')
    ap.add_argument("location", nargs="?", help='e.g. "Bangalore"')
    ap.add_argument("--details", default="", help="optional: seniority, remote/on-site, currency...")
    ap.add_argument("--approve-plan", action="store_true", help="enable the second pause (approve the search plan)")
    ap.add_argument("--out", default="outputs", help="folder for the saved brief")
    args = ap.parse_args()

    if (missing := missing_config()):
        sys.exit("Missing settings in your .env file: " + ", ".join(missing) + "\nSee README.md, step 4.")

    try:
        check_llm()
    except LLMError as exc:
        sys.exit(f"\nSTOPPED: {exc}")

    role = args.role or input("Role (e.g. Data Analyst): ")
    location = args.location or input("Location (e.g. Bangalore): ")
    request = HiringRequest(role=role, location=location, details=args.details)

    graph, thread = build_graph(), str(uuid.uuid4())
    step = lambda name: print(f"  [{name}]")
    print("Working...")
    try:
        result = start_run(graph, request, thread, args.approve_plan, step)
        while isinstance(result, Paused):
            result = resume_run(graph, thread, ask_terminal(result), step)
    except LLMError as exc:
        sys.exit(f"\nSTOPPED: {exc}")

    assert isinstance(result, Finished)
    print("\n" + result.markdown)
    slug = re.sub(r"[^a-z0-9]+", "-", f"{role}-{location}".lower()).strip("-")
    folder = save_outputs(f"{args.out}/{slug}", result.brief)
    print(f"Saved brief.json, brief.md and questions.md in: {folder}")


if __name__ == "__main__":
    main()
