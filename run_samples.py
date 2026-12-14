"""Generates the two required sample runs into samples/.   Usage: python run_samples.py

Run 1: a clear request that goes straight through.
Run 2: an ambiguous request. The clarifying questions are answered by a *simulated* hiring manager
       (an LLM playing a persona) so that the run is reproducible. Real use asks a real human.
"""
import sys
import uuid

from scout.config import missing_config
from scout.graph import build_graph
from scout.llm import LLMError, check_llm, get_llm
from scout.render import save_outputs
from scout.runner import Finished, Paused, resume_run, start_run
from scout.schemas import HiringRequest

RUNS = [
    ("sample1_clear_data_analyst_bangalore", HiringRequest(role="Data Analyst", location="Bangalore"), None),
    ("sample2_ambiguous_engineer_texas", HiringRequest(role="Engineer", location="Texas"),
     "You are a hiring manager who needs to hire a mid-level backend software engineer in Austin, Texas, on-site."),
]


def simulated_answers(persona: str, questions: list[str]) -> list[str]:
    llm = get_llm()
    return [llm.invoke(f"{persona}\nAnswer this question in one short sentence:\n{q}").text.strip() for q in questions]


def main():
    if (missing := missing_config()):
        sys.exit("Missing settings in .env: " + ", ".join(missing))
    try:
        check_llm()
    except LLMError as exc:
        sys.exit(f"STOPPED: {exc}")
    for folder, request, persona in RUNS:
        print(f"\n=== {folder} ===")
        graph, thread = build_graph(), str(uuid.uuid4())
        result = start_run(graph, request, thread, on_step=lambda n: print(f"  [{n}]"))
        while isinstance(result, Paused):
            print("  PAUSED. Questions:", result.payload.get("questions"))
            result = resume_run(graph, thread, simulated_answers(persona, result.payload["questions"]),
                                on_step=lambda n: print(f"  [{n}]"))
        assert isinstance(result, Finished)
        save_outputs(f"samples/{folder}", result.brief)
        print(f"  saved to samples/{folder}/")


if __name__ == "__main__":
    main()
