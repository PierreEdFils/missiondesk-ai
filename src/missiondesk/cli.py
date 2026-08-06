"""Command-line interface for quick local checks."""

from __future__ import annotations

import argparse

from .service import MissionDeskService


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one MissionDesk inquiry.")
    parser.add_argument("inquiry", help="French or English nonprofit inquiry")
    args = parser.parse_args()

    response = MissionDeskService().handle(args.inquiry)
    print(f"Language: {response.language.value}")
    print(f"Route: {response.intent.value}")
    print(f"Mode: {response.mode}")
    print(f"Human review: {response.escalation_required}")
    print(f"\n{response.answer}")
    if response.citations:
        print("\nSources:")
        for citation in response.citations:
            print(f"- {citation.title}: {citation.url}")


if __name__ == "__main__":
    main()
