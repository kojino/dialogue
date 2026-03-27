"""CLI entry point for the Taniguchi-Hirai dialogue system."""

import argparse
import logging
import sys

from src.orchestrator import Orchestrator


def main():
    parser = argparse.ArgumentParser(
        description="Taniguchi x Hirai researcher dialogue system"
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to discuss (omit for interactive mode)",
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Interactive REPL mode",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show orchestrator reasoning and retrieved passages",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=None,
        help="Override number of exchange rounds (default: from config)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild knowledge profiles before running",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Rebuild ChromaDB index before running",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    if args.rebuild:
        from src.knowledge.build_profiles import main as build_profiles
        build_profiles()

    if args.reindex:
        from src.knowledge.build_index import main as build_index
        build_index()

    if args.interactive:
        _interactive_mode(args)
    elif args.question:
        _single_question(args.question, args)
    else:
        parser.print_help()
        sys.exit(1)


def _single_question(question: str, args):
    if args.rounds:
        import src.config
        src.config.NUM_EXCHANGE_ROUNDS = args.rounds
    orchestrator = Orchestrator(verbose=args.verbose)
    orchestrator.run(question)


def _interactive_mode(args):
    print("Taniguchi x Hirai Dialogue System")
    print("Type your question, or 'quit' to exit.\n")

    orchestrator = None

    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not question or question.lower() in ("quit", "exit", "q"):
            print("Goodbye.")
            break

        # Create fresh orchestrator for each question
        if args.rounds:
            import src.config
            src.config.NUM_EXCHANGE_ROUNDS = args.rounds
        orchestrator = Orchestrator(verbose=args.verbose)
        orchestrator.run(question)
        print()


if __name__ == "__main__":
    main()
