"""Run interactively or pass one question as an argument. No network or model."""

import sys

from evidroute.demo import EXAMPLES, inspect_question


def show(text):
    try:
        decision, answer = inspect_question(text)
    except ValueError as exc:
        print(exc)
        return
    print(f"{decision.state}  p={decision.p_value:.3f}  energy={decision.energy:.3f}")
    print(answer)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]))
    else:
        print("EvidRoute / transit desk · toy word vectors")
        print("\n".join(EXAMPLES))
        while True:
            try:
                question = input("\nAsk a question (Enter to quit) > ")
            except (EOFError, KeyboardInterrupt):
                break
            if not question.strip():
                break
            show(question)
