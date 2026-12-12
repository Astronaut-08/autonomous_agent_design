"""Запуск Shopping Agent: CLI з SqliteSaver (збереження стану) і HITL для place_order."""
from __future__ import annotations

import argparse
import uuid

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from config import CHECKPOINT_DB, RECURSION_LIMIT
from graph import build_graph

DEFAULT_TASK = (
    "Знайди 3 найкращих варіанти бездротових навушників до 3000 грн: порівняй ціни, перевір наявність, "
    "порахуй повну вартість з доставкою до Львова, запропонуй оптимальний вибір."
)


def run(app, payload, config) -> None:
    """Стрімить оновлення; при interrupt питає людину і продовжує через Command(resume=...)."""
    while True:
        interrupted = None
        for chunk in app.stream(payload, config, stream_mode="updates"):
            if "__interrupt__" in chunk:
                interrupted = chunk["__interrupt__"][0].value
                break
            for node, update in chunk.items():
                if node == "planner":
                    print("\n[PLAN]")
                    for i, s in enumerate(update["plan"], 1):
                        print(f"  {i}. {s}")
                elif node == "executor":
                    step, result = update["past_steps"][-1]
                    print(f"\n[EXECUTE] {step}\n  -> {str(result)[:400]}")
                elif node == "replanner":
                    if update.get("response"):
                        print("\n[REPLAN] завершую")
                    else:
                        print("\n[REPLAN] оновлений план:")
                        for i, s in enumerate(update["plan"], 1):
                            print(f"  {i}. {s}")
        if interrupted is None:
            break
        print("\n=== ПОТРІБНЕ ПІДТВЕРДЖЕННЯ ЛЮДИНИ (HITL) ===")
        for k, v in interrupted.items():
            print(f"  {k}: {v}")
        answer = input("Ваша відповідь (yes/no): ").strip()
        payload = Command(resume=answer)

    final = app.get_state(config).values.get("response", "(відповіді немає)")
    print("\n=== ФІНАЛЬНА ВІДПОВІДЬ ===\n" + final)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default=DEFAULT_TASK)
    ap.add_argument("--thread", default=None, help="thread_id; той самий id продовжує збережену сесію")
    ap.add_argument("--resume", action="store_true", help="продовжити зупинену сесію з --thread")
    ap.add_argument("--order", action="store_true", help="додати до запиту оформлення замовлення (демо HITL)")
    ap.add_argument("--mermaid", action="store_true", help="вивести граф у Mermaid і вийти")
    args = ap.parse_args()

    query = args.query
    if args.order:
        query += " Після вибору оформи замовлення 1 шт. на адресу: Львів, вул. Городоцька 1, оплата карткою."

    with SqliteSaver.from_conn_string(str(CHECKPOINT_DB)) as saver:
        app = build_graph(saver)
        if args.mermaid:
            print(app.get_graph().draw_mermaid())
            return
        thread_id = args.thread or str(uuid.uuid4())[:8]
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}
        print(f"thread_id = {thread_id}")
        payload = None if args.resume else {"input": query, "past_steps": [], "response": "", "step_count": 0, "tools_used": []}
        run(app, payload, config)


if __name__ == "__main__":
    main()
