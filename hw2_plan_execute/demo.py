"""Демонстрація всіх чотирьох завдань.

python demo.py task1
python demo.py task2-start      # зупиняється посередині, процес завершується
python demo.py task2-resume     # НОВИЙ процес продовжує з того самого місця
python demo.py task3
python demo.py task4            # approve, reject, edit (автоматично)
python demo.py chat             # власний запит, рішення приймаєте ви
"""
import json
import sys

from langgraph.types import Command

from plan_execute import build_graph, make_saver, initial_state


def config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}


def run(app, payload, cfg, **kwargs) -> None:
    """Виконати граф і друкувати кожне нове повідомлення."""
    for update in app.stream(payload, cfg, stream_mode="updates", **kwargs):
        for node, data in update.items():
            if node == "__interrupt__":
                continue
            for message in (data or {}).get("messages", []):
                print(f"\n[{node}] {message.content}")
            if node == "replanner" and not data:
                print("\n[replanner] continue")


def pending_interrupt(app, cfg) -> dict | None:
    interrupts = [i for task in app.get_state(cfg).tasks for i in task.interrupts]
    return interrupts[0].value if interrupts else None


def show_state(app, cfg) -> None:
    snapshot = app.get_state(cfg)
    values = snapshot.values
    print(f"\nthread_id={cfg['configurable']['thread_id']}")
    if not values:
        print("  стан порожній")
        return
    print(f"  current_step={values['current_step']} із {len(values['plan'])}, "
          f"completed={values['completed']}, наступний вузол={snapshot.next}")
    print(f"  plan={values['plan']}")
    for result in values["results"]:
        print(f"  {result[:200]}")


def header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def start_thread(app, saver, thread_id: str, request: str, **kwargs) -> dict:
    saver.delete_thread(thread_id)  # щоб повторний запуск демо починався з нуля
    cfg = config(thread_id)
    header(f"[{thread_id}] {request}")
    run(app, initial_state(request), cfg, **kwargs)
    return cfg


def task1(app, saver):
    for i, request in enumerate([
        "Які є веганські десерти?",
        "Підбери веганський десерт і веганський напій та порахуй вартість",
        "Перевір, чи є DISH-006 і DISH-011, і порахуй суму тільки за доступні страви",
    ], 1):
        start_thread(app, saver, f"task1-{i}", request)


def task2_start(app, saver):
    cfg = start_thread(
        app, saver, "session-001",
        "Знайди безглютенову основну страву, перевір наявність і порахуй 2 порції",
        interrupt_after=["replanner"], durability="sync",  # зупинка після першого кроку
    )
    header("ЗУПИНЕНО після першого кроку. Стан у agent_state.db:")
    show_state(app, cfg)
    print("\nТепер запустіть: python demo.py task2-resume")


def task2_resume(app, saver):
    cfg = config("session-001")
    header("ВІДНОВЛЕНИЙ стан (новий процес)")
    show_state(app, cfg)
    if app.get_state(cfg).next:
        header("Продовжуємо: invoke(None), planner повторно не викликається")
        run(app, None, cfg)
    else:
        print("\nНемає що продовжувати: спершу python demo.py task2-start")
        return
    header("Незалежність thread_id")
    show_state(app, config("session-002-empty"))
    other = start_thread(app, saver, "session-002", "О котрій кафе відчиняється в суботу?")
    show_state(app, other)
    show_state(app, cfg)


def task3(app, saver):
    for i, request in enumerate([
        "Чи є доставка і від якої суми вона безкоштовна?",        # -> search_knowledge
        "Порахуй вартість: 2 порції DISH-002 і 1 DISH-011",       # -> calculate_order
        "Які напої є дешевше 100 грн?",                           # -> search_items
    ], 1):
        start_thread(app, saver, f"task3-{i}", request)


ORDER_REQUEST = "Оформи замовлення: 2 порції DISH-010, ім'я Олена, столик 4"


def task4(app, saver):
    scenarios = {
        "approve": {"action": "approve"},
        "reject": {"action": "reject", "reason": "Гість передумав"},
        "edit": {"action": "edit", "args": {"table_number": 7}},
    }
    for name, decision in scenarios.items():
        cfg = start_thread(app, saver, f"hitl-{name}", ORDER_REQUEST)
        details = pending_interrupt(app, cfg)
        if details is None:
            print("\nМодель не викликала place_order, interrupt не спрацював.")
            continue
        print("\n[INTERRUPT]", json.dumps(details, ensure_ascii=False, indent=2))
        print("\nСтан збережено, чекає вузол:", app.get_state(cfg).next)
        print("Рішення людини:", decision)
        run(app, Command(resume=decision), cfg)


def ask_human() -> dict:
    while True:
        choice = input("\n[a]pprove / [r]eject / [e]dit: ").strip().lower()
        if choice == "a":
            return {"action": "approve"}
        if choice == "r":
            return {"action": "reject", "reason": input("Причина: ")}
        if choice == "e":
            try:
                return {"action": "edit", "args": json.loads(input('Нові параметри, напр. {"table_number": 7}: '))}
            except json.JSONDecodeError as e:
                print("Це не JSON:", e)


def chat(app, saver):
    thread_id = input("thread_id [chat]: ").strip() or "chat"
    cfg = config(thread_id)
    while True:
        details = pending_interrupt(app, cfg)
        if details:  # є незавершене підтвердження, навіть після перезапуску
            print("\n[INTERRUPT]", json.dumps(details, ensure_ascii=False, indent=2))
            run(app, Command(resume=ask_human()), cfg)
            continue
        request = input("\nВи (порожньо = вихід): ").strip()
        if not request:
            return
        run(app, initial_state(request), cfg)


COMMANDS = {
    "task1": task1, "task2-start": task2_start, "task2-resume": task2_resume,
    "task3": task3, "task4": task4, "chat": chat,
}


def main(argv: list[str], llm=None) -> None:
    if len(argv) != 1 or argv[0] not in COMMANDS:
        sys.exit(__doc__)
    saver = make_saver()
    COMMANDS[argv[0]](build_graph(llm=llm, checkpointer=saver), saver)


if __name__ == "__main__":
    main(sys.argv[1:])
