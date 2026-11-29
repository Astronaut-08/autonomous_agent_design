import os, dotenv
dotenv.load_dotenv()

import json
import re
import sqlite3
from pathlib import Path
from typing import Literal

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama

from menu_data import find_dish
from hitl import approval_node, step_update, validate_args
from schema import Plan, PlanExecuteState, ReplaceDecision
from tools import TOOLS, TOOLS_BY_NAME, RISKY_TOOLS, VALIDATION_ERROR

DB_PATH = Path(__file__).parent / "agent_state.db"
MAX_EXECUTED_STEPS = 8  # запобіжник від нескінченного перепланування
MAX_TOOL_ATTEMPTS = 3   # скільки разів модель може виправити параметри в межах кроку

TOOLS_HELP = """Доступні tools:
- search_items: знайти страви в меню (категорія, дієта, алергени, ціна, час)
- get_item_details: склад і деталі страви за id
- check_availability: чи доступні страви за id
- calculate_order: порахувати суму (нічого не замовляє)
- search_knowledge: довідка про кафе (графік, доставка, бронювання, оплата, правила)
- place_order: ОФОРМИТИ замовлення (лише якщо клієнт прямо про це просить)

У меню є тільки категорії: супи, салати, основні страви, десерти, напої."""

PLANNER_PROMPT = """Ти планувальник асистента кафе. Склади план з 1-5 кроків.
Правила:
- Простий запит = 1 крок. Не додавай того, про що клієнт не просив.
- У кроці напиши назву tool і що знайти звичайними словами.
- search_items вже показує лише доступні страви та перелічує недоступні, тому check_availability після нього не потрібен.
- Заміна недоступної страви = search_items у тій самій категорії без назви страви.
- Якщо клієнт просить суму, останній крок обов'язково calculate_order (1 порція, якщо кількість не названа).
"""

EXECUTOR_PROMPT = """Виконай РІВНО ОДИН крок плану, викликавши відповідний tool.

Допустимі значення параметрів search_items (тільки англійською):
- category: soups (супи), salads (салати), mains (основні страви, м'ясо, риба), desserts, drinks (напої, лимонад, кава)
- dietary_tags: список із vegan, vegetarian, gluten_free (безглютенове), lactose_free (безлактозне, без молочного), high_protein
- exclude_allergens: список із gluten, dairy (молочне), eggs, fish, sesame
- query: ЛИШЕ назва страви чи інгредієнт, наприклад "лосось". В інших випадках не передавай.
Для заміни недоступної страви передай тільки category (і названі клієнтом обмеження), без query.
Якщо calculate_order повернув unavailable, порахуй ще раз без цих позицій.
Передавай тільки ті фільтри, які є в запиті клієнта. Списки передавай як JSON-масив.

id страв бери лише з попередніх результатів або з запиту, не вигадуй.
Не вигадуй ім'я клієнта та номер столика."""



# ── Ваші tools (з ДЗ1 або нові) ─────────────────────────────────
def _last_request(state: PlanExecuteState) -> str:
    return next(m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)) # type:ignore

CATEGORY_NAMES = {"soups": "супи", "salads": "салати", "mains": "основні страви",
                  "desserts": "десерти", "drinks": "напої"}
TOOL_JSON = re.compile(r"(search_items|calculate_order|place_order)[^:{]*: (\{.*\})$")


def summarize_money(results: list[str]) -> str | None:
    """Відповідь про суму та замовлення складає КОД, а не LLM.

    Маленькі моделі писали «оформлено», коли замовлення лише порахували.
    Повертає None, якщо в запиті не було ні розрахунку, ні замовлення.
    """
    quote, order, rejected, money = None, None, False, False
    unavailable, empty, found, alternatives = {}, set(), set(), {}
    last_search = None
    for line in "\n".join(results).splitlines():
        if "place_order" in line and ("ВІДХИЛЕНО" in line or "НЕ виконано" in line
                                      or "невалідні" in line):
            money = rejected = True
        if line.startswith("  аргументи: ") and last_search is not None:
            category = json.loads(line.removeprefix("  аргументи: ")).get("category")
            if category:
                (found if last_search else empty).add(category)
            last_search = None
        match = TOOL_JSON.search(line)
        if not match:
            continue
        name, data = match.group(1), json.loads(match.group(2))
        if name == "search_items":
            last_search = bool(data.get("items") or data.get("unavailable_matches"))
            for dish in data.get("unavailable_matches", []):
                unavailable[dish["id"]] = dish["name"]
            for dish in data.get("items", []):
                alternatives[dish["id"]] = dish
            continue
        money = True
        for dish_id in data.get("unavailable", []):
            dish = find_dish(dish_id)
            unavailable[dish_id] = dish["name"] if dish else dish_id
        if name == "place_order" and data.get("status") == "placed":
            order = data
        elif name == "calculate_order" and "total" in data:
            quote = data
    if not money:
        return None

    shown = order or quote
    if order:
        text = [f"Замовлення {order['order_id']} оформлено (столик {order['table_number']})."]
    elif rejected:
        text = ["Замовлення НЕ оформлено."]
    elif quote:
        text = ["Це лише розрахунок, замовлення НЕ оформлено."]
    else:
        text = ["Суму порахувати не вдалося, замовлення НЕ оформлено."]
    if shown:
        text += [f"- {l['name']} x {l['quantity']} = {l['line_total']} грн" for l in shown["lines"]]
        text.append(f"Разом: {shown['total']} грн.")
    if unavailable:
        text.append("Зараз недоступно: " + ", ".join(unavailable.values()) + ".")
        categories = {find_dish(i)["category"] for i in unavailable if find_dish(i)} # type: ignore
        used = {l["id"] for l in shown["lines"]} if shown else set()
        options = [f"{d['name']} ({d['price']} грн)" for i, d in alternatives.items()
                   if d["category"] in categories and i not in used]
        if options:
            text.append("Можлива заміна: " + ", ".join(options) + ".")
    if empty - found:
        names = ", ".join(CATEGORY_NAMES[c] for c in sorted(empty - found))
        text.append(f"За вашими умовами нічого не знайдено в категоріях: {names}.")
    return "\n".join(text)


def build_graph(llm=None, checkpointer=None):
    if llm is None:
        # ── LLM ──────────────────────────────────────────────────────────
        llm = ChatOllama(model=os.getenv('LLM_MODEL', 'qwen3'), temperature=0, reasoning=False)
    planner_llm = llm.with_structured_output(Plan)
    replanner_llm = llm.with_structured_output(ReplaceDecision)
    executor_llm = llm.bind_tools(TOOLS)

    # ── Planner ──────────────────────────────────────────────────
    def planner_node(state: PlanExecuteState) -> dict:
        plan = planner_llm.invoke([
            SystemMessage(PLANNER_PROMPT + TOOLS_HELP),
            HumanMessage(_last_request(state)),
        ])
        listing = "\n".join(f"{i}. {s}" for i, s in enumerate(plan.steps, 1)) # type: ignore
        # Скидаємо все, що лишилося від попереднього запиту в цьому thread_id
        return {
            "plan": plan.steps, # type: ignore
            "current_step": 0,
            "results": [],
            "completed": False,
            "pending_action": None,
            "final_answer": "",
            "messages": [AIMessage(content=f"Ціль: {plan.goal}\nПлан:\n{listing}")], # type: ignore
        }

    # ── Executor ─────────────────────────────────────────────────
    def executor_node(state: PlanExecuteState) -> dict:
        step = state["plan"][state["current_step"]]
        messages = [
            SystemMessage(EXECUTOR_PROMPT),
            HumanMessage(
                f"Запит клієнта: {_last_request(state)}\n"
                f"Крок: {step}\n"
                f"Попередні результати: {state['results']}"
            ),
        ]
        outputs, errors, risky = [], [], None

        for _ in range(MAX_TOOL_ATTEMPTS):
            response = executor_llm.invoke(messages)
            if not response.tool_calls:
                if not outputs and not errors:
                    outputs.append(str(response.content))
                break

            errors, replies, recalculate = [], [], False
            for call in response.tool_calls:
                name, args = call["name"], call["args"]
                if name not in TOOLS_BY_NAME:
                    reply = f"{VALIDATION_ERROR}: інструмента {name} немає"
                    errors.append(f"{name}: {reply}")
                elif name in RISKY_TOOLS:
                    # Ризикову дію з помилкою НЕ повторюємо: модель могла б вигадати
                    # відсутні дані (наприклад, номер столика).
                    valid, error = validate_args(name, args)
                    if error:
                        reply = f"невалідні параметри: {error}"
                        outputs.append(f"{name}: {reply}")
                    else:
                        reply = "очікує підтвердження"
                        risky = risky or {"tool": name, "args": valid}
                else:
                    reply = str(TOOLS_BY_NAME[name].invoke(args))
                    if reply.startswith(VALIDATION_ERROR):
                        errors.append(f"{name}: {reply}")
                    else:
                        entry = f"{name}: {reply}"
                        if name == "search_items":  # щоб було видно, з якими фільтрами шукали
                            entry += f"\n  аргументи: {json.dumps(args, ensure_ascii=False)}"
                        elif name == "calculate_order" and '"error"' in reply:
                            problem = json.loads(reply)
                            skip = problem["unavailable"] + problem["not_found"]
                            rest = [i for i in args["items"] if i["item_id"].strip().upper() not in skip]
                            if rest:  # рахуємо лише доступне (це тільки розрахунок, не замовлення)
                                entry += f"\ncalculate_order: {TOOLS_BY_NAME[name].invoke({'items': rest})}"
                            else:
                                recalculate = True
                        if entry not in outputs:
                            outputs.append(entry)
                replies.append(ToolMessage(content=reply, tool_call_id=call["id"]))

            if risky or not (errors or recalculate):
                break
            messages += [response, *replies]  # модель бачить помилку і виправляє виклик

        result = "\n".join([*outputs, *errors])
        if risky:  # крок ще не завершений: чекаємо на людину
            return {"pending_action": {**risky, "prior_results": result}}
        return step_update(state, result)

    # ── Replanner ────────────────────────────────────────────────
    def finish(state: PlanExecuteState, reason: str) -> dict:
        answer = summarize_money(state["results"]) or str(llm.invoke([
            SystemMessage(
                "Дай клієнту коротку відповідь українською ЛИШЕ на основі результатів. "
                "Нічого не вигадуй. Якщо дію відхилено або не виконано, прямо скажи про це. "
                "Суму називай лише з результату calculate_order. Замовлення вважається "
                "оформленим лише за результатом place_order зі статусом placed. "
                "Про недоступні страви повідом."
            ),
            HumanMessage(f"Запит: {_last_request(state)}\nРезультати: {state['results']}"),
        ]).content)
        return {
            "completed": True,
            "final_answer": answer,
            "messages": [AIMessage(content=f"Завершено ({reason})\n{answer}")],
        }

    def replanner_node(state: PlanExecuteState) -> dict:
        done = state["current_step"]
        remaining = state["plan"][done:]

        if len(state["results"]) >= MAX_EXECUTED_STEPS:
            return finish(state, "досягнуто ліміту кроків")

        decision = replanner_llm.invoke([
            SystemMessage(
                "Оціни прогрес і виріши: continue, replan або finish.\n"
                "finish: КОЖНА частина запиту має результат tool, АБО виконати її неможливо.\n"
                "Якщо клієнт просив суму, а успішного calculate_order ще немає, "
                "це не finish. Якщо однієї страви немає, решту все одно виконай.\n"
                "replan: результати показують, що залишок плану треба змінити "
                "(страва недоступна, нічого не знайдено, помилка параметрів).\n"
                "Рішення оператора щодо замовлення остаточне: не повторюй відхилену "
                "або змінену дію.\n" + TOOLS_HELP
            ),
            HumanMessage(
                f"Запит: {_last_request(state)}\n"
                f"Виконані кроки: {state['plan'][:done]}\n"
                f"Результати: {state['results']}\n"
                f"Залишилось: {remaining}"
            ),
        ])

        if decision.action == "replan" and decision.updated_steps: # type: ignore
            return {
                "plan": state["plan"][:done] + decision.updated_steps, # type: ignore
                "messages": [AIMessage(
                    content=f"Перепланування: {decision.reasoning}\nНові кроки: {decision.updated_steps}" # type: ignore
                )],
            }
        if decision.action == "finish" or not remaining: # type: ignore
            return finish(state, decision.reasoning) # type: ignore
        return {}  # continue

    # ── Routers ──────────────────────────────────────────────────
    def after_executor(state: PlanExecuteState) -> Literal["approval", "replanner"]:
        return "approval" if state.get("pending_action") else "replanner"

    def should_end(state: PlanExecuteState) -> Literal["executor", "__end__"]:
        return END if state.get("completed") else "executor" # type: ignore

    # ── Граф ─────────────────────────────────────────────────────
    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("approval", approval_node)
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_conditional_edges("executor", after_executor)
    graph.add_edge("approval", "replanner")
    graph.add_conditional_edges("replanner", should_end)

    return graph.compile(checkpointer=checkpointer)


def make_saver(path: Path | str = DB_PATH) -> SqliteSaver:
    """SqliteSaver на ФАЙЛІ: стан переживає перезапуск програми."""
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))

def initial_state(request: str) -> dict:
    return {
        "messages": [HumanMessage(content=request)],
        "plan": [], "current_step": 0, "results": [], "completed": False,
        "pending_action": None, "final_answer": "",
    }