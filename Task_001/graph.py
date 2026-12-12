"""Plan-and-Execute граф на LangGraph: planner -> executor -> replanner (цикл) із max_steps."""
from __future__ import annotations

import json
import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langchain.agents import create_agent
from langchain_core.messages import ToolMessage
from pydantic import BaseModel, Field

from config import MAX_STEPS
from llm import get_llm
from rag import knowledge_base_search
from tools import RISKY_TOOLS, SAFE_TOOLS

ALL_TOOLS = SAFE_TOOLS + RISKY_TOOLS + [knowledge_base_search]

TOOLS_DESCRIPTION = """Доступні інструменти:
- product_search(query, category, max_price): пошук товарів у каталозі
- price_compare(product_id, stores): ціни в магазинах
- stock_check(product_id, store): наявність у магазині
- shipping_cost(product_id, city): вартість доставки
- discount_calculator(price, promo_code): ціна після промокоду
- knowledge_base_search(question): ПОРАДИ щодо вибору (технології, бренди, гарантія), без цін
- place_order(...): оформлення замовлення (РИЗИКОВИЙ, лише якщо користувач прямо просить купити)"""


# --------------------------------------------------------------------------- state
class PlanExecuteState(TypedDict):
    input: str
    plan: list[str]
    past_steps: Annotated[list[tuple[str, str]], operator.add]
    response: str
    step_count: int
    tools_used: Annotated[list[str], operator.add]
    available: Annotated[list[str], operator.add]
    shipped: Annotated[list[str], operator.add]


# --------------------------------------------------------------------------- structured outputs
class Plan(BaseModel):
    steps: list[str] = Field(description="Впорядковані конкретні кроки плану (3-7 кроків)")


class Act(BaseModel):
    done: bool = Field(description="True, якщо вже можна дати фінальну відповідь")
    final_answer: str = Field(default="", description="Фінальна відповідь користувачу, якщо done=True")
    remaining_steps: list[str] = Field(default_factory=list,
                                       description="Нові/залишкові кроки, якщо done=False (без вже виконаних)")

# --------------------------------------------------------------------------- helpers
def _collect(messages) -> tuple[list[str], list[str]]:
    avail, shipped = [], []
    for m in messages:
        if isinstance(m, ToolMessage) and m.name in ("price_compare", "shipping_cost"):
            try:
                data = json.loads(m.content) # type: ignore
            except Exception:  # noqa: BLE001
                continue
            if "error" in data:
                continue
            if m.name == "price_compare" and data.get("cheapest_available_store"):
                avail.append(data["product_id"])
            if m.name == "shipping_cost":
                shipped.append(data["product_id"])
    return avail, shipped

# --------------------------------------------------------------------------- nodes
def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    llm = get_llm()
    planner_llm = llm.with_structured_output(Plan)
    replanner_llm = llm.with_structured_output(Act)
    executor_agent = create_agent(llm, ALL_TOOLS)

    def planner(state: PlanExecuteState) -> dict:
        prompt = (
            "Ти планувальник Shopping Agent. Розбий запит користувача на невеликі конкретні кроки, "
            "кожен з яких виконується одним-двома викликами інструментів.\n"
            f"{TOOLS_DESCRIPTION}\n\n"
            "Типовий порядок: порада з бази знань -> пошук кандидатів -> порівняння цін -> перевірка наявності "
            "-> доставка і промокоди -> підсумок і вибір.\n"
            "Не вказуй аргументи викликів у кроках, лише що зробити. Дані каталогу: category = headphones, "
            "міста пиши українською (Львів), магазини: Rozetka, Comfy, Foxtrot, Allo.\n"
            "Кожен крок стосується одного товару або одного запиту."
            f"Запит: {state['input']}"
        )
        plan = planner_llm.invoke(prompt)
        return {"plan": plan.steps, "step_count": 0} # type: ignore

    def executor(state: PlanExecuteState) -> dict:
        task = state["plan"][0]
        history = "\n".join(f"- {s}: {r}" for s, r in state.get("past_steps", [])) or "(поки нічого)"
        message = (
            f"Загальна ціль: {state['input']}\n\nВже зроблено:\n{history}\n\n"
            f"Виконай ТІЛЬКИ цей крок: {task}\n"
            "Використовуй інструменти, не вигадуй дані. Дай стислий результат з конкретними числами."
        )

        used, avail, shipped = [], [], []
        try:
            result = executor_agent.invoke({"messages": [("user", message)]}) # type: ignore
            output = result["messages"][-1].content
            used = [m.name for m in result["messages"] if isinstance(m, ToolMessage)] # type: ignore
            avail, shipped = _collect(result["messages"])
        except GraphInterrupt:
            raise  # HITL: пропускаємо interrupt нагору, не ковтаємо його як помилку
        except Exception as e:  # noqa: BLE001
            # fallback: помилка інструмента/моделі стає спостереженням, replanner вирішить, що далі
            output = f"ПОМИЛКА виконання кроку: {e}"
        return {"past_steps": [(task, output)], "tools_used": used,
                "available": avail, "shipped": shipped,
                "step_count": state.get("step_count", 0) + 1}

    def replanner(state: PlanExecuteState) -> dict:
        steps_done = state["step_count"]
        history = "\n".join(f"- {s}: {r}" for s, r in state["past_steps"])

        last_step, last_result = state["past_steps"][-1]
        ready = set(state.get("available", [])) & set(state.get("shipped", []))

        # Помилка кроку: не даємо LLM "завершити" за нас, повторюємо крок
        if last_result.startswith("ПОМИЛКА"):
            errors = sum(1 for _, r in state["past_steps"] if r.startswith("ПОМИЛКА"))
            if errors <= 3:
                return {"plan": state["plan"]}  # той самий крок виконається знову
            return {"response": "Не вдалося отримати дані з інструментів "
                                "(помилки LLM або сервера). Фінальну відповідь не формую."}

        # Захист max_steps: примусово завершуємо, навіть якщо план не закінчено
        if steps_done >= MAX_STEPS:
            final = llm.invoke(
                f"Ліміт кроків ({MAX_STEPS}) вичерпано. На основі зробленого дай найкращу можливу фінальну "
                f"відповідь і явно зазнач, що даних може бути недостатньо.\nЗапит: {state['input']}\n"
                f"Зроблено:\n{history}"
            )
            return {"response": final.content}

        prompt = (
            f"Запит користувача: {state['input']}\n\n"
            f"Початковий план: {state['plan']}\n\nВиконані кроки та результати:\n{history}\n\n"
            "Вирішуй:\n"
            "- Якщо даних достатньо: done=true і дай final_answer (3 варіанти, повна вартість з доставкою, "
            "оптимальний вибір з обґрунтуванням).\n"
            "- Якщо ні: done=false і remaining_steps з тим, що ще треба зробити.\n"
            "- Якщо товар недоступний або інструмент дав помилку: ЗМІНИ план, додай крок пошуку альтернативи "
            "і не повторюй той самий невдалий крок.\n"
            "final_answer формуй ТІЛЬКИ з результатів інструментів. Не вигадуй товари, ціни чи магазини.\n"
            "Повна вартість = ціна в найдешевшому магазині, де товар Є В НАЯВНОСТІ, + shipping_cost з інструмента.\n"
            "Не припускай доставку. Бренди називай лідерами лише якщо це сказано в базі знань.\n"
            "Ціну бери з cheapest_available_price (магазин, де товар Є). Не поєднуй ціну з одного магазину з наявністю з іншого.\n"
            "У рекомендації порівнюй повні вартості числами. Якщо обраний варіант дорожчий, назви компроміс "
            "і за що саме доплата (автономність, тип навушників, бренд за базою знань).\n"
            f"Товари з повними даними (ціна в наявному магазині + доставка): {sorted(ready)}. Рекомендуй ТІЛЬКИ їх.\n"
            f"{TOOLS_DESCRIPTION}"
        )
        act = replanner_llm.invoke(prompt)

        HINTS = {
            "product_search": "Знайди кандидатів через product_search (category='headphones', max_price=3000)",
            "price_compare": "Порівняй ціни кандидатів через price_compare",
            "stock_check": "Перевір наявність кандидатів через stock_check у кожному магазині",
            "shipping_cost": "Розрахуй shipping_cost до міста Львів для кожного з обраних товарів",
        }
        missing = [t for t in HINTS if t not in state.get("tools_used", [])]
        
        if act.done and len(ready) < 3: # type: ignore
            return {"plan": [
                "Знайди додаткових кандидатів через product_search (category='headphones', max_price=3000) "
                f"з ANC, яких немає серед {sorted(ready)}; для кожного виклич price_compare і shipping_cost до Львова"
            ]}
        if act.done and missing: # type: ignore
            return {"plan": [HINTS[t] for t in missing]}
        if act.done and act.final_answer: # type: ignore
            return {"response": act.final_answer} # type: ignore
        if not act.remaining_steps:  # модель не дала ні відповіді, ні кроків: не зациклюємось | # type: ignore
            final = llm.invoke(f"Сформуй фінальну відповідь.\nЗапит: {state['input']}\nЗроблено:\n{history}")
            return {"response": final.content}
        return {"plan": act.remaining_steps} # type: ignore

    def route_after_replan(state: PlanExecuteState) -> str:
        return END if state.get("response") else "executor"

    g = StateGraph(PlanExecuteState)
    g.add_node("planner", planner)
    g.add_node("executor", executor)
    g.add_node("replanner", replanner)
    g.add_edge(START, "planner")
    g.add_edge("planner", "executor")
    g.add_edge("executor", "replanner")
    g.add_conditional_edges("replanner", route_after_replan, ["executor", END])
    return g.compile(checkpointer=checkpointer)
