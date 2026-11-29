import json

from langgraph.types import interrupt
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from schema import PlanExecuteState
from tools import TOOLS_BY_NAME, calculate_order


def validate_args(tool_name: str, args: dict) -> tuple[dict | None, str | None]:
    """Повертає (нормалізовані аргументи, None) або (None, текст помилки)."""
    try:
        model = TOOLS_BY_NAME[tool_name].args_schema.model_validate(args) # type: ignore
    except ValidationError as e:
        return None, "; ".join(
            f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()
        )
    return model.model_dump(), None


def describe_action(tool_name: str, args: dict) -> dict:
    """Те, що бачить людина перед рішенням."""
    quote = json.loads(calculate_order.invoke({"items": args["items"]}))
    return {
        "action": tool_name,
        "args": args,
        "quote": quote,
        "message": "Підтвердіть ризикову дію: замовлення піде на кухню.",
    }

def step_update(state: PlanExecuteState, result: str) -> dict:
    """Записати результат поточного кроку та перейти до наступного."""
    number = len(state["results"]) + 1
    return {
        "current_step": state["current_step"] + 1,
        "results": [*state["results"], f"Крок {number}: {result}"],
        "messages": [AIMessage(content=f"Крок {number}: {result}")],
    }


# ── Executor з HITL ──────────────────────────────────────────────
def approval_node(state: PlanExecuteState) -> dict:
    """Зупиняє граф і чекає на approve / reject / edit."""
    pending: dict = state["pending_action"] # type: ignore
    name, args = pending["tool"], pending["args"]

    decision = interrupt(describe_action(name, args))

    # Безпечний варіант за замовчуванням: усе незрозуміле = відхилення.
    kind = decision.get("action") if isinstance(decision, dict) else None
    if kind is None and isinstance(decision, dict) and decision.get("approved") is True:
        kind = "edit" if decision.get("args") else "approve"  
    if kind == "edit":
        args, error = validate_args(name, {**args, **(decision.get("args") or {})})
        if error:
            result = f"{name}: НЕ виконано, невалідні змінені параметри: {error}"
        else:
            output = TOOLS_BY_NAME[name].invoke(args) # type: ignore
            result = f"{name} (параметри змінені, це остаточна версія): {output}"
    elif kind == "approve":
        result = f"{name} (підтверджено): {TOOLS_BY_NAME[name].invoke(args)}"
    else:
        reason = decision.get("reason", "") if isinstance(decision, dict) else ""
        result = f"{name}: ВІДХИЛЕНО, дію не виконано. Причина: {reason or 'не вказана'}"

    if pending.get("prior_results"):
        result = f"{pending['prior_results']}\n{result}"
    return {**step_update(state, result), "pending_action": None}