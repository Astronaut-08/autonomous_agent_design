"""Тести графа без Ollama: LLM та embeddings підмінені."""
import json

import pytest
from chromadb import Documents, EmbeddingFunction
from langchain_core.messages import AIMessage
from langgraph.types import Command

import knowledge
import tools
from plan_execute import MAX_EXECUTED_STEPS, build_graph, initial_state, make_saver
from schema import Plan, ReplaceDecision, SearchItemsInput


class FakeEmbeddings(EmbeddingFunction):
    def __init__(self):
        pass

    @staticmethod
    def name():
        return "fake"

    def __call__(self, input: Documents): # type: ignore
        return [[float("доставк" in t.lower()), 1.0] for t in input]


class FakeLLM:
    """Віддає заздалегідь задані план, виклики tools і рішення replanner."""

    def __init__(self, steps, calls, decisions=()):
        self.steps, self.calls, self.decisions = steps, list(calls), list(decisions)
        self.executor_calls = 0

    def with_structured_output(self, schema):
        return _Fake(lambda: Plan(goal="тест", steps=self.steps) if schema is Plan
                     else self._decision())

    def _decision(self):
        if self.decisions:
            return self.decisions.pop(0)
        return ReplaceDecision(action="continue", reasoning="далі")

    def bind_tools(self, _tools):
        def next_call():
            self.executor_calls += 1
            name, args = self.calls.pop(0)
            return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "1"}])
        return _Fake(next_call)

    def invoke(self, _messages):
        return AIMessage(content="Готово")


class _Fake:
    def __init__(self, fn):
        self.fn = fn

    def invoke(self, _messages):
        return self.fn()


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "ORDERS_PATH", tmp_path / "orders.json")
    knowledge.set_embedding_function(FakeEmbeddings())


CFG = {"configurable": {"thread_id": "t1"}}
ORDER = {"items": [{"item_id": "DISH-010", "quantity": 2}], "customer_name": "Олена", "table_number": 4}


def orders():
    path = tools.ORDERS_PATH
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def make(tmp_path, llm):
    return build_graph(llm=llm, checkpointer=make_saver(tmp_path / "state.db"))


def test_executes_all_steps(tmp_path):
    llm = FakeLLM(["a", "b"], [("search_items", {"category": "drinks"}),
                               ("search_knowledge", {"query": "доставка"})])
    result = make(tmp_path, llm).invoke(initial_state("x"), CFG) # type: ignore
    assert result["completed"] and len(result["results"]) == 2
    assert "Доставка працює" in result["results"][1]


def test_replan_replaces_only_remaining_steps(tmp_path):
    llm = FakeLLM(["a", "b"], [("check_availability", {"item_ids": ["DISH-006"]}),
                               ("search_items", {"category": "mains"})],
                  [ReplaceDecision(action="replan", updated_steps=["c"], reasoning="немає")])
    result = make(tmp_path, llm).invoke(initial_state("x"), CFG) # type: ignore
    assert result["plan"] == ["a", "c"] and len(result["results"]) == 2


def test_finish_stops_early(tmp_path):
    llm = FakeLLM(["a", "b"], [("search_items", {})],
                  [ReplaceDecision(action="finish", reasoning="досить")])
    result = make(tmp_path, llm).invoke(initial_state("x"), CFG) # type: ignore
    assert result["completed"] and result["current_step"] == 1


def test_endless_replan_is_capped(tmp_path):
    llm = FakeLLM(["a"], [("search_items", {})] * 20,
                  [ReplaceDecision(action="replan", updated_steps=["a"], reasoning="ще")] * 20)
    result = make(tmp_path, llm).invoke(initial_state("x"), {**CFG, "recursion_limit": 50}) # type: ignore
    assert len(result["results"]) == MAX_EXECUTED_STEPS


def test_resume_after_restart_and_independent_threads(tmp_path):
    first = make(tmp_path, FakeLLM(["a", "b"], [("search_items", {})]))
    first.invoke(initial_state("x"), CFG, interrupt_after=["replanner"], durability="sync") # type: ignore

    llm = FakeLLM(["не має викликатися"], [("search_items", {})])
    second = make(tmp_path, llm)  # нове з'єднання з тим самим файлом
    assert second.get_state(CFG).values["current_step"] == 1 # type: ignore
    assert second.get_state({"configurable": {"thread_id": "t2"}}).values == {} # type: ignore
    result = second.invoke(None, CFG) # type: ignore
    assert result["plan"] == ["a", "b"] and llm.executor_calls == 1


@pytest.mark.parametrize("decision, tables", [
    ({"action": "approve"}, [4]),
    ({"action": "reject", "reason": "дорого"}, []),
    ({"action": "edit", "args": {"table_number": 7}}, [7]),
    ({"action": "edit", "args": {"table_number": 999}}, []),  # невалідна зміна
    ({"action": "???"}, []),                                  # незрозуміла відповідь
    ({"approved": True}, [4]),                                # формат з умови
    ({"approved": False, "reason": "дорого"}, []),
])
def test_human_in_the_loop(tmp_path, decision, tables):
    llm = FakeLLM(["замовити"], [("place_order", ORDER)])
    app = make(tmp_path, llm)
    paused = app.invoke(initial_state("замов"), CFG) # type: ignore
    assert paused["__interrupt__"][0].value["quote"]["total"] == 290
    assert orders() == []  # до рішення людини нічого не виконано

    result = app.invoke(Command(resume=decision), CFG) # type: ignore
    assert [o["table_number"] for o in orders()] == tables
    assert llm.executor_calls == 1  # після resume LLM не перегенеровує параметри
    assert result["completed"] and result["pending_action"] is None


def test_executor_retries_after_invalid_args(tmp_path):
    llm = FakeLLM(["a"], [("search_items", {"category": "напої"}),
                          ("search_items", {"category": "drinks"})])
    result = make(tmp_path, llm).invoke(initial_state("x"), CFG) # type: ignore
    assert llm.executor_calls == 2
    assert "DISH-012" in result["results"][0] and "Невалідні" not in result["results"][0]


def test_executor_gives_up_after_three_attempts(tmp_path):
    llm = FakeLLM(["a"], [("search_items", {"category": "x"})] * 3)
    result = make(tmp_path, llm).invoke(initial_state("x"), CFG) # type: ignore
    assert llm.executor_calls == 3 and "Невалідні" in result["results"][0]


@pytest.mark.parametrize("value", ["dairy", '["dairy"]', ["dairy"]])
def test_list_params_accept_single_string(value):
    assert SearchItemsInput(exclude_allergens=value).exclude_allergens == ["dairy"]


def test_unavailable_dish_is_recalculated_and_answer_is_factual(tmp_path):
    llm = FakeLLM(["заміна", "сума"], [
        ("search_items", {"category": "mains"}),
        ("calculate_order", {"items": [{"item_id": "DISH-006"}, {"item_id": "DISH-011"}]}),
        ("calculate_order", {"items": [{"item_id": "DISH-011"}]}),
    ])
    answer = make(tmp_path, llm).invoke(initial_state("x"), CFG)["final_answer"] # type: ignore
    assert "НЕ оформлено" in answer and "Разом: 95 грн" in answer
    assert "Зараз недоступно: Філе лосося" in answer and "Можлива заміна" in answer
    assert "Лимонад маракуйя-розмарин x 1" in answer


def test_answer_reports_empty_category(tmp_path):
    llm = FakeLLM(["суп", "сума"], [
        ("search_items", {"category": "soups", "exclude_allergens": ["dairy"]}),
        ("calculate_order", {"items": [{"item_id": "DISH-008"}]}),
    ])
    answer = make(tmp_path, llm).invoke(initial_state("x"), CFG)["final_answer"] # type: ignore
    assert "категоріях: супи" in answer and "Разом: 275 грн" in answer


@pytest.mark.parametrize("decision, expected", [
    ({"action": "approve"}, "ORD-001 оформлено (столик 4)"),
    ({"action": "reject"}, "НЕ оформлено"),
])
def test_order_answer(tmp_path, decision, expected):
    app = make(tmp_path, FakeLLM(["замовити"], [("place_order", ORDER)]))
    app.invoke(initial_state("замов"), CFG) # type: ignore
    assert expected in app.invoke(Command(resume=decision), CFG)["final_answer"] # type: ignore


def test_invalid_order_does_not_reach_human(tmp_path):
    llm = FakeLLM(["замовити"], [("place_order", {**ORDER, "table_number": 0})])
    result = make(tmp_path, llm).invoke(initial_state("замов"), CFG) # type: ignore
    assert "__interrupt__" not in result and orders() == []
    assert "невалідні" in result["results"][0]
