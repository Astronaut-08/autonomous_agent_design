from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, ConfigDict, field_validator
from menu_data import (
    CategoryType, DietaryTagType, AllergenType,
    normalize_item_id, MAX_QTY_PER_ITEM
)


# State (з Завдання 1 — повторюємо для зручності)
class PlanExecuteState(TypedDict):
    messages: Annotated[list, add_messages]
    step_count: int
    final_response: dict | None
    stop_reason: str | None 
    formatter_fallback: bool | None

class StrictModel(BaseModel):
    """Базова модель яка забороняє додаткові поля для LMM"""
    model_config = ConfigDict(extra='forbid')

class SearchItemsInput(StrictModel):
    """Параметри пошуку страв у меню."""
    
    query: str | None = Field(
        default=None,
        description=(
        "Ключові слова з НАЗВИ страви або ІНГРЕДІЄНТІВ (наприклад 'лосось', 'гриби'). "
        "НЕ вказуйте тут тип страви (десерт, напій, салат), дієту, ціну чи алерген: "
        "для цього є окремі параметри."
        )
    )
    category: CategoryType | None = Field(
        default=None,
        description=(
        "Тип страви: десерти → desserts, напої → drinks, супи → soups, "
        "салати → salads, основні/гарячі страви → mains."
        )
    )
    dietary_tags: list[DietaryTagType] | None = Field(
        default=None,
        description=(
        "Обов'язкові дієтичні теги: веганське → vegan, вегетаріанське → vegetarian, "
        "безглютенове → gluten_free, безлактозне → lactose_free, багато білка → high_protein. "
        "Страва має містити УСІ вказані теги."
        )
    )
    exclude_allergens: list[AllergenType] | None = Field(
        default=None,
        description='Алергени, яких НЕ повинно бути ні в полі allergens, ні в інгредієнтах.'
    )
    max_price: float | None = Field(
        default=None,
        description='Максимальна ціна за порцію в гривнях (UAH).',
        gt=0
    )
    max_prep_time_min: int | None = Field(
        default=None,
        description='Максимальний час приготування у хвилинах.',
        gt=0
    )
    only_available: bool = Field(
        default=True,
        description='Якщо True — повертати лише страви з available=True.'
    )
    limit: int = Field(
        default=3,
        ge=1,
        le=20,
        description='Максимальна кількість позицій у результаті.'
    )
 
    @field_validator("query")
    @classmethod
    def clean_query(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        return v or None  # порожній рядок = «без запиту»

    @field_validator("dietary_tags", "exclude_allergens")
    @classmethod
    def dedupe(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        return list(dict.fromkeys(v))  # прибирає дублі, зберігає порядок

class ItemDetailsInput(StrictModel):
    """Параметри для отримання повної інформації про одну страву."""

    item_id: str = Field(
        description="Ідентифікатор страви у форматі DISH-001 (id беруть із результатів search_items).",
        examples=["DISH-001"],
    )

    @field_validator("item_id")
    @classmethod
    def check_item_id(cls, v: str) -> str:
        return normalize_item_id(v)

class CheckAvailabilityInput(StrictModel):
    """Параметри для перевірки наявності кількох страв."""

    item_ids: list[str] = Field(
        min_length=1,
        max_length=10,
        description="Список id страв для перевірки наявності (від 1 до 10), наприклад ['DISH-001', 'DISH-006'].",
    )

    @field_validator("item_ids")
    @classmethod
    def check_item_ids(cls, v: list[str]) -> list[str]:
        normalized = [normalize_item_id(i) for i in v]
        return list(dict.fromkeys(normalized))

class OrderLine(StrictModel):
    """Одна позиція замовлення."""

    item_id: str = Field(description="Ідентифікатор страви, наприклад DISH-010.")
    quantity: int = Field(
        default=1, ge=1, le=MAX_QTY_PER_ITEM,
        description=f"Кількість порцій (від 1 до {MAX_QTY_PER_ITEM}).",
    )

    @field_validator("item_id")
    @classmethod
    def check_item_id(cls, v: str) -> str:
        return normalize_item_id(v)

class CalculateOrderInput(StrictModel):
    """Параметри для розрахунку вартості замовлення."""

    items: list[OrderLine] = Field(
        min_length=1,
        max_length=15,
        description="Позиції замовлення: список об'єктів {item_id, quantity}.",
    )

    @field_validator("items")
    @classmethod
    def merge_duplicates(cls, v: list[OrderLine]) -> list[OrderLine]:
        totals: dict[str, int] = {}
        for line in v:
            totals[line.item_id] = totals.get(line.item_id, 0) + line.quantity

        too_many = [i for i, q in totals.items() if q > MAX_QTY_PER_ITEM]
        if too_many:
            raise ValueError(
                f"Для {', '.join(too_many)} сумарна кількість перевищує {MAX_QTY_PER_ITEM}."
            )
        return [OrderLine(item_id=i, quantity=q) for i, q in totals.items()]