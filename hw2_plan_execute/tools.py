import json
from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool
from menu_data import (
    AllergenType, DietaryTagType, CategoryType,
    has_excluded_allergen, find_dish, MENU
)
from schema import (
    SearchItemsInput, ItemDetailsInput, CheckAvailabilityInput,
    CalculateOrderInput, OrderLine, PlaceOrderInput
)
from knowledge import search_knowledge

ORDERS_PATH = Path(__file__).parent / 'orders.json'

def _json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False)

# Tools (з Завдання 1)
CATEGORY_UA = {
    "soups": "супи суп", "salads": "салати салат", "mains": "основні гарячі страви",
    "desserts": "десерти десерт", "drinks": "напої напій",
}

def _matches_query(dish: dict, query: str) -> bool:
    """Кожне слово запиту має знайтися в назві, категорії або складі."""
    searchable = " ".join([
        dish.get("name", ""),
        dish.get("category", ""),
        CATEGORY_UA.get(dish["category"], ""),
        " ".join(dish.get("ingredients", [])),
    ]).lower()

    for word in query.lower().split():
        stem = word[:-2] if len(word) > 5 else word  # «лосося» -> «лосо» знайде «лосось»
        if stem not in searchable:
            return False
    return True


@tool(args_schema=SearchItemsInput)
def search_items(
    query: str | None = None,
    category: CategoryType | None = None,
    dietary_tags: list[DietaryTagType] | None = None,
    exclude_allergens: list[AllergenType] | None = None,
    max_price: float | None = None,
    max_prep_time_min: int | None = None,
    only_available: bool = True,
    limit: int = 3,
) -> str:
    """Знайти страви в меню за ключовими словами, категорією, дієтою, алергенами, ціною та часом приготування.

    Використовуйте цей інструмент, коли клієнт шукає, що замовити, або просить
    порекомендувати страву. Це перший крок: він повертає id страв, які потім
    можна передати в get_item_details, check_availability та calculate_order.

    Повертає JSON: {"found": N, "items": [...]}, де кожна позиція має id, name,
    category, price (грн), available, dietary_tags, allergens, prep_time_min.
    Результати відсортовані за зростанням ціни.
    """
    required_tags = set(dietary_tags or [])
    results, hidden = [], []
    for dish in MENU:
        if category and dish["category"] != category:
            continue
        if required_tags and not required_tags.issubset(dish.get("dietary_tags", [])):
            continue
        if has_excluded_allergen(dish, exclude_allergens):
            continue
        if max_price is not None and dish["price"] > max_price:
            continue
        if max_prep_time_min is not None and dish["prep_time_min"] > max_prep_time_min:
            continue
        if query and not _matches_query(dish, query):
            continue
        if only_available and not dish["available"]:   # остання перевірка
            hidden.append({"id": dish["id"], "name": dish["name"]})
            continue
        results.append(dish)

    results.sort(key=lambda d: d["price"])
    items = [
        {k: d[k] for k in ("id", "name", "category", "price", "available",
                           "dietary_tags", "allergens", "prep_time_min")}
        for d in results[:limit]
    ]

    response = {"found": len(items), "items": items}
    if hidden:
        response["unavailable_matches"] = hidden
        response["note"] = "Ці страви підходять під запит, але зараз недоступні: повідом про це клієнту."
    if not items:
        response["message"] = (
            "За заданими критеріями страв не знайдено. Перевірте параметри: "
            "тип страви задається в category, а не в query."
        )
    return _json(response)

@tool(args_schema=ItemDetailsInput)
def get_item_details(item_id: str) -> str:
    """Отримати повну інформацію про одну страву за її id.

    Використовуйте, коли id страви вже відомий (зазвичай зі search_items) і клієнт
    питає про склад, вагу, алергени, час приготування або ціну конкретної страви.

    Повертає JSON з усіма полями страви: id, name, category, price, weight_g,
    prep_time_min, available, dietary_tags, allergens, ingredients.
    Якщо страви з таким id немає, повертає {"error": ..., "hint": ...}.
    """
    dish = find_dish(item_id)
    if dish is None:
        return _json({
            "error": f"Страву {item_id} не знайдено в меню.",
            "hint": "Скористайтеся search_items, щоб знайти правильний id.",
        })
    return _json(dish)

@tool(args_schema=CheckAvailabilityInput)
def check_availability(item_ids: list[str]) -> str:
    """Перевірити, чи доступні зараз для замовлення вказані страви.

    Використовуйте перед формуванням замовлення або коли клієнт питає, чи є
    певна страва. Приймає від 1 до 10 id.

    Повертає JSON: {"all_available": bool, "items": [{"id", "name", "status"}]},
    де status це "available", "unavailable" (страва є в меню, але її зараз
    немає) або "not_found" (такого id немає в меню).
    """
    items = []
    for item_id in item_ids:
        dish = find_dish(item_id)
        if dish is None:
            items.append({"id": item_id, "name": None, "status": "not_found"})
        else:
            status = "available" if dish["available"] else "unavailable"
            items.append({"id": item_id, "name": dish["name"], "status": status})

    all_available = all(i["status"] == "available" for i in items)
    return _json({"all_available": all_available, "items": items})

@tool(args_schema=CalculateOrderInput)
def calculate_order(items: list[OrderLine]) -> str:
    """Порахувати вартість замовлення за списком страв і кількостей.

    Використовуйте, коли клієнт вирішив, що замовляє, і хоче дізнатися суму та
    орієнтовний час приготування. Передавайте позиції як {"item_id", "quantity"}.
    Дублікати одного id об'єднуються автоматично.

    Повертає JSON: {"lines": [{"id", "name", "quantity", "unit_price",
    "line_total"}], "total", "currency": "UAH", "estimated_prep_time_min"}.
    Якщо якась страва не знайдена або недоступна, замовлення не рахується, а
    повертається {"error": ..., "not_found": [...], "unavailable": [...]}.
    """
    lines = [l if isinstance(l, OrderLine) else OrderLine(**l) for l in items]

    not_found, unavailable, priced = [], [], []
    for line in lines:
        dish = find_dish(line.item_id)
        if dish is None:
            not_found.append(line.item_id)
        elif not dish["available"]:
            unavailable.append(line.item_id)
        else:
            priced.append((line, dish))

    if not_found or unavailable:
        return _json({
            "error": "Замовлення не можна порахувати.",
            "not_found": not_found,
            "unavailable": unavailable,
            "hint": "Приберіть ці позиції або підберіть заміну через search_items.",
        })

    result_lines = [
        {
            "id": dish["id"],
            "name": dish["name"],
            "quantity": line.quantity,
            "unit_price": dish["price"],
            "line_total": dish["price"] * line.quantity,
        }
        for line, dish in priced
    ]
    return _json({
        "lines": result_lines,
        "total": sum(l["line_total"] for l in result_lines),
        "currency": "UAH",
        "estimated_prep_time_min": max(d["prep_time_min"] for _, d in priced),
    })

# ── Ризиковий tool ───────────────────────────────────────────────
@tool(args_schema=PlaceOrderInput)
def place_order(items: list[OrderLine], customer_name: str, table_number: int) -> str:
    """Оформити замовлення та передати його на кухню (РИЗИКОВА ДІЯ, потребує підтвердження).

    Використовуйте ТІЛЬКИ коли клієнт прямо просить оформити/зробити замовлення
    і відомі позиції, ім'я клієнта та номер столика. Щоб лише дізнатися суму,
    використовуйте calculate_order.
    """
    lines = [l if isinstance(l, OrderLine) else OrderLine(**l) for l in items]
    quote = json.loads(calculate_order.invoke({"items": [l.model_dump() for l in lines]}))
    if "error" in quote:
        return _json(quote)

    orders = json.loads(ORDERS_PATH.read_text(encoding="utf-8")) if ORDERS_PATH.exists() else []
    order = {
        "order_id": f"ORD-{len(orders) + 1:03d}",
        "customer_name": customer_name,
        "table_number": table_number,
        "lines": quote["lines"],
        "total": quote["total"],
        "currency": quote["currency"],
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    ORDERS_PATH.write_text(
        json.dumps([*orders, order], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return _json({"status": "placed", **order})


TOOLS = [search_items, get_item_details, check_availability, calculate_order, search_knowledge, place_order]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
RISKY_TOOLS = {"place_order"}  # виконуються лише після підтвердження людини

VALIDATION_ERROR = "Невалідні параметри виклику"

def _format_validation_error(e) -> str:
    parts = [f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()]
    return f"{VALIDATION_ERROR}, виправте та повторіть: " + "; ".join(parts)

for t in TOOLS:
    t.handle_validation_error = _format_validation_error