"""Tools для Shopping Agent: mock-дані, валідація через Pydantic v2."""
from __future__ import annotations

import json
from typing import Optional

from langchain_core.tools import tool
from langgraph.types import interrupt

from config import CATALOG_PATH
from schema import (
    ProductSearchInput, PriceCompareInput, StockCheckInput,
    ShippingCostInput, DiscountInput, PlaceOrderInput
)


_DB = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
_PRODUCTS = {p["id"]: p for p in _DB["products"]}
_STORES = _DB["stores"]


def _price_in_store(product_id: str, store: str) -> int:
    base = _PRODUCTS[product_id]["base_price"]
    return round(base * _DB["store_markup"][store])


def _check_product(product_id: str) -> None:
    if product_id not in _PRODUCTS:
        raise ValueError(f"Невідомий product_id: {product_id}")


def _check_store(store: str) -> None:
    if store not in _STORES:
        raise ValueError(f"Невідомий магазин: {store}. Доступні: {_STORES}")


def _err(e: Exception) -> str:
    """Помилки tools повертаються як текст, щоб replanner міг відреагувати."""
    return json.dumps({"error": str(e)}, ensure_ascii=False)


# ---------------------------------------------------------------- product_search
@tool(args_schema=ProductSearchInput)
def product_search(query: str, category: Optional[str] = None, max_price: Optional[float] = None) -> str:
    """Пошук товарів у mock-каталозі. Повертає список товарів з базовою ціною та характеристиками."""
    try:
        words = [w for w in query.lower().replace(",", " ").split() if len(w) > 2]
        results = []
        for p in _PRODUCTS.values():
            if category and category.lower() not in {"headphones", "laptops"}:
                category = None
            if category and p["category"] != category.lower():
                continue
            if max_price is not None and p["base_price"] > max_price:
                continue
            haystack = " ".join(str(v) for v in p.values()).lower()
            # навушники/ANC тощо: збіг хоча б по одному слову або по категорії
            if words and not any(w in haystack for w in words) and not category:
                if not any(w in ("навушники", "headphones", "бездротові") for w in words):
                    continue
            if not category and p["category"] == "laptops" and "ноутбук" not in query.lower() and "laptop" not in query.lower():
                continue
            results.append({k: p[k] for k in ("id", "name", "brand", "type", "anc", "codec", "battery_h", "base_price")})
        results.sort(key=lambda x: x["base_price"])
        return json.dumps({"count": len(results), "products": results}, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        return _err(e)


# ---------------------------------------------------------------- price_compare
@tool(args_schema=PriceCompareInput)
def price_compare(product_id: str, stores: Optional[list[str]] = None) -> str:
    """Порівнює ціни в магазинах і показує, де товар є в наявності та де найдешевше серед наявних."""
    try:
        _check_product(product_id)
        stores = stores or _STORES
        for s in stores: # type: ignore
            _check_store(s)
        prices = {s: _price_in_store(product_id, s) for s in stores} # type: ignore
        in_stock = {s: _DB["stock"][product_id][s] > 0 for s in stores} # type: ignore
        available = {s: p for s, p in prices.items() if in_stock[s]}
        best = min(available, key=available.get) if available else None # type: ignore
        return json.dumps({
            "product_id": product_id,
            "prices": prices,
            "in_stock": in_stock,
            "cheapest_available_store": best,
            "cheapest_available_price": available.get(best) if best else None,
            "note": None if best else "Товару немає в жодному магазині",
        }, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        return _err(e)


# ---------------------------------------------------------------- stock_check
@tool(args_schema=StockCheckInput)
def stock_check(product_id: str, store: str) -> str:
    """Перевіряє наявність товару в конкретному магазині."""
    try:
        _check_product(product_id)
        _check_store(store)
        qty = _DB["stock"][product_id][store]
        return json.dumps({"product_id": product_id, "store": store, "in_stock": qty > 0, "quantity": qty},
                          ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        return _err(e)


# ---------------------------------------------------------------- shipping_cost
@tool(args_schema=ShippingCostInput)
def shipping_cost(product_id: str, city: str) -> str:
    """Розраховує вартість доставки товару до міста. Безкоштовно, якщо ціна товару від порогу."""
    try:
        _check_product(product_id)
        ship = _DB["shipping"]
        p = _PRODUCTS[product_id]
        cost = ship["base_by_city"].get(city.strip().title(), ship["default"]) + round(p["weight_kg"] * ship["per_kg"])
        free = p["base_price"] >= ship["free_from"]
        return json.dumps({"product_id": product_id, "city": city, "shipping_cost": 0 if free else cost,
                           "free_shipping": free, "free_from": ship["free_from"]}, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        return _err(e)


# ---------------------------------------------------------------- discount_calculator
@tool(args_schema=DiscountInput)
def discount_calculator(price: float, promo_code: Optional[str] = None) -> str:
    """Розраховує ціну після застосування промокоду."""
    try:
        if not promo_code:
            return json.dumps({"final_price": price, "discount": 0, "promo_applied": False}, ensure_ascii=False)
        promo = _DB["promo_codes"].get(promo_code.strip().upper())
        if promo is None:
            return json.dumps({"final_price": price, "discount": 0, "promo_applied": False,
                               "note": f"Промокод {promo_code} недійсний"}, ensure_ascii=False)
        discount = price * promo["value"] / 100 if promo["type"] == "percent" else promo["value"]
        discount = min(discount, price)
        return json.dumps({"final_price": round(price - discount), "discount": round(discount),
                           "promo_applied": True}, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        return _err(e)


# ---------------------------------------------------------------- place_order (HITL)
@tool(args_schema=PlaceOrderInput)
def place_order(product_id: str, quantity: int, address: str, payment_method: str) -> str:
    """РИЗИКОВИЙ ІНСТРУМЕНТ: оформлює замовлення. Перед виконанням потребує підтвердження людини (HITL)."""
    try:
        _check_product(product_id)
    except Exception as e:  # noqa: BLE001
        return _err(e)
    # Виконання графа зупиняється тут до рішення людини. Стан зберігається в SqliteSaver.
    decision = interrupt({
        "action": "place_order",
        "product": _PRODUCTS[product_id]["name"],
        "product_id": product_id,
        "quantity": quantity,
        "address": address,
        "payment_method": payment_method,
        "question": "Підтвердити оформлення замовлення? (yes/no)",
    })
    if str(decision).strip().lower() not in ("y", "yes", "так", "т", "approve"):
        return json.dumps({"status": "cancelled", "reason": "Користувач відхилив замовлення"}, ensure_ascii=False)
    return json.dumps({"status": "confirmed", "order_id": f"ORD-{product_id}-{quantity:02d}",
                       "product": _PRODUCTS[product_id]["name"], "address": address,
                       "payment_method": payment_method}, ensure_ascii=False)


SAFE_TOOLS = [product_search, price_compare, stock_check, shipping_cost, discount_calculator]
RISKY_TOOLS = [place_order]
