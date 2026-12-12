from pydantic import BaseModel, Field, field_validator, ConfigDict
from typing import Optional, Literal


class StrictModel(BaseModel):
    """Базова модель яка забороняє додаткові поля для LMM"""
    model_config = ConfigDict(extra='forbid')

# ---------------------------------------------------------------- product_search
class ProductSearchInput(StrictModel):
    query: str = Field(description="Пошуковий запит, напр. 'бездротові навушники ANC'")
    category: Optional[str] = Field(default=None, description="Категорія: headphones або laptops")
    max_price: Optional[float] = Field(default=None, gt=0, description="Максимальна ціна в грн")

# ---------------------------------------------------------------- price_compare
class PriceCompareInput(StrictModel):
    product_id: str = Field(description="ID товару, напр. H001")
    stores: Optional[list[str]] = Field(default=None, description="Список магазинів; за замовчуванням усі")

    @field_validator("product_id")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()

# ---------------------------------------------------------------- stock_check
class StockCheckInput(StrictModel):
    product_id: str = Field(description="ID товару")
    store: str = Field(description="Назва магазину: Rozetka, Comfy, Foxtrot, Allo")

    @field_validator("product_id")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()

# ---------------------------------------------------------------- shipping_cost
class ShippingCostInput(StrictModel):
    product_id: str = Field(description="ID товару")
    city: str = Field(min_length=2, description="Місто доставки, напр. Львів")

    @field_validator("product_id")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()

# ---------------------------------------------------------------- discount_calculator
class DiscountInput(StrictModel):
    price: float = Field(gt=0, description="Ціна до знижки, грн")
    promo_code: Optional[str] = Field(default=None, description="Промокод, напр. AUDIO10")

# ---------------------------------------------------------------- place_order (HITL)
class PlaceOrderInput(StrictModel):
    product_id: str
    quantity: int = Field(ge=1, le=10)
    address: str = Field(min_length=5)
    payment_method: Literal["card", "cash_on_delivery"]