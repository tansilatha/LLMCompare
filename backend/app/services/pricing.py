from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from litellm import get_model_info, model_cost
from litellm.exceptions import ModelNotMappedError

MICRO = Decimal("1000000")


@dataclass(frozen=True)
class ResolvedPricing:
    source: str
    status: str
    currency: str
    input_cost_per_token: Decimal | None
    output_cost_per_token: Decimal | None
    cache_read_input_cost_per_token: Decimal | None
    cache_creation_input_cost_per_token: Decimal | None
    reasoning_output_cost_per_token: Decimal | None
    snapshot: dict[str, Any]

    @property
    def input_price_per_million(self) -> Decimal | None:
        if self.input_cost_per_token is None:
            return None
        return self.input_cost_per_token * MICRO

    @property
    def output_price_per_million(self) -> Decimal | None:
        if self.output_cost_per_token is None:
            return None
        return self.output_cost_per_token * MICRO


def resolve_model_pricing(
    provider: str,
    model_identifier: str,
    input_token_price: Decimal | None,
    output_token_price: Decimal | None,
    currency: str,
) -> ResolvedPricing:
    normalized_provider = "".join(
        character for character in provider.casefold() if character.isalnum()
    )
    normalized_currency = currency.upper()
    configured_input = _per_million_to_per_token(input_token_price)
    configured_output = _per_million_to_per_token(output_token_price)
    catalog_info = (
        _catalog_info(provider, model_identifier)
        if normalized_currency == "USD"
        else None
    )
    is_openrouter_free_variant = (
        normalized_provider == "openrouter"
        and model_identifier.casefold().endswith(":free")
    )

    catalog_input = _decimal_or_none(
        catalog_info.get("input_cost_per_token")
        if catalog_info is not None
        else None
    )
    catalog_output = _decimal_or_none(
        catalog_info.get("output_cost_per_token")
        if catalog_info is not None
        else None
    )
    free_variant_input = Decimal(0) if is_openrouter_free_variant else None
    free_variant_output = Decimal(0) if is_openrouter_free_variant else None

    input_price, input_source = _select_price(
        configured_input,
        free_variant_input,
        catalog_input,
    )
    output_price, output_source = _select_price(
        configured_output,
        free_variant_output,
        catalog_output,
    )

    sources = {source for source in (input_source, output_source) if source}
    source = (
        next(iter(sources))
        if len(sources) == 1
        else "mixed"
        if sources
        else "unavailable"
    )
    use_catalog_categories = (
        input_source == "litellm_catalog"
        and output_source == "litellm_catalog"
        and catalog_info is not None
    )
    cache_read_price = _decimal_or_none(
        catalog_info.get("cache_read_input_token_cost")
        if use_catalog_categories and catalog_info is not None
        else None
    )
    cache_creation_price = _decimal_or_none(
        catalog_info.get("cache_creation_input_token_cost")
        if use_catalog_categories and catalog_info is not None
        else None
    )
    reasoning_price = _decimal_or_none(
        catalog_info.get("output_cost_per_reasoning_token")
        if use_catalog_categories and catalog_info is not None
        else None
    )

    complete_rates = input_price is not None and output_price is not None
    status = (
        "missing_data"
        if not complete_rates
        else "free"
        if input_price == 0 and output_price == 0
        else "available"
    )
    catalog_key = (
        catalog_info.get("key") if catalog_info is not None else None
    )
    catalog_entry = _catalog_entry(catalog_key)
    if source in {"litellm_catalog", "mixed"} and catalog_entry:
        catalog_source = catalog_entry.get("source")
    else:
        catalog_source = None

    snapshot: dict[str, Any] = {
        "source": source,
        "status": status,
        "currency": normalized_currency,
        "input_source": input_source,
        "output_source": output_source,
        "input_cost_per_token": _string_or_none(input_price),
        "output_cost_per_token": _string_or_none(output_price),
        "cache_read_input_cost_per_token": _string_or_none(cache_read_price),
        "cache_creation_input_cost_per_token": _string_or_none(
            cache_creation_price
        ),
        "reasoning_output_cost_per_token": _string_or_none(reasoning_price),
        "catalog_key": catalog_key,
        "catalog_source": catalog_source,
    }
    return ResolvedPricing(
        source=source,
        status=status,
        currency=normalized_currency,
        input_cost_per_token=input_price,
        output_cost_per_token=output_price,
        cache_read_input_cost_per_token=cache_read_price,
        cache_creation_input_cost_per_token=cache_creation_price,
        reasoning_output_cost_per_token=reasoning_price,
        snapshot=snapshot,
    )


def _catalog_info(
    provider: str,
    model_identifier: str,
) -> Mapping[str, Any] | None:
    try:
        info = get_model_info(
            model_identifier,
            custom_llm_provider=provider.casefold().replace(" ", ""),
        )
    except ModelNotMappedError:
        return None
    return info


def _catalog_entry(key: Any) -> Mapping[str, Any] | None:
    if not isinstance(key, str):
        return None
    entry = model_cost.get(key)
    return entry if isinstance(entry, Mapping) else None


def _select_price(
    configured: Decimal | None,
    free_variant: Decimal | None,
    catalog: Decimal | None,
) -> tuple[Decimal | None, str | None]:
    if configured is not None:
        return configured, "custom"
    if free_variant is not None:
        return free_variant, "openrouter_free_variant"
    if catalog is not None:
        return catalog, "litellm_catalog"
    return None, None


def _per_million_to_per_token(value: Decimal | None) -> Decimal | None:
    if value is None:
        return None
    return value / MICRO


def _decimal_or_none(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = Decimal(str(value))
    except (ValueError, ArithmeticError):
        return None
    if not result.is_finite() or result < 0:
        return None
    return result


def _string_or_none(value: Decimal | None) -> str | None:
    return str(value) if value is not None else None
