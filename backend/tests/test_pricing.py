from decimal import Decimal
from unittest import TestCase

from app.models import ExecutionResult, ModelExecution, ModelMetricAggregate
from app.services.llm import LLMService
from app.services.pricing import resolve_model_pricing
from app.services.run_metrics_aggregator import RunMetricsAggregator


class PricingResolutionTests(TestCase):
    def test_openrouter_free_variant_resolves_to_zero_cost(self) -> None:
        pricing = resolve_model_pricing(
            "OpenRouter",
            "provider/unlisted-model:free",
            None,
            None,
            "USD",
        )

        self.assertEqual(pricing.status, "free")
        self.assertEqual(pricing.source, "openrouter_free_variant")
        self.assertEqual(pricing.input_cost_per_token, Decimal(0))
        self.assertEqual(pricing.output_cost_per_token, Decimal(0))

    def test_paid_model_uses_litellm_catalog_rates(self) -> None:
        pricing = resolve_model_pricing(
            "openai",
            "gpt-4o",
            None,
            None,
            "USD",
        )

        self.assertEqual(pricing.status, "available")
        self.assertEqual(pricing.source, "litellm_catalog")
        self.assertEqual(pricing.input_cost_per_token, Decimal("0.0000025"))
        self.assertEqual(pricing.output_cost_per_token, Decimal("0.00001"))
        self.assertTrue(pricing.snapshot["catalog_source"])

    def test_unknown_pricing_is_missing_and_name_alone_does_not_mean_free(
        self,
    ) -> None:
        pricing = resolve_model_pricing(
            "openai",
            "provider/model-with-free-in-name",
            None,
            None,
            "USD",
        )

        self.assertEqual(pricing.status, "missing_data")
        self.assertEqual(pricing.source, "unavailable")
        self.assertIsNone(pricing.input_cost_per_token)
        self.assertIsNone(pricing.output_cost_per_token)

    def test_custom_prices_are_converted_from_per_million_tokens(self) -> None:
        pricing = resolve_model_pricing(
            "custom-provider",
            "custom-model",
            Decimal("2.5"),
            Decimal("7.5"),
            "USD",
        )

        self.assertEqual(pricing.status, "available")
        self.assertEqual(pricing.source, "custom")
        self.assertEqual(pricing.input_cost_per_token, Decimal("0.0000025"))
        self.assertEqual(pricing.output_cost_per_token, Decimal("0.0000075"))
        self.assertEqual(pricing.input_price_per_million, Decimal("2.5"))


class CostAggregationTests(TestCase):
    @staticmethod
    def _aggregate(
        pricing_snapshot: dict[str, str | None],
        result: ExecutionResult,
        pricing_source: str = "test",
    ) -> ModelMetricAggregate:
        execution = ModelExecution(
            total_test_cases=1,
            currency_snapshot="USD",
            pricing_source_snapshot=pricing_source,
            pricing_snapshot=pricing_snapshot,
        )
        aggregate = ModelMetricAggregate()
        RunMetricsAggregator._populate_tokens(aggregate, execution, [result])
        RunMetricsAggregator._populate_cost(aggregate, execution, [result])
        return aggregate

    def test_paid_pricing_calculates_input_output_and_total_cost(self) -> None:
        result = ExecutionResult(
            status="succeeded",
            input_tokens=1000,
            output_tokens=500,
        )

        aggregate = self._aggregate(
            {
                "status": "available",
                "input_cost_per_token": "0.0000025",
                "output_cost_per_token": "0.00001",
                "cache_read_input_cost_per_token": None,
                "cache_creation_input_cost_per_token": None,
                "reasoning_output_cost_per_token": None,
            },
            result,
        )

        self.assertEqual(result.request_cost, Decimal("0.0075000"))
        self.assertEqual(result.cost_status, "available")
        self.assertEqual(aggregate.input_cost, Decimal("0.0025000"))
        self.assertEqual(aggregate.output_cost, Decimal("0.005000"))
        self.assertEqual(aggregate.total_cost, Decimal("0.0075000"))
        self.assertEqual(
            aggregate.average_cost_per_successful_request,
            Decimal("0.0075000"),
        )

    def test_unknown_pricing_or_missing_usage_stays_missing(self) -> None:
        unknown_result = ExecutionResult(
            status="succeeded",
            input_tokens=100,
            output_tokens=50,
        )
        unknown = self._aggregate(
            {
                "status": "missing_data",
                "input_cost_per_token": None,
                "output_cost_per_token": None,
            },
            unknown_result,
            pricing_source="unavailable",
        )
        self.assertEqual(unknown_result.cost_status, "missing_data")
        self.assertEqual(unknown.cost_status, "missing_data")
        self.assertIsNone(unknown.total_cost)

        missing_usage_result = ExecutionResult(
            status="succeeded",
            input_tokens=None,
            output_tokens=50,
        )
        missing_usage = self._aggregate(
            {
                "status": "available",
                "input_cost_per_token": "0.000001",
                "output_cost_per_token": "0.000002",
            },
            missing_usage_result,
        )
        self.assertEqual(missing_usage_result.cost_status, "missing_data")
        self.assertEqual(missing_usage.cost_status, "missing_data")
        self.assertIsNone(missing_usage.total_cost)

    def test_free_models_keep_zero_cost_and_are_classified_free(self) -> None:
        result = ExecutionResult(
            status="succeeded",
            input_tokens=100,
            output_tokens=25,
        )

        aggregate = self._aggregate(
            {
                "status": "free",
                "input_cost_per_token": "0",
                "output_cost_per_token": "0",
            },
            result,
            pricing_source="openrouter_free_variant",
        )

        self.assertEqual(result.request_cost, Decimal(0))
        self.assertEqual(result.cost_status, "free")
        self.assertEqual(aggregate.cost_status, "free")
        self.assertEqual(aggregate.total_cost, Decimal(0))
        self.assertEqual(aggregate.prompt_tokens, 100)
        self.assertEqual(aggregate.completion_tokens, 25)

    def test_cached_and_reasoning_tokens_are_priced_without_double_counting(
        self,
    ) -> None:
        result = ExecutionResult(
            status="succeeded",
            input_tokens=1000,
            output_tokens=500,
            cached_input_tokens=200,
            cache_creation_input_tokens=100,
            reasoning_tokens=100,
        )

        aggregate = self._aggregate(
            {
                "status": "available",
                "input_cost_per_token": "0.00001",
                "output_cost_per_token": "0.00002",
                "cache_read_input_cost_per_token": "0.000002",
                "cache_creation_input_cost_per_token": "0.000012",
                "reasoning_output_cost_per_token": "0.00003",
            },
            result,
        )

        self.assertEqual(result.input_cost, Decimal("0.008600"))
        self.assertEqual(result.output_cost, Decimal("0.011000"))
        self.assertEqual(result.reasoning_cost, Decimal("0.00300"))
        self.assertEqual(result.request_cost, Decimal("0.019600"))
        self.assertEqual(aggregate.cached_input_tokens, 200)
        self.assertEqual(aggregate.cache_creation_input_tokens, 100)
        self.assertEqual(aggregate.reasoning_tokens, 100)

    def test_provider_reported_total_cost_is_used_when_present(self) -> None:
        result = ExecutionResult(
            status="succeeded",
            input_tokens=None,
            output_tokens=None,
            provider_reported_cost=Decimal("0.0042"),
        )

        aggregate = self._aggregate(
            {
                "status": "missing_data",
                "input_cost_per_token": None,
                "output_cost_per_token": None,
            },
            result,
            pricing_source="unavailable",
        )

        self.assertEqual(result.request_cost, Decimal("0.0042"))
        self.assertEqual(result.cost_status, "available")
        self.assertEqual(result.cost_source, "provider_reported")
        self.assertEqual(aggregate.total_cost, Decimal("0.0042"))
        self.assertIsNone(aggregate.input_cost)
        self.assertIsNone(aggregate.output_cost)

    def test_historical_cost_status_and_value_are_not_rewritten(self) -> None:
        result = ExecutionResult(
            status="succeeded",
            request_cost=Decimal("0.000123"),
            cost_status="available",
            cost_currency="USD",
        )
        execution = ModelExecution(
            total_test_cases=1,
            currency_snapshot="USD",
            input_token_price_snapshot=None,
            output_token_price_snapshot=None,
            pricing_snapshot=None,
        )
        aggregate = ModelMetricAggregate(
            cost_status="available",
            total_cost=Decimal("0.000123"),
            cost_reason="historical cost snapshot",
        )

        RunMetricsAggregator._populate_cost(aggregate, execution, [result])

        self.assertEqual(result.request_cost, Decimal("0.000123"))
        self.assertEqual(result.cost_status, "available")
        self.assertEqual(aggregate.total_cost, Decimal("0.000123"))
        self.assertEqual(
            aggregate.cost_reason,
            "historical cost snapshot",
        )

        missing_result = ExecutionResult(
            status="succeeded",
            request_cost=None,
            cost_status="missing_data",
            cost_reason="historical pricing was unavailable",
        )
        missing_execution = ModelExecution(
            total_test_cases=1,
            currency_snapshot="USD",
            input_token_price_snapshot=Decimal("1000"),
            output_token_price_snapshot=Decimal("1000"),
            pricing_snapshot=None,
        )
        missing_aggregate = ModelMetricAggregate(
            cost_status="missing_data",
            total_cost=None,
            cost_reason="historical cost incomplete",
        )
        RunMetricsAggregator._populate_cost(
            missing_aggregate,
            missing_execution,
            [missing_result],
        )

        self.assertEqual(missing_result.cost_status, "missing_data")
        self.assertIsNone(missing_result.request_cost)
        self.assertEqual(
            missing_result.cost_reason,
            "historical pricing was unavailable",
        )
        self.assertEqual(
            missing_aggregate.cost_reason,
            "historical cost incomplete",
        )

    def test_unexecuted_request_cost_is_not_applicable(self) -> None:
        result = ExecutionResult(status="pending")
        aggregate = self._aggregate(
            {
                "status": "missing_data",
                "input_cost_per_token": None,
                "output_cost_per_token": None,
            },
            result,
            pricing_source="unavailable",
        )

        self.assertEqual(result.cost_status, "not_applicable")
        self.assertEqual(aggregate.cost_status, "not_applicable")
        self.assertIsNone(result.request_cost)


class ProviderUsageNormalizationTests(TestCase):
    def test_normalizes_cached_reasoning_and_reported_cost(self) -> None:
        normalized = LLMService._normalize_response(
            {
                "choices": [{"message": {"content": "Answer"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "prompt_tokens_details": {"cached_tokens": 3},
                    "completion_tokens_details": {"reasoning_tokens": 2},
                    "cost": "0.0004",
                },
            },
            "test/model",
            1.0,
        )

        self.assertEqual(normalized.cached_input_tokens, 3)
        self.assertEqual(normalized.reasoning_tokens, 2)
        self.assertEqual(normalized.provider_reported_cost, Decimal("0.0004"))

