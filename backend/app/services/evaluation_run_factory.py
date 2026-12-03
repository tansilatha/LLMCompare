from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.evaluation_metrics import SUPPORTED_METRICS_BY_NAME
from app.models import (
    Dataset,
    EvaluationRun,
    ExecutionResult,
    ModelConfig,
    ModelExecution,
    Project,
    TestCase,
)
from app.schemas.evaluation_run import EvaluationRunCreate
from app.services.pricing import resolve_model_pricing


def build_evaluation_run(
    db: Session,
    project_id: int,
    run_data: EvaluationRunCreate,
) -> EvaluationRun:
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project with ID {project_id} not found.",
        )

    dataset = db.get(Dataset, run_data.dataset_id)
    if dataset is None or dataset.project_id != project_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found in the requested project.",
        )

    model_configs = list(
        db.scalars(
            select(ModelConfig).where(
                ModelConfig.id.in_(run_data.model_config_ids)
            )
        ).all()
    )
    if (
        len(model_configs) != len(run_data.model_config_ids)
        or any(config.project_id != project_id for config in model_configs)
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="All model configuration IDs must belong to this project.",
        )
    configs_by_id = {config.id: config for config in model_configs}
    model_configs = [
        configs_by_id[config_id] for config_id in run_data.model_config_ids
    ]

    test_cases = list(
        db.scalars(
            select(TestCase)
            .where(TestCase.dataset_id == dataset.id)
            .order_by(TestCase.id)
        ).all()
    )
    if not test_cases:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="The dataset has no test cases to execute.",
        )

    missing_requirements = []
    for metric_name in run_data.metric_names:
        metric = SUPPORTED_METRICS_BY_NAME[metric_name]
        missing_case_fields: dict[str, list[int]] = {}
        for test_case in test_cases:
            for field_name in metric.required_dataset_fields:
                value = getattr(test_case, field_name)
                if field_name == "context":
                    is_present = any(
                        isinstance(passage, str) and passage.strip()
                        for passage in (value or [])
                    )
                else:
                    is_present = isinstance(value, str) and bool(value.strip())
                if not is_present:
                    missing_case_fields.setdefault(field_name, []).append(
                        test_case.id
                    )
        if missing_case_fields:
            field_details = ", ".join(
                f"{field_name} missing for test case(s) {', '.join(map(str, case_ids))}"
                for field_name, case_ids in missing_case_fields.items()
            )
            missing_requirements.append(
                f"{metric.label} cannot be evaluated: {field_details}"
            )
    if missing_requirements:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "The dataset is missing required fields for selected metrics. "
                + "; ".join(missing_requirements)
                + "."
            ),
        )

    model_executions = []
    for config in model_configs:
        pricing = resolve_model_pricing(
            provider=config.provider,
            model_identifier=config.model_identifier,
            input_token_price=config.input_token_price,
            output_token_price=config.output_token_price,
            currency=config.currency,
        )
        model_executions.append(
            ModelExecution(
                model_config_id=config.id,
                model_config_id_snapshot=config.id,
                model_name_snapshot=config.name,
                provider_snapshot=config.provider,
                model_identifier_snapshot=config.model_identifier,
                api_base_url_snapshot=config.api_base_url,
                api_key_encrypted_snapshot=config.api_key_encrypted,
                input_token_price_snapshot=pricing.input_price_per_million,
                output_token_price_snapshot=pricing.output_price_per_million,
                pricing_source_snapshot=pricing.source,
                pricing_snapshot=pricing.snapshot,
                currency_snapshot=pricing.currency,
                parameters_snapshot=dict(config.parameters or {}),
                total_test_cases=len(test_cases),
                results=[
                    ExecutionResult(
                        test_case_id=test_case.id,
                        input_snapshot=test_case.input,
                        expected_output_snapshot=test_case.expected_output,
                        expected_label_snapshot=test_case.expected_label,
                        label_category_snapshot=test_case.label_category,
                        context_snapshot=test_case.context,
                    )
                    for test_case in test_cases
                ],
            )
        )
    return EvaluationRun(
        project_id=project_id,
        dataset_id=dataset.id,
        task_type_snapshot=dataset.task_type,
        positive_label_snapshot=dataset.positive_label,
        metric_names=list(run_data.metric_names),
        total_test_cases=len(test_cases),
        total_models=len(model_configs),
        total_executions=len(test_cases) * len(model_configs),
        model_executions=model_executions,
    )
