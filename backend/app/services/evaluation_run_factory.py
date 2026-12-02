from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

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

    model_executions = [
        ModelExecution(
            model_config_id=config.id,
            model_config_id_snapshot=config.id,
            model_name_snapshot=config.name,
            provider_snapshot=config.provider,
            model_identifier_snapshot=config.model_identifier,
            api_base_url_snapshot=config.api_base_url,
            api_key_encrypted_snapshot=config.api_key_encrypted,
            input_token_price_snapshot=config.input_token_price,
            output_token_price_snapshot=config.output_token_price,
            currency_snapshot=config.currency,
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
        for config in model_configs
    ]
    return EvaluationRun(
        project_id=project_id,
        dataset_id=dataset.id,
        task_type_snapshot=dataset.task_type,
        positive_label_snapshot=dataset.positive_label,
        total_test_cases=len(test_cases),
        total_models=len(model_configs),
        total_executions=len(test_cases) * len(model_configs),
        model_executions=model_executions,
    )
