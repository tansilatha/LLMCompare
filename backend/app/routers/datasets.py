import csv
import json
from io import TextIOWrapper
from pathlib import PurePosixPath

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Dataset, Project, TestCase
from app.schemas import DatasetResponse, TestCaseResponse

router = APIRouter(tags=["Datasets"])

VALID_TASK_TYPES = {"classification", "qa", "rag"}


def _read_csv(
    upload: UploadFile,
) -> tuple[str | None, list[dict[str, object | None]]]:
    text_file = TextIOWrapper(upload.file, encoding="utf-8-sig", newline="")
    try:
        reader = csv.reader(text_file, strict=True)
        headers = next(reader, None)
        if not headers:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="The CSV file must include a header row.",
            )

        headers = [header.strip() for header in headers]
        if len(headers) != len(set(headers)):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="CSV column names must be unique.",
            )
        if "input" not in headers:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="The CSV file must include an 'input' column.",
            )

        input_index = headers.index("input")
        optional_indexes = {
            name: headers.index(name) if name in headers else None
            for name in (
                "expected_output",
                "expected_label",
                "label_category",
                "context",
                "task_type",
            )
        }
        test_cases: list[dict[str, object | None]] = []
        csv_task_types: set[str] = set()
        for row_number, row in enumerate(reader, start=2):
            if len(row) > len(headers):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"CSV row {row_number} has more values than the header.",
                )
            input_value = row[input_index] if input_index < len(row) else ""
            if not input_value.strip():
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"CSV row {row_number} has an empty input.",
                )
            values = {
                name: row[index].strip() if index is not None and index < len(row) else ""
                for name, index in optional_indexes.items()
                if name != "context"
            }
            row_task_type = values.get("task_type") or ""
            if row_task_type:
                csv_task_types.add(row_task_type.casefold())
            expected_label = values.get("expected_label") or None
            label_category = values.get("label_category") or None
            for field_name, field_value in (
                ("expected_label", expected_label),
                ("label_category", label_category),
            ):
                if field_value is not None and len(field_value) > 255:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail=(
                            f"CSV row {row_number} {field_name} must be "
                            "255 characters or fewer."
                        ),
                    )

            context_index = optional_indexes["context"]
            context_value = (
                row[context_index].strip()
                if context_index is not None and context_index < len(row)
                else ""
            )
            context: list[str] | None = None
            if context_value:
                try:
                    parsed_context = json.loads(context_value)
                except json.JSONDecodeError:
                    context = [context_value]
                else:
                    if isinstance(parsed_context, list):
                        if not all(
                            isinstance(item, str) and item.strip()
                            for item in parsed_context
                        ):
                            raise HTTPException(
                                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                                detail=(
                                    f"CSV row {row_number} context JSON must "
                                    "be an array of non-empty strings."
                                ),
                            )
                        context = [item.strip() for item in parsed_context]
                    elif isinstance(parsed_context, str) and parsed_context.strip():
                        context = [parsed_context.strip()]
                    else:
                        raise HTTPException(
                            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail=(
                                f"CSV row {row_number} context must be a "
                                "string or an array of strings."
                            ),
                        )

            expected_output = values.get("expected_output") or None
            test_cases.append(
                {
                    "input": input_value,
                    "expected_output": expected_output,
                    "expected_label": expected_label,
                    "label_category": label_category,
                    "context": context,
                    "task_type": row_task_type.casefold() or None,
                }
            )

        if not test_cases:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="The CSV file must contain at least one test case.",
            )
        if len(csv_task_types) > 1:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="All CSV task_type values must match within a dataset.",
            )
        csv_task_type = next(iter(csv_task_types), None)
        if csv_task_type is not None and csv_task_type not in VALID_TASK_TYPES:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="task_type must be classification, qa, or rag.",
            )
        return csv_task_type, test_cases
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The CSV file must use UTF-8 encoding.",
        ) from exc
    except csv.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is not a valid CSV.",
        ) from exc
    finally:
        text_file.detach()


@router.post(
    "/projects/{project_id}/datasets",
    response_model=DatasetResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a project dataset",
    description=(
        "Upload a UTF-8 CSV with an input column and an optional expected_output "
        "column. An optional name overrides the name derived from the filename."
    ),
    responses={
        400: {"description": "The uploaded file is not valid UTF-8 CSV."},
        404: {"description": "The project was not found."},
        415: {"description": "The uploaded file must have a .csv filename."},
        422: {"description": "The CSV headers or test case rows are invalid."},
        500: {"description": "A database operation failed."},
    },
)
def upload_dataset(
    project_id: int,
    file: UploadFile = File(..., description="A UTF-8 CSV dataset."),
    name: str | None = Form(default=None, description="Optional dataset name."),
    task_type: str | None = Form(
        default=None,
        description="Optional task type: classification, qa, or rag.",
    ),
    positive_label: str | None = Form(
        default=None,
        description="Optional positive class for binary classification metrics.",
    ),
    db: Session = Depends(get_db),
) -> Dataset:
    try:
        project = db.get(Project, project_id)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project with ID {project_id} not found.",
        )

    original_filename = file.filename
    if not original_filename or PurePosixPath(
        original_filename.replace("\\", "/")
    ).suffix.lower() != ".csv":
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="The uploaded file must have a .csv filename.",
        )

    csv_task_type, test_cases = _read_csv(file)
    normalized_task_type = task_type.strip().casefold() if task_type else None
    if normalized_task_type and normalized_task_type not in VALID_TASK_TYPES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="task_type must be classification, qa, or rag.",
        )
    if (
        normalized_task_type
        and csv_task_type
        and normalized_task_type != csv_task_type
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Form task_type must match the CSV task_type values.",
        )
    normalized_task_type = normalized_task_type or csv_task_type
    normalized_positive_label = positive_label.strip() if positive_label else None
    if normalized_positive_label:
        labels = {
            str(case["expected_label"]).strip().casefold()
            for case in test_cases
            if case["expected_label"]
        }
        if normalized_task_type != "classification":
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="positive_label can only be set for classification datasets.",
            )
        if normalized_positive_label.casefold() not in labels:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="positive_label must match an expected_label in the dataset.",
            )

    clean_filename = PurePosixPath(original_filename.replace("\\", "/")).name
    dataset_name = (
        name.strip() if name is not None else PurePosixPath(clean_filename).stem
    )
    if not dataset_name:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Dataset name must not be empty.",
        )
    if len(dataset_name) > 255:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Dataset name must be 255 characters or fewer.",
        )

    dataset = Dataset(
        project_id=project_id,
        name=dataset_name,
        original_filename=original_filename,
        test_case_count=len(test_cases),
        task_type=normalized_task_type,
        positive_label=normalized_positive_label,
        test_cases=[
            TestCase(
                input=str(test_case["input"]),
                expected_output=(
                    str(test_case["expected_output"])
                    if test_case["expected_output"] is not None
                    else None
                ),
                expected_label=(
                    str(test_case["expected_label"])
                    if test_case["expected_label"] is not None
                    else None
                ),
                label_category=(
                    str(test_case["label_category"])
                    if test_case["label_category"] is not None
                    else None
                ),
                context=(
                    test_case["context"]
                    if isinstance(test_case["context"], list)
                    else None
                ),
            )
            for test_case in test_cases
        ],
    )
    try:
        db.add(dataset)
        db.commit()
        db.refresh(dataset)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
    return dataset


@router.get(
    "/projects/{project_id}/datasets",
    response_model=list[DatasetResponse],
    summary="List project datasets",
    description="Return all datasets belonging to an existing project.",
    responses={
        404: {"description": "The project was not found."},
        500: {"description": "A database operation failed."},
    },
)
def list_project_datasets(
    project_id: int,
    db: Session = Depends(get_db),
) -> list[Dataset]:
    try:
        project = db.get(Project, project_id)
        if project is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Project with ID {project_id} not found.",
            )
        return list(
            db.scalars(
                select(Dataset)
                .where(Dataset.project_id == project_id)
                .order_by(Dataset.id)
            ).all()
        )
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc


@router.get(
    "/datasets/{dataset_id}",
    response_model=DatasetResponse,
    summary="Get a dataset",
    description="Return metadata for a dataset by its ID.",
    responses={
        404: {"description": "The dataset was not found."},
        500: {"description": "A database operation failed."},
    },
)
def get_dataset(dataset_id: int, db: Session = Depends(get_db)) -> Dataset:
    try:
        dataset = db.get(Dataset, dataset_id)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset with ID {dataset_id} not found.",
        )
    return dataset


@router.get(
    "/datasets/{dataset_id}/test-cases",
    response_model=list[TestCaseResponse],
    summary="List dataset test cases",
    description="Return all test cases stored in a dataset.",
    responses={
        404: {"description": "The dataset was not found."},
        500: {"description": "A database operation failed."},
    },
)
def list_dataset_test_cases(
    dataset_id: int,
    db: Session = Depends(get_db),
) -> list[TestCase]:
    try:
        dataset = db.get(Dataset, dataset_id)
        if dataset is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Dataset with ID {dataset_id} not found.",
            )
        return list(
            db.scalars(
                select(TestCase)
                .where(TestCase.dataset_id == dataset_id)
                .order_by(TestCase.id)
            ).all()
        )
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
