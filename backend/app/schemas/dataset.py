from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DatasetResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: int
    name: str
    original_filename: str
    test_case_count: int
    task_type: str | None
    positive_label: str | None
    uploaded_at: datetime


class TestCaseResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    input: str
    expected_output: str | None
    expected_label: str | None
    label_category: str | None
    context: list[str] | None
    created_at: datetime
