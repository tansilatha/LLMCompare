from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

if TYPE_CHECKING:
    from app.models.model_execution import ModelExecution


class ExecutionResult(Base):
    __tablename__ = "execution_results"

    id: Mapped[int] = mapped_column(primary_key=True)
    model_execution_id: Mapped[int] = mapped_column(
        ForeignKey("model_executions.id"),
        nullable=False,
    )
    test_case_id: Mapped[int] = mapped_column(
        ForeignKey("test_cases.id"),
        nullable=False,
    )
    input_snapshot: Mapped[str] = mapped_column(Text, nullable=False)
    expected_output_snapshot: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )
    expected_label_snapshot: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )
    label_category_snapshot: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )
    context_snapshot: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    actual_output: Mapped[str | None] = mapped_column(Text, nullable=True)
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cached_input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cache_creation_input_tokens: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    reasoning_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    provider_reported_cost: Mapped[Decimal | None] = mapped_column(
        Numeric(28, 18), nullable=True
    )
    input_cost: Mapped[Decimal | None] = mapped_column(
        Numeric(28, 18), nullable=True
    )
    output_cost: Mapped[Decimal | None] = mapped_column(
        Numeric(28, 18), nullable=True
    )
    cached_input_cost: Mapped[Decimal | None] = mapped_column(
        Numeric(28, 18), nullable=True
    )
    cache_creation_input_cost: Mapped[Decimal | None] = mapped_column(
        Numeric(28, 18), nullable=True
    )
    reasoning_cost: Mapped[Decimal | None] = mapped_column(
        Numeric(28, 18), nullable=True
    )
    request_cost: Mapped[Decimal | None] = mapped_column(
        Numeric(28, 18), nullable=True
    )
    cost_currency: Mapped[str | None] = mapped_column(String(3), nullable=True)
    cost_source: Mapped[str | None] = mapped_column(String(64), nullable=True)
    cost_status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="missing_data",
        server_default="missing_data",
    )
    cost_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="pending",
        server_default="pending",
    )
    error_code: Mapped[str | None] = mapped_column(String(100), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    model_execution: Mapped["ModelExecution"] = relationship(
        back_populates="results"
    )
