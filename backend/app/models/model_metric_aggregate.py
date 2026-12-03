from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

if TYPE_CHECKING:
    from app.models.model_execution import ModelExecution


class ModelMetricAggregate(Base):
    __tablename__ = "model_metric_aggregates"
    __table_args__ = (
        UniqueConstraint(
            "model_execution_id",
            name="uq_model_metric_aggregate_execution",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    evaluation_run_id: Mapped[int] = mapped_column(
        ForeignKey("evaluation_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model_execution_id: Mapped[int] = mapped_column(
        ForeignKey("model_executions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    classification_status: Mapped[str] = mapped_column(
        String(32), nullable=False
    )
    classification_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    classification_accuracy: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    classification_precision: Mapped[dict[str, float | None] | None] = mapped_column(
        JSON, nullable=True
    )
    classification_recall: Mapped[dict[str, float | None] | None] = mapped_column(
        JSON, nullable=True
    )
    classification_f1: Mapped[dict[str, float | None] | None] = mapped_column(
        JSON, nullable=True
    )
    classification_labels: Mapped[list[str] | None] = mapped_column(
        JSON, nullable=True
    )
    classification_confusion_columns: Mapped[list[str | None] | None] = mapped_column(
        JSON, nullable=True
    )
    classification_confusion_matrix: Mapped[list[list[int]] | None] = mapped_column(
        JSON, nullable=True
    )
    classification_total_predictions: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    classification_valid_predictions: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    classification_invalid_predictions: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    execution_status: Mapped[str] = mapped_column(String(32), nullable=False)
    execution_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    successful_requests: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    failed_requests: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    pending_requests: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    success_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    failure_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    average_latency_status: Mapped[str] = mapped_column(String(32), nullable=False)
    total_latency_status: Mapped[str] = mapped_column(String(32), nullable=False)
    latency_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    average_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    token_usage_status: Mapped[str] = mapped_column(String(32), nullable=False)
    token_usage_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cached_input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cache_creation_input_tokens: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    reasoning_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost_status: Mapped[str] = mapped_column(String(32), nullable=False)
    cost_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    input_cost_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="missing_data", server_default="missing_data"
    )
    output_cost_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="missing_data", server_default="missing_data"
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
    average_successful_cost_status: Mapped[str] = mapped_column(
        String(32), nullable=False
    )
    average_successful_cost_reason: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )
    total_cost: Mapped[Decimal | None] = mapped_column(
        Numeric(28, 18), nullable=True
    )
    average_cost_per_successful_request: Mapped[Decimal | None] = mapped_column(
        Numeric(28, 18), nullable=True
    )
    currency: Mapped[str] = mapped_column(String(3), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    model_execution: Mapped["ModelExecution"] = relationship(
        back_populates="metric_aggregate"
    )
