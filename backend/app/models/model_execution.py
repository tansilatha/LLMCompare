from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    DateTime,
    ForeignKey,
    Integer,
    JSON,
    Numeric,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

if TYPE_CHECKING:
    from app.models.evaluation_run import EvaluationRun
    from app.models.execution_result import ExecutionResult
    from app.models.model_metric_aggregate import ModelMetricAggregate
    from app.models.model_config import ModelConfig


class ModelExecution(Base):
    __tablename__ = "model_executions"

    id: Mapped[int] = mapped_column(primary_key=True)
    evaluation_run_id: Mapped[int] = mapped_column(
        ForeignKey("evaluation_runs.id"),
        nullable=False,
    )
    model_config_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_configs.id", ondelete="SET NULL"),
        nullable=True,
    )
    model_config_id_snapshot: Mapped[int] = mapped_column(Integer, nullable=False)
    model_name_snapshot: Mapped[str] = mapped_column(String(255), nullable=False)
    provider_snapshot: Mapped[str] = mapped_column(String(255), nullable=False)
    model_identifier_snapshot: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )
    api_base_url_snapshot: Mapped[str | None] = mapped_column(
        String(2048),
        nullable=True,
    )
    api_key_encrypted_snapshot: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )
    input_token_price_snapshot: Mapped[Decimal | None] = mapped_column(
        Numeric(20, 12),
        nullable=True,
    )
    output_token_price_snapshot: Mapped[Decimal | None] = mapped_column(
        Numeric(20, 12),
        nullable=True,
    )
    pricing_source_snapshot: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )
    pricing_snapshot: Mapped[dict[str, Any] | None] = mapped_column(
        JSON,
        nullable=True,
    )
    currency_snapshot: Mapped[str] = mapped_column(
        String(3),
        nullable=False,
        default="USD",
        server_default="USD",
    )
    parameters_snapshot: Mapped[dict[str, Any]] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
    )
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="pending",
        server_default="pending",
    )
    total_test_cases: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    completed_executions: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    failed_executions: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    evaluation_run: Mapped["EvaluationRun"] = relationship(
        back_populates="model_executions"
    )
    model_config: Mapped["ModelConfig | None"] = relationship(
        back_populates="model_executions"
    )
    results: Mapped[list["ExecutionResult"]] = relationship(
        back_populates="model_execution",
        cascade="all, delete-orphan",
        order_by="ExecutionResult.id",
    )
    metric_aggregate: Mapped["ModelMetricAggregate | None"] = relationship(
        back_populates="model_execution",
        cascade="all, delete-orphan",
        uselist=False,
    )
