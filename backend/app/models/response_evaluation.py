from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    DateTime,
    ForeignKey,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

if TYPE_CHECKING:
    from app.models.evaluation_job import EvaluationJob
    from app.models.execution_result import ExecutionResult
    from app.models.metric_result import MetricResult


class ResponseEvaluation(Base):
    __tablename__ = "response_evaluations"
    __table_args__ = (
        UniqueConstraint(
            "evaluation_job_id",
            "execution_result_id",
            name="uq_response_evaluation_job_execution_result",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    evaluation_job_id: Mapped[int] = mapped_column(
        ForeignKey("evaluation_jobs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    execution_result_id: Mapped[int] = mapped_column(
        ForeignKey("execution_results.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="pending",
        server_default="pending",
    )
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

    evaluation_job: Mapped["EvaluationJob"] = relationship(
        back_populates="response_evaluations"
    )
    execution_result: Mapped["ExecutionResult"] = relationship()
    metric_results: Mapped[list["MetricResult"]] = relationship(
        back_populates="response_evaluation",
        cascade="all, delete-orphan",
        order_by="MetricResult.id",
    )
