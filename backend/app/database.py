from collections.abc import Generator

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings


connect_args = (
    {"check_same_thread": False}
    if make_url(settings.database_url).get_backend_name() == "sqlite"
    else {}
)

engine = create_engine(settings.database_url, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def initialize_database(bind=engine) -> None:
    Base.metadata.create_all(bind=bind)
    additions = {
        "model_configs": {
            "api_base_url": "VARCHAR(2048)",
            "api_key_encrypted": "TEXT",
            "input_token_price": "NUMERIC(20, 12)",
            "output_token_price": "NUMERIC(20, 12)",
            "currency": "VARCHAR(3) NOT NULL DEFAULT 'USD'",
        },
        "model_executions": {
            "api_base_url_snapshot": "VARCHAR(2048)",
            "api_key_encrypted_snapshot": "TEXT",
            "input_token_price_snapshot": "NUMERIC(20, 12)",
            "output_token_price_snapshot": "NUMERIC(20, 12)",
            "pricing_source_snapshot": "VARCHAR(64)",
            "pricing_snapshot": "JSON",
            "currency_snapshot": "VARCHAR(3) NOT NULL DEFAULT 'USD'",
        },
        "datasets": {
            "task_type": "VARCHAR(32)",
            "positive_label": "VARCHAR(255)",
        },
        "test_cases": {
            "expected_label": "VARCHAR(255)",
            "label_category": "VARCHAR(255)",
            "context": "JSON",
        },
        "evaluation_runs": {
            "task_type_snapshot": "VARCHAR(32)",
            "positive_label_snapshot": "VARCHAR(255)",
            "metric_names": "JSON",
        },
        "execution_results": {
            "expected_label_snapshot": "VARCHAR(255)",
            "label_category_snapshot": "VARCHAR(255)",
            "context_snapshot": "JSON",
            "request_cost": "NUMERIC(28, 18)",
            "cost_currency": "VARCHAR(3)",
            "cost_status": "VARCHAR(32) NOT NULL DEFAULT 'missing_data'",
            "cost_reason": "TEXT",
            "cached_input_tokens": "INTEGER",
            "cache_creation_input_tokens": "INTEGER",
            "reasoning_tokens": "INTEGER",
            "provider_reported_cost": "NUMERIC(28, 18)",
            "input_cost": "NUMERIC(28, 18)",
            "output_cost": "NUMERIC(28, 18)",
            "cached_input_cost": "NUMERIC(28, 18)",
            "cache_creation_input_cost": "NUMERIC(28, 18)",
            "reasoning_cost": "NUMERIC(28, 18)",
            "cost_source": "VARCHAR(64)",
        },
        "model_metric_aggregates": {
            "cached_input_tokens": "INTEGER",
            "cache_creation_input_tokens": "INTEGER",
            "reasoning_tokens": "INTEGER",
            "input_cost_status": "VARCHAR(32) NOT NULL DEFAULT 'missing_data'",
            "output_cost_status": "VARCHAR(32) NOT NULL DEFAULT 'missing_data'",
            "input_cost": "NUMERIC(28, 18)",
            "output_cost": "NUMERIC(28, 18)",
            "cached_input_cost": "NUMERIC(28, 18)",
            "cache_creation_input_cost": "NUMERIC(28, 18)",
            "reasoning_cost": "NUMERIC(28, 18)",
        },
    }
    inspector = inspect(bind)
    with bind.begin() as connection:
        for table_name, columns in additions.items():
            existing_columns = {
                column["name"] for column in inspector.get_columns(table_name)
            }
            for column_name, column_type in columns.items():
                if column_name not in existing_columns:
                    connection.execute(
                        text(
                            f'ALTER TABLE "{table_name}" ADD COLUMN '
                            f'"{column_name}" {column_type}'
                        )
                    )


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
