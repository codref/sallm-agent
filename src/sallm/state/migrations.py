"""Ordered schema upgrades for existing state files.

``create_tables`` adds missing tables but never touches one that exists, so every new
column on an existing table needs a step here. Steps run in order inside one
transaction together with the version marker: a failed upgrade leaves the file as it was.
"""

from __future__ import annotations

from peewee import SqliteDatabase


def _add_column(db: SqliteDatabase, model, name: str) -> None:
    """Add the column behind field ``name`` unless the table already has it."""
    table = model._meta.table_name
    field = model._meta.fields[name]
    if field.column_name in {c.name for c in db.get_columns(table)}:
        return
    sql = f'ALTER TABLE "{table}" ADD COLUMN "{field.column_name}" {field.field_type}'
    if not field.null:
        # SQLite needs a default to fill existing rows of a NOT NULL column.
        sql += f" NOT NULL DEFAULT {int(field.default)}"
    db.execute_sql(sql)


def _to_4(db: SqliteDatabase, m) -> None:
    _add_column(db, m.DerivedMemory, "replaced_by")
    _add_column(db, m.PendingExtract, "attempts")


def _to_5(db: SqliteDatabase, m) -> None:
    _add_column(db, m.DerivedMemory, "origin")


# Version the step leads to -> step. Versions 2 and 3 only added tables.
MIGRATIONS = {4: _to_4, 5: _to_5}


def migrate(db: SqliteDatabase, m, current: int, target: int) -> None:
    """Bring a state file from version ``current`` to ``target``."""
    with db.atomic():
        for version in range(current + 1, target + 1):
            step = MIGRATIONS.get(version)
            if step is not None:
                step(db, m)
        m.SchemaMeta.update(value=str(target)).where(m.SchemaMeta.key == "version").execute()
