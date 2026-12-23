"""PostgreSQL 17 catalog audit proving ENABLE + FORCE RLS and NOBYPASSRLS."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence

import psycopg

V2_SUMMARY_ENTITY_GRAPH_TABLES: tuple[str, ...] = (
    "doc_summaries",
    "doc_entities",
    "doc_edges",
)

V3_WHOLE_DOC_TABLES: tuple[str, ...] = ("doc_documents_v3",)


def audit_rls_catalog(
    db_url: str,
    *,
    app_role: str = "scout_app_user",
    required_tables: Sequence[str] | None = None,
) -> tuple[int, list[str]]:
    """Audits public PostgreSQL tables for tenant_id, ENABLE/FORCE RLS, policies, and role."""
    messages: list[str] = []
    with psycopg.connect(db_url, connect_timeout=5) as conn:
        tables = conn.execute(
            "SELECT c.oid, c.relname, c.relrowsecurity, c.relforcerowsecurity "
            "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = 'public' AND c.relkind = 'r' "
            "AND c.relname NOT IN ('alembic_version') ORDER BY c.relname;"
        ).fetchall()

        if not tables:
            messages.append("[FAIL] No application tables found in schema 'public'.")
            return 1, messages

        present_names = {str(name) for _oid, name, _en, _frc in tables}
        if required_tables:
            missing_req = [tbl for tbl in required_tables if tbl not in present_names]
            if missing_req:
                messages.append(
                    "[FAIL] Required tables missing from schema 'public': " + ", ".join(missing_req)
                )
                return 1, messages

        missing_rls = [(name, en, frc) for _oid, name, en, frc in tables if not (en and frc)]
        if missing_rls:
            messages.append("[FAIL] Tables missing ENABLE + FORCE ROW LEVEL SECURITY:")
            for name, en, frc in missing_rls:
                messages.append(f"  - {name}: relrowsecurity={en}, relforcerowsecurity={frc}")
            return 1, messages

        missing_tenant_col: list[str] = []
        missing_acl_col: list[str] = []
        missing_policies: list[str] = []
        for oid, name, _en, _frc in tables:
            col_row = conn.execute(
                "SELECT a.attnotnull, format_type(a.atttypid, a.atttypmod) "
                "FROM pg_attribute a "
                "WHERE a.attrelid = %s AND a.attname = 'tenant_id' AND NOT a.attisdropped;",
                (oid,),
            ).fetchone()
            if col_row is None or not col_row[0] or col_row[1] != "uuid":
                missing_tenant_col.append(f"{name} ({col_row})")

            if str(name) in V2_SUMMARY_ENTITY_GRAPH_TABLES:
                acl_row = conn.execute(
                    "SELECT a.attnotnull, format_type(a.atttypid, a.atttypmod) "
                    "FROM pg_attribute a "
                    "WHERE a.attrelid = %s AND a.attname = 'acl_allow_principals' "
                    "AND NOT a.attisdropped;",
                    (oid,),
                ).fetchone()
                if acl_row is None or not acl_row[0] or acl_row[1] != "text[]":
                    missing_acl_col.append(f"{name} ({acl_row})")
            elif str(name) in V3_WHOLE_DOC_TABLES:
                acl_row = conn.execute(
                    "SELECT a.attnotnull, format_type(a.atttypid, a.atttypmod) "
                    "FROM pg_attribute a "
                    "WHERE a.attrelid = %s AND a.attname = 'allowed_scopes' "
                    "AND NOT a.attisdropped;",
                    (oid,),
                ).fetchone()
                if acl_row is None or not acl_row[0] or acl_row[1] != "text[]":
                    missing_acl_col.append(f"{name} ({acl_row})")

            pol_row = conn.execute(
                "SELECT COUNT(*) FROM pg_policy WHERE polrelid = %s;",
                (oid,),
            ).fetchone()
            if pol_row is None or int(pol_row[0]) < 1:
                missing_policies.append(str(name))

        if missing_tenant_col:
            messages.append("[FAIL] Tables missing non-null UUID tenant_id column:")
            for item in missing_tenant_col:
                messages.append(f"  - {item}")
            return 1, messages

        if missing_acl_col:
            messages.append("[FAIL] Tables missing non-null TEXT[] ACL column:")
            for item in missing_acl_col:
                messages.append(f"  - {item}")
            return 1, messages

        if missing_policies:
            messages.append("[FAIL] Tables missing RLS policies in pg_policy:")
            for item in missing_policies:
                messages.append(f"  - {item}")
            return 1, messages

        role_row = conn.execute(
            "SELECT rolsuper, rolbypassrls, rolcreatedb, rolcreaterole, rolinherit "
            "FROM pg_roles WHERE rolname = %s;",
            (app_role,),
        ).fetchone()
        if role_row is None:
            messages.append(f"[FAIL] Runtime role '{app_role}' does not exist.")
            return 1, messages
        if any(role_row):
            messages.append(
                f"[FAIL] Runtime role '{app_role}' violates least privilege "
                f"(rolsuper, rolbypassrls, rolcreatedb, rolcreaterole, rolinherit): {role_row}"
            )
            return 1, messages

    messages.append(
        f"[PASS] All {len(tables)} public tables enforce tenant_id UUID NOT NULL + "
        f"ENABLE/FORCE RLS + pg_policy, and '{app_role}' is strictly unprivileged "
        "(NOBYPASSRLS NOINHERIT)."
    )
    return 0, messages


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m context_scout.db.rls_catalog_audit``."""
    parser = argparse.ArgumentParser(
        description="Audit PostgreSQL 17 pg_class/pg_policy/pg_roles for FORCE RLS invariants."
    )
    parser.add_argument(
        "--db-url",
        default=None,
        help="PostgreSQL DSN (defaults to SCOUT_DB_ADMIN_URL or local postgres).",
    )
    parser.add_argument(
        "--app-role",
        default=None,
        help="Runtime application role name (defaults to SCOUT_DB_APP_ROLE or scout_app_user).",
    )
    parser.add_argument(
        "--require-v2-graph",
        action="store_true",
        help="Require V2 doc_summaries, doc_entities, and doc_edges tables to be present.",
    )
    parser.add_argument(
        "--require-v3-docs",
        action="store_true",
        help="Require V3 doc_documents_v3 table to be present.",
    )
    args = parser.parse_args(argv)

    db_url = args.db_url or os.environ.get(
        "SCOUT_DB_ADMIN_URL",
        "postgresql://postgres@127.0.0.1:54329/context_scout",
    )
    app_role = args.app_role or os.environ.get("SCOUT_DB_APP_ROLE", "scout_app_user")

    req: list[str] = []
    if args.require_v2_graph:
        req.extend(V2_SUMMARY_ENTITY_GRAPH_TABLES)
    if args.require_v3_docs:
        req.extend(V3_WHOLE_DOC_TABLES)
    code, messages = audit_rls_catalog(
        db_url,
        app_role=app_role,
        required_tables=tuple(req) if req else None,
    )
    for line in messages:
        print(line)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
