-- Runs before mlflow_snapshot.sql (docker-entrypoint-initdb.d executes files
-- in this directory alphabetically; "00_" sorts first). The snapshot dump was
-- taken via pg_dump against production, where an "admin" role owns several
-- objects (functions, etc.) — that role doesn't exist in this disposable
-- container (only the POSTGRES_USER superuser does), and the official
-- postgres image runs initdb.d/*.sql with ON_ERROR_STOP=1, so an unresolved
-- "ALTER FUNCTION ... OWNER TO admin" aborts the ENTIRE restore, not just
-- that one statement — leaving every table/row after it unloaded. Creating a
-- role of that name (no login, no privileges — it only needs to exist to
-- satisfy ownership statements) lets the rest of the dump load unmodified.
DO
$$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'admin') THEN
        CREATE ROLE admin NOLOGIN;
    END IF;
END
$$;
