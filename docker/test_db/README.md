# Disposable test DB for `src/tracking/db_migrate.py` verification

This directory sets up
a real, disposable `postgres:16` container, self-seeded from a snapshot of the
actual MLflow database, so `db_migrate.py`'s write path can be rehearsed end-to-end
without any risk to production.

## Usage

```bash
docker compose -f docker/test_db/docker-compose.yml up -d
```

Postgres auto-restores `mlflow_snapshot.sql` on first boot of a
fresh volume (via its own `docker-entrypoint-initdb.d` convention), so the
container comes up already seeded. First boot takes longer than usual while
the restore runs; `docker compose ps` / the container's health status settles
once it's done.

This only restores once per volume — if you bring a fresh `mlflow_snapshot.sql`
in later, run `docker compose down -v` first so the restore
actually re-runs against a clean volume.

### Connecting from Python (`db_migrate.py` etc.)

The container's credentials are fixed defaults (see `docker-compose.yml`).
Save them once as `.env.test`:

Then point any script that uses `src.tracking.mlflow_db.build_pg_uri()` at it for
that shell session (see `src.tracking.mlflow_db.py:_env_file_path()`):

```bash
export ITSM_ENV_FILE="$(pwd)/.env.test"
python -m src.tracking.db_migrate --dry-run --verbose   # writes ARE applied - MLFLOW_PG_ENV=test
```

`--dry-run` only skips writes when the target's `MLFLOW_PG_ENV` is `production` this changed from "always read-only" to "read-only in production."

The real `.env` is never touched by any of this.

## Teardown

```bash
docker compose -f docker/test_db/docker-compose.yml down -v
```

Stops and removes the container and its volume. `mlflow_snapshot.sql` and
`.env.test` aren't touched by this — delete them yourself if you're
done with them.

## Producing / refreshing `mlflow_snapshot.sql`

Run this from whichever environment can actually reach the real
`MLFLOW_PG_HOST` (i.e. wherever the training workers themselves run) - that's
not necessarily the same environment you're reading this from. It's a single
**read-only** `pg_dump` — the only thing here that ever touches production,
and it never writes:
Use set -a && source .env to read variables into context. 
This avoids typing in credentials for shell commands.

```bash
set -a && source .env && docker run --rm \
  -v "$(pwd)/docker/test_db:/dump" \
  -e PGPASSWORD="$MLFLOW_PG_PASSWORD" \
  --add-host=host.docker.internal:host-gateway \
  postgres:16 \
  pg_dump -h host.docker.internal -p 5432 -U "$MLFLOW_PG_USER" -d "$MLFLOW_PG_DB" \
    -F p -f /dump/mlflow_snapshot.sql
```

(`host.docker.internal` is only needed if the real `MLFLOW_PG_HOST` is
`localhost`/`127.0.0.1` from this machine's own point of view — a container
can't reach the host that way, but can via `host.docker.internal`. Use the
real hostname directly otherwise.)

## Sharing this test DB with someone else

Because the snapshot restore is built into `docker-compose.yml` itself, a
fully-seeded copy of this DB is portable to anyone with Docker — they don't
need repo access to the real `MLFLOW_PG_HOST`.

**Producer** (you, with `mlflow_snapshot.sql` and `.env.test` already in
place): encrypt the credentials file so it isn't sent in the clear —

```bash
openssl enc -aes-256-cbc -pbkdf2 -salt -in .env.test \
  -out docker/test_db/mlflow_snapshot.env.enc
```

Recipient receives three files: `docker-compose.yml`,
`mlflow_snapshot.sql`, and `mlflow_snapshot.env.enc`. 

**Recipient**: put all three files together in one directory, decrypt the
credentials (straight into your own checkout's `.env.test` if you have
this repo), then bring the stack up:

```bash
openssl enc -d -aes-256-cbc -pbkdf2 -in mlflow_snapshot.env.enc \
  -out .env.test
docker compose up -d
# first boot takes longer than usual - it's restoring the snapshot
export ITSM_ENV_FILE="$(pwd)/.env.test"
python -m src.tracking.db_migrate --dry-run --verbose   # MLFLOW_PG_ENV=test -> writes applied
```

Teardown is the same either way: `docker compose down -v`, then delete the
local files (`mlflow_snapshot.sql`, `mlflow_snapshot.env.enc`, your decrypted
`.env.test`) if you're done with them.
