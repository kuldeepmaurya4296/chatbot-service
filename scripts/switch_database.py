"""
switch_database.py
==================
1-Click CLI Database Switcher & 360-Enterprise Re-Trainer.

Uses the core `app.rag.db_switcher` and `app.rag.db_profile` engines so CLI
and UI switches share a single verified path with zero code duplication:
  1. Validates MongoDB URI & auto-extracts DB name if omitted
  2. Verifies target connectivity & discovers collections with RBAC governance
  3. Backs up `.env` and updates `MONGODB_URI` + `MONGODB_DB_NAME`
  4. Wipes old ChromaDB collection, checkpoints, sync lock, BM25, and caches
  5. Re-indexes all approved & auto-discovered collections with RBAC metadata

Usage:
    # Preview scan & plan (no changes made):
    uv run python scripts/switch_database.py --url "mongodb+srv://user:pass@host/new_db" --dry-run

    # Execute full clean wipe + switch + 360 re-train:
    uv run python scripts/switch_database.py --url "mongodb+srv://user:pass@host/new_db"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.rag.db_profile import build_db_profile  # noqa: E402
from app.rag.db_switcher import (  # noqa: E402
    parse_db_name_from_uri,
    switch_active_database,
    verify_mongo_connection,
)
from app.rag.mongo_catalog import get_effective_approved_collections  # noqa: E402


def _preview_dry_run(uri: str, db_name: str) -> None:
    """Connects read-only and prints discovered collections, RBAC levels, and company profile."""
    from pymongo import MongoClient  # noqa: E402

    col_count, _ = verify_mongo_connection(uri, db_name)
    client = MongoClient(uri, serverSelectionTimeoutMS=6000, datetime_conversion="DATETIME_AUTO")
    try:
        db = client[db_name]
        profile = build_db_profile(db)
        effective = get_effective_approved_collections(db)
    finally:
        client.close()

    print(f"\n[DRY RUN] Target Database : {db_name}")
    print(f"          Company Name    : {profile.company_name} (UI Brand: {profile.brand_name})")
    print(f"          Collections     : {col_count} readable / {len(effective)} RBAC-classified")
    for name, spec in sorted(effective.items()):
        print(f"            - {name:30s} dept={spec.department:<11s} access={spec.access_level:<11s} title={spec.title_field}")
    print("\n[DRY RUN] No files, .env, or ChromaDB data were modified.")


def main() -> None:
    """CLI entrypoint for runtime database inspection, wipe, switch, and re-training."""
    parser = argparse.ArgumentParser(description="1-Click Database Switcher & 360-Enterprise AI Re-Trainer")
    parser.add_argument("--url", "--uri", dest="uri", required=True, help="MongoDB Connection URL")
    parser.add_argument("--db", default=None, help="Database name (optional; extracted from URL if omitted)")
    parser.add_argument("--dry-run", action="store_true", help="Inspect target database without modifying files or ChromaDB")
    parser.add_argument("--skip-env", action="store_true", help="Skip updating .env file")
    parser.add_argument("--skip-sync", action="store_true", help="Skip full ChromaDB indexing after wipe")
    args = parser.parse_args()

    try:
        db_name = parse_db_name_from_uri(args.uri, args.db)
        if args.dry_run:
            _preview_dry_run(args.uri, db_name)
            return

        print(f"\nSwitching active database to '{db_name}' (wiping previous memory & re-training)...")
        outcome = switch_active_database(
            args.uri,
            db_name,
            update_env_file=not args.skip_env,
            run_sync=not args.skip_sync,
        )
        print(f"\nSUCCESS: {outcome['message']}")
        print(f"  Brand Name           : {outcome['brand_name']}")
        print(f"  Collections Discovered: {outcome['collections_discovered']}")
        print(f"  Collections Synced    : {outcome['collections_synced']}")
        print(f"  Previous Chunks Wiped : {outcome['previous_chunks_purged']}")
        print(f"  New Chunks Indexed    : {outcome['total_chunks']}")
        print(f"  Elapsed Seconds       : {outcome['elapsed_seconds']}s")
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
