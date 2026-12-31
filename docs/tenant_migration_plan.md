# Safe Staging Tenant Migration, ChromaDB Re-Index & Strict Isolation Plan

## 1. Phase A — Live Migration Review (`fakhri2_0` & `./chroma_db`, Read-Only Audit)

### Database & Vector Store Snapshot
- **Inspected MongoDB Target**: `fakhri2_0` (`57,482` docs across `108` collections; discovered workspace: `["fakhri2.0"]`).
  - `users`: `1,484 / 1,484` mapped (`workspaceId = "fakhri2.0"`).
  - `platformworkspaces`: `1` record (`workspaceId = "fakhri2.0"`, `_id = 6abe6383c725532f25b7590e`).
  - `clientaccounts`: `1,453` records carry `companyId` pointing to commercial brand `clientcompanies._id` — **never** used as SaaS tenant `workspaceId`.
- **Backup & Staging Infrastructure Status**:
  - No current up-to-date `fakhri2_0` staging clone exists yet (`fakhri-original-backup` latest update `2026-09-30`; `fakhri_backup_2026-08-25T05-06-25` `2026-08-25`; `clientsettings.backup.lastBackupAt = 2026-10-02`; `fakhri-e2e` is an 8-user E2E fixture DB).
- **Live ChromaDB Status (`./chroma_db`)**:
  - Active collection `company_docs_multilingual_e5_small_hierarchical_t50`: `348` chunks total — `0` `with_company_id`, `0` `global_shared_chunks`, `348` `missing_company_id`, `0` `with_client_id`.
- **`REQUIRE_TENANT_ISOLATION`**: Remains **`False`** until staging clone, migration, re-index, and acceptance verification pass.

---

## 2. Collection-by-Collection Inspection of the 1,174 Original Missing Records

### A. Safely Mappable via Newly Verified Authoritative FKs (**+59 records**; zero guessing)
Updating `app/rag/tenant_migration.py` to traverse verified non-guessing FKs recovered **59** of the original `1,174` missing records (`17,826 -> 17,885` mapped; `0` ambiguous; `0` invalid):

| Collection | Prior Missing | Newly Mapped | Authoritative Verification Path | Remaining Missing | Classification |
| :--- | :---: | :---: | :--- | :---: | :--- |
| `leads` | 50 | **43** | `teamId -> teams -> users.workspaceId` (`fakhri2.0`) | 7 | Public website intake (`source="website"`) -> Manual review |
| `approvalrequests` | 5 | **5** | `ref.model == "Task"` and `ref.id -> tasks` (`fakhri2.0`) | **0** | Safely resolved |
| `kpiassignments` | 4 | **4** | `sourceAssignmentId -> kpiassignments` (`fakhri2.0`) | **0** | Safely resolved |
| `departments` | 2 | **2** | `users.departmentId` & `clientaccounts.departmentIds` (`DEP-SALES`, `DEP-ECOM`) | **0** | Safely resolved |
| `kpidefinitions` | 2 | **2** | Mapped usage from `kpiassignments` / `kpitargets` (`CLIENT_RETENTION_RATE`, `SALES_TOTAL_REVENUE`) | **0** | Safely resolved |
| `clientaccounts` | 2 | **1** | `managerId` + `attribution[].userId/departmentId` (`fakhri2.0`) | 1 | Orphan `companyId`/`clientId` -> Unresolved |
| `kpitargets` | 1 | **1** | `approvedBy` / `assignedBy -> users.workspaceId` (`fakhri2.0`) | **0** | Safely resolved |
| `flexsellattributions` | 1 | **1** | `fakhriUserId` / `assignedBy -> users.workspaceId` (`fakhri2.0`) | **0** | Safely resolved |

### B. Remaining 1,115 Records Requiring Approval / Owner Triage (Never Guessed or Deleted)

| Classification | Collection | Count | Reason & Authoritative Gap | Operator Action Required |
| :--- | :--- | :---: | :--- | :--- |
| `requires_manual_review` | `jobapplications` | 963 | Public careers portal (`access_level="hr"`; 846 link `jobs` global catalog, 117 dead `jobId`, email not in `users`) | Confirm workspace ownership of portal applications (or tenant-tag `jobs`) |
| `requires_manual_review` | `contacts` | 55 | Public website Contact Us intake (`email` not in `users`, no `workspaceId`) | Confirm default intake workspace or mark external CRM intake |
| `requires_manual_review` | `teammembers` | 27 | Website "About Us / Team Showcase" directory (`name`, `role`, `category`; no user/team FK) | Decide whether to classify as `global_shared` catalog or backfill `workspaceId="fakhri2.0"` |
| `requires_manual_review` | `leads` (website) | 7 | `source="website"` intake without `teamId` or `users` email match | Assign owning workspace via CRM sales ops sign-off |
| `requires_manual_review` | `scoresnapshots` | 2 | `scopeType="workspace"`, `scopeId="000000000000000000000000"` zero sentinel | Confirm single-workspace owner before assigning `workspaceId` |
| `requires_manual_review` | `clientsettings` | 1 | Singleton settings (`singletonKey="client_settings"`) | Confirm workspace ownership |
| `requires_manual_review` | `kpiperiods` | 1 | Workspace KPI period config (`createdBy`/`workspaceId` absent) | Confirm workspace ownership |
| `requires_manual_review` | `orgversions` | 1 | Org chart version singleton (`_id="org"`) | Confirm workspace ownership |
| `unresolved` | `invoices` | 35 | Paid legacy invoices (`isDeleted=False`) with deleted/orphan `client.id` and `client.email` (`4` emails exist in `leads` only) | Finance owner review / reconciliation; **do not delete** |
| `unresolved` | `leavebalances` | 11 | Orphan `userId` deleted from `users` | HR owner review |
| `unresolved` | `clientcompanies` | 9 | Orphan `clientId` deleted from `users` | Sales owner review |
| `unresolved` | `clientaccounts` | 1 | `6abf896e4cac717caf21ee0f` references orphan `clientcompany` & deleted `clientId`/`managerId` | Sales owner review |
| `unresolved` | `profileupdaterequests` | 1 | Approved legacy request referencing deleted `client`/`user` | HR owner review |
| `unresolved` | `tasks` | 1 | `TSK-6098` referencing deleted `client.id` and `assignee.id` | Operations owner review |

### Updated Classification Summary (`19,207` Approved Collection Docs)
- `already_mapped`: **1,485** (`users` 1,484 + `platformworkspaces` 1)
- `safely_mappable` (ready for batch `workspaceId` backfill via verified FKs): **16,400**
- `global_shared` (`22` `GLOBAL_CATALOG_COLLECTIONS`, tagged `company_id="__global__"` in Chroma): **207**
- `requires_manual_review`: **1,057**
- `unresolved`: **58**
- `ambiguous` / `invalid`: **0**

---

## 3. Staging Rollout & Rollback Protocol (Gated Behind Approval)

1. **Provision Isolated Staging Targets**:
   - Restore a fresh `mongodump` snapshot of `fakhri2_0` into a separate staging database (e.g., `fakhri2_0_staging`). Never target `fakhri2_0`.
   - Point staging `CHROMA_PERSIST_DIR` and `SYNC_CHECKPOINT_PATH` to staging-only paths (never `./chroma_db` or `data/sync_checkpoints.json`).
2. **Pre-Write Backup & Staging Migration**:
   - Confirm `APP_ENV=staging` and `MONGODB_DB_NAME=fakhri2_0_staging`.
   - Execute `execute_staging_tenant_backfill(staging_db, target_db_name="fakhri2_0_staging", approved=True)` which hard-refuses production DB names, writes `workspaceId` idempotently only on `safely_mappable` records, preserves `clientaccounts.companyId`, leaves all `requires_manual_review` / `unresolved` docs intact, and emits an exact `rollback_manifest`.
3. **Staging ChromaDB Full Re-Index**:
   - Run full sync against staging DB into staging Chroma collection; verify `audit_chroma_tenant_metadata` reports tenant `with_company_id > 0`, `global_shared_chunks > 0` (`__global__`), `invalid_global_chunks == 0`, `missing_company_id == 0` (excluding approved `requires_manual_review` triage items if indexed).
4. **Strict Isolation Verification (`REQUIRE_TENANT_ISOLATION=true` in Staging Only)**:
   - Run cross-tenant isolation suite (Chroma, BM25, MongoDB, Entity 360, relationship traversal, sessions, chat history, reports, and background `export_jobs` Atlas persistence).
5. **Rollback Procedure**:
   - Flip `REQUIRE_TENANT_ISOLATION=false` immediately.
   - Invoke `rollback_staging_tenant_backfill(staging_db, manifest, target_db_name="fakhri2_0_staging")` or restore the pre-migration `mongodump` snapshot + staging Chroma backup.
