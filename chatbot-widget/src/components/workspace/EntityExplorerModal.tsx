/**
 * Fakhri ERP AI — Dynamic Entity Intelligence & Relationship Explorer Modal
 * Displays entity overview, multi-hop relationship tree, mapping fields, paginated records, and CSV/JSON export.
 */
import React, { useState, useEffect, useRef, useCallback } from "react";
import { DatabaseIcon, SearchIcon, XIcon, ShieldCheckIcon } from "../ui/Icons";
import { IconButton } from "../ui/IconButton";
import { Badge } from "../ui/Badge";
import { LoadMoreControl } from "../ui/LoadMoreControl";
import { usePagination } from "../../hooks/usePagination";
import {
  DEFAULT_PAGE_SIZE,
  mergeUniqueRecords,
  type PaginatedQueryParams,
} from "../../services/paginationController.ts";
import {
  EntityDetailsPayload,
  EntityIdentityItem,
  RelationshipItem,
  searchEntities,
  getEntityDetails,
  getEntityRecordsBatch,
  fetchPaginatedResource,
  downloadEntityExport,
} from "../../services/entityService";

import type { DirectoryResourceTab, QuickEntityHint } from "../../services/workspaceService";

export interface EntityExplorerModalProps {
  isOpen: boolean;
  apiUrl: string;
  authToken: string;
  activeRole: string;
  quickEntities?: QuickEntityHint[];
  directoryResources?: DirectoryResourceTab[];
  onClose: () => void;
  onAskInChat: (promptText: string) => void;
}

const DEFAULT_QUICK_CHIPS: QuickEntityHint[] = [
  { label: "Active Staff", query: "employee" },
  { label: "Open Tasks", query: "TSK" },
  { label: "Departments", query: "department" },
];

const DEFAULT_DIRECTORY_RESOURCES: DirectoryResourceTab[] = [
  { id: "clients", label: "Clients" },
  { id: "employees", label: "Employees" },
  { id: "clientaccounts", label: "Client Accounts" },
  { id: "tasks", label: "Tasks" },
  { id: "leads", label: "Leads" },
  { id: "invoices", label: "Invoices" },
];

export const EntityExplorerModal: React.FC<EntityExplorerModalProps> = ({
  isOpen,
  apiUrl,
  authToken,
  activeRole,
  quickEntities,
  directoryResources,
  onClose,
  onAskInChat,
}) => {
  const activeQuickChips = quickEntities && quickEntities.length > 0 ? quickEntities : DEFAULT_QUICK_CHIPS;
  const activeResources = directoryResources && directoryResources.length > 0 ? directoryResources : DEFAULT_DIRECTORY_RESOURCES;
  const [explorerMode, setExplorerMode] = useState<"graph" | "directory">("graph");
  const [selectedResource, setSelectedResource] = useState<string>("clients");
  const [dirSearchInput, setDirSearchInput] = useState("");
  const [dirStatusFilter, setDirStatusFilter] = useState("");
  const [dirSortKey, setDirSortKey] = useState("createdAt:desc");

  const [query, setQuery] = useState("");
  const [entityTypeFilter, setEntityTypeFilter] = useState("");
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [searchHits, setSearchHits] = useState<EntityIdentityItem[]>([]);
  const [details, setDetails] = useState<EntityDetailsPayload | null>(null);
  const [expandedRel, setExpandedRel] = useState<string | null>(null);
  const [relFilterMap, setRelFilterMap] = useState<Record<string, string>>({});
  const [relSortMap, setRelSortMap] = useState<Record<string, string>>({});
  const [relLoadingMap, setRelLoadingMap] = useState<Record<string, boolean>>({});
  const [relErrorMap, setRelErrorMap] = useState<Record<string, string | null>>({});
  const [exporting, setExporting] = useState<"csv" | "json" | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const relInFlightRef = useRef<Record<string, boolean>>({});
  const relGenRef = useRef<Record<string, number>>({});

  const isClientBlocked = activeRole === "client" || !authToken;

  const resourceFetcher = useCallback(
    (params: PaginatedQueryParams) =>
      fetchPaginatedResource<Record<string, unknown>>(
        apiUrl,
        authToken,
        selectedResource,
        params
      ),
    [apiUrl, authToken, selectedResource]
  );

  const directoryPagination = usePagination<Record<string, unknown>>({
    fetcher: resourceFetcher,
    initialLimit: DEFAULT_PAGE_SIZE,
    initialSortBy: "createdAt",
    initialSortDir: "desc",
  });

  useEffect(() => {
    if (isOpen && explorerMode === "directory" && !isClientBlocked) {
      const [sortBy, dir] = dirSortKey.split(":");
      void directoryPagination.fetchInitial({
        q: dirSearchInput,
        status: dirStatusFilter,
        sortBy: sortBy || "createdAt",
        sortDir: dir === "asc" ? "asc" : "desc",
      });
    }
  }, [isOpen, explorerMode, selectedResource, isClientBlocked]);

  useEffect(() => {
    if (isOpen) {
      setTimeout(() => inputRef.current?.focus(), 60);
    }
  }, [isOpen]);

  if (!isOpen) return null;

  const handleSearchOrResolve = async (targetQuery?: string, explicitType?: string) => {
    const q = (targetQuery ?? query).trim();
    if (!q || isClientBlocked) return;
    setLoading(true);
    setErrorMsg(null);
    setExpandedRel(null);
    try {
      const payload = await getEntityDetails(apiUrl, authToken, q, explicitType || entityTypeFilter || undefined);
      setDetails(payload);
      if (!payload.entity && !payload.ambiguous) {
        const list = await searchEntities(apiUrl, authToken, q, explicitType || entityTypeFilter || undefined);
        setSearchHits(list);
      } else {
        setSearchHits([]);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to inspect entity.");
    } finally {
      setLoading(false);
    }
  };

  const parseSortOption = (raw: string): { sortBy: string; sortDir: "asc" | "desc" } => {
    const [sb, sd] = (raw || "createdAt:desc").split(":");
    return { sortBy: sb || "createdAt", sortDir: sd === "asc" ? "asc" : "desc" };
  };

  const handleLoadNextBatch = async (rel: RelationshipItem) => {
    if (!details?.entity || !rel.has_more) return;
    const key = rel.relation_name;
    if (relInFlightRef.current[key] || relLoadingMap[key]) return;
    relInFlightRef.current[key] = true;
    const reqGen = relGenRef.current[key] || 0;

    setRelLoadingMap((prev) => ({ ...prev, [key]: true }));
    setRelErrorMap((prev) => ({ ...prev, [key]: null }));
    try {
      const filterText = relFilterMap[key] || "";
      const { sortBy, sortDir } = parseSortOption(relSortMap[key] || "createdAt:desc");
      const nextPage = await getEntityRecordsBatch(
        apiUrl,
        authToken,
        details.entity.id,
        key,
        {
          offset: rel.records.length,
          cursor: rel.next_cursor ?? undefined,
          batchSize: DEFAULT_PAGE_SIZE,
          q: filterText,
          sortBy,
          sortDir,
          entityType: details.entity.type,
        }
      );
      if ((relGenRef.current[key] || 0) !== reqGen) return;

      setDetails((prev) => {
        if (!prev) return prev;
        const updatedRels = prev.relationships.map((item) => {
          if (item.relation_name !== key) return item;
          const merged = mergeUniqueRecords(item.records, nextPage.records);
          return {
            ...item,
            total_records: nextPage.total_records,
            retrieved_records: merged.length,
            has_more: nextPage.has_more && nextPage.records.length > 0 && merged.length < nextPage.total_records,
            next_cursor: nextPage.next_cursor,
            records: merged,
          };
        });
        const totalAll = updatedRels.filter((r) => r.accessible).reduce((a, b) => a + b.total_records, 0);
        const loadedAll = updatedRels.filter((r) => r.accessible).reduce((a, b) => a + b.retrieved_records, 0);
        const partial = updatedRels.filter((r) => r.accessible && (r.has_more || r.retrieved_records < r.total_records));
        return {
          ...prev,
          relationships: updatedRels,
          retrieval: {
            ...prev.retrieval,
            complete: partial.length === 0,
            total_records: totalAll,
            retrieved_records: loadedAll,
            partial_relationships: partial.map((r) => `${r.relation_name} (${r.retrieved_records}/${r.total_records})`),
          },
        };
      });
    } catch (err) {
      if ((relGenRef.current[key] || 0) !== reqGen) return;
      // Preserve loaded records intact while surfacing retryable per-relation error.
      setRelErrorMap((prev) => ({
        ...prev,
        [key]: err instanceof Error ? err.message : "Failed to load next batch.",
      }));
    } finally {
      relInFlightRef.current[key] = false;
      setRelLoadingMap((prev) => ({ ...prev, [key]: false }));
    }
  };

  const handleQueryOrSortRelation = async (
    rel: RelationshipItem,
    text: string,
    sortRaw: string
  ) => {
    const key = rel.relation_name;
    const reqGen = (relGenRef.current[key] || 0) + 1;
    relGenRef.current[key] = reqGen;
    relInFlightRef.current[key] = false;

    setRelFilterMap((prev) => ({ ...prev, [key]: text }));
    setRelSortMap((prev) => ({ ...prev, [key]: sortRaw }));
    if (!details?.entity) return;

    setRelLoadingMap((prev) => ({ ...prev, [key]: true }));
    setRelErrorMap((prev) => ({ ...prev, [key]: null }));
    try {
      const { sortBy, sortDir } = parseSortOption(sortRaw);
      const filteredPage = await getEntityRecordsBatch(
        apiUrl,
        authToken,
        details.entity.id,
        key,
        {
          page: 1,
          offset: 0,
          batchSize: DEFAULT_PAGE_SIZE,
          q: text,
          sortBy,
          sortDir,
          entityType: details.entity.type,
        }
      );
      if ((relGenRef.current[key] || 0) !== reqGen) return;

      const deduped = mergeUniqueRecords([], filteredPage.records);
      setDetails((prev) => {
        if (!prev) return prev;
        return {
          ...prev,
          relationships: prev.relationships.map((item) =>
            item.relation_name === key
              ? {
                  ...item,
                  total_records: filteredPage.total_records,
                  retrieved_records: deduped.length,
                  has_more: filteredPage.has_more && deduped.length < filteredPage.total_records,
                  next_cursor: filteredPage.next_cursor,
                  records: deduped,
                }
              : item
          ),
        };
      });
    } catch (err) {
      if ((relGenRef.current[key] || 0) !== reqGen) return;
      setRelErrorMap((prev) => ({
        ...prev,
        [key]: err instanceof Error ? err.message : "Failed to filter records.",
      }));
    } finally {
      if ((relGenRef.current[key] || 0) === reqGen) {
        setRelLoadingMap((prev) => ({ ...prev, [key]: false }));
      }
    }
  };

  const handleExport = async (fmt: "csv" | "json") => {
    if (!details?.entity) return;
    setExporting(fmt);
    setErrorMsg(null);
    try {
      await downloadEntityExport(apiUrl, authToken, details.entity.id, fmt);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Export failed.");
    } finally {
      setExporting(null);
    }
  };

  const formatCell = (val: unknown): string => {
    if (val === null || val === undefined) return "—";
    if (typeof val === "object") return JSON.stringify(val).slice(0, 80);
    return String(val).slice(0, 80);
  };

  const extractTableColumns = (rows: Array<Record<string, unknown>>): string[] => {
    if (rows.length === 0) return [];
    return Object.keys(rows[0])
      .filter((k) => !["_id", "__v", "updates", "messages", "evidence"].includes(k))
      .slice(0, 6);
  };

  const dirCols = extractTableColumns(directoryPagination.items);

  return (
    <div className="fkh-modal-backdrop" onClick={onClose}>
      <div
        className="fkh-modal-panel fkh-entity-modal-panel"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-label="Entity Intelligence and Relationship Explorer"
      >
        {/* Header & Search */}
        <div className="fkh-entity-modal-header">
          <div className="fkh-entity-title-row">
            <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
              <DatabaseIcon size={18} />
              <h2 className="fkh-entity-modal-heading">Dynamic Entity Explorer</h2>
              <Badge variant="blue" size="sm">{activeRole.toUpperCase()}</Badge>
            </div>
            <IconButton icon={<XIcon size={16} />} title="Close Explorer" aria-label="Close Explorer" onClick={onClose} size="sm" />
          </div>

          <div className="fkh-entity-mode-tabs" role="tablist" aria-label="Explorer modes">
            <button
              type="button"
              role="tab"
              aria-selected={explorerMode === "graph"}
              className={`fkh-entity-mode-tab ${explorerMode === "graph" ? "is-active" : ""}`}
              onClick={() => setExplorerMode("graph")}
            >
              Entity Relationship Graph
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={explorerMode === "directory"}
              className={`fkh-entity-mode-tab ${explorerMode === "directory" ? "is-active" : ""}`}
              onClick={() => setExplorerMode("directory")}
            >
              Browse Records Directory (20/page)
            </button>
          </div>

          {explorerMode === "graph" ? (
            <>
              <form
                className="fkh-entity-search-bar"
                onSubmit={(e) => {
                  e.preventDefault();
                  void handleSearchOrResolve();
                }}
              >
                <SearchIcon size={16} className="fkh-search-icon" />
                <input
                  ref={inputRef}
                  type="text"
                  className="fkh-search-input-field"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Search any entity name, ID, code, or email from connected DB..."
                  aria-label="Search entity identifier"
                />
                <select
                  className="fkh-entity-type-select"
                  value={entityTypeFilter}
                  onChange={(e) => setEntityTypeFilter(e.target.value)}
                  aria-label="Filter entity type"
                >
                  <option value="">All Types</option>
                  <option value="Client">Client</option>
                  <option value="Employee">Employee</option>
                  <option value="AccountType">Marketplace</option>
                  <option value="Department">Department</option>
                  <option value="PricingPlan">Pricing Plan</option>
                  <option value="Team">Team</option>
                  <option value="Task">Task</option>
                  <option value="Lead">Lead</option>
                </select>
                <button type="submit" className="fkh-entity-primary-btn" disabled={loading || isClientBlocked}>
                  {loading ? "Discovering..." : "Explore"}
                </button>
              </form>

              <div className="fkh-entity-quick-chips">
                {activeQuickChips.map((chip) => (
                  <button
                    key={chip.query}
                    type="button"
                    className="fkh-entity-chip"
                    onClick={() => {
                      setQuery(chip.query);
                      void handleSearchOrResolve(chip.query);
                    }}
                  >
                    {chip.label}
                  </button>
                ))}
              </div>
            </>
          ) : (
            <form
              className="fkh-entity-search-bar"
              onSubmit={(e) => {
                e.preventDefault();
                void directoryPagination.setSearch(dirSearchInput);
              }}
            >
              <select
                className="fkh-entity-type-select"
                value={selectedResource}
                onChange={(e) => setSelectedResource(e.target.value)}
                aria-label="Select database collection"
              >
                {activeResources.map((res) => (
                  <option key={res.id} value={res.id}>{res.label}</option>
                ))}
              </select>
              <SearchIcon size={16} className="fkh-search-icon" />
              <input
                type="text"
                className="fkh-search-input-field"
                value={dirSearchInput}
                onChange={(e) => {
                  const val = e.target.value;
                  setDirSearchInput(val);
                  void directoryPagination.setSearch(val);
                }}
                placeholder={`Search ${selectedResource}...`}
                aria-label="Search directory records"
              />
              <select
                className="fkh-entity-type-select"
                value={dirStatusFilter}
                onChange={(e) => {
                  const st = e.target.value;
                  setDirStatusFilter(st);
                  void directoryPagination.setFilter({ status: st });
                }}
                aria-label="Filter record status"
              >
                <option value="">All Statuses</option>
                <option value="active">Active</option>
                <option value="pending">Pending</option>
                <option value="completed">Completed</option>
                <option value="inactive">Inactive</option>
                <option value="paid">Paid</option>
              </select>
              <select
                className="fkh-entity-type-select"
                value={dirSortKey}
                onChange={(e) => {
                  const val = e.target.value;
                  setDirSortKey(val);
                  const { sortBy, sortDir } = parseSortOption(val);
                  void directoryPagination.setSort(sortBy, sortDir);
                }}
                aria-label="Sort directory records"
              >
                <option value="createdAt:desc">Newest First</option>
                <option value="createdAt:asc">Oldest First</option>
                <option value="name:asc">Name A–Z</option>
                <option value="name:desc">Name Z–A</option>
                <option value="status:asc">Status A–Z</option>
              </select>
            </form>
          )}
        </div>

        {/* Body */}
        <div className="fkh-entity-modal-body">
          {isClientBlocked && (
            <div className="fkh-entity-notice-warn">
              <ShieldCheckIcon size={16} />
              <span>Entity Explorer requires an authenticated internal staff role. Client roles are isolated from cross-collection exploration.</span>
            </div>
          )}

          {explorerMode === "directory" ? (
            <div className="fkh-entity-section-card">
              {directoryPagination.error && (
                <div className="fkh-entity-notice-err">{directoryPagination.error}</div>
              )}
              {directoryPagination.isLoadingInitial ? (
                <div className="fkh-entity-meta-sub">Loading first 20 records...</div>
              ) : directoryPagination.items.length === 0 ? (
                <div className="fkh-entity-empty">
                  No records matched in {selectedResource}.
                </div>
              ) : (
                <>
                  <div className="fkh-entity-table-scroll">
                    <table className="fkh-entity-table">
                      <thead>
                        <tr>
                          <th>#</th>
                          <th>ID</th>
                          {dirCols.map((col) => (
                            <th key={col}>{col}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {directoryPagination.items.map((rec, idx) => (
                          <tr key={String(rec._id ?? idx)}>
                            <td>{idx + 1}</td>
                            <td><code>{String(rec._id ?? "").slice(-8)}</code></td>
                            {dirCols.map((col) => (
                              <td key={col}>{formatCell(rec[col])}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <LoadMoreControl
                    loadedCount={directoryPagination.items.length}
                    totalRecords={directoryPagination.totalRecords}
                    hasNextPage={directoryPagination.hasNextPage}
                    isLoadingMore={directoryPagination.isLoadingMore}
                    pageSize={directoryPagination.pageSize}
                    errorMessage={directoryPagination.loadMoreError}
                    onLoadMore={() => void directoryPagination.loadMore()}
                  />
                </>
              )}
            </div>
          ) : (
            <>
              {errorMsg && <div className="fkh-entity-notice-err">{errorMsg}</div>}

          {/* Disambiguation Picker */}
          {details?.ambiguous && details.candidates.length > 0 && (
            <div className="fkh-entity-section-card">
              <h3 className="fkh-entity-section-title">
                Multiple entities matched ({details.candidates.length}) — select the exact record:
              </h3>
              <div className="fkh-entity-candidates-grid">
                {details.candidates.map((cand) => (
                  <button
                    key={`${cand.collection}-${cand.id}`}
                    type="button"
                    className="fkh-entity-candidate-btn"
                    onClick={() => {
                      setQuery(cand.name);
                      void handleSearchOrResolve(cand.id, cand.type);
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px" }}>
                      <strong>{cand.name}</strong>
                      <Badge variant="slate" size="sm">{cand.type}</Badge>
                    </div>
                    <span className="fkh-entity-meta-sub">
                      {cand.collection}{cand.code ? ` · ${cand.code}` : ""}{cand.subtitle ? ` · ${cand.subtitle}` : ""}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {!details?.entity && !details?.ambiguous && searchHits.length === 0 && !loading && !isClientBlocked && (
            <div className="fkh-entity-empty">
              Enter any entity name, ID, or code above to dynamically discover database mappings, multi-hop relationships, paginated records, and completeness status.
            </div>
          )}

          {/* Resolved Entity View */}
          {details?.entity && (
            <>
              {/* Entity Overview + Completeness + Exports */}
              <div className="fkh-entity-section-card">
                <div className="fkh-entity-overview-top">
                  <div>
                    <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
                      <h3 style={{ margin: 0, fontSize: "16px", color: "var(--fkh-text-primary)" }}>{details.entity.name}</h3>
                      <Badge variant="blue" size="sm">{details.entity.type}</Badge>
                      <Badge variant={details.retrieval.complete ? "green" : "amber"} size="sm">
                        {details.retrieval.complete
                          ? `Complete (${details.retrieval.retrieved_records}/${details.retrieval.total_records})`
                          : `Partial (${details.retrieval.retrieved_records}/${details.retrieval.total_records})`}
                      </Badge>
                    </div>
                    <div className="fkh-entity-meta-sub" style={{ marginTop: "4px" }}>
                      ID: <code>{details.entity.id}</code> · Collection: <code>mongo:{details.entity.collection}</code>
                      {" · "}Mapped Locations: {details.database_locations.map((l) => `mongo:${l}`).join(", ")}
                    </div>
                  </div>
                  <div className="fkh-entity-export-actions">
                    <button
                      type="button"
                      className="fkh-entity-secondary-btn"
                      onClick={() => void handleExport("csv")}
                      disabled={exporting !== null}
                    >
                      {exporting === "csv" ? "Exporting..." : "Export CSV"}
                    </button>
                    <button
                      type="button"
                      className="fkh-entity-secondary-btn"
                      onClick={() => void handleExport("json")}
                      disabled={exporting !== null}
                    >
                      {exporting === "json" ? "Exporting..." : "Export JSON"}
                    </button>
                    <button
                      type="button"
                      className="fkh-entity-primary-btn"
                      onClick={() => {
                        onAskInChat(`Give me complete information about ${details.entity?.name} (ID: ${details.entity?.id}) and show everywhere it is mapped`);
                        onClose();
                      }}
                    >
                      Ask in Chat
                    </button>
                  </div>
                </div>

                {details.retrieval.warnings.length > 0 && (
                  <div className="fkh-entity-warnings">
                    {details.retrieval.warnings.map((w, idx) => (
                      <div key={idx}>{w}</div>
                    ))}
                  </div>
                )}

                {details.relationship_tree && (
                  <pre className="fkh-entity-tree-pre">{details.relationship_tree}</pre>
                )}
              </div>

              {/* Connected Relationships & Paginated Records */}
              <div className="fkh-entity-rels-list">
                {details.relationships.map((rel) => {
                  const isExp = expandedRel === rel.relation_name;
                  const sampleCols = extractTableColumns(rel.records);
                  return (
                    <div key={`${rel.hop}-${rel.relation_name}`} className="fkh-entity-rel-card">
                      <div
                        className="fkh-entity-rel-header"
                        onClick={() => rel.accessible && setExpandedRel(isExp ? null : rel.relation_name)}
                        role="button"
                        tabIndex={0}
                        onKeyDown={(e) => {
                          if ((e.key === "Enter" || e.key === " ") && rel.accessible) {
                            e.preventDefault();
                            setExpandedRel(isExp ? null : rel.relation_name);
                          }
                        }}
                      >
                        <div>
                          <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
                            <strong>{rel.target}</strong>
                            <Badge variant={rel.hop === 1 ? "blue" : "purple"} size="sm">
                              {rel.hop === 1 ? "Direct" : `Indirect Hop ${rel.hop}`}
                            </Badge>
                            <span className="fkh-entity-meta-sub">{rel.relationship_type}</span>
                          </div>
                          <div className="fkh-entity-meta-sub" style={{ marginTop: "2px" }}>
                            Path: <code>{rel.path.join(" -> ")}</code> · Mapping: <code>{rel.mapping_field}</code>
                          </div>
                        </div>
                        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                          {rel.accessible ? (
                            <Badge variant={rel.has_more ? "amber" : "green"} size="sm">
                              {rel.retrieved_records} / {rel.total_records} records
                            </Badge>
                          ) : (
                            <Badge variant="red" size="sm">Restricted ({rel.restriction_reason})</Badge>
                          )}
                          {rel.accessible && (
                            <span style={{ fontSize: "12px", color: "var(--fkh-text-secondary)" }}>
                              {isExp ? "▲" : "▼"}
                            </span>
                          )}
                        </div>
                      </div>

                      {isExp && rel.accessible && (
                        <div className="fkh-entity-rel-body">
                          <div className="fkh-entity-rel-toolbar">
                            <input
                              type="text"
                              className="fkh-entity-rel-filter"
                              value={relFilterMap[rel.relation_name] || ""}
                              onChange={(e) =>
                                void handleQueryOrSortRelation(
                                  rel,
                                  e.target.value,
                                  relSortMap[rel.relation_name] || "createdAt:desc"
                                )
                              }
                              placeholder={`Filter ${rel.target} records...`}
                              aria-label={`Filter ${rel.target} records`}
                            />
                            <select
                              className="fkh-entity-type-select"
                              value={relSortMap[rel.relation_name] || "createdAt:desc"}
                              onChange={(e) =>
                                void handleQueryOrSortRelation(
                                  rel,
                                  relFilterMap[rel.relation_name] || "",
                                  e.target.value
                                )
                              }
                              aria-label={`Sort ${rel.target} records`}
                            >
                              <option value="createdAt:desc">Newest First</option>
                              <option value="createdAt:asc">Oldest First</option>
                              <option value="name:asc">Name A–Z</option>
                              <option value="name:desc">Name Z–A</option>
                            </select>
                          </div>

                          {rel.records.length === 0 ? (
                            <div className="fkh-entity-meta-sub">No matching records in this slice.</div>
                          ) : (
                            <div className="fkh-entity-table-scroll">
                              <table className="fkh-entity-table">
                                <thead>
                                  <tr>
                                    <th>ID</th>
                                    {sampleCols.map((col) => <th key={col}>{col}</th>)}
                                  </tr>
                                </thead>
                                <tbody>
                                  {rel.records.map((rec, rIdx) => (
                                    <tr key={String(rec._id ?? rIdx)}>
                                      <td><code>{String(rec._id ?? "").slice(-8)}</code></td>
                                      {sampleCols.map((col) => <td key={col}>{formatCell(rec[col])}</td>)}
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                          )}

                          <LoadMoreControl
                            loadedCount={rel.records.length}
                            totalRecords={rel.total_records}
                            hasNextPage={rel.has_more}
                            isLoadingMore={Boolean(relLoadingMap[rel.relation_name])}
                            pageSize={DEFAULT_PAGE_SIZE}
                            errorMessage={relErrorMap[rel.relation_name] || null}
                            onLoadMore={() => void handleLoadNextBatch(rel)}
                          />
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </>
          )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
