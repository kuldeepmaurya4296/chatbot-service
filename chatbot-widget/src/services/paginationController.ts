/**
 * Reusable ChatGPT-style Load More & Server Pagination Controller.
 * Framework-agnostic state machine ensuring:
 * - Initial page = 1, default page size = 20
 * - Append + ID deduplication without replacing loaded records
 * - Preservation of existing records + inline error on Load More failure
 * - Synchronous rapid-click deduplication & stale response cancellation on search/filter/sort changes
 */

export const DEFAULT_PAGE_SIZE = 20;
export const MAX_PAGE_SIZE = 100;

export interface PaginationMeta {
  currentPage: number;
  pageSize: number;
  totalRecords: number;
  totalPages: number;
  hasNextPage: boolean;
  hasPreviousPage: boolean;
}

export interface PaginatedResponse<T> {
  resource?: string;
  data: T[];
  pagination: PaginationMeta;
}

export interface PaginatedQueryParams {
  page: number;
  limit: number;
  q: string;
  status: string;
  plan: string;
  sortBy: string;
  sortDir: "asc" | "desc";
}

export interface PaginationState<T> {
  items: T[];
  currentPage: number;
  pageSize: number;
  totalRecords: number;
  totalPages: number;
  hasNextPage: boolean;
  hasPreviousPage: boolean;
  isLoadingInitial: boolean;
  isLoadingMore: boolean;
  error: string | null;
  loadMoreError: string | null;
  query: PaginatedQueryParams;
}

export function getDefaultRecordKey<T>(item: T): string | null {
  if (!item || typeof item !== "object") return null;
  const rec = item as Record<string, unknown>;
  const raw = rec._id ?? rec.id ?? rec.taskId ?? rec.invoiceNumber ?? rec.leadCode ?? rec.empId;
  if (raw === undefined || raw === null || raw === "") return null;
  return String(raw);
}

/**
 * Appends incoming records after existing records while removing duplicates by identity key.
 */
export function mergeUniqueRecords<T>(
  existing: T[],
  incoming: T[],
  getKey: (item: T) => string | null = getDefaultRecordKey
): T[] {
  if (incoming.length === 0) return existing;
  const seen = new Set<string>();
  const result: T[] = [];

  for (const item of existing) {
    const key = getKey(item);
    if (key) {
      if (seen.has(key)) continue;
      seen.add(key);
    }
    result.push(item);
  }

  for (const item of incoming) {
    const key = getKey(item);
    if (key) {
      if (seen.has(key)) continue;
      seen.add(key);
    }
    result.push(item);
  }
  return result;
}

export function formatShowingCounter(loadedCount: number, totalRecords: number): string {
  const safeTotal = Math.max(0, totalRecords);
  const safeLoaded = Math.max(0, safeTotal > 0 ? Math.min(loadedCount, safeTotal) : loadedCount);
  return `Showing ${safeLoaded} of ${safeTotal}`;
}

export function clampPageSize(limit?: number): number {
  const val = Number.isFinite(limit) ? Math.floor(limit as number) : DEFAULT_PAGE_SIZE;
  return Math.min(Math.max(val, 1), MAX_PAGE_SIZE);
}

export type PaginationListener<T> = (state: PaginationState<T>) => void;

export interface CreatePaginationControllerOptions<T> {
  fetcher: (params: PaginatedQueryParams) => Promise<PaginatedResponse<T>>;
  initialLimit?: number;
  initialSortBy?: string;
  initialSortDir?: "asc" | "desc";
  getKey?: (item: T) => string | null;
  onChange?: PaginationListener<T>;
}

export interface PaginationController<T> {
  getState: () => PaginationState<T>;
  subscribe: (listener: PaginationListener<T>) => () => void;
  fetchInitial: (overrides?: Partial<Omit<PaginatedQueryParams, "page">>) => Promise<void>;
  loadMore: () => Promise<void>;
  setSearch: (q: string) => Promise<void>;
  setFilter: (filters: { status?: string; plan?: string }) => Promise<void>;
  setSort: (sortBy: string, sortDir: "asc" | "desc") => Promise<void>;
  reset: () => void;
}

export function createPaginationController<T>(
  options: CreatePaginationControllerOptions<T>
): PaginationController<T> {
  const getKey = options.getKey ?? getDefaultRecordKey;
  const pageSize = clampPageSize(options.initialLimit ?? DEFAULT_PAGE_SIZE);
  const listeners = new Set<PaginationListener<T>>();
  if (options.onChange) listeners.add(options.onChange);

  let state: PaginationState<T> = {
    items: [],
    currentPage: 1,
    pageSize,
    totalRecords: 0,
    totalPages: 0,
    hasNextPage: false,
    hasPreviousPage: false,
    isLoadingInitial: false,
    isLoadingMore: false,
    error: null,
    loadMoreError: null,
    query: {
      page: 1,
      limit: pageSize,
      q: "",
      status: "",
      plan: "",
      sortBy: options.initialSortBy ?? "createdAt",
      sortDir: options.initialSortDir ?? "desc",
    },
  };

  let inFlightLoadMore = false;
  let activeGeneration = 0;

  const emit = (next: PaginationState<T>) => {
    state = next;
    for (const listener of listeners) {
      listener(state);
    }
  };

  const normalizeError = (err: unknown): string => {
    if (err instanceof Error && err.message) return err.message;
    return "Failed to load records. Please try again.";
  };

  const fetchInitial = async (overrides?: Partial<Omit<PaginatedQueryParams, "page">>) => {
    const nextGen = ++activeGeneration;
    inFlightLoadMore = false;

    const nextQuery: PaginatedQueryParams = {
      ...state.query,
      ...overrides,
      limit: clampPageSize(overrides?.limit ?? state.query.limit),
      page: 1,
    };

    emit({
      ...state,
      items: [],
      currentPage: 1,
      pageSize: nextQuery.limit,
      totalRecords: 0,
      totalPages: 0,
      hasNextPage: false,
      hasPreviousPage: false,
      isLoadingInitial: true,
      isLoadingMore: false,
      error: null,
      loadMoreError: null,
      query: nextQuery,
    });

    try {
      const response = await options.fetcher(nextQuery);
      if (nextGen !== activeGeneration) return;

      const deduped = mergeUniqueRecords<T>([], response.data || [], getKey);
      const pg = response.pagination;
      const total = Math.max(0, pg.totalRecords);
      const effectiveHasNext =
        Boolean(pg.hasNextPage) && deduped.length > 0 && deduped.length < total;

      emit({
        ...state,
        items: deduped,
        currentPage: pg.currentPage || 1,
        pageSize: pg.pageSize || nextQuery.limit,
        totalRecords: total,
        totalPages: pg.totalPages,
        hasNextPage: effectiveHasNext,
        hasPreviousPage: Boolean(pg.hasPreviousPage),
        isLoadingInitial: false,
        isLoadingMore: false,
        error: null,
        loadMoreError: null,
      });
    } catch (err) {
      if (nextGen !== activeGeneration) return;
      emit({
        ...state,
        items: [],
        isLoadingInitial: false,
        isLoadingMore: false,
        error: normalizeError(err),
      });
    }
  };

  const loadMore = async () => {
    if (
      inFlightLoadMore ||
      state.isLoadingInitial ||
      state.isLoadingMore ||
      !state.hasNextPage
    ) {
      return;
    }

    const reqGen = activeGeneration;
    inFlightLoadMore = true;
    const nextPage = state.currentPage + 1;
    const nextQuery: PaginatedQueryParams = {
      ...state.query,
      page: nextPage,
    };

    emit({
      ...state,
      isLoadingMore: true,
      loadMoreError: null,
    });

    try {
      const response = await options.fetcher(nextQuery);
      if (reqGen !== activeGeneration) return;

      const merged = mergeUniqueRecords<T>(state.items, response.data || [], getKey);
      const pg = response.pagination;
      const total = Math.max(0, pg.totalRecords);
      const receivedRows = response.data?.length ?? 0;
      const effectiveHasNext =
        Boolean(pg.hasNextPage) && receivedRows > 0 && merged.length < total;

      emit({
        ...state,
        items: merged,
        currentPage: pg.currentPage || nextPage,
        pageSize: pg.pageSize || nextQuery.limit,
        totalRecords: total,
        totalPages: pg.totalPages,
        hasNextPage: effectiveHasNext,
        hasPreviousPage: Boolean(pg.hasPreviousPage),
        isLoadingMore: false,
        loadMoreError: null,
        query: nextQuery,
      });
    } catch (err) {
      if (reqGen !== activeGeneration) return;
      // Keep existing items, page cursor, and hasNextPage so the user can retry seamlessly.
      emit({
        ...state,
        isLoadingMore: false,
        loadMoreError: normalizeError(err),
      });
    } finally {
      if (reqGen === activeGeneration) {
        inFlightLoadMore = false;
      }
    }
  };

  const setSearch = (q: string) => fetchInitial({ q });

  const setFilter = (filters: { status?: string; plan?: string }) =>
    fetchInitial({
      ...(filters.status !== undefined ? { status: filters.status } : {}),
      ...(filters.plan !== undefined ? { plan: filters.plan } : {}),
    });

  const setSort = (sortBy: string, sortDir: "asc" | "desc") =>
    fetchInitial({ sortBy, sortDir });

  const reset = () => {
    activeGeneration++;
    inFlightLoadMore = false;
    emit({
      items: [],
      currentPage: 1,
      pageSize,
      totalRecords: 0,
      totalPages: 0,
      hasNextPage: false,
      hasPreviousPage: false,
      isLoadingInitial: false,
      isLoadingMore: false,
      error: null,
      loadMoreError: null,
      query: {
        page: 1,
        limit: pageSize,
        q: "",
        status: "",
        plan: "",
        sortBy: options.initialSortBy ?? "createdAt",
        sortDir: options.initialSortDir ?? "desc",
      },
    });
  };

  const subscribe = (listener: PaginationListener<T>) => {
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  };

  return {
    getState: () => state,
    subscribe,
    fetchInitial,
    loadMore,
    setSearch,
    setFilter,
    setSort,
    reset,
  };
}
