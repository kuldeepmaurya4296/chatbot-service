/**
 * Reusable React hook binding the framework-agnostic PaginationController
 * to component state with clean lifecycle cleanup and rapid-click protection.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import {
  DEFAULT_PAGE_SIZE,
  type PaginatedQueryParams,
  type PaginatedResponse,
  type PaginationController,
  type PaginationState,
  createPaginationController,
} from "../services/paginationController.ts";

export interface UsePaginationOptions<T> {
  fetcher: (params: PaginatedQueryParams) => Promise<PaginatedResponse<T>>;
  initialLimit?: number;
  initialSortBy?: string;
  initialSortDir?: "asc" | "desc";
  getKey?: (item: T) => string | null;
}

export function usePagination<T>(options: UsePaginationOptions<T>) {
  const fetcherRef = useRef(options.fetcher);
  fetcherRef.current = options.fetcher;
  const getKeyRef = useRef(options.getKey);
  getKeyRef.current = options.getKey;

  const controllerRef = useRef<PaginationController<T> | null>(null);
  if (!controllerRef.current) {
    controllerRef.current = createPaginationController<T>({
      fetcher: (params) => fetcherRef.current(params),
      initialLimit: options.initialLimit ?? DEFAULT_PAGE_SIZE,
      initialSortBy: options.initialSortBy,
      initialSortDir: options.initialSortDir,
      getKey: (item) => (getKeyRef.current ? getKeyRef.current(item) : null),
    });
  }

  const [state, setState] = useState<PaginationState<T>>(() =>
    controllerRef.current!.getState()
  );

  useEffect(() => {
    const ctrl = controllerRef.current!;
    setState(ctrl.getState());
    return ctrl.subscribe((next) => setState(next));
  }, []);

  const fetchInitial = useCallback(
    (overrides?: Partial<Omit<PaginatedQueryParams, "page">>) =>
      controllerRef.current!.fetchInitial(overrides),
    []
  );

  const loadMore = useCallback(() => controllerRef.current!.loadMore(), []);
  const setSearch = useCallback((q: string) => controllerRef.current!.setSearch(q), []);
  const setFilter = useCallback(
    (filters: { status?: string; plan?: string }) =>
      controllerRef.current!.setFilter(filters),
    []
  );
  const setSort = useCallback(
    (sortBy: string, sortDir: "asc" | "desc") =>
      controllerRef.current!.setSort(sortBy, sortDir),
    []
  );
  const reset = useCallback(() => controllerRef.current!.reset(), []);

  return {
    ...state,
    fetchInitial,
    loadMore,
    setSearch,
    setFilter,
    setSort,
    reset,
  };
}
