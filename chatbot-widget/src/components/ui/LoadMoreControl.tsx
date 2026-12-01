/**
 * Shared ChatGPT-style "Showing X of Y" counter & Load More pagination footer.
 * Hides the Load More action automatically when no additional records exist.
 */
import React from "react";
import { formatShowingCounter } from "../../services/paginationController.ts";

export interface LoadMoreControlProps {
  loadedCount: number;
  totalRecords: number;
  hasNextPage: boolean;
  isLoadingMore: boolean;
  pageSize?: number;
  errorMessage?: string | null;
  itemLabel?: string;
  onLoadMore: () => void;
}

export const LoadMoreControl: React.FC<LoadMoreControlProps> = ({
  loadedCount,
  totalRecords,
  hasNextPage,
  isLoadingMore,
  pageSize = 20,
  errorMessage = null,
  itemLabel = "more",
  onLoadMore,
}) => {
  if (totalRecords === 0 && loadedCount === 0 && !errorMessage) {
    return null;
  }

  const remaining = Math.max(0, totalRecords - loadedCount);
  const nextBatch = Math.min(pageSize, remaining || pageSize);

  return (
    <div className="fkh-pagination-bar" role="region" aria-label="Pagination controls">
      <div className="fkh-pagination-counter">
        <span>{formatShowingCounter(loadedCount, totalRecords)}</span>
        {totalRecords > 0 && !hasNextPage && loadedCount >= totalRecords && (
          <span className="fkh-pagination-complete-tag">All records shown</span>
        )}
      </div>

      {errorMessage && (
        <div className="fkh-pagination-inline-err" role="alert">
          <span>{errorMessage}</span>
        </div>
      )}

      {hasNextPage && (
        <button
          type="button"
          className="fkh-load-more-btn"
          onClick={onLoadMore}
          disabled={isLoadingMore}
          aria-busy={isLoadingMore}
        >
          {isLoadingMore && <span className="fkh-load-more-spinner" aria-hidden="true" />}
          <span>
            {isLoadingMore
              ? "Loading..."
              : errorMessage
                ? `Retry Load More (${nextBatch} ${itemLabel})`
                : `Load More (${nextBatch} ${itemLabel})`}
          </span>
        </button>
      )}
    </div>
  );
};
