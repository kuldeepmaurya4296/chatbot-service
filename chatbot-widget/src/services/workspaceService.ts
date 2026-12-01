/**
 * Service client for live workspace branding, DB capability discovery, and runtime DB switching.
 */

export interface QuickEntityHint {
  label: string;
  query: string;
}

export interface DirectoryResourceTab {
  id: string;
  label: string;
}

export interface SupportContactItem {
  category: string;
  contact: string;
}

export interface SuggestedSearchTopic {
  tag: string;
  query: string;
  allowedRoles: string[];
}

export interface WorkspaceStarterPrompt {
  id: string;
  category: string;
  title: string;
  prompt: string;
  icon: string;
  allowedRoles: string[];
}

export interface RolePersonaMeta {
  title: string;
  name: string;
  color: string;
  desc: string;
  badgeVariant: string;
}

export interface WorkspaceInfo {
  database_name: string;
  company_name: string;
  brand_name: string;
  monogram: string;
  tagline: string;
  support_email: string;
  support_phone: string;
  headquarters: string;
  email_domain: string;
  indexed_chunks: number;
  counts: Record<string, number>;
  departments: Array<{ name: string; code: string }>;
  support_contacts: SupportContactItem[];
  quick_entities: QuickEntityHint[];
  directory_resources: DirectoryResourceTab[];
  suggested_searches: SuggestedSearchTopic[];
  starter_prompts: WorkspaceStarterPrompt[];
  role_personas: Record<string, RolePersonaMeta>;
  is_live_loaded: boolean;
}

export interface SwitchDatabaseOutcome {
  status: string;
  message: string;
  database_name: string;
  company_name: string;
  brand_name: string;
  collections_discovered: number;
  collections_synced: number;
  previous_chunks_purged: number;
  total_chunks: number;
  elapsed_seconds: number;
  brain_summary?: Record<string, number>;
  verification_summary?: {
    passed: number;
    total: number;
    probes?: Array<{ name: string; passed: boolean; detail: string }>;
  };
  workspace_info: WorkspaceInfo;
}

/** Fetches live workspace branding and DB capabilities (authenticated when token is supplied). */
export async function fetchWorkspaceInfo(
  apiUrl: string,
  token?: string
): Promise<WorkspaceInfo | null> {
  try {
    const cleanBase = apiUrl.replace(/\/+$/, "");
    const headers: Record<string, string> = {};
    if (token) {
      headers.Authorization = `Bearer ${token}`;
    }
    const res = await fetch(`${cleanBase}/workspace/info`, { headers });
    if (!res.ok) return null;
    return (await res.json()) as WorkspaceInfo;
  } catch {
    return null;
  }
}

/** Switches backend MongoDB database, purges previous ChromaDB/caches, and re-trains on the new DB. */
export async function switchBackendDatabase(
  apiUrl: string,
  token: string,
  mongodbUri: string,
  mongodbDbName?: string
): Promise<SwitchDatabaseOutcome> {
  const cleanBase = apiUrl.replace(/\/+$/, "");
  const body: Record<string, unknown> = {
    mongodb_uri: mongodbUri.trim(),
    update_env: true,
  };
  if (mongodbDbName && mongodbDbName.trim()) {
    body.mongodb_db_name = mongodbDbName.trim();
  }

  const res = await fetch(`${cleanBase}/sync/switch-database`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });

  const contentType = res.headers.get("content-type") || "";
  const data = contentType.includes("application/json")
    ? await res.json()
    : { detail: await res.text() };

  if (!res.ok) {
    throw new Error(String(data?.detail || `Database switch failed (${res.status})`));
  }
  return data as SwitchDatabaseOutcome;
}
