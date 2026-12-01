/**
 * Fakhri ERP AI — Enterprise Workspace Demo Application
 * Integrates WorkspaceShell with in-memory JWT management and MongoDB knowledge sync.
 */
import React, { useState, useEffect, useCallback } from "react";
import { WorkspaceShell, RoleType, PersonaInfo, HealthTelemetry } from "../components/workspace/WorkspaceShell";
import { resolveDevAuthEnabled } from "../services/securityGate";
import { fetchWorkspaceInfo, switchBackendDatabase, type WorkspaceInfo } from "../services/workspaceService";
import "../styles/widget.css";
import "../styles/workspace.css";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

interface DecodedToken {
  role?: string;
  sub?: string;
  exp?: number;
}

const parseJwt = (rawToken: string): DecodedToken | null => {
  try {
    const parts = rawToken.trim().split(".");
    if (parts.length === 3) {
      const base64 = parts[1].replace(/-/g, "+").replace(/_/g, "/");
      const jsonPayload = decodeURIComponent(
        atob(base64)
          .split("")
          .map((c) => "%" + ("00" + c.charCodeAt(0).toString(16)).slice(-2))
          .join("")
      );
      return JSON.parse(jsonPayload) as DecodedToken;
    }
  } catch {
    return null;
  }
  return null;
};

export const DemoApp: React.FC = () => {
  const [pastedInput, setPastedInput] = useState("");
  const [tokens, setTokens] = useState<Record<RoleType, string>>({
    "super-admin": "",
    founder: "",
    hr: "",
    operations: "",
    it: "",
    finance: "",
    employee: "",
  });
  const [activeRole, setActiveRole] = useState<RoleType | "none">("none");
  const [isSyncing, setIsSyncing] = useState(false);
  const [syncStatus, setSyncStatus] = useState<string | null>(null);
  const [lastSyncTime, setLastSyncTime] = useState<string | null>(null);
  const [lastSyncChunks, setLastSyncChunks] = useState<number | null>(null);
  const [isSwitchingDb, setIsSwitchingDb] = useState(false);
  const [switchDbStatus, setSwitchDbStatus] = useState<string | null>(null);
  const [workspaceInfo, setWorkspaceInfo] = useState<WorkspaceInfo | null>(null);
  const [healthInfo, setHealthInfo] = useState<HealthTelemetry>({ status: "checking" });

  const refreshWorkspace = useCallback(async (tok?: string) => {
    const info = await fetchWorkspaceInfo(API_URL, tok);
    if (info) {
      setWorkspaceInfo(info);
    }
  }, []);

  const refreshHealth = useCallback(async () => {
    try {
      const cleanBaseUrl = API_URL.replace(/\/+$/, "");
      const res = await fetch(`${cleanBaseUrl}/health`);
      if (!res.ok) {
        setHealthInfo({ status: "offline", checkedAt: new Date().toISOString() });
        return;
      }
      const data = await res.json();
      setHealthInfo({
        status: data?.status === "ok" ? "online" : "offline",
        orchestrator: data?.orchestrator,
        llm_provider: data?.llm_provider,
        version: data?.version,
        checkedAt: new Date().toISOString(),
      });
    } catch {
      setHealthInfo({ status: "offline", checkedAt: new Date().toISOString() });
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  useEffect(() => {
    const tok = activeRole !== "none" ? tokens[activeRole] || "" : "";
    void refreshWorkspace(tok || undefined);
  }, [activeRole, tokens, refreshWorkspace]);

  const detected = pastedInput.trim() ? parseJwt(pastedInput.trim()) : null;
  const activeTokenClaims =
    activeRole !== "none" && tokens[activeRole] ? parseJwt(tokens[activeRole]) : null;

  // In-memory token lookup function for the widget
  const getActiveToken = (): string => {
    if (activeRole !== "none") {
      return tokens[activeRole] || "";
    }
    return "";
  };

  const handleAssignRole = (role: RoleType) => {
    const trimmed = pastedInput.trim();
    if (trimmed) {
      setTokens((prev) => ({ ...prev, [role]: trimmed }));
      setActiveRole(role);
      setPastedInput("");
    }
  };

  const handleSyncMongo = async () => {
    const token = getActiveToken();
    if (!token) {
      setSyncStatus("✗ Cannot sync: Assign an active JWT persona first.");
      return;
    }
    setIsSyncing(true);
    setSyncStatus("Syncing MongoDB Atlas data to ChromaDB vector store...");
    try {
      const cleanBaseUrl = API_URL.replace(/\/+$/, "");
      const res = await fetch(`${cleanBaseUrl}/sync/mongo`, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${token}`,
        },
      });
      const contentType = res.headers.get("content-type") || "";
      const data = contentType.includes("application/json")
        ? await res.json()
        : { detail: await res.text() };
      if (res.ok) {
        setSyncStatus(`✓ Success: ${data.message}`);
        setLastSyncTime(new Date().toISOString());
        setLastSyncChunks(typeof data.total_chunks === "number" ? data.total_chunks : null);
        await refreshWorkspace(token);
      } else {
        setSyncStatus(`✗ Sync failed (${res.status}): ${data.detail || "Unauthorized or error"}`);
      }
    } catch (err: unknown) {
      setSyncStatus(`✗ Sync error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setIsSyncing(false);
    }
  };

  const handleSwitchDatabase = async (mongodbUri: string, mongodbDbName?: string) => {
    const token = getActiveToken();
    if (!token) {
      setSwitchDbStatus("✗ Cannot switch database: Assign an active Admin/Founder JWT persona first.");
      return;
    }
    setIsSwitchingDb(true);
    setSwitchDbStatus("Verifying DB connection, wiping old vector memory, and re-training...");
    try {
      const outcome = await switchBackendDatabase(API_URL, token, mongodbUri, mongodbDbName);
      setWorkspaceInfo(outcome.workspace_info);
      setLastSyncTime(new Date().toISOString());
      setLastSyncChunks(outcome.total_chunks);
      const bs = outcome.brain_summary;
      const vs = outcome.verification_summary;
      const brainNote = bs?.collections_profiled
        ? ` | Brain: ${bs.collections_profiled} collections, ${bs.prefixes_learned ?? 0} prefixes, ${bs.relationships_learned ?? 0} links`
        : "";
      const verifyNote = vs && vs.total > 0 ? ` | Self-Test: ${vs.passed}/${vs.total} PASSED` : "";
      setSwitchDbStatus(`✓ ${outcome.message}${brainNote}${verifyNote} (${outcome.elapsed_seconds}s)`);
    } catch (err: unknown) {
      setSwitchDbStatus(`✗ ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setIsSwitchingDb(false);
    }
  };

  const handleAutoAssign = () => {
    if (detected?.role && detected.role in tokens) {
      handleAssignRole(detected.role as RoleType);
    }
  };

  const handleSignOut = () => {
    setActiveRole("none");
  };

  const defaultRoleLabels: Record<RoleType, PersonaInfo> = {
    "super-admin": {
      title: "Super Admin",
      name: "Super Admin User",
      color: "#b91c1c",
      desc: "Platform Owner / Full unrestricted company-wide access to all knowledge and data.",
      badgeVariant: "red",
    },
    founder: {
      title: "Founder",
      name: "Founder User",
      color: "#dc2626",
      desc: "Full Root Access — reads all company knowledge, HR benefits, and operational data.",
      badgeVariant: "red",
    },
    hr: {
      title: "HR",
      name: "HR Manager",
      color: "#7c3aed",
      desc: "Employee docs, leave balances, reporting hierarchy, and HR policies.",
      badgeVariant: "purple",
    },
    operations: {
      title: "Operations",
      name: "Operations Lead",
      color: "#0891b2",
      desc: "Employee docs, operations workflows, approvals, tasks, and departments.",
      badgeVariant: "cyan",
    },
    employee: {
      title: "Employee",
      name: "Staff Member",
      color: "#0284c7",
      desc: "General policies, FAQs, service catalogs, job openings, leave guidelines.",
      badgeVariant: "blue",
    },
    it: {
      title: "IT",
      name: "IT Administrator",
      color: "#059669",
      desc: "General docs, IT infrastructure, security guidelines, system administration.",
      badgeVariant: "green",
    },
    finance: {
      title: "Finance & Accounts",
      name: "Finance Team",
      color: "#d97706",
      desc: "General docs, commercial billing, invoice records, pricing plans.",
      badgeVariant: "amber",
    },
  };

  const roleLabels: Record<RoleType, PersonaInfo> = (Object.keys(defaultRoleLabels) as RoleType[]).reduce(
    (acc, key) => {
      const liveMeta = workspaceInfo?.role_personas?.[key];
      const base = defaultRoleLabels[key];
      acc[key] = liveMeta
        ? {
            title: liveMeta.title || base.title,
            name: liveMeta.name || base.name,
            color: liveMeta.color || base.color,
            desc: liveMeta.desc || base.desc,
            badgeVariant: (liveMeta.badgeVariant as PersonaInfo["badgeVariant"]) || base.badgeVariant,
          }
        : base;
      return acc;
    },
    {} as Record<RoleType, PersonaInfo>
  );

  const enableDevAuth = resolveDevAuthEnabled(
    Boolean(import.meta.env.DEV),
    import.meta.env.VITE_ENABLE_DEV_AUTH
  );

  return (
    <WorkspaceShell
      apiUrl={API_URL}
      enableDevAuth={enableDevAuth}
      getActiveToken={getActiveToken}
      activeRole={activeRole}
      tokens={tokens}
      pastedInput={pastedInput}
      setPastedInput={setPastedInput}
      onAssignRole={handleAssignRole}
      onAutoAssign={handleAutoAssign}
      onSelectRole={(role) => setActiveRole(role)}
      onSignOut={handleSignOut}
      detectedRole={detected}
      activeTokenClaims={activeTokenClaims}
      healthInfo={healthInfo}
      onRefreshHealth={refreshHealth}
      workspaceInfo={workspaceInfo}
      isSyncing={isSyncing}
      syncStatus={syncStatus}
      lastSyncTime={lastSyncTime}
      lastSyncChunks={lastSyncChunks}
      onSyncMongo={handleSyncMongo}
      isSwitchingDb={isSwitchingDb}
      switchDbStatus={switchDbStatus}
      onSwitchDatabase={handleSwitchDatabase}
      roleLabels={roleLabels}
    />
  );
};
