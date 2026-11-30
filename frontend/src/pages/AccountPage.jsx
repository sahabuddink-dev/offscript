import React, { useState } from "react";
import { useAuth } from "../context/AuthContext.jsx";
import { getStoredAccessToken } from "../services/apiClient.js";

export default function AccountPage() {
  const { user, logout, refreshUser } = useAuth();
  const [refreshing, setRefreshing] = useState(false);
  const [statusMessage, setStatusMessage] = useState("");

  const handleRefresh = async () => {
    setRefreshing(true);
    setStatusMessage("");
    try {
      await refreshUser();
      setStatusMessage("Account details synchronized successfully.");
    } catch {
      setStatusMessage("Failed to refresh session.");
    } finally {
      setRefreshing(false);
    }
  };

  const token = getStoredAccessToken();
  const tokenPreview = token
    ? `${token.slice(0, 16)}••••••••${token.slice(-12)}`
    : "No active token";

  return (
    <div className="page-content" style={{ maxWidth: "780px" }}>
      <section className="page-heading">
        <div>
          <p className="eyebrow">USER PROFILE & SECURITY</p>
          <h1>Account Settings</h1>
          <p className="subtitle">
            Manage your session, authentication credentials, and platform identity.
          </p>
        </div>
      </section>

      {statusMessage && (
        <div className="feedback feedback-success" role="status" style={{ marginBottom: "20px" }}>
          <span>{statusMessage}</span>
          <button type="button" onClick={() => setStatusMessage("")} aria-label="Dismiss message">
            ×
          </button>
        </div>
      )}

      <div className="account-card">
        <div className="account-card-header">
          <div className="account-avatar-large">
            {user?.username ? user.username.slice(0, 2).toUpperCase() : "U"}
          </div>
          <div>
            <h2 style={{ margin: "0 0 4px", fontSize: "20px" }}>{user?.username || "Authenticated User"}</h2>
            <p style={{ margin: 0, color: "#6e7a72", fontSize: "14px" }}>{user?.email}</p>
          </div>
          <span className="status-pill status-completed" style={{ marginLeft: "auto" }}>
            {user?.is_superuser ? "Superuser" : "Standard User"}
          </span>
        </div>

        <dl className="details-list" style={{ marginTop: "20px" }}>
          <div>
            <dt>Email Address</dt>
            <dd>{user?.email || "—"}</dd>
          </div>
          <div>
            <dt>Username</dt>
            <dd>{user?.username || "—"}</dd>
          </div>
          <div>
            <dt>Account ID</dt>
            <dd className="id-value">{user?.id || "—"}</dd>
          </div>
          <div>
            <dt>Active Status</dt>
            <dd>{user?.is_active ? "Active" : "Disabled"}</dd>
          </div>
          <div>
            <dt>Member Since</dt>
            <dd>
              {user?.created_at
                ? new Intl.DateTimeFormat(undefined, { dateStyle: "long", timeStyle: "short" }).format(
                    new Date(user.created_at),
                  )
                : "—"}
            </dd>
          </div>
          <div>
            <dt>JWT Bearer Token</dt>
            <dd className="id-value">{tokenPreview}</dd>
          </div>
        </dl>

        <div className="account-actions-bar" style={{ display: "flex", gap: "12px", marginTop: "24px", paddingTop: "20px", borderTop: "1px solid #edf0ed" }}>
          <button
            type="button"
            className="button button-secondary"
            onClick={handleRefresh}
            disabled={refreshing}
          >
            {refreshing ? "Refreshing…" : "Sync Session"}
          </button>
          <button
            type="button"
            className="button button-primary"
            style={{ background: "#a64b3c", borderColor: "#a64b3c" }}
            onClick={logout}
          >
            Sign Out
          </button>
        </div>
      </div>
    </div>
  );
}
