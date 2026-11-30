import React from "react";
import { useAuth } from "../context/AuthContext.jsx";

export default function Navbar({ activeTab, onSelectTab }) {
  const { user, logout } = useAuth();

  const navItems = [
    { id: "documents", label: "Documents", icon: "▤" },
    { id: "search", label: "Search", icon: "🔍" },
    { id: "assistant", label: "AI Assistant", icon: "⚡" },
    { id: "account", label: "Account", icon: "👤" },
  ];

  return (
    <header className="topbar">
      <div className="topbar-left">
        <button
          type="button"
          className="brand"
          onClick={() => onSelectTab("documents")}
          style={{ background: "none", border: 0, padding: 0 }}
          aria-label="OffScript home"
        >
          <span className="brand-mark" aria-hidden="true">O</span>
          <span>OffScript</span>
        </button>

        <nav className="main-nav" aria-label="Main Navigation">
          {navItems.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`nav-tab ${activeTab === item.id ? "is-active" : ""}`}
              onClick={() => onSelectTab(item.id)}
            >
              <span className="nav-icon" aria-hidden="true">{item.icon}</span>
              <span>{item.label}</span>
            </button>
          ))}
        </nav>
      </div>

      <div className="topbar-right">
        {user ? (
          <div className="user-profile-badge">
            <span className="user-avatar-tiny" aria-hidden="true">
              {user.username ? user.username.charAt(0).toUpperCase() : "U"}
            </span>
            <span className="user-name-label">{user.username}</span>
            <button
              type="button"
              className="text-button text-muted-link"
              onClick={logout}
              style={{ marginLeft: "6px" }}
              title="Sign out of OffScript"
            >
              Sign out
            </button>
          </div>
        ) : (
          <span className="workspace-label">Enterprise Document Intelligence</span>
        )}
      </div>
    </header>
  );
}
