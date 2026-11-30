import React, { useEffect, useState } from "react";
import Navbar from "./components/Navbar.jsx";
import { AuthProvider, useAuth } from "./context/AuthContext.jsx";
import AccountPage from "./pages/AccountPage.jsx";
import AssistantPage from "./pages/AssistantPage.jsx";
import AuthPage from "./pages/AuthPage.jsx";
import DocumentsPage from "./pages/DocumentsPage.jsx";
import SearchPage from "./pages/SearchPage.jsx";
import "./styles/index.css";

function AppContent() {
  const { user, loading } = useAuth();

  // Route/tab state with hash synchronization
  const [activeTab, setActiveTab] = useState(() => {
    const hash = window.location.hash.replace("#", "").toLowerCase();
    if (["documents", "search", "assistant", "account"].includes(hash)) {
      return hash;
    }
    return "documents";
  });

  useEffect(() => {
    const handleHashChange = () => {
      const hash = window.location.hash.replace("#", "").toLowerCase();
      if (["documents", "search", "assistant", "account"].includes(hash)) {
        setActiveTab(hash);
      }
    };
    window.addEventListener("hashchange", handleHashChange);
    return () => window.removeEventListener("hashchange", handleHashChange);
  }, []);

  const handleSelectTab = (tabId) => {
    setActiveTab(tabId);
    window.location.hash = tabId;
  };

  if (loading) {
    return (
      <main className="app-shell" style={{ display: "grid", placeItems: "center" }}>
        <div className="state-card" style={{ padding: "40px" }} role="status">
          <div className="brand-mark" style={{ margin: "0 auto 12px" }}>O</div>
          <p style={{ margin: 0 }}>Initializing OffScript…</p>
        </div>
      </main>
    );
  }

  if (!user) {
    return (
      <main className="app-shell">
        <AuthPage onLoginSuccess={() => handleSelectTab("documents")} />
      </main>
    );
  }

  return (
    <main className="app-shell">
      <Navbar activeTab={activeTab} onSelectTab={handleSelectTab} />

      {activeTab === "documents" && <DocumentsPage />}
      {activeTab === "search" && <SearchPage />}
      {activeTab === "assistant" && <AssistantPage />}
      {activeTab === "account" && <AccountPage />}
    </main>
  );
}

class AppErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, message: error?.message || "Unexpected rendering error" };
  }

  render() {
    if (this.state.hasError) {
      return (
        <main className="app-shell" style={{ display: "grid", placeItems: "center" }}>
          <div className="state-card" style={{ padding: "32px", maxWidth: "520px" }} role="alert">
            <h2 style={{ marginTop: 0 }}>Something went wrong</h2>
            <p>{this.state.message}</p>
            <button
              type="button"
              className="button button-primary"
              onClick={() => window.location.reload()}
            >
              Reload Application
            </button>
          </div>
        </main>
      );
    }
    return this.props.children;
  }
}

export default function App() {
  return (
    <AppErrorBoundary>
      <AuthProvider>
        <AppContent />
      </AuthProvider>
    </AppErrorBoundary>
  );
}
