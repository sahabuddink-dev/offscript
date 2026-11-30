import React, { useState } from "react";
import { useAuth } from "../context/AuthContext.jsx";
import { getErrorMessage } from "../services/apiClient.js";

export default function AuthPage({ onLoginSuccess }) {
  const { login, register } = useAuth();
  const [mode, setMode] = useState("login"); // "login" | "register"

  // Login form state
  const [loginEmail, setLoginEmail] = useState("");
  const [loginPassword, setLoginPassword] = useState("");

  // Register form state
  const [regEmail, setRegEmail] = useState("");
  const [regUsername, setRegUsername] = useState("");
  const [regPassword, setRegPassword] = useState("");
  const [regConfirmPassword, setRegConfirmPassword] = useState("");

  // Status state
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [successNotice, setSuccessNotice] = useState("");

  const handleLoginSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setSuccessNotice("");

    if (!loginEmail.trim() || !loginPassword) {
      setError("Please enter both email and password.");
      return;
    }

    setLoading(true);
    try {
      await login({ email: loginEmail, password: loginPassword });
      if (onLoginSuccess) onLoginSuccess();
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  const handleRegisterSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setSuccessNotice("");

    if (!regEmail.trim() || !regUsername.trim() || !regPassword) {
      setError("Please fill in all required fields.");
      return;
    }

    if (regUsername.trim().length < 3) {
      setError("Username must be at least 3 characters.");
      return;
    }

    if (regPassword.length < 8) {
      setError("Password must be at least 8 characters.");
      return;
    }

    if (regPassword !== regConfirmPassword) {
      setError("Passwords do not match.");
      return;
    }

    setLoading(true);
    try {
      await register({
        email: regEmail,
        username: regUsername,
        password: regPassword,
      });

      // Automatically sign in after successful registration
      try {
        await login({ email: regEmail, password: regPassword });
        if (onLoginSuccess) onLoginSuccess();
      } catch {
        setMode("login");
        setLoginEmail(regEmail);
        setSuccessNotice("Account created successfully! Please sign in.");
      }
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-container">
      <div className="auth-card">
        <div className="auth-header">
          <div className="brand" style={{ justifyContent: "center", marginBottom: "16px" }}>
            <span className="brand-mark" aria-hidden="true">O</span>
            <span>OffScript</span>
          </div>
          <h1>{mode === "login" ? "Welcome back" : "Create your account"}</h1>
          <p className="subtitle">
            {mode === "login"
              ? "Sign in to access your enterprise document workspace."
              : "Register to organize, extract, and search your documents."}
          </p>
        </div>

        <div className="auth-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={mode === "login"}
            className={`auth-tab ${mode === "login" ? "is-active" : ""}`}
            onClick={() => {
              setMode("login");
              setError("");
            }}
          >
            Sign In
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "register"}
            className={`auth-tab ${mode === "register" ? "is-active" : ""}`}
            onClick={() => {
              setMode("register");
              setError("");
            }}
          >
            Register
          </button>
        </div>

        {error && (
          <div className="feedback feedback-error" role="alert" style={{ margin: "16px 0 0" }}>
            <span>{error}</span>
            <button type="button" onClick={() => setError("")} aria-label="Dismiss error">
              ×
            </button>
          </div>
        )}

        {successNotice && (
          <div className="feedback feedback-success" role="status" style={{ margin: "16px 0 0" }}>
            <span>{successNotice}</span>
            <button type="button" onClick={() => setSuccessNotice("")} aria-label="Dismiss notice">
              ×
            </button>
          </div>
        )}

        {mode === "login" ? (
          <form onSubmit={handleLoginSubmit} className="auth-form">
            <div className="form-group">
              <label htmlFor="login-email">Email address</label>
              <input
                id="login-email"
                type="email"
                className="input-text"
                autoComplete="email"
                required
                placeholder="name@company.com"
                value={loginEmail}
                onChange={(e) => setLoginEmail(e.target.value)}
              />
            </div>

            <div className="form-group">
              <label htmlFor="login-password">Password</label>
              <input
                id="login-password"
                type="password"
                className="input-text"
                autoComplete="current-password"
                required
                placeholder="••••••••"
                value={loginPassword}
                onChange={(e) => setLoginPassword(e.target.value)}
              />
            </div>

            <button
              type="submit"
              className="button button-primary auth-submit-btn"
              disabled={loading}
            >
              {loading ? "Signing in…" : "Sign In"}
            </button>
          </form>
        ) : (
          <form onSubmit={handleRegisterSubmit} className="auth-form">
            <div className="form-group">
              <label htmlFor="reg-email">Email address</label>
              <input
                id="reg-email"
                type="email"
                className="input-text"
                autoComplete="email"
                required
                placeholder="name@company.com"
                value={regEmail}
                onChange={(e) => setRegEmail(e.target.value)}
              />
            </div>

            <div className="form-group">
              <label htmlFor="reg-username">Username</label>
              <input
                id="reg-username"
                type="text"
                className="input-text"
                autoComplete="username"
                required
                placeholder="johndoe"
                value={regUsername}
                onChange={(e) => setRegUsername(e.target.value)}
              />
            </div>

            <div className="form-group">
              <label htmlFor="reg-password">Password (min 8 characters)</label>
              <input
                id="reg-password"
                type="password"
                className="input-text"
                autoComplete="new-password"
                required
                placeholder="••••••••"
                value={regPassword}
                onChange={(e) => setRegPassword(e.target.value)}
              />
            </div>

            <div className="form-group">
              <label htmlFor="reg-confirm">Confirm Password</label>
              <input
                id="reg-confirm"
                type="password"
                className="input-text"
                autoComplete="new-password"
                required
                placeholder="••••••••"
                value={regConfirmPassword}
                onChange={(e) => setRegConfirmPassword(e.target.value)}
              />
            </div>

            <button
              type="submit"
              className="button button-primary auth-submit-btn"
              disabled={loading}
            >
              {loading ? "Creating account…" : "Create Account"}
            </button>
          </form>
        )}
      </div>
    </div>
  );
}
