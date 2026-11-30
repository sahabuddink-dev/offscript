import React, { createContext, useContext, useEffect, useState } from "react";
import {
  getCurrentUser,
  getStoredUser,
  isAuthenticated as checkIsAuthenticated,
  loginUser,
  logoutUser,
  registerUser,
} from "../services/authService.js";

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(() => getStoredUser());
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function initAuth() {
      if (checkIsAuthenticated()) {
        try {
          const userData = await getCurrentUser();
          setUser(userData);
        } catch {
          // Token expired or invalid
          logoutUser();
          setUser(null);
        }
      } else {
        setUser(null);
      }
      setLoading(false);
    }

    initAuth();

    function handleAuthExpired() {
      logoutUser();
      setUser(null);
    }

    window.addEventListener("offscript-auth-expired", handleAuthExpired);
    return () => {
      window.removeEventListener("offscript-auth-expired", handleAuthExpired);
    };
  }, []);

  const login = async (credentials) => {
    const { user: loggedInUser } = await loginUser(credentials);
    setUser(loggedInUser);
    return loggedInUser;
  };

  const register = async (userData) => {
    return await registerUser(userData);
  };

  const logout = () => {
    logoutUser();
    setUser(null);
  };

  const refreshUser = async () => {
    try {
      const updated = await getCurrentUser();
      setUser(updated);
      return updated;
    } catch {
      logout();
      return null;
    }
  };

  const value = {
    user,
    loading,
    isAuthenticated: Boolean(user),
    login,
    register,
    logout,
    refreshUser,
  };

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error("useAuth must be used within an AuthProvider");
  }
  return context;
}
