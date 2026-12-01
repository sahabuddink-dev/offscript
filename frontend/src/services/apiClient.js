import axios from "axios";

export const BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8001";

const apiClient = axios.create({
  baseURL: BASE_URL,
});

export const TOKEN_STORAGE_KEY = "offscript_access_token";
export const REFRESH_TOKEN_KEY = "offscript_refresh_token";
export const USER_STORAGE_KEY = "offscript_user";

export function getStoredAccessToken() {
  return localStorage.getItem(TOKEN_STORAGE_KEY);
}

export function getStoredRefreshToken() {
  return localStorage.getItem(REFRESH_TOKEN_KEY);
}

export function setStoredTokens(accessToken, refreshToken) {
  if (accessToken) localStorage.setItem(TOKEN_STORAGE_KEY, accessToken);
  if (refreshToken) localStorage.setItem(REFRESH_TOKEN_KEY, refreshToken);
}

export function isTokenExpiredOrExpiring(token, skewSeconds = 30) {
  if (!token) return true;
  try {
    const parts = token.split(".");
    if (parts.length !== 3) return true;
    const base64 = parts[1].replace(/-/g, "+").replace(/_/g, "/");
    const json = decodeURIComponent(
      atob(base64)
        .split("")
        .map((c) => "%" + ("00" + c.charCodeAt(0).toString(16)).slice(-2))
        .join(""),
    );
    const payload = JSON.parse(json);
    if (typeof payload.exp !== "number") return false;
    return payload.exp * 1000 <= Date.now() + skewSeconds * 1000;
  } catch {
    return true;
  }
}

export function clearStoredAuth() {
  localStorage.removeItem(TOKEN_STORAGE_KEY);
  localStorage.removeItem(REFRESH_TOKEN_KEY);
  localStorage.removeItem(USER_STORAGE_KEY);
}

// Response/proactive refresh coordination
let isRefreshing = false;
let failedQueue = [];

const processQueue = (error, token = null) => {
  failedQueue.forEach((prom) => {
    if (error) {
      prom.reject(error);
    } else {
      prom.resolve(token);
    }
  });
  failedQueue = [];
};

async function refreshAccessTokenSingleFlight() {
  if (isRefreshing) {
    return new Promise((resolve, reject) => {
      failedQueue.push({ resolve, reject });
    });
  }

  const refreshToken = getStoredRefreshToken();
  if (!refreshToken) {
    clearStoredAuth();
    window.dispatchEvent(new CustomEvent("offscript-auth-expired"));
    throw new Error("Session expired");
  }

  isRefreshing = true;
  try {
    const { data } = await axios.post(`${BASE_URL}/api/auth/refresh`, {
      refresh_token: refreshToken,
    });
    setStoredTokens(data.access_token, data.refresh_token);
    apiClient.defaults.headers.common.Authorization = `Bearer ${data.access_token}`;
    processQueue(null, data.access_token);
    return data.access_token;
  } catch (refreshError) {
    processQueue(refreshError, null);
    clearStoredAuth();
    window.dispatchEvent(new CustomEvent("offscript-auth-expired"));
    throw refreshError;
  } finally {
    isRefreshing = false;
  }
}

export async function ensureFreshAccessToken() {
  const token = getStoredAccessToken();
  if (token && !isTokenExpiredOrExpiring(token)) {
    return token;
  }
  if (getStoredRefreshToken()) {
    try {
      return await refreshAccessTokenSingleFlight();
    } catch {
      return getStoredAccessToken();
    }
  }
  return token;
}

// Request interceptor: proactively refresh expired access token & attach Bearer token
apiClient.interceptors.request.use(
  async (config) => {
    const isAuthUrl =
      config.url?.includes("/api/auth/login") ||
      config.url?.includes("/api/auth/register") ||
      config.url?.includes("/api/auth/refresh");

    const token = isAuthUrl ? getStoredAccessToken() : await ensureFreshAccessToken();
    if (token && !config.headers.Authorization) {
      config.headers.Authorization = `Bearer ${token}`;
    }
    return config;
  },
  (error) => Promise.reject(error),
);

apiClient.interceptors.response.use(
  (response) => response,
  async (error) => {
    const originalRequest = error.config;

    // Do not attempt refresh on auth endpoints (login, register, refresh)
    const isAuthUrl =
      originalRequest.url?.includes("/api/auth/login") ||
      originalRequest.url?.includes("/api/auth/register") ||
      originalRequest.url?.includes("/api/auth/refresh");

    if (error.response?.status === 401 && !originalRequest._retry && !isAuthUrl) {
      originalRequest._retry = true;
      try {
        const token = await refreshAccessTokenSingleFlight();
        originalRequest.headers.Authorization = `Bearer ${token}`;
        return apiClient(originalRequest);
      } catch (refreshError) {
        return Promise.reject(refreshError);
      }
    }

    return Promise.reject(error);
  },
);

export function getErrorMessage(error) {
  if (error.response?.data?.detail) {
    const detail = error.response.data.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail.map((d) => d.msg || JSON.stringify(d)).join(", ");
    }
  }
  return error.message || "An unexpected error occurred. Please try again.";
}

export default apiClient;
