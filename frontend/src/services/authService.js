import apiClient, {
  clearStoredAuth,
  getStoredAccessToken,
  setStoredTokens,
  USER_STORAGE_KEY,
} from "./apiClient.js";

export function getStoredUser() {
  try {
    const raw = localStorage.getItem(USER_STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

export function setStoredUser(user) {
  if (user) {
    localStorage.setItem(USER_STORAGE_KEY, JSON.stringify(user));
  } else {
    localStorage.removeItem(USER_STORAGE_KEY);
  }
}

export async function registerUser({ email, username, password }) {
  const { data } = await apiClient.post("/api/auth/register", {
    email: email.trim().toLowerCase(),
    username: username.trim(),
    password,
  });
  return data;
}

export async function loginUser({ email, password }) {
  const { data } = await apiClient.post("/api/auth/login", {
    email: email.trim().toLowerCase(),
    password,
  });
  setStoredTokens(data.access_token, data.refresh_token);

  // Fetch current user details
  const user = await getCurrentUser();
  setStoredUser(user);
  return { token: data, user };
}

export async function getCurrentUser() {
  const { data } = await apiClient.get("/api/auth/me");
  setStoredUser(data);
  return data;
}

export function logoutUser() {
  clearStoredAuth();
}

export function isAuthenticated() {
  return Boolean(getStoredAccessToken());
}
