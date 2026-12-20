import { getJson, sendJson } from "./http";

export interface AuthUser {
  user_id: string;
  username: string;
  display_name: string;
  role: "admin" | "member" | string;
  is_active: boolean;
}

export interface AuthStatusResponse {
  auth_enabled: boolean;
  needs_setup: boolean;
  user: AuthUser | null;
  invite_code?: string;
}

export interface AuthSessionResponse {
  ok: boolean;
  user: AuthUser;
  invite_code?: string;
}

export interface AdminUserItem extends AuthUser {
  created_at: number;
  updated_at: number;
}

export interface AdminUsersListResponse {
  users: AdminUserItem[];
  invite_code: string;
}

export function fetchAuthStatus(): Promise<AuthStatusResponse> {
  return getJson<AuthStatusResponse>("/api/auth/status");
}

export function setupAdmin(payload: {
  username: string;
  password: string;
  display_name?: string;
}): Promise<AuthSessionResponse> {
  return sendJson<AuthSessionResponse>("/api/auth/setup", "POST", payload);
}

export function loginWithPassword(payload: {
  username: string;
  password: string;
}): Promise<AuthSessionResponse> {
  return sendJson<AuthSessionResponse>("/api/auth/login", "POST", payload);
}

export function registerWithInvite(payload: {
  username: string;
  password: string;
  invite_code: string;
  display_name?: string;
}): Promise<AuthSessionResponse> {
  return sendJson<AuthSessionResponse>("/api/auth/register", "POST", payload);
}

export function logoutSession(): Promise<{ ok: boolean }> {
  return sendJson<{ ok: boolean }>("/api/auth/logout", "POST", {});
}

export function changePassword(payload: {
  old_password: string;
  new_password: string;
}): Promise<{ ok: boolean }> {
  return sendJson<{ ok: boolean }>("/api/auth/change-password", "POST", payload);
}

export function fetchMembers(): Promise<AdminUsersListResponse> {
  return getJson<AdminUsersListResponse>("/api/auth/users");
}

export function createMember(payload: {
  username: string;
  password: string;
  display_name?: string;
  role: "admin" | "member";
}): Promise<AuthSessionResponse> {
  return sendJson<AuthSessionResponse>("/api/auth/users", "POST", payload);
}

export function updateMember(
  userId: string,
  payload: {
    display_name?: string;
    role?: "admin" | "member";
    is_active?: boolean;
    password?: string;
  },
): Promise<AuthSessionResponse> {
  return sendJson<AuthSessionResponse>(`/api/auth/users/${encodeURIComponent(userId)}`, "PATCH", payload);
}

export function deleteMember(userId: string): Promise<{ ok: boolean }> {
  return sendJson<{ ok: boolean }>(`/api/auth/users/${encodeURIComponent(userId)}`, "DELETE");
}

export function updateInviteCode(inviteCode: string): Promise<{ ok: boolean; invite_code: string }> {
  return sendJson<{ ok: boolean; invite_code: string }>("/api/auth/settings", "PATCH", {
    invite_code: inviteCode,
  });
}
