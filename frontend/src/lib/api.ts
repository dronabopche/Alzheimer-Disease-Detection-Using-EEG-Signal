const rawBackendUrl = (process.env.NEXT_PUBLIC_BACKEND_URL || "").trim();

export const BACKEND_BASE_URL = rawBackendUrl.replace(/\/+$/, "");

export function apiUrl(path: string): string {
  const normalized = path.startsWith("/") ? path : `/${path}`;
  return BACKEND_BASE_URL ? `${BACKEND_BASE_URL}${normalized}` : normalized;
}
