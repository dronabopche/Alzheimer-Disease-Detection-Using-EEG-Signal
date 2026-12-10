const rawBackendUrl = (process.env.NEXT_PUBLIC_BACKEND_URL ?? "").trim();

export const BACKEND_BASE_URL = rawBackendUrl.replace(/\/+$/, "");

export function apiUrl(path: string): string {
  if (!BACKEND_BASE_URL) {
    throw new Error(
      "NEXT_PUBLIC_BACKEND_URL environment variable is not configured."
    );
  }
  const normalized = path.startsWith("/") ? path : `/${path}`;
  return `${BACKEND_BASE_URL}${normalized}`;
}
