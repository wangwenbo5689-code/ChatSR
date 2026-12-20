/**
 * FastAPI 接口的最小封装：统一错误信息提取，避免各页面重复处理 detail。
 */
export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

/** 401 时派发全局登出事件，登录门 / 侧栏据此清空前端会话态。 */
export function reportUnauthorized(status: number, url = ""): void {
  if (
    status === 401 &&
    typeof window !== "undefined" &&
    typeof window.dispatchEvent === "function" &&
    !url.startsWith("/api/auth/")
  ) {
    window.dispatchEvent(new CustomEvent("chatsr:unauthorized"));
  }
}

async function parseError(response: Response, url = ""): Promise<ApiError> {
  reportUnauthorized(response.status, url)
  let detail = `请求失败（HTTP ${response.status}）`;
  try {
    const body = await response.json();
    if (typeof body?.detail === "string") detail = body.detail;
    else if (typeof body?.message === "string") detail = body.message;
    else if (Array.isArray(body?.detail)) detail = body.detail.map((d: any) => d.msg).join("；");
  } catch {
    /* 响应不是 JSON 时保留默认信息 */
  }
  return new ApiError(detail, response.status);
}

export async function getJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(url, { signal });
  if (!response.ok) throw await parseError(response, url);
  return (await response.json()) as T;
}

export async function sendJson<T>(
  url: string,
  method: "POST" | "PUT" | "PATCH" | "DELETE",
  payload?: unknown,
): Promise<T> {
  const response = await fetch(url, {
    method,
    headers: payload ? { "Content-Type": "application/json" } : undefined,
    body: payload ? JSON.stringify(payload) : undefined,
  });
  if (!response.ok) throw await parseError(response, url);
  return (await response.json()) as T;
}

export async function sendForm<T>(
  url: string,
  form: FormData,
  method: "POST" | "PATCH" = "POST",
): Promise<T> {
  const response = await fetch(url, { method, body: form });
  if (!response.ok) throw await parseError(response, url);
  return (await response.json()) as T;
}

export async function download(url: string): Promise<Blob> {
  const response = await fetch(url);
  if (!response.ok) throw await parseError(response, url);
  return await response.blob();
}
