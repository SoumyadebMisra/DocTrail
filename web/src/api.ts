export type Actor = { member: boolean; name: string; picture: string };
export type Session = { actor: Actor | null; auth_enabled: boolean; storage_enabled: boolean; version_notes_enabled: boolean };
export type Project = { id: string; name: string; expires_at: string; revision: number };
export type Version = { id: string; number: number; label: string; published_at: string; note?: string };
export type Catalog = { project: Project; versions: Version[] };
export type FileRef = { id: string; path: string };
export type TablePage = {
  sheets: string[]; sheet: string; header_row: number; columns: string[]; first_row: number;
  rows: { number: number; cells: string[] }[]; previous: number | null; next: number | null;
};
export type Document = FileRef & { text: string; pages?: string[]; table?: TablePage; version: Version };

export class ApiError extends Error {
  constructor(message: string, public status: number, public versionId?: string) { super(message); }
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch("/api" + path, init);
  if (!response.ok) {
    const result = await response.json().catch(() => null);
    throw new ApiError(typeof result?.detail === "string" ? result.detail : "The workspace request failed.", response.status, result?.version_id);
  }
  return response.json() as Promise<T>;
}

export const post = (payload?: object): RequestInit => ({
  method: "POST", headers: { "Content-Type": "application/json" },
  body: payload ? JSON.stringify(payload) : undefined,
});

export const projectPath = (id: string) => "/projects/" + encodeURIComponent(id);
export const versionPath = (id: string, version: string) => (
  projectPath(id) + "/versions/" + encodeURIComponent(version)
);

export type Citation = {
  id: string; version_id: string; version_label: string; file_id: string; path: string;
  text: string; start_line: number; end_line: number; page?: number; sheet?: string; cell_range?: string; number?: number;
};
export type Change = { path: string; kind: "added" | "removed" | "modified"; truncated: boolean;
  hunks: { before: string; after: string; earlier: Citation | null; later: Citation | null }[];
};
export type Comparison = { before: string; after: string; files: Change[] };
export type TokenUsage = {
  provider: string; model: string; context_window: number | null;
  model_input_limit: number | null; model_output_limit: number | null;
  input_budget: number; output_budget: number; estimated_input: number;
  included_passages: number; available_passages: number;
  input_tokens: number | null; output_tokens: number | null;
  total_tokens: number | null; reasoning_tokens: number | null;
};

export type Turn = {
  id: string; question: string; answer: string; evidence: Citation[]; citations: Citation[];
  versions: Version[]; comparison: Comparison[]; warning: string | null; tokens?: TokenUsage;
};
export type Picker = {
  kind: "selection"; pending_id: string; question: string; minimum: number;
  selected: string[]; reason: string; versions: Version[];
};
export type QueryResult = (Picker | { kind: "answer"; turn: Turn; default: string[] }) & { chat_title: string };
export type Chat = { id: string; title: string; named?: boolean | null };
export const chatsPath = (project: string) => projectPath(project) + "/chats";
export const conversationPath = (project: string, chat: string, suffix = "") =>
  projectPath(project) + "/conversation" + suffix + "?chat_id=" + encodeURIComponent(chat);
export type Conversation = { id: string; default: string[]; turns: Turn[]; pending?: Picker | null };
