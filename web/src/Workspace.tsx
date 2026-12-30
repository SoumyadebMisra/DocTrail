import { useEffect, useRef, useState } from "react";
import { BookOpen, FileText, FileUp, FolderClosed, GitBranch, History, LogOut, MessageSquare, Plus, SunMoon, Trash2 } from "lucide-react";
import { Query, type QueryAction } from "./Query";
import { ChatSidebar } from "./ChatSidebar";
import { FileUpdateDialog, type FileAction, type FileUpdate, type SavedVersion } from "./FileUpdate";
import { zip as compressZip } from "fflate";
import { api, chatsPath, post, projectPath, versionPath, type Actor, type Citation, type Catalog, type Chat, type Document, type FileRef, type Project, type Session, type TablePage, type Version } from "./api";

export const errorText = (error: unknown) => error instanceof Error ? error.message : "Something went wrong.";

async function folderZip(files: File[]): Promise<Uint8Array> {
  const entries = await Promise.all(files.map(async file =>
    [file.webkitRelativePath || file.name, new Uint8Array(await file.arrayBuffer())] as const,
  ));
  return new Promise((resolve, reject) => {
    compressZip(Object.fromEntries(entries), { level: 6 }, (error, archive) => {
      if (error) reject(error);
      else resolve(archive);
    });
  });
}

function Avatar({ actor, signOut }: { actor: Actor; signOut: () => void }) {
  const [failed, setFailed] = useState(false);
  const [open, setOpen] = useState(false);
  const account = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const image = /^https:\/\/lh\d+\.googleusercontent\.com\/\S+$/.test(actor.picture);
  useEffect(() => {
    if (!open) return;
    function outside(event: PointerEvent) {
      if (!account.current?.contains(event.target as Node)) setOpen(false);
    }
    globalThis.document.addEventListener("pointerdown", outside);
    return () => globalThis.document.removeEventListener("pointerdown", outside);
  }, [open]);
  return <div className="account" ref={account} onKeyDown={event => {
    if (event.key === "Escape" && open) { setOpen(false); trigger.current?.focus(); }
  }}>
    <button type="button" className="avatar" ref={trigger} aria-label="Account menu"
      aria-expanded={open} aria-controls={open ? "account-actions" : undefined} onClick={() => setOpen(!open)}>
      {image && !failed ? <img alt="" src={actor.picture} referrerPolicy="no-referrer" onError={() => setFailed(true)} /> : Array.from(actor.name.trim())[0]?.toUpperCase() || "?"}
    </button>
    {open && <div className="account-menu" id="account-actions"><strong>{actor.name}</strong><button onClick={signOut}><LogOut size={16} /> Sign out</button></div>}
  </div>;
}

type Folder = { files: FileRef[]; folders: Map<string, Folder> };

function makeTree(files: FileRef[]): Folder {
  const root: Folder = { files: [], folders: new Map() };
  for (const file of files) {
    let node = root;
    for (const part of file.path.split("/").slice(0, -1)) {
      if (!node.folders.has(part)) node.folders.set(part, { files: [], folders: new Map() });
      node = node.folders.get(part)!;
    }
    node.files.push(file);
  }
  return root;
}

function FileTree({ tree, active, open, update, folder = "" }: {
  tree: Folder; active?: string; open: (file: FileRef) => void; update?: (action: FileAction) => void; folder?: string;
}) {
  return <ul className="tree">
    {[...tree.folders].map(([name, node]) => {
      const path = folder ? folder + "/" + name : name;
      return <li key={name}><details open><summary><FolderClosed size={15} /> {name}</summary>
        <FileTree tree={node} active={active} open={open} update={update} folder={path} />
        {update && <button type="button" className="quiet folder-add" aria-label={`Add file to ${path}`}
          onClick={() => update({ operation: "add", folder: path })}><Plus size={15} /> Add file</button>}
      </details></li>;
    })}
    {tree.files.map(file => <li key={file.id} className="file-row">
      <button type="button" className="file-open" aria-current={file.id === active || undefined} onClick={() => open(file)}>
        <FileText size={15} /><span>{file.path.split("/").at(-1)}</span>
      </button>
      {update && <div className="file-row-actions">
        <button type="button" className="quiet" aria-label={`Replace ${file.path}`} title="Replace file"
          onClick={() => update({ operation: "replace", path: file.path })}><FileUp size={15} aria-hidden="true" /></button>
        <button type="button" className="quiet file-remove" aria-label={`Remove ${file.path}`} title="Remove file"
          onClick={() => update({ operation: "remove", path: file.path })}><Trash2 size={15} aria-hidden="true" /></button>
      </div>}
    </li>)}
  </ul>;
}

export function lines(text: string) { return text.split(/\r\n|\n|\r/); }

function TablePreview({ table, citation, changePage, ask }: {
  table: TablePage; citation?: Citation; changePage: (sheet: string, row: number) => void; ask?: () => void;
}) {
  const highlighted = useRef<HTMLTableRowElement>(null);
  useEffect(() => { highlighted.current?.scrollIntoView({ block: "nearest", inline: "nearest" }); }, [table, citation]);
  const active = citation?.sheet === table.sheet ? citation : undefined;
  const headerSelected = active && table.header_row >= active.start_line && table.header_row <= active.end_line;
  return <>
    <div className="table-actions">
      <label>Sheet <select value={table.sheet} onChange={event => changePage(event.target.value, 1)}>
        {table.sheets.map(name => <option key={name}>{name}</option>)}
      </select></label>
      {ask && <button className="quiet" type="button" onClick={ask}>Ask about this table</button>}
      {active && <span className="chip">{active.sheet}!{active.cell_range}</span>}
    </div>
    <div className="table-scroll" tabIndex={0} aria-label="Table rows">
      <table className="data-table">
        <thead><tr className={headerSelected ? "highlight" : undefined} ref={headerSelected ? highlighted : null}>
          <th scope="col">Row</th>{table.columns.map((column, index) =>
          <th scope="col" key={index}>{column}</th>)}</tr></thead>
        <tbody>{table.rows.map(row => {
          const selected = active && row.number >= active.start_line && row.number <= active.end_line;
          return <tr key={row.number} ref={active?.start_line === row.number ? highlighted : null}
            className={selected ? "highlight" : undefined}>
            <th scope="row">{row.number}</th>
            {table.columns.map((_, index) => <td key={index}>{row.cells[index] ?? ""}</td>)}
          </tr>;
        })}</tbody>
      </table>
      {!table.rows.length && <p className="status">This sheet has headers and no data rows.</p>}
    </div>
    {(table.previous !== null || table.next !== null) && <div className="table-actions">
      <button type="button" disabled={table.previous === null}
        onClick={() => { if (table.previous !== null) changePage(table.sheet, table.previous); }}>Previous rows</button>
      <button type="button" disabled={table.next === null}
        onClick={() => { if (table.next !== null) changePage(table.sheet, table.next); }}>Next rows</button>
    </div>}
  </>;
}

export function Preview({ document, citation, close, update, changeTablePage, askTable }: {
  document: Document; citation?: Citation; close: () => void; update?: (action: FileAction) => void;
  changeTablePage?: (sheet: string, row: number) => void; askTable?: () => void;
}) {
  const highlighted = useRef<HTMLSpanElement>(null);
  const [page, setPage] = useState(citation?.page ?? 1);
  const currentPage = Math.min(page, document.pages?.length ?? 1);
  const activeCitation = citation?.page === (document.pages ? currentPage : undefined) ? citation : undefined;
  useEffect(() => { setPage(citation?.page ?? 1); }, [document, citation]);
  useEffect(() => { highlighted.current?.scrollIntoView({ block: "nearest" }); }, [document, activeCitation, currentPage]);
  return <aside className="preview" aria-label="File preview">
    <div className="panel-heading"><div><span className="chip">{document.version.label}</span><h2>{document.path}</h2></div><button className="quiet" onClick={close} aria-label="Close preview">×</button></div>
    {update && <div className="file-actions">
      <button onClick={() => update({ operation: "replace", path: document.path })}>Replace file</button>
      <button onClick={() => update({ operation: "remove", path: document.path })}>Remove file</button>
    </div>}
    {document.pages && <label>PDF page <select value={currentPage} onChange={event => setPage(Number(event.target.value))}>
      {document.pages.map((_, index) => <option key={index} value={index + 1}>{index + 1} of {document.pages!.length}</option>)}
    </select></label>}
    {document.table && changeTablePage ? <TablePreview table={document.table} citation={citation}
      changePage={changeTablePage} ask={askTable} /> : <pre className="source">{lines(document.pages?.[currentPage - 1] ?? document.text).map((line, index) => {
      const selected = activeCitation && index + 1 >= activeCitation.start_line && index + 1 <= activeCitation.end_line;
      return <span key={index} ref={activeCitation?.start_line === index + 1 ? highlighted : null} className={selected ? "highlight" : undefined}><i>{index + 1}</i>{line || " "}</span>;
    })}</pre>}
  </aside>;
}

export function Workspace() {
  const [session, setSession] = useState<Session>();
  const [projects, setProjects] = useState<Project[]>([]);
  const [projectId, setProjectId] = useState("");
  const [catalog, setCatalog] = useState<Catalog>();
  const [version, setVersion] = useState<Version>();
  const [files, setFiles] = useState<FileRef[]>([]);
  const [document, setDocument] = useState<Document>();
  const [citation, setCitation] = useState<Citation>();
  const activeProject = useRef(projectId);
  activeProject.current = projectId;
  const previewRequest = useRef(0);
  const [fileAction, setFileAction] = useState<FileAction>();
  const [saveResult, setSaveResult] = useState<SavedVersion>();
  const [indexing, setIndexing] = useState(false);
  const [queryAction, setQueryAction] = useState<QueryAction>();
  const [chats, setChats] = useState<Chat[]>([]);
  const [chatId, setChatId] = useState("");
  const [chatError, setChatError] = useState("");
  const [creatingChat, setCreatingChat] = useState(false);
  const actionId = useRef(0);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(false);
  const [importing, setImporting] = useState(false);
  const [theme, setTheme] = useState(localStorage.getItem("ask-docs-theme") || "system");

  useEffect(() => { api<Session>("/session").then(setSession).catch(e => setError(errorText(e))); }, []);
  useEffect(() => {
    globalThis.document.documentElement.dataset.theme = theme;
    localStorage.setItem("ask-docs-theme", theme);
  }, [theme]);
  useEffect(() => {
    if (!session?.actor) return;
    let current = true;
    api<Project[]>("/projects").then(result => {
      if (current) { setProjects(result); setProjectId(existing => result.some(p => p.id === existing) ? existing : result[0]?.id || ""); }
    }).catch(e => { if (current) setError(errorText(e)); });
    return () => { current = false; };
  }, [session?.actor]);

  useEffect(() => {
    setCatalog(undefined); setVersion(undefined); setDocument(undefined); setFiles([]);
    setFileAction(undefined); setSaveResult(undefined); setQueryAction(undefined);
    setChats([]); setChatId(""); setChatError(""); setCreatingChat(false);
    if (!projectId) return;
    let current = true;
    setLoading(true);
    api<Catalog>(projectPath(projectId)).then(result => {
      if (current) { setCatalog(result); setVersion(result.versions[0]); }
    }).catch(e => { if (current) setError(errorText(e)); }).finally(() => { if (current) setLoading(false); });
    return () => { current = false; };
  }, [projectId]);

  useEffect(() => {
    setFiles([]);
    if (!version || catalog?.project.id !== projectId) return;
    let current = true;
    api<FileRef[]>(versionPath(projectId, version.id) + "/files").then(result => { if (current) setFiles(result); })
      .catch(e => { if (current) setError(errorText(e)); });
    return () => { current = false; };
  }, [projectId, version, catalog]);

  useEffect(() => {
    if (!projectId) return;
    let current = true;
    const path = chatsPath(projectId);
    setCreatingChat(true);
    api<Chat[]>(path).then(async list => {
      if (!current) return;
      const first = list.length ? list : [await api<Chat>(path, post({ initial: true }))];
      if (current) { setChats(first); setChatId(first[0].id); }
    }).catch(error => { if (current) setChatError(errorText(error)); })
      .finally(() => { if (current) setCreatingChat(false); });
    return () => { current = false; };
  }, [projectId]);

  function selectChat(id: string) {
    if (id === chatId) return;
    setChatId(id);
    setQueryAction(undefined);
    setChatError("");
    closePreview();
  }

  async function newChat() {
    setChatError("");
    setCreatingChat(true);
    try {
      const chat = await api<Chat>(chatsPath(projectId), post({ initial: false }));
      if (activeProject.current !== projectId) return;
      setChats(previous => [chat, ...previous]);
      selectChat(chat.id);
    } catch (error) {
      if (activeProject.current === projectId) setChatError(errorText(error));
    } finally {
      if (activeProject.current === projectId) setCreatingChat(false);
    }
  }

  async function renameChat(id: string, title: string) {
    const updated = await api<Chat>(chatsPath(projectId) + "/" + id, { ...post({ title }), method: "PATCH" });
    if (activeProject.current !== projectId) return;
    setChats(previous => previous.map(chat => chat.id === id ? updated : chat));
  }

  async function removeChat(id: string) {
    await api(chatsPath(projectId) + "/" + id, { method: "DELETE" });
    if (activeProject.current !== projectId) return;
    const remaining = chats.filter(chat => chat.id !== id);
    setChats(previous => previous.filter(chat => chat.id !== id));
    if (chatId === id) selectChat(remaining[0]?.id ?? "");
    setChatError("");
  }

  async function changeSession(path: string) {
    setBusy(true); setError("");
    try {
      await api(path, post());
      setSession(await api<Session>("/session"));
      setProjectId(""); setProjects([]);
    } catch (e) { setError(errorText(e)); }
    finally { setBusy(false); }
  }

  function closePreview() {
    previewRequest.current++;
    setDocument(undefined);
    setCitation(undefined);
  }

  async function open(file: FileRef, evidence?: Citation, tablePage?: { snapshot: string; sheet: string; row: number }) {
    const snapshot = tablePage?.snapshot ?? evidence?.version_id ?? version?.id;
    if (!snapshot) return;
    const request = ++previewRequest.current;
    setError("");
    try {
      const sheet = tablePage?.sheet ?? evidence?.sheet;
      const params = sheet ? "?" + new URLSearchParams({ sheet, row: String(tablePage?.row ?? evidence?.start_line ?? 1) }) : "";
      const source = await api<Document>(versionPath(projectId, snapshot) + "/files/" + file.id + params);
      if (activeProject.current !== projectId || request !== previewRequest.current) return;
      setDocument(source);
      setCitation(evidence);
    } catch (error) {
      if (activeProject.current === projectId && request === previewRequest.current) setError(errorText(error));
    }
  }

  async function refreshCatalog() {
    const fresh = await api<Catalog>(projectPath(projectId));
    if (activeProject.current !== projectId) return;
    setCatalog(fresh);
    setProjects(previous => previous.map(item => item.id === projectId ? fresh.project : item));
    setVersion(fresh.versions[0]);
    setFileAction(undefined);
    if (!citation) closePreview();
  }

  async function saveFile(update: FileUpdate) {
    if (!catalog) return;
    const result = await api<SavedVersion>(projectPath(projectId) + "/files/update",
      post({ ...update, expected_revision: catalog.project.revision }));
    if (activeProject.current !== projectId) return;
    const project = { ...catalog.project, revision: result.version.number };
    setCatalog({ project, versions: [result.version, ...catalog.versions] });
    setProjects(previous => previous.map(item => item.id === projectId ? project : item));
    setVersion(result.version);
    setFileAction(undefined);
    setSaveResult(result);
    if (!citation) closePreview();
  }

  async function retryIndex(result: SavedVersion) {
    setIndexing(true);
    setError("");
    try {
      await api(versionPath(projectId, result.version.id) + "/index", post());
      setSaveResult(previous => previous?.version.id === result.version.id ? { ...previous, index: "ready" } : previous);
    } catch (error) {
      if (activeProject.current === projectId) setError(errorText(error));
    } finally { setIndexing(false); }
  }

  async function upload(form: HTMLFormElement) {
    setBusy(true); setError("");
    const fields = new FormData(form);
    try {
      const zip = fields.get("zip") as File;
      const folder = (fields.getAll("folder") as File[]).filter(file => /\.(md|txt|pdf|xlsx|csv)$/i.test(file.name));
      const budget = session?.actor?.member ? 2 * 1024 * 1024 : 512 * 1024;
      if (zip.size > budget || folder.reduce((total, file) => total + file.size, 0) > budget) throw new Error("This upload exceeds your project limit.");
      if (folder.length > 100) throw new Error("Choose a folder with up to 100 files.");
      const raw = zip.size ? zip : folder.length ? await folderZip(folder) : null;
      if (!raw) throw new Error("Choose a ZIP or a folder of Markdown, text, PDF, XLSX, or CSV files.");
      const result = await api<Project>("/projects?name=" + encodeURIComponent(String(fields.get("name"))), { method: "POST", body: raw as BodyInit });
      setProjects(previous => [result, ...previous.filter(item => session?.actor?.member && item.id !== result.id)]);
      setProjectId(result.id); setImporting(false);
    } catch (e) { setError(errorText(e)); }
    finally { setBusy(false); }
  }

  if (!session?.actor) return <main className="welcome">
    <span className="brand-icon"><BookOpen size={23} /></span><h1>DocTrail</h1>
    <p>Ask questions about your documents and open the evidence.</p>
    {new URLSearchParams(location.search).has("auth") && <p role="alert">Sign-in could not be completed. Try again.</p>}
    {error && <p role="alert">{error}</p>}
    {session?.auth_enabled && <div className="welcome-actions"><a className="button primary" href="/auth/login">Log in</a><a className="button" href="/auth/login?signup=true">Sign up</a></div>}
    {session ? <button disabled={busy} className="quiet" onClick={() => changeSession("/session/guest")}>Continue as guest</button> : !error && <p role="status">Loading workspace…</p>}
  </main>;

  const canUpdateFiles = session.actor.member && catalog?.project.id === projectId;
  const browsingLatest = canUpdateFiles && version?.number === catalog?.project.revision;
  const previewingLatest = canUpdateFiles && document?.version.number === catalog?.project.revision;

  return <div className="workspace">
    <header className="topbar">
      <div className="brand"><span className="brand-icon"><BookOpen size={19} /></span><strong>DocTrail</strong></div>
      <select aria-label="Project" value={projectId} onChange={e => { setProjectId(e.target.value); closePreview(); setError(""); }}>
        <option value="" disabled>Select a project</option>{projects.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
      </select>
      <span className="saved-version"><GitBranch size={15} /> {catalog ? `${session.actor.member ? "Saved" : "Temporary"} v${catalog.project.revision}` : "No project"}</span>
      <div className="top-actions"><button className="quiet icon" aria-label={`Theme: ${theme}`} title={`Theme: ${theme}`} onClick={() => setTheme(theme === "system" ? "light" : theme === "light" ? "dark" : "system")}><SunMoon size={19} /></button><Avatar actor={session.actor} signOut={() => changeSession("/session/logout")} /></div>
    </header>

    {error && <div className="error" role="alert">{error}<button className="quiet" aria-label="Dismiss error" onClick={() => setError("")}>×</button></div>}
    <div className={`work-area ${document ? "with-preview" : ""}`}>
      <aside className="navigation" aria-label="Project navigation">
        <div className="panel-heading"><h2>Files</h2><button className="quiet icon" aria-label="Import project" onClick={() => setImporting(!importing)}><Plus size={19} /></button></div>
        {importing && <form className="import-form" onSubmit={e => { e.preventDefault(); void upload(e.currentTarget); }}>
          <label>Project name<input name="name" maxLength={100} required /></label>
          <label>ZIP file<input type="file" name="zip" accept=".zip" /></label>
          <label>Or folder<input type="file" name="folder" multiple {...{ webkitdirectory: "" }} /></label>
          <button className="primary" disabled={busy}>{busy ? "Importing…" : "Import"}</button>
        </form>}
        {version && <p className="sidebar-note">Browsing {version.label}</p>}
        {browsingLatest && <button className="sidebar-add" onClick={() => setFileAction({ operation: "add", folder: "" })}><Plus size={15} /> Add file</button>}
        {files.length > 0 ? <FileTree tree={makeTree(files)} active={document?.version.id === version?.id ? document?.id : undefined}
          open={file => void open(file)} update={browsingLatest ? setFileAction : undefined} /> : <p className="sidebar-note">No files open.</p>}
        {catalog?.project.id === projectId && <ChatSidebar key={projectId} chats={chats} selected={chatId}
          creating={creatingChat} error={chatError} create={() => void newChat()} select={selectChat}
          rename={renameChat} remove={removeChat} />}
        <div className="panel-heading history-heading"><h2><History size={16} /> Version history</h2></div>
        <ul className="versions">{catalog?.versions.map(item => <li key={item.id}>
          <button aria-current={version?.id === item.id || undefined} onClick={() => { setVersion(item); closePreview(); }}><span className="chip">{item.label}</span><time dateTime={item.published_at}>{new Date(item.published_at).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}</time>{item.note && <small>{item.note}</small>}</button>
        </li>)}</ul>
      </aside>
      <main className="canvas" aria-busy={loading}>
        {saveResult && <section className="save-result" aria-label="Saved version">
          <h2>Saved {saveResult.version.label}</h2>
          {saveResult.index === "failed" && <p role="alert">Search indexing failed for this version.</p>}
          <div className="dialog-actions">
            {saveResult.index === "failed" && <button disabled={indexing} onClick={() => void retryIndex(saveResult)}>{indexing ? "Indexing…" : "Retry index"}</button>}
            <button onClick={() => setQueryAction({ id: ++actionId.current, versions: [saveResult.version], compare: false })}>Query {saveResult.version.label}</button>
            <button onClick={() => setQueryAction({ id: ++actionId.current, versions: [saveResult.base, saveResult.version], compare: true })}>Compare with base version</button>
            <button className="quiet" aria-label="Dismiss save confirmation" onClick={() => setSaveResult(undefined)}>×</button>
          </div>
        </section>}
        {catalog?.project.id === projectId && chatId && <Query key={chatId} project={projectId} chatId={chatId} versions={catalog.versions}
          action={queryAction} cite={item => void open({ id: item.file_id, path: item.path }, item)}
          updateTitle={title => setChats(previous => previous.map(chat =>
            chat.id === chatId && !chat.named && chat.title === "New chat" ? { ...chat, title, named: true } : chat))} />}
        {catalog && !chatId && <div className="empty">
          <h1>{creatingChat ? "Opening chats…" : "Open a chat"}</h1>
          {!creatingChat && <p>Use New chat in the sidebar to start a conversation.</p>}
        </div>}
        {!catalog && <div className="empty">
          <span className="empty-icon"><MessageSquare size={25} /></span>
          <h1>{loading ? "Opening project…" : "Ask about your documents"}</h1>
          <p>Import a folder or ZIP of Markdown, text, PDF, XLSX, or CSV files to start.</p>
          <button className="primary" onClick={() => setImporting(true)}><Plus size={17} /> Import project</button>
        </div>}
      </main>
      {document && <Preview document={document} citation={citation} close={closePreview}
        update={previewingLatest ? setFileAction : undefined}
        changeTablePage={(sheet, row) => void open(document, citation, { snapshot: document.version.id, sheet, row })}
        askTable={document.table && chatId ? () => {
          const file = JSON.stringify(document.path);
          const sheet = JSON.stringify(document.table!.sheet);
          const target = document.path.toLowerCase().endsWith(".csv") ? file : `the ${sheet} sheet in ${file}`;
          setQueryAction({ id: ++actionId.current, versions: [document.version], compare: false,
            question: `@${document.version.label} Count rows in ${target}.` });
          closePreview();
        } : undefined} />}
      {catalog && canUpdateFiles && fileAction && <FileUpdateDialog action={fileAction} revision={catalog.project.revision}
        notes={session.version_notes_enabled} close={() => setFileAction(undefined)} save={saveFile} refresh={refreshCatalog} />}
    </div>
  </div>;
}
