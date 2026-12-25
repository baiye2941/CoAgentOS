/**
 * CoAgentOS Studio v2 — Multi-turn diagnostic workbench controller.
 *
 * Key engineering invariants:
 * - Zero full-thread innerHTML rebuilds during streaming; turns/steps are keyed by ID
 *   and expanded activity/step states live in Sets so panels never collapse mid-stream.
 * - All SVG chart colors are read from CSS custom properties via getComputedStyle().
 * - All user-controlled text and diff tokens are escaped through esc() before insertion.
 * - All session mutations from SSE streams are guarded by ev.session_id === state.currentSessionId.
 * - New v2 backend fields/endpoints degrade gracefully when absent (older server compatibility).
 */

(() => {
  "use strict";

  // ── Static Topology & Role Metadata ─────────────────────────────────────────
  const DAG_NODES = [
    { id: "user", label: "User", x: 10, y: 92, w: 58, h: 34, role: "user", colorVar: "--role-user" },
    { id: "planner", label: "Planner", x: 88, y: 92, w: 68, h: 34, role: "planner", colorVar: "--role-planner" },
    { id: "t_resource", label: "CPU", x: 182, y: 12, w: 68, h: 32, role: "resource_analyst", colorVar: "--role-resource" },
    { id: "t_disk", label: "Disk", x: 182, y: 58, w: 68, h: 32, role: "storage_analyst", colorVar: "--role-storage" },
    { id: "t_network", label: "Net", x: 182, y: 104, w: 68, h: 32, role: "network_analyst", colorVar: "--role-network" },
    { id: "t_log", label: "Log", x: 182, y: 150, w: 68, h: 32, role: "log_analyst", colorVar: "--role-log" },
    { id: "t_diag", label: "Diagnoser", x: 276, y: 92, w: 78, h: 34, role: "diagnoser", colorVar: "--role-diag" },
    { id: "t_review", label: "Reviewer", x: 376, y: 92, w: 74, h: 34, role: "reviewer", colorVar: "--role-review" },
    { id: "t_report", label: "Reporter", x: 472, y: 92, w: 72, h: 34, role: "reporter", colorVar: "--role-report" },
  ];
  const DAG_EDGES = [
    ["user", "planner"],
    ["planner", "t_resource"], ["planner", "t_disk"], ["planner", "t_network"], ["planner", "t_log"],
    ["t_resource", "t_diag"], ["t_disk", "t_diag"], ["t_network", "t_diag"], ["t_log", "t_diag"],
    ["t_diag", "t_review"], ["t_review", "t_diag"], ["t_review", "t_report"],
  ];

  const ROLE_COLOR_VAR = {
    planner: "--role-planner",
    resource_analyst: "--role-resource",
    storage_analyst: "--role-storage",
    network_analyst: "--role-network",
    log_analyst: "--role-log",
    diagnoser: "--role-diag",
    reviewer: "--role-review",
    reporter: "--role-report",
    studio_context: "--accent-text",
    benchmark: "--accent-text",
    assistant: "--accent-text",
    probe: "--role-storage",
    user: "--role-user",
  };

  const MODAL_TITLES = {
    wizard: "环境与部署向导",
    endpoint: "模型与端点",
    download: "模型库 / HF 搜索",
    env: "环境与自检",
  };

  const COMPLIANCE_ORDER = [
    "compliant_8b",
    "compliant_light",
    "upgrade_9b",
  ];

  const STORAGE_KEYS = {
    theme: "coagent-theme",
    drawerW: "coagent-drawer-w",
    drawerZen: "coagent-drawer-zen",
    sidebarCollapsed: "coagent-sb-collapsed",
    maxParallel: "coagent-max-parallel",
  };

  // ── Application State ───────────────────────────────────────────────────────
  const state = {
    overview: null,
    sessions: [],
    sessionQuery: "",
    renamingSid: null,
    confirmDeleteSid: null,
    confirmDeleteTimer: null,
    currentSessionId: null,
    currentSession: null,

    // Composer options
    compareEnabled: false,
    maxParallel: Number(safeStorageGet(STORAGE_KEYS.maxParallel)) || 4,
    streaming: false,
    activeStreamAbort: null,
    activeStreamSessionId: null,
    streamRafId: null,
    pendingContentMsg: null,

    // Drawer & navigation state
    drawerOpen: false,
    drawerZen: safeStorageGet(STORAGE_KEYS.drawerZen) === "1",
    drawerTab: "diff",
    sidebarCollapsed: safeStorageGet(STORAGE_KEYS.sidebarCollapsed) === "1",

    // Diff viewer state
    selectedDiffPath: null,
    workspacePreview: null, // { path, content, total_lines, language } when viewing non-patch file
    diffMode: "unified", // unified | split
    diffWrap: false,
    sandboxFiles: [],

    // Trace / Efficiency / Report state
    effSrc: "live_direct",
    reportMode: "md",
    lastBundle: null,
    nodeStates: {},
    activeRoleFilter: null,

    // Incremental thread UI memory
    openActivities: new Set(), // message IDs whose <details> is open
    openSteps: new Set(),      // `${msgId}:${stepId}` whose .step-extra is open

    // Logs state
    liveLogs: [],
    logAutoScroll: true,

    // Models / Env cache
    modelsData: null,
    modelsLoaded: false,
    envReport: null,
    envLoaded: false,
    downloadPoller: null,
    sse: null,

    // Command palette
    paletteIndex: 0,
    paletteItems: [],
  };

  const $ = (id) => document.getElementById(id);

  // ── Small Safe Utilities ────────────────────────────────────────────────────
  function safeStorageGet(key) {
    try { return localStorage.getItem(key); } catch (_) { return null; }
  }
  function safeStorageSet(key, val) {
    try { localStorage.setItem(key, val); } catch (_) {}
  }

  /** Escape HTML special chars including single quote to prevent XSS in attributes/text. */
  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  /** Read a CSS custom property value from :root for theme-reactive SVG rendering. */
  function cssVar(name, fallback = "") {
    const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return val || fallback;
  }

  function isMobile() {
    return window.matchMedia("(max-width: 1080px)").matches;
  }

  function formatTime(tsSec) {
    const d = tsSec ? new Date(tsSec * 1000) : new Date();
    if (Number.isNaN(d.getTime())) return "--:--:--";
    const hh = String(d.getHours()).padStart(2, "0");
    const mm = String(d.getMinutes()).padStart(2, "0");
    const ss = String(d.getSeconds()).padStart(2, "0");
    const ms = String(d.getMilliseconds()).padStart(3, "0");
    return `${hh}:${mm}:${ss}.${ms}`;
  }

  /** Typed, dismissible toast notifications (max 3 stacked). */
  function toast(msg, type = "info", ms = 3200) {
    const host = $("toastHost");
    if (!host) return;
    while (host.children.length >= 3) {
      host.firstElementChild.remove();
    }
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.setAttribute("role", type === "error" ? "alert" : "status");
    const text = document.createElement("span");
    text.className = "toast-text";
    text.textContent = String(msg ?? "");
    const close = document.createElement("button");
    close.type = "button";
    close.className = "toast-close";
    close.setAttribute("aria-label", "关闭提示");
    close.textContent = "×";
    close.addEventListener("click", () => el.remove());
    el.append(text, close);
    host.appendChild(el);
    if (ms > 0) setTimeout(() => el.remove(), ms);
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      ...opts,
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        detail = j.detail || j.error || detail;
      } catch (_) {}
      const err = new Error(detail);
      err.status = res.status;
      throw err;
    }
    return res.json();
  }

  async function copyText(text, okLabel = "已复制到剪贴板") {
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(String(text ?? ""));
      } else {
        const ta = document.createElement("textarea");
        ta.value = String(text ?? "");
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      toast(okLabel, "success", 2000);
      return true;
    } catch (err) {
      toast(`复制失败：${err.message}`, "error");
      return false;
    }
  }

  function downloadBlob(content, filename, mime) {
    try {
      const url = URL.createObjectURL(new Blob([content], { type: mime }));
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (err) {
      toast(`导出失败：${err.message}`, "error");
    }
  }

  // ── Upgraded Markdown Renderer ──────────────────────────────────────────────
  function sanitizeHref(raw) {
    const href = String(raw ?? "").trim();
    if (href.startsWith("#")) return href;
    try {
      const u = new URL(href, window.location.origin);
      if (["http:", "https:", "mailto:"].includes(u.protocol)) return u.href;
    } catch (_) {}
    return "";
  }

  function renderInlineMd(raw) {
    // Protect inline code spans first so emphasis/link regexes never mutate code contents.
    const codeTokens = [];
    const withPlaceholders = String(raw ?? "").replace(/`([^`\n]+)`/g, (_, inner) => {
      const idx = codeTokens.length;
      if (/^(?:log|proc|disk|port|tcp):[A-Za-z0-9_:#/.-]+$/.test(inner)) {
        codeTokens.push(`<button type="button" class="ev-link" data-ev="${esc(inner)}">${esc(inner)}</button>`);
      } else {
        codeTokens.push(`<code>${esc(inner)}</code>`);
      }
      return `\u0000CODE${idx}\u0000`;
    });

    let out = esc(withPlaceholders);
    // Safe Markdown links [text](url)
    out = out.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, url) => {
      const safe = sanitizeHref(url);
      if (!safe) return `${label} (${url})`;
      return `<a href="${esc(safe)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
    });
    // Bold & italic
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
    out = out.replace(/(^|[^\w])_([^_\n]+)_(?!\w)/g, "$1<em>$2</em>");
    // Hard soft-break marker (two trailing spaces)
    out = out.replace(/  \n/g, "<br />");

    return out.replace(/\u0000CODE(\d+)\u0000/g, (_, i) => codeTokens[Number(i)] || "");
  }

  function parseTableRow(line) {
    const trimmed = line.trim().replace(/^\|/, "").replace(/\|$/, "");
    return trimmed.split("|").map((c) => c.trim());
  }

  function isTableSeparator(line) {
    const trimmed = line.trim();
    if (!trimmed.includes("|") && !trimmed.includes("-")) return false;
    const cells = parseTableRow(trimmed);
    return cells.length > 0 && cells.every((c) => /^:?-{2,}:?$/.test(c));
  }

  /** Render GFM Markdown safely: fenced code + copy button, tables, nested lists, hr, links, evidence links. */
  function renderMd(md) {
    if (!md) return "";
    const normalized = String(md).replace(/\r\n/g, "\n").replace(/\r/g, "\n");
    const lines = normalized.split("\n");
    const out = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];

      // Fenced code block
      const fenceMatch = line.match(/^```([A-Za-z0-9_+-]*)\s*$/);
      if (fenceMatch) {
        const lang = fenceMatch[1] || "text";
        const body = [];
        i++;
        while (i < lines.length && !/^```\s*$/.test(lines[i])) {
          body.push(lines[i]);
          i++;
        }
        i++; // skip closing fence
        const rawCode = body.join("\n");
        const highlighted = highlightLineBlock(rawCode, lang);
        out.push(
          `<div class="md-code-block">` +
            `<div class="md-code-head"><span>${esc(lang)}</span><button type="button" class="md-code-copy" data-copy-code="1">复制</button></div>` +
            `<pre><code data-raw="${esc(rawCode)}">${highlighted}</code></pre>` +
          `</div>`
        );
        continue;
      }

      // Blank line
      if (!line.trim()) { i++; continue; }

      // Horizontal rule
      if (/^(?:---+|\*\*\*+|___+)\s*$/.test(line.trim())) {
        out.push("<hr />");
        i++;
        continue;
      }

      // Heading
      const hMatch = line.match(/^(#{1,4})\s+(.+)$/);
      if (hMatch) {
        const lvl = hMatch[1].length;
        out.push(`<h${lvl}>${renderInlineMd(hMatch[2])}</h${lvl}>`);
        i++;
        continue;
      }

      // Blockquote (supports multi-line quotes)
      if (/^>\s?/.test(line)) {
        const qLines = [];
        while (i < lines.length && /^>\s?/.test(lines[i])) {
          qLines.push(lines[i].replace(/^>\s?/, ""));
          i++;
        }
        out.push(`<blockquote>${renderInlineMd(qLines.join("  \n"))}</blockquote>`);
        continue;
      }

      // GFM Table
      if (line.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
        const headers = parseTableRow(line);
        const aligns = parseTableRow(lines[i + 1]).map((c) => {
          if (c.startsWith(":") && c.endsWith(":")) return "center";
          if (c.endsWith(":")) return "right";
          return "left";
        });
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
          rows.push(parseTableRow(lines[i]));
          i++;
        }
        const th = headers.map((h, idx) => `<th style="text-align:${aligns[idx] || "left"}">${renderInlineMd(h)}</th>`).join("");
        const trs = rows.map((r) => `<tr>${headers.map((_, idx) => `<td style="text-align:${aligns[idx] || "left"}">${renderInlineMd(r[idx] || "")}</td>`).join("")}</tr>`).join("");
        out.push(`<div class="md-table-wrap"><table class="md-table"><thead><tr>${th}</tr></thead><tbody>${trs}</tbody></table></div>`);
        continue;
      }

      // Unordered / ordered / nested lists
      const listMatch = line.match(/^(\s*)([-*]|\d+\.)\s+(.+)$/);
      if (listMatch) {
        const listLines = [];
        while (i < lines.length) {
          const lm = lines[i].match(/^(\s*)([-*]|\d+\.)\s+(.+)$/);
          if (lm) {
            listLines.push({ indent: lm[1].length, ordered: /\d+\./.test(lm[2]), text: lm[3] });
            i++;
          } else if (listLines.length && /^\s{2,}\S/.test(lines[i]) && !/^```/.test(lines[i].trim())) {
            // Soft continuation belonging to previous list item
            listLines[listLines.length - 1].text += "  \n" + lines[i].trim();
            i++;
          } else {
            break;
          }
        }
        out.push(renderNestedList(listLines));
        continue;
      }

      // Paragraph (accumulate consecutive plain lines respecting two-space soft breaks)
      const pLines = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^```/.test(lines[i]) &&
        !/^#{1,4}\s/.test(lines[i]) &&
        !/^>\s?/.test(lines[i]) &&
        !/^(\s*)([-*]|\d+\.)\s+/.test(lines[i]) &&
        !/^(?:---+|\*\*\*+|___+)\s*$/.test(lines[i].trim()) &&
        !(lines[i].includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1]))
      ) {
        pLines.push(lines[i]);
        i++;
      }
      out.push(`<p>${renderInlineMd(pLines.join("\n"))}</p>`);
    }

    return `<div class="md-view">${out.join("")}</div>`;
  }

  function renderNestedList(items) {
    let html = "";
    const stack = []; // [{ tag, indent }]
    for (const item of items) {
      const tag = item.ordered ? "ol" : "ul";
      while (stack.length && item.indent < stack[stack.length - 1].indent) {
        html += `</li></${stack.pop().tag}>`;
      }
      if (!stack.length || item.indent > stack[stack.length - 1].indent) {
        html += `<${tag}><li>${renderInlineMd(item.text)}`;
        stack.push({ tag, indent: item.indent });
      } else {
        html += `</li><li>${renderInlineMd(item.text)}`;
      }
    }
    while (stack.length) {
      html += `</li></${stack.pop().tag}>`;
    }
    return html;
  }

  // ── Lightweight Safe Syntax Highlighter (for Diff & Code Blocks) ────────────
  function normalizeLang(lang) {
    const l = String(lang || "").toLowerCase();
    if (["yml", "yaml"].includes(l)) return "yaml";
    if (["py", "python"].includes(l)) return "python";
    if (["sh", "bash", "shell", "zsh"].includes(l)) return "bash";
    if (["ini", "conf", "service", "systemd", "cfg", "toml"].includes(l)) return "ini";
    if (["json", "jsonl"].includes(l)) return "json";
    if (["js", "javascript", "mjs", "ts", "typescript"].includes(l)) return "js";
    return "text";
  }

  /** Tokenize one line safely into HTML-escaped spans using CSS token vars. */
  function highlightLine(rawLine, lang) {
    const text = String(rawLine ?? "");
    const norm = normalizeLang(lang);
    if (norm === "text" || !text) return esc(text);

    // Full-line comments for hash-comment languages
    if ((norm === "yaml" || norm === "python" || norm === "bash" || norm === "ini") && /^\s*#/.test(text)) {
      return `<span class="syn-cmt">${esc(text)}</span>`;
    }
    if (norm === "ini" && /^\s*\[[^\]]+\]\s*$/.test(text)) {
      return `<span class="syn-kw">${esc(text)}</span>`;
    }
    if (norm === "ini" && /^\s*[A-Za-z0-9_.-]+\s*=/.test(text)) {
      const idx = text.indexOf("=");
      return `<span class="syn-key">${esc(text.slice(0, idx))}</span>=<span class="syn-str">${esc(text.slice(idx + 1))}</span>`;
    }

    const patterns = {
      yaml: /(\s#.*$)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(^\s*[A-Za-z0-9_./-]+(?=\s*:))|\b(true|false|null|yes|no)\b|\b(\d+(?:\.\d+)?)\b/gm,
      json: /("(?:\\.|[^"\\])*"(?=\s*:))|("(?:\\.|[^"\\])*")|\b(true|false|null)\b|(-?\b\d+(?:\.\d+)?\b)/gm,
      python: /(#.*$)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|\b(def|class|return|if|elif|else|for|while|try|except|finally|with|as|import|from|pass|break|continue|True|False|None|and|or|not|in|is|raise|yield|lambda|async|await)\b|\b(\d+(?:\.\d+)?)\b/gm,
      bash: /(\s#.*$|^#.*$)|("(?:\\.|[^"\\])*"|'[^']*')|(\$\{?[A-Za-z_][A-Za-z0-9_]*\}?)|\b(if|then|else|elif|fi|for|do|done|while|case|esac|in|set|export|local|return|exit|printf|echo|bash|test)\b|(\s--?[A-Za-z0-9-]+)\b/gm,
      js: /(\/\/.*$)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`[^`]*`)|\b(const|let|var|function|return|if|else|for|while|try|catch|finally|async|await|class|new|true|false|null|undefined|export|import|from)\b|\b(\d+(?:\.\d+)?)\b/gm,
      ini: /(#.*$)|("(?:\\.|[^"\\])*"|'[^']*')|\b(\d+(?:\.\d+)?[smhdKMG%]?)\b/gm,
    };
    const re = patterns[norm];
    if (!re) return esc(text);

    let out = "";
    let last = 0;
    let m;
    while ((m = re.exec(text)) !== null) {
      if (m.index > last) out += esc(text.slice(last, m.index));
      const full = m[0];
      let cls = "syn-str";
      if (norm === "yaml") cls = m[1] ? "syn-cmt" : m[2] ? "syn-str" : m[3] ? "syn-key" : m[4] ? "syn-kw" : "syn-num";
      else if (norm === "json") cls = m[1] ? "syn-key" : m[2] ? "syn-str" : m[3] ? "syn-kw" : "syn-num";
      else if (norm === "python") cls = m[1] ? "syn-cmt" : m[2] ? "syn-str" : m[3] ? "syn-kw" : "syn-num";
      else if (norm === "bash") cls = m[1] ? "syn-cmt" : m[2] ? "syn-str" : m[3] ? "syn-fn" : m[4] ? "syn-kw" : "syn-flag";
      else if (norm === "js") cls = m[1] ? "syn-cmt" : m[2] ? "syn-str" : m[3] ? "syn-kw" : "syn-num";
      else if (norm === "ini") cls = m[1] ? "syn-cmt" : m[2] ? "syn-str" : "syn-num";
      out += `<span class="${cls}">${esc(full)}</span>`;
      last = m.index + full.length;
      if (full.length === 0) re.lastIndex++;
    }
    if (last < text.length) out += esc(text.slice(last));
    return out;
  }

  function highlightLineBlock(raw, lang) {
    return String(raw ?? "").split("\n").map((l) => highlightLine(l, lang)).join("\n");
  }

  // Delegate evidence links & code copy buttons once on both chat and report containers.
  function bindRichContentDelegation(container) {
    if (!container || container.dataset.delegated === "1") return;
    container.dataset.delegated = "1";
    container.addEventListener("click", (e) => {
      const evBtn = e.target.closest(".ev-link");
      if (evBtn) {
        const ev = evBtn.dataset.ev;
        if (ev) sendPrompt(`解释证据 ${ev} 的具体数值、来源与影响`);
        return;
      }
      const copyBtn = e.target.closest(".md-code-copy");
      if (copyBtn) {
        const block = copyBtn.closest(".md-code-block");
        const codeEl = block?.querySelector("code");
        if (codeEl) {
          copyText(codeEl.dataset.raw ?? codeEl.textContent ?? "", "已复制代码块").then((ok) => {
            if (ok) {
              const prev = copyBtn.textContent;
              copyBtn.textContent = "已复制";
              setTimeout(() => { copyBtn.textContent = prev; }, 1400);
            }
          });
        }
      }
    });
  }

  // ── Shell / Layout / Resizer / Smart Scroll ─────────────────────────────────
  function updateBackdrop() {
    const scrim = $("backdropScrim");
    if (!scrim) return;
    const show = isMobile() && (state.drawerOpen || !state.sidebarCollapsed);
    scrim.classList.toggle("hidden", !show);
  }

  function updateDrawerToggleLabel() {
    const label = $("drawerToggleLabel");
    if (!label) return;
    const diffs = (state.currentSession?.latest_diffs || []).length;
    if (state.drawerOpen) {
      const tabNames = { diff: diffs ? `变更 (${diffs})` : "变更", trace: "轨迹", report: "报告", logs: "日志" };
      label.textContent = tabNames[state.drawerTab] || "审查面板";
    } else {
      label.textContent = diffs > 0 ? `变更 (${diffs})` : "审查面板";
    }
    $("drawerToggleBtn")?.setAttribute("aria-expanded", String(state.drawerOpen));
    $("drawerToggleBtn")?.classList.toggle("active", state.drawerOpen);
  }

  function setDrawer(open, tab) {
    state.drawerOpen = Boolean(open);
    if (isMobile() && state.drawerOpen) {
      state.sidebarCollapsed = true;
      $("appShell").classList.add("sb-collapsed");
      $("expandSidebarBtn").classList.remove("hidden");
    }
    $("appShell").classList.toggle("drawer-open", state.drawerOpen);
    $("appShell").classList.toggle("drawer-zen", state.drawerOpen && state.drawerZen);
    if (tab) switchDrawerTab(tab);
    else updateDrawerToggleLabel();
    updateBackdrop();
  }

  function toggleDrawerZen() {
    state.drawerZen = !state.drawerZen;
    safeStorageSet(STORAGE_KEYS.drawerZen, state.drawerZen ? "1" : "0");
    $("expandDrawerBtn")?.setAttribute("aria-pressed", String(state.drawerZen));
    $("appShell").classList.toggle("drawer-zen", state.drawerOpen && state.drawerZen);
    if (state.drawerTab === "trace") { renderDag(); renderEfficiency(); }
  }

  function switchDrawerTab(tab) {
    state.drawerTab = tab;
    document.querySelectorAll(".dr-tab").forEach((b) => {
      const active = b.dataset.dtab === tab;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    ["diff", "trace", "report", "logs"].forEach((t) => {
      $(`dtab-${t}`)?.classList.toggle("hidden", t !== tab);
    });
    if (tab === "trace") { renderDag(); renderEfficiency(); renderMatrix(); renderGuardrailMatrix(); renderContextMetrics(); renderChartsGallery(); }
    if (tab === "diff") { renderDiffDrawer(); loadSandbox(); }
    if (tab === "report") renderReportDrawer();
    if (tab === "logs") renderLogsTab(true);
    updateDrawerToggleLabel();
  }

  function toggleSidebar(collapse) {
    state.sidebarCollapsed = Boolean(collapse);
    if (!isMobile()) safeStorageSet(STORAGE_KEYS.sidebarCollapsed, state.sidebarCollapsed ? "1" : "0");
    if (isMobile() && !state.sidebarCollapsed) {
      state.drawerOpen = false;
      $("appShell").classList.remove("drawer-open", "drawer-zen");
    }
    $("appShell").classList.toggle("sb-collapsed", state.sidebarCollapsed);
    $("expandSidebarBtn").classList.toggle("hidden", !state.sidebarCollapsed);
    updateBackdrop();
  }

  function initDrawerResizer() {
    const handle = $("drawerResizer");
    if (!handle) return;
    let dragging = false;

    const applyWidth = (w) => {
      const clamped = Math.max(400, Math.min(780, Math.round(w)));
      document.documentElement.style.setProperty("--drawer-w", `${clamped}px`);
      return clamped;
    };

    handle.addEventListener("pointerdown", (e) => {
      if (isMobile() || state.drawerZen) return;
      dragging = true;
      $("appShell").classList.add("resizing");
      handle.setPointerCapture?.(e.pointerId);
      e.preventDefault();
    });
    window.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const w = applyWidth(window.innerWidth - e.clientX);
      safeStorageSet(STORAGE_KEYS.drawerW, String(w));
    });
    window.addEventListener("pointerup", () => {
      if (!dragging) return;
      dragging = false;
      $("appShell").classList.remove("resizing");
    });
    handle.addEventListener("keydown", (e) => {
      const cur = parseInt(getComputedStyle(document.documentElement).getPropertyValue("--drawer-w"), 10) || 480;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        safeStorageSet(STORAGE_KEYS.drawerW, String(applyWidth(cur + 24)));
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        safeStorageSet(STORAGE_KEYS.drawerW, String(applyWidth(cur - 24)));
      }
    });
  }

  function initComposerResizeObserver() {
    const wrap = $("composerWrap");
    if (!wrap || typeof ResizeObserver === "undefined") return;
    const sync = () => {
      const h = Math.ceil(wrap.getBoundingClientRect().height);
      if (h > 40) document.documentElement.style.setProperty("--composer-h", `${h}px`);
    };
    const ro = new ResizeObserver(sync);
    ro.observe(wrap);
    sync();
  }

  function isNearBottom() {
    const sc = $("threadScroll");
    if (!sc) return true;
    return sc.scrollHeight - sc.scrollTop - sc.clientHeight <= 80;
  }

  function scrollThreadToBottom(force = false) {
    const sc = $("threadScroll");
    if (!sc) return;
    if (force || isNearBottom()) {
      sc.scrollTop = sc.scrollHeight;
      $("scrollBottomBtn")?.classList.add("hidden");
    } else {
      $("scrollBottomBtn")?.classList.remove("hidden");
    }
  }

  function updateContextPill() {
    const isMock = $("modeSelect").value === "replay_mock";
    const modeTxt = isMock ? "回放" : "AIOS";
    const sc = (state.overview?.scenarios || []).find((x) => x.id === $("scenarioSelect").value);
    $("contextPillText").textContent = `${modeTxt} · ${sc?.short || "组合故障"} · ${state.maxParallel}×`;
    $("modeDot").className = `dot ${isMock ? "warn" : "ok"}`;
    $("modeDot").title = isMock ? "模拟回放模式（无 GPU）" : "真实 AIOS 内核模式";
    $("composerHint").textContent = isMock
      ? "回放模拟仅用于验证流程与交互，非真实 GPU 性能 · 补丁默认仅预览，不修改宿主机"
      : "已切换至真实 AIOS 内核模式 · 建议先在「模型与设置」完成三层链路体检";
    document.querySelectorAll("#parallelSegGroup .seg").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.par) === state.maxParallel);
    });
    updateWelcomeStatus();
  }

  function updateWelcomeStatus() {
    const el = $("welcomeStatusLine");
    if (!el) return;
    const model = $("modelChipLabel").textContent || "—";
    const isMock = $("modeSelect").value === "replay_mock";
    const catalog = state.modelsData?.catalog?.models || [];
    const matched = catalog.find((m) => m.served_name === model || m.id === model);
    const comp = matched?.compliance_label ? ` · ${matched.compliance_label}` : "";
    el.textContent = `${isMock ? "模拟回放" : "真机 AIOS"} · 模型 ${model}${comp}`;
  }

  // ── Session Management (Search, Date Grouping, Inline Rename, 2-Click Delete) ─
  function getSessionDateGroup(s) {
    const raw = s.updated_at || s.created_at || s.ts;
    let d = null;
    if (typeof raw === "number") d = new Date(raw > 1e12 ? raw : raw * 1000);
    else if (raw) d = new Date(raw);
    if (!d || Number.isNaN(d.getTime())) return "更早";
    const now = new Date();
    const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    const startYesterday = startToday - 86400000;
    const t = d.getTime();
    if (t >= startToday) return "今天";
    if (t >= startYesterday) return "昨天";
    return "更早";
  }

  async function loadSessions() {
    try {
      const data = await api("/api/sessions");
      state.sessions = data.items || [];
      renderSessionList();
    } catch (err) {
      toast(`加载会话列表失败：${err.message}`, "error");
    }
  }

  function renderSessionList() {
    const el = $("sessionList");
    const q = state.sessionQuery.trim().toLowerCase();
    const items = q
      ? state.sessions.filter((s) => String(s.title || "新任务").toLowerCase().includes(q))
      : state.sessions;

    if (!items.length) {
      el.innerHTML = `<div class="empty-muted">${q ? "未找到匹配会话" : "暂无历史会话"}</div>`;
      return;
    }

    const groups = { "今天": [], "昨天": [], "更早": [] };
    for (const s of items) groups[getSessionDateGroup(s)].push(s);

    const html = [];
    for (const label of ["今天", "昨天", "更早"]) {
      if (!groups[label].length) continue;
      html.push(`<div class="session-group-label">${label}</div>`);
      for (const s of groups[label]) {
        const isActive = s.id === state.currentSessionId;
        const isRenaming = s.id === state.renamingSid;
        const isConfirm = s.id === state.confirmDeleteSid;
        const statusCls = s.status === "running" ? "running" : s.status === "error" ? "err" : s.status === "done" ? "done" : "";
        html.push(
          `<div class="session-item ${isActive ? "active" : ""} ${isConfirm ? "confirming-del" : ""}" role="listitem" data-sid="${esc(s.id)}">` +
            `<span class="dot ${statusCls}"></span>` +
            (isRenaming
              ? `<input class="session-rename-input" type="text" data-rename-input="${esc(s.id)}" value="${esc(s.title || "新任务")}" />`
              : `<span class="s-title" title="${esc(s.title || "新任务")}">${esc(s.title || "新任务")}</span>`) +
            `<span class="s-actions">` +
              (isRenaming
                ? ""
                : `<button type="button" class="s-act-btn" data-rename="${esc(s.id)}" title="重命名" aria-label="重命名">✎</button>` +
                  `<button type="button" class="s-act-btn ${isConfirm ? "confirm" : ""}" data-del="${esc(s.id)}" title="${isConfirm ? "再次点击确认删除" : "删除会话"}" aria-label="删除会话">${isConfirm ? "确认?" : "×"}</button>`) +
            `</span>` +
          `</div>`
        );
      }
    }
    el.innerHTML = html.join("");

    // Focus active rename input if present
    if (state.renamingSid) {
      const inp = el.querySelector(`[data-rename-input="${CSS.escape(state.renamingSid)}"]`);
      if (inp) {
        inp.focus();
        inp.select();
        const finish = async (save) => {
          const sid = state.renamingSid;
          const nextTitle = inp.value.trim();
          state.renamingSid = null;
          if (save && nextTitle && sid) await renameSession(sid, nextTitle);
          renderSessionList();
        };
        inp.addEventListener("keydown", (e) => {
          if (e.key === "Enter") { e.preventDefault(); finish(true); }
          if (e.key === "Escape") { e.preventDefault(); finish(false); }
        });
        inp.addEventListener("blur", () => finish(true), { once: true });
      }
    }

    el.querySelectorAll(".session-item").forEach((row) => {
      row.addEventListener("click", (e) => {
        if (e.target.closest(".s-act-btn") || e.target.closest(".session-rename-input")) return;
        openSession(row.dataset.sid);
        if (isMobile()) toggleSidebar(true);
      });
      row.addEventListener("dblclick", (e) => {
        if (e.target.closest(".s-act-btn")) return;
        state.renamingSid = row.dataset.sid;
        renderSessionList();
      });
    });
    el.querySelectorAll("[data-rename]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        state.renamingSid = btn.dataset.rename;
        renderSessionList();
      });
    });
    el.querySelectorAll("[data-del]").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const sid = btn.dataset.del;
        if (state.confirmDeleteSid !== sid) {
          state.confirmDeleteSid = sid;
          clearTimeout(state.confirmDeleteTimer);
          state.confirmDeleteTimer = setTimeout(() => {
            if (state.confirmDeleteSid === sid) { state.confirmDeleteSid = null; renderSessionList(); }
          }, 3000);
          renderSessionList();
          return;
        }
        clearTimeout(state.confirmDeleteTimer);
        state.confirmDeleteSid = null;
        await deleteSession(sid);
      });
    });
  }

  async function renameSession(sid, title) {
    try {
      await api(`/api/sessions/${encodeURIComponent(sid)}`, {
        method: "PATCH",
        body: JSON.stringify({ title }),
      });
      const local = state.sessions.find((s) => s.id === sid);
      if (local) local.title = title;
      if (state.currentSessionId === sid && state.currentSession) {
        state.currentSession.title = title;
        $("sessionTitle").textContent = title;
      }
      toast("已重命名会话", "success", 1800);
    } catch (err) {
      if (err.status === 404 || err.status === 405) {
        const local = state.sessions.find((s) => s.id === sid);
        if (local) local.title = title;
        if (state.currentSessionId === sid && state.currentSession) {
          state.currentSession.title = title;
          $("sessionTitle").textContent = title;
        }
        toast("后端暂未提供 PATCH 接口，已仅在当前视图更新标题", "warn");
      } else {
        toast(`重命名失败：${err.message}`, "error");
      }
    }
  }

  function resetStaleSessionViews() {
    state.lastBundle = null;
    state.selectedDiffPath = null;
    state.workspacePreview = null;
    state.nodeStates = {};
    state.activeRoleFilter = null;
    state.openActivities.clear();
    state.openSteps.clear();
    $("backToPatchBar")?.classList.add("hidden");
    $("sandboxVerifyBanner")?.classList.add("hidden");
    $("dagFilterPill")?.classList.add("hidden");
    $("messages").innerHTML = "";
    renderDiffDrawer();
    renderReportDrawer();
    renderDag();
    renderEfficiency();
    updateDrawerToggleLabel();
  }

  async function deleteSession(sid) {
    try {
      await api(`/api/sessions/${encodeURIComponent(sid)}`, { method: "DELETE" });
      if (state.currentSessionId === sid) {
        abortActiveStream(false);
        state.currentSessionId = null;
        state.currentSession = null;
        resetStaleSessionViews();
        syncWelcomeAndTitle();
      }
      await loadSessions();
      toast("会话已删除", "success", 2000);
    } catch (err) {
      toast(`删除失败：${err.message}`, "error");
    }
  }

  async function createNewSession() {
    try {
      abortActiveStream(false);
      const s = await api("/api/sessions", {
        method: "POST",
        body: JSON.stringify({
          title: "新诊断会话",
          scenario: $("scenarioSelect").value || "composed",
          mode: $("modeSelect").value || "replay_mock",
        }),
      });
      state.currentSessionId = s.id;
      state.currentSession = s;
      resetStaleSessionViews();
      await loadSessions();
      syncWelcomeAndTitle();
      $("composerInput").focus();
      return s;
    } catch (err) {
      toast(`新建会话失败：${err.message}`, "error");
      return null;
    }
  }

  async function openSession(sid) {
    try {
      abortActiveStream(false);
      const s = await api(`/api/sessions/${encodeURIComponent(sid)}`);
      resetStaleSessionViews();
      state.currentSessionId = s.id;
      state.currentSession = s;
      state.selectedDiffPath = (s.latest_diffs || [])[0]?.path || null;
      if (s.scenario && [...$("scenarioSelect").options].some((o) => o.value === s.scenario)) {
        $("scenarioSelect").value = s.scenario;
      }
      if (s.mode) $("modeSelect").value = s.mode;
      updateContextPill();
      if (s.last_bundle_id) {
        try {
          state.lastBundle = await api(`/api/runs/${encodeURIComponent(s.last_bundle_id)}`);
          if (state.lastBundle?.efficiency) state.effSrc = "latest";
        } catch (_) {
          state.lastBundle = null;
        }
      }
      renderSessionList();
      renderAllMessages();
      renderDiffDrawer();
      renderReportDrawer();
      renderDag();
      renderEfficiency();
      updateDrawerToggleLabel();
      scrollThreadToBottom(true);
    } catch (err) {
      toast(`打开会话失败：${err.message}`, "error");
    }
  }

  // ── Incremental Keyed Message & Step Rendering ──────────────────────────────
  function syncWelcomeAndTitle() {
    const msgs = state.currentSession?.messages || [];
    $("sessionTitle").textContent = state.currentSession?.title || "新任务";
    $("welcomeView").classList.toggle("hidden", msgs.length > 0);
    $("diffCount").textContent = String((state.currentSession?.latest_diffs || []).length);
    updateDrawerToggleLabel();
  }

  function stepMatchesFilter(st) {
    if (!state.activeRoleFilter) return true;
    const role = String(st.agent || st.kind || "");
    if (role === state.activeRoleFilter) return true;
    if (state.activeRoleFilter === "resource_analyst" && role.includes("resource")) return true;
    if (state.activeRoleFilter === "storage_analyst" && role.includes("disk")) return true;
    if (state.activeRoleFilter === "network_analyst" && role.includes("net")) return true;
    if (state.activeRoleFilter === "log_analyst" && role.includes("log")) return true;
    return false;
  }

  function buildStepElement(msgId, st, idx) {
    const sid = String(st.id || `s-${idx}`);
    const key = `${msgId}:${sid}`;
    const isOpen = state.openSteps.has(key);
    const status = st.status === "done" || st.status === "ok" ? "done" : st.status === "failed" ? "failed" : st.status === "warn" ? "warn" : "running";
    const icon = status === "done" ? "✓" : status === "failed" ? "✕" : status === "warn" ? "!" : "◌";
    const role = String(st.agent || st.kind || "studio");
    const roleColor = cssVar(ROLE_COLOR_VAR[role] || "--text-3");
    const hasExtra = Boolean(st.think || st.detail);

    const wrap = document.createElement("div");
    wrap.className = `step-item${stepMatchesFilter(st) ? "" : " filtered-out"}`;
    wrap.dataset.stepId = sid;
    wrap.dataset.agent = role;

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "step-line";
    btn.setAttribute("aria-expanded", String(isOpen));
    btn.innerHTML =
      `<span class="step-icon ${status}">${icon}</span>` +
      `<span class="step-role"><span class="role-dot" style="background:${esc(roleColor)}"></span>${esc(role)}</span>` +
      `<span class="step-title">${esc(st.title || "")}</span>` +
      (st.latency_ms != null ? `<span class="step-lat">${Number(st.latency_ms).toFixed(0)}ms</span>` : "");

    wrap.appendChild(btn);

    if (hasExtra) {
      const extra = document.createElement("div");
      extra.className = `step-extra${isOpen ? "" : " hidden"}`;
      extra.innerHTML =
        (st.think ? `<div class="think-note">${esc(st.think)}</div>` : "") +
        (st.detail ? `<div class="step-json">${esc(st.detail)}</div>` : "");
      wrap.appendChild(extra);
      btn.addEventListener("click", () => {
        const willOpen = extra.classList.contains("hidden");
        extra.classList.toggle("hidden", !willOpen);
        btn.setAttribute("aria-expanded", String(willOpen));
        if (willOpen) state.openSteps.add(key);
        else state.openSteps.delete(key);
      });
    }
    return wrap;
  }

  function renderDiffSummaryCard(diffs) {
    if (!diffs?.length) return "";
    const addSum = diffs.reduce((a, d) => a + (d.added || 0), 0);
    const delSum = diffs.reduce((a, d) => a + (d.removed || 0), 0);
    return (
      `<div class="diff-card">` +
        `<div class="diff-card-head">` +
          `<span><strong>${diffs.length} 个建议变更</strong> <span class="d-add">+${addSum}</span> <span class="d-del">-${delSum}</span></span>` +
          `<span class="badge warn">未修改宿主机</span>` +
        `</div>` +
        diffs.map((d) => {
          const srcLabel = d.source === "llm" ? "LLM" : d.source === "template" ? "模板" : "";
          return (
            `<button type="button" class="diff-card-row" data-diff-path="${esc(d.path)}">` +
              `<span class="mono-sm" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(d.path)}</span>` +
              `<span class="file-row-meta">` +
                (d.synthetic ? `<span class="badge warn">示例</span>` : "") +
                (srcLabel ? `<span class="badge neutral">${srcLabel}</span>` : "") +
                (d.applied ? `<span class="badge pass">已写入沙盒</span>` : "") +
                `<span class="d-add">+${d.added || 0}</span><span class="d-del">-${d.removed || 0}</span>` +
              `</span>` +
            `</button>`
          );
        }).join("") +
      `</div>`
    );
  }

  function activitySummaryText(m) {
    const steps = m.steps || [];
    if (m._live) return `正在协同执行… (${steps.length} 个步骤)`;
    const dur = m.meta?.duration_ms != null ? ` · ${(Number(m.meta.duration_ms) / 1000).toFixed(2)}s` : "";
    return `思考与执行 · ${steps.length} 个步骤${dur}${m.simulated ? " · 回放模拟" : ""}`;
  }

  function buildTurnElement(m, isLast) {
    const mid = String(m.id || `m-${Math.random().toString(36).slice(2, 8)}`);
    const root = document.createElement("div");
    root.dataset.mid = mid;

    if (m.role === "user") {
      root.className = "msg-user";
      const bubble = document.createElement("div");
      bubble.className = "bubble";
      bubble.textContent = m.content || "";
      root.appendChild(bubble);
      return root;
    }

    root.className = "msg-assistant";
    const metaRow = document.createElement("div");
    metaRow.className = "ast-meta-row";
    metaRow.innerHTML =
      `<span class="ast-avatar">C</span><strong>CoAgentOS</strong>` +
      (m.simulated ? `<span class="badge warn">模拟</span>` : `<span class="badge pass">真机</span>`) +
      (m.meta?.audit_total ? `<span class="badge ${m.meta.audit_pass === m.meta.audit_total ? "pass" : "fail"}">审计 ${m.meta.audit_pass}/${m.meta.audit_total}</span>` : "");
    root.appendChild(metaRow);

    // Honest probe warning banner if live_aios silently fell back to replay
    const warnSlot = document.createElement("div");
    warnSlot.className = "probe-warn-slot";
    if (m.meta?.probe_warning) {
      warnSlot.innerHTML = `<div class="probe-warning-banner" role="alert"><span>⚠</span><span>${esc(m.meta.probe_warning)}</span></div>`;
    }
    root.appendChild(warnSlot);

    // Collapsible activity box (tracked in state.openActivities)
    const steps = m.steps || [];
    const hasActivity = Boolean(steps.length || m.thinking || m._live);
    if (hasActivity) {
      const details = document.createElement("details");
      details.className = "activity-box";
      const shouldOpen = state.openActivities.has(mid) || Boolean(m._live);
      if (shouldOpen) details.open = true;

      const summary = document.createElement("summary");
      summary.innerHTML =
        `<span class="dot ${m._live ? "running" : "done"}"></span>` +
        `<span class="activity-sum-text">${esc(activitySummaryText(m))}</span>` +
        `<span class="caret">▾</span>`;
      details.appendChild(summary);

      const stepBox = document.createElement("div");
      stepBox.className = "activity-steps";
      steps.forEach((st, idx) => stepBox.appendChild(buildStepElement(mid, st, idx)));
      if (m._thinkingDelta) {
        const td = document.createElement("div");
        td.className = "think-note stream-delta-thinking";
        td.textContent = m._thinkingDelta;
        stepBox.appendChild(td);
      } else if (!steps.length && m.thinking) {
        const td = document.createElement("div");
        td.className = "think-note stream-delta-thinking";
        td.textContent = m.thinking;
        stepBox.appendChild(td);
      }
      details.appendChild(stepBox);

      details.addEventListener("toggle", () => {
        if (details.open) state.openActivities.add(mid);
        else state.openActivities.delete(mid);
      });
      root.appendChild(details);
    }

    const bodySlot = document.createElement("div");
    bodySlot.className = "msg-body-slot";
    if (m.content) bodySlot.innerHTML = renderMd(m.content);
    root.appendChild(bodySlot);

    if (m.meta?.speedup) {
      const cmp = document.createElement("div");
      cmp.className = "cmp-bar";
      cmp.innerHTML =
        `<span>本次串/并行对比：加速比 <strong>${esc(m.meta.speedup)}×</strong> · 耗时${m.meta.reduction_pct >= 0 ? "减少" : "增加"} <strong>${Math.abs(Number(m.meta.reduction_pct)).toFixed(1)}%</strong>${m.simulated ? "（模拟）" : ""}</span>` +
        `<button type="button" class="link-btn" data-open-trace="1">查看甘特图</button>`;
      cmp.querySelector("[data-open-trace]")?.addEventListener("click", () => setDrawer(true, "trace"));
      root.appendChild(cmp);
    }

    const diffSlot = document.createElement("div");
    diffSlot.className = "msg-diffs-slot";
    if (m.diffs?.length) {
      diffSlot.innerHTML = renderDiffSummaryCard(m.diffs);
      diffSlot.querySelectorAll("[data-diff-path]").forEach((row) => {
        row.addEventListener("click", () => {
          state.workspacePreview = null;
          state.selectedDiffPath = row.dataset.diffPath;
          setDrawer(true, "diff");
        });
      });
    }
    root.appendChild(diffSlot);

    if (isLast && (m.suggestions || []).length && !m._live) {
      const sugg = document.createElement("div");
      sugg.className = "suggestions";
      sugg.innerHTML = m.suggestions.map((s) => `<button type="button" class="sugg-chip" data-sugg="${esc(s)}">${esc(s)}</button>`).join("");
      sugg.querySelectorAll("[data-sugg]").forEach((b) => {
        b.addEventListener("click", () => sendPrompt(b.dataset.sugg));
      });
      root.appendChild(sugg);
    }

    return root;
  }

  /** Full render used only on session switch / initial load / apply-patch reconciliation. */
  function renderAllMessages() {
    syncWelcomeAndTitle();
    const box = $("messages");
    const msgs = state.currentSession?.messages || [];
    box.innerHTML = "";
    msgs.forEach((m, i) => {
      box.appendChild(buildTurnElement(m, i === msgs.length - 1));
    });
  }

  /** Incremental step append — NEVER destroys open <details> or other turns! */
  function appendStepToTurn(msg, step) {
    const mid = String(msg.id);
    const turnEl = $("messages").querySelector(`[data-mid="${CSS.escape(mid)}"]`);
    if (!turnEl) {
      $("messages").appendChild(buildTurnElement(msg, true));
      scrollThreadToBottom();
      return;
    }
    const stepBox = turnEl.querySelector(".activity-steps");
    if (!stepBox) {
      const replaced = buildTurnElement(msg, true);
      turnEl.replaceWith(replaced);
      scrollThreadToBottom();
      return;
    }
    const existing = step.id ? stepBox.querySelector(`[data-step-id="${CSS.escape(String(step.id))}"]`) : null;
    const node = buildStepElement(mid, step, msg.steps.length - 1);
    if (existing) existing.replaceWith(node);
    else stepBox.appendChild(node);
    const sumText = turnEl.querySelector(".activity-sum-text");
    if (sumText) sumText.textContent = activitySummaryText(msg);
    scrollThreadToBottom();
  }

  function updateThinkingDeltaInTurn(msg) {
    const mid = String(msg.id);
    const turnEl = $("messages").querySelector(`[data-mid="${CSS.escape(mid)}"]`);
    const stepBox = turnEl?.querySelector(".activity-steps");
    if (!stepBox) return;
    let td = stepBox.querySelector(".stream-delta-thinking");
    if (!td) {
      td = document.createElement("div");
      td.className = "think-note stream-delta-thinking";
      stepBox.appendChild(td);
    }
    td.textContent = msg._thinkingDelta || msg.thinking || "";
    scrollThreadToBottom();
  }

  function scheduleContentDeltaRender(msg) {
    state.pendingContentMsg = msg;
    if (state.streamRafId != null) return;
    state.streamRafId = requestAnimationFrame(() => {
      state.streamRafId = null;
      const target = state.pendingContentMsg;
      state.pendingContentMsg = null;
      if (!target) return;
      const turnEl = $("messages").querySelector(`[data-mid="${CSS.escape(String(target.id))}"]`);
      const bodySlot = turnEl?.querySelector(".msg-body-slot");
      if (bodySlot) {
        bodySlot.innerHTML = renderMd(target.content || "");
        scrollThreadToBottom();
      }
    });
  }

  function replaceSingleTurn(oldId, msg, isLast) {
    const box = $("messages");
    const oldEl = box.querySelector(`[data-mid="${CSS.escape(String(oldId))}"]`);
    // Carry over open-activity preference if assistant_start replaced tmp ID
    if (oldId !== msg.id && state.openActivities.has(String(oldId))) {
      state.openActivities.add(String(msg.id));
    }
    const nextEl = buildTurnElement(msg, isLast);
    if (oldEl) oldEl.replaceWith(nextEl);
    else box.appendChild(nextEl);
  }

  function applyStepRoleFilter() {
    $("messages").querySelectorAll(".step-item").forEach((el) => {
      const dummy = { agent: el.dataset.agent };
      el.classList.toggle("filtered-out", !stepMatchesFilter(dummy));
    });
    const pill = $("dagFilterPill");
    if (state.activeRoleFilter) {
      pill.classList.remove("hidden");
      $("dagFilterText").textContent = `仅显示角色步骤：${state.activeRoleFilter}`;
    } else {
      pill.classList.add("hidden");
    }
  }

  // ── Streaming Send / Cancel (Hardened SSE Parser) ───────────────────────────
  function setSendButtonStreaming(streaming) {
    state.streaming = streaming;
    const btn = $("sendBtn");
    btn.classList.toggle("stop-mode", streaming);
    btn.querySelector(".icon-send")?.classList.toggle("hidden", streaming);
    btn.querySelector(".icon-stop")?.classList.toggle("hidden", !streaming);
    btn.title = streaming ? "停止生成 (POST /cancel)" : "发送 (Enter)";
    btn.setAttribute("aria-label", streaming ? "停止生成" : "发送");
  }

  async function abortActiveStream(notifyBackend = true) {
    const sid = state.activeStreamSessionId || state.currentSessionId;
    if (state.activeStreamAbort) {
      state.activeStreamAbort.abort();
      state.activeStreamAbort = null;
    }
    state.activeStreamSessionId = null;
    setSendButtonStreaming(false);
    if (notifyBackend && sid) {
      try {
        await api(`/api/sessions/${encodeURIComponent(sid)}/cancel`, { method: "POST" });
        toast("已请求停止当前生成", "info", 2000);
      } catch (err) {
        if (err.status !== 404 && err.status !== 405) {
          toast(`取消请求失败：${err.message}`, "warn");
        }
      }
    }
  }

  function parseSseChunk(chunk) {
    const dataLines = [];
    for (const line of chunk.split("\n")) {
      if (!line || line.startsWith(":")) continue; // ignore comments/keepalives
      if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).replace(/^ /, ""));
      }
    }
    if (!dataLines.length) return null;
    return JSON.parse(dataLines.join("\n"));
  }

  async function sendPrompt(textOverride, opts = {}) {
    if (state.streaming) {
      if (!textOverride) await abortActiveStream(true);
      return;
    }
    const text = (textOverride ?? $("composerInput").value).trim();
    if (!text) return;
    if (!textOverride) {
      $("composerInput").value = "";
      $("composerInput").style.height = "auto";
    }

    if (!state.currentSessionId) {
      const created = await createNewSession();
      if (!created) return;
    }

    const sessionId = state.currentSessionId;
    const mode = $("modeSelect").value;
    const scenario = opts.scenario || $("scenarioSelect").value;
    const compare = Boolean(opts.compare ?? state.compareEnabled);
    if (opts.scenario) $("scenarioSelect").value = opts.scenario;
    updateContextPill();

    const controller = new AbortController();
    state.activeStreamAbort = controller;
    state.activeStreamSessionId = sessionId;
    setSendButtonStreaming(true);
    state.nodeStates = { user: "done", planner: "running" };

    const cur = state.currentSession;
    const tmpU = { id: `tmp-u-${Date.now()}`, role: "user", content: text, simulated: mode === "replay_mock" };
    const liveAst = {
      id: `tmp-a-${Date.now()}`,
      role: "assistant",
      content: "",
      thinking: "",
      _thinkingDelta: "",
      steps: [],
      diffs: [],
      suggestions: [],
      simulated: mode === "replay_mock",
      _live: true,
      meta: {},
    };
    const origAstId = liveAst.id;
    void origAstId;
    cur.messages.push(tmpU, liveAst);
    state.openActivities.add(String(liveAst.id));
    syncWelcomeAndTitle();
    $("messages").appendChild(buildTurnElement(tmpU, false));
    $("messages").appendChild(buildTurnElement(liveAst, true));
    scrollThreadToBottom(true);

    try {
      const resp = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          text,
          scenario,
          mode,
          compare,
          max_parallel: state.maxParallel,
          use_llm_plan: $("llmPlanToggle").checked,
          sim_delay_ms: 190,
          force_intent: opts.force_intent || null,
        }),
      });
      if (!resp.ok) {
        let msg = `HTTP ${resp.status}`;
        try { const j = await resp.json(); msg = j.detail || j.error || msg; } catch (_) {}
        throw new Error(msg);
      }

      const reader = resp.body.getReader();
      const dec = new TextDecoder("utf-8");
      let buf = "";

      const processFrame = (rawFrame) => {
        if (!rawFrame.trim()) return;
        try {
          const ev = parseSseChunk(rawFrame);
          if (ev) handleChatEvent(ev, sessionId, liveAst, tmpU);
        } catch (_) {
          // Ignore malformed SSE frame without aborting the stream
        }
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true }).replace(/\r\n/g, "\n").replace(/\r/g, "\n");
        const parts = buf.split("\n\n");
        buf = parts.pop() || "";
        for (const chunk of parts) processFrame(chunk);
      }
      // Flush trailing SSE frame on EOF if server didn't append final blank line
      buf += dec.decode().replace(/\r\n/g, "\n").replace(/\r/g, "\n");
      if (buf.trim()) {
        for (const chunk of buf.split("\n\n")) processFrame(chunk);
      }
    } catch (err) {
      liveAst._live = false;
      if (err.name === "AbortError") {
        liveAst.content = (liveAst.content ? liveAst.content + "\n\n" : "") + "> 已手动停止本次生成。";
      } else {
        liveAst.content = `请求失败：\`${err.message}\``;
        toast(`执行失败：${err.message}`, "error");
      }
      if (state.currentSessionId === sessionId) {
        replaceSingleTurn(liveAst.id, liveAst, true);
      }
    } finally {
      if (state.activeStreamAbort === controller) {
        state.activeStreamAbort = null;
        state.activeStreamSessionId = null;
        setSendButtonStreaming(false);
      }
      await loadSessions();
      if (state.currentSessionId === sessionId && state.currentSession) {
        const matched = state.sessions.find((x) => x.id === sessionId);
        if (matched) {
          state.currentSession.title = matched.title;
          $("sessionTitle").textContent = matched.title;
        }
        syncWelcomeAndTitle();
      }
    }
  }

  function handleChatEvent(ev, expectedSid, liveAst, tmpU) {
    // Strictly guard session mutations against late/stale events from another session
    if (ev.session_id && ev.session_id !== state.currentSessionId) return;
    if (expectedSid !== state.currentSessionId) return;

    const p = ev.payload || {};
    if (ev.type === "user_msg" && p.message) {
      const oldU = tmpU.id;
      Object.assign(tmpU, p.message);
      const uEl = $("messages").querySelector(`[data-mid="${CSS.escape(String(oldU))}"]`);
      if (uEl) uEl.dataset.mid = String(tmpU.id);
    } else if (ev.type === "assistant_start" && p.id) {
      const prevId = liveAst.id;
      liveAst.id = p.id;
      if (state.openActivities.has(String(prevId))) state.openActivities.add(String(p.id));
      const aEl = $("messages").querySelector(`[data-mid="${CSS.escape(String(prevId))}"]`);
      if (aEl) aEl.dataset.mid = String(p.id);
    } else if (ev.type === "step_update" && p.step) {
      liveAst.steps.push(p.step);
      const raw = p.raw || {};
      if (raw.ev === "task_start" && raw.task) state.nodeStates[raw.task] = "running";
      if (raw.ev === "task_end" && raw.task) state.nodeStates[raw.task] = raw.state === "done" ? "done" : "failed";
      if (raw.ev === "plan_mode") state.nodeStates.planner = "done";
      appendStepToTurn(liveAst, p.step);
      if (state.drawerOpen && state.drawerTab === "trace") renderDag();
    } else if (ev.type === "thinking_delta" && (p.delta || p.text)) {
      liveAst._thinkingDelta = (liveAst._thinkingDelta || "") + (p.delta || p.text);
      updateThinkingDeltaInTurn(liveAst);
    } else if (ev.type === "thinking_done" && p.text) {
      liveAst.thinking += (liveAst.thinking ? "\n" : "") + (p.agent ? `[${p.agent}] ${p.text}` : p.text);
      liveAst._thinkingDelta = liveAst.thinking;
      updateThinkingDeltaInTurn(liveAst);
    } else if (ev.type === "content_delta" && (p.delta || p.text)) {
      liveAst.content += (p.delta || p.text);
      scheduleContentDeltaRender(liveAst);
    } else if (ev.type === "probe_warning" && p.message) {
      liveAst.meta = { ...(liveAst.meta || {}), probe_warning: p.message };
      liveAst.simulated = true;
      toast(p.message, "warn", 5000);
      const turnEl = $("messages").querySelector(`[data-mid="${CSS.escape(String(liveAst.id))}"]`);
      const slot = turnEl?.querySelector(".probe-warn-slot");
      if (slot) slot.innerHTML = `<div class="probe-warning-banner" role="alert"><span>⚠</span><span>${esc(p.message)}</span></div>`;
    } else if (ev.type === "file_diff" && p.diff) {
      if (!liveAst.diffs.some((d) => d.path === p.diff.path)) liveAst.diffs.push(p.diff);
      if (!state.selectedDiffPath) state.selectedDiffPath = p.diff.path;
      if (state.currentSession) state.currentSession.latest_diffs = liveAst.diffs;
      $("diffCount").textContent = String(liveAst.diffs.length);
      updateDrawerToggleLabel();
      if (state.drawerOpen && state.drawerTab === "diff" && !state.workspacePreview) renderDiffDrawer();
    } else if (ev.type === "assistant_msg" && p.message) {
      const prevId = liveAst.id;
      const warn = p.bundle?.probe_warning || p.message.meta?.probe_warning || liveAst.meta?.probe_warning;
      Object.assign(liveAst, p.message, { _live: false, _thinkingDelta: "" });
      if (warn) {
        liveAst.meta = { ...(liveAst.meta || {}), probe_warning: warn };
        toast(warn, "warn", 5000);
      }
      if (p.bundle) {
        state.lastBundle = p.bundle;
        if (state.currentSession) {
          state.currentSession.latest_board = p.bundle.primary?.board || {};
          state.currentSession.latest_report_md = p.bundle.primary?.report_md || "";
          state.currentSession.latest_efficiency = p.bundle.efficiency || null;
        }
        if (p.bundle.efficiency) state.effSrc = "latest";
        // Update final DAG node states from bundle
        (p.bundle.primary?.intervals || []).forEach((it) => {
          state.nodeStates[it.task] = it.state === "done" ? "done" : "failed";
        });
        state.nodeStates.user = "done";
        state.nodeStates.planner = "done";
      }
      replaceSingleTurn(prevId, liveAst, true);
      if (liveAst.diffs?.length) {
        if (state.currentSession) state.currentSession.latest_diffs = liveAst.diffs;
        state.workspacePreview = null;
        state.selectedDiffPath = state.selectedDiffPath || liveAst.diffs[0].path;
        setDrawer(true, "diff");
      }
      renderReportDrawer();
      renderEfficiency();
      renderDag();
      syncWelcomeAndTitle();
      scrollThreadToBottom();
    } else if (ev.type === "turn_done") {
      if (liveAst._live) {
        liveAst._live = false;
        replaceSingleTurn(liveAst.id, liveAst, true);
      }
      if (p.status === "cancelled") {
        toast("生成已取消", "info", 2000);
      }
    }
  }

  // ── Diff Viewer (Full Height, Unified/Split, Wrap, Syntax Highlight, Sandbox) ─
  function buildSplitRows(hunks) {
    const rows = [];
    let i = 0;
    while (i < hunks.length) {
      const h = hunks[i];
      if (h.type === "meta") {
        rows.push({ kind: "meta", text: h.text || "" });
        i++;
      } else if (h.type === "ctx") {
        rows.push({ kind: "pair", left: h, right: h });
        i++;
      } else {
        const dels = [];
        const adds = [];
        while (i < hunks.length && hunks[i].type === "del") { dels.push(hunks[i]); i++; }
        while (i < hunks.length && hunks[i].type === "add") { adds.push(hunks[i]); i++; }
        const maxLen = Math.max(dels.length, adds.length);
        for (let k = 0; k < maxLen; k++) {
          rows.push({ kind: "pair", left: dels[k] || null, right: adds[k] || null });
        }
      }
    }
    return rows;
  }

  function renderDiffCode(hunks, lang, fallbackDiff = "") {
    const codeEl = $("diffCode");
    codeEl.classList.toggle("wrap", state.diffWrap);
    $("diffWrapBtn").setAttribute("aria-pressed", String(state.diffWrap));
    document.querySelectorAll("#diffModeGroup .seg").forEach((b) => {
      b.classList.toggle("active", b.dataset.dmode === state.diffMode);
    });

    if (!hunks?.length) {
      codeEl.innerHTML = `<div class="diff-line meta"><span class="diff-ln"></span><span class="diff-ln"></span><span class="diff-sig"></span><span class="diff-text">${esc(fallbackDiff || "无差异内容")}</span></div>`;
      return;
    }

    if (state.diffMode === "split") {
      const rows = buildSplitRows(hunks);
      const cellHtml = (h, side) => {
        if (!h) return `<div class="diff-split-cell empty"><span class="diff-ln"></span><span class="diff-sig"></span><span class="diff-text"></span></div>`;
        const cls = h.type === "add" ? "add" : h.type === "del" ? "del" : "ctx";
        const ln = side === "left" ? (h.old_ln ?? "") : (h.new_ln ?? "");
        const sig = h.type === "add" ? "+" : h.type === "del" ? "-" : " ";
        return `<div class="diff-split-cell ${cls}"><span class="diff-ln">${ln}</span><span class="diff-sig">${sig}</span><span class="diff-text">${highlightLine(h.text ?? "", lang)}</span></div>`;
      };
      codeEl.innerHTML = `<div class="diff-split-table">${rows.map((r) =>
        r.kind === "meta"
          ? `<div class="diff-split-meta">${esc(r.text)}</div>`
          : `<div class="diff-split-row">${cellHtml(r.left, "left")}${cellHtml(r.right, "right")}</div>`
      ).join("")}</div>`;
    } else {
      codeEl.innerHTML = hunks.map((h) => {
        if (h.type === "meta") {
          return `<div class="diff-line meta"><span class="diff-ln"></span><span class="diff-ln"></span><span class="diff-sig"></span><span class="diff-text">${esc(h.text ?? "")}</span></div>`;
        }
        const sig = h.type === "add" ? "+" : h.type === "del" ? "-" : " ";
        const textHtml = highlightLine(h.text ?? "", lang);
        return (
          `<div class="diff-line ${esc(h.type)}">` +
            `<span class="diff-ln">${h.old_ln ?? ""}</span>` +
            `<span class="diff-ln">${h.new_ln ?? ""}</span>` +
            `<span class="diff-sig">${sig}</span>` +
            `<span class="diff-text">${textHtml}</span>` +
          `</div>`
        );
      }).join("");
    }
  }

  function renderDiffDrawer() {
    const diffs = state.currentSession?.latest_diffs || [];
    $("diffCount").textContent = String(diffs.length);
    updateDrawerToggleLabel();

    // Workspace file preview overrides patch viewer cleanly with a back-to-patch bar
    if (state.workspacePreview) {
      const wp = state.workspacePreview;
      $("backToPatchBar").classList.remove("hidden");
      $("backToPatchLabel").textContent = `只读预览：${wp.path}`;
      $("diffFileList").classList.add("hidden");
      $("diffViewer").classList.remove("hidden");
      $("diffPath").textContent = wp.path;
      $("diffLangBadge").textContent = wp.language || "text";
      $("diffLangBadge").classList.remove("hidden");
      $("diffSourceBadge").textContent = "只读";
      $("diffSourceBadge").className = "badge neutral";
      $("diffRiskPill").classList.add("hidden");
      $("diffStats").textContent = `${wp.total_lines ?? wp.content.split("\n").length} 行`;
      $("diffSummary").textContent = wp.summary || "仓库/沙盒文件只读预览";
      $("applySandboxBtn").disabled = true;
      $("applySandboxBtn").textContent = "只读";
      const lines = (wp.content || "").split("\n");
      $("diffCode").classList.toggle("wrap", state.diffWrap);
      $("diffCode").innerHTML = lines.map((l, i) =>
        `<div class="diff-line"><span class="diff-ln">${i + 1}</span><span class="diff-ln"></span><span class="diff-sig"> </span><span class="diff-text">${highlightLine(l, wp.language)}</span></div>`
      ).join("");
      return;
    }

    $("backToPatchBar").classList.add("hidden");
    $("diffFileList").classList.remove("hidden");

    const listEl = $("diffFileList");
    if (!diffs.length) {
      listEl.innerHTML = `<div class="empty-muted">暂无建议补丁。运行故障诊断后，补丁 Diff 会自动出现在这里。</div>`;
      $("diffViewer").classList.add("hidden");
      return;
    }
    if (!state.selectedDiffPath || !diffs.some((d) => d.path === state.selectedDiffPath)) {
      state.selectedDiffPath = diffs[0].path;
    }
    listEl.innerHTML = diffs.map((d) => {
      const risk = String(d.risk || "confirm").toLowerCase();
      return (
        `<button type="button" class="file-row ${d.path === state.selectedDiffPath ? "active" : ""}" data-fpath="${esc(d.path)}">` +
          `<span class="fpath" title="${esc(d.path)}">${esc(d.path)}</span>` +
          `<span class="file-row-meta">` +
            `<span class="badge ${esc(risk)}">${esc(risk)}</span>` +
            (d.applied ? `<span class="badge pass">已应用</span>` : "") +
            `<span class="d-add">+${d.added || 0}</span><span class="d-del">-${d.removed || 0}</span>` +
          `</span>` +
        `</button>`
      );
    }).join("");
    listEl.querySelectorAll(".file-row").forEach((r) => {
      r.addEventListener("click", () => {
        state.selectedDiffPath = r.dataset.fpath;
        renderDiffDrawer();
      });
    });

    const cur = diffs.find((d) => d.path === state.selectedDiffPath);
    if (!cur) return;

    const risk = String(cur.risk || "confirm").toLowerCase();
    const srcLabel = cur.source === "llm" ? "LLM 生成" : "模板生成";
    $("diffViewer").classList.remove("hidden");
    $("diffPath").textContent = cur.path;
    $("diffLangBadge").textContent = cur.language || "text";
    $("diffLangBadge").classList.remove("hidden");
    $("diffSourceBadge").textContent = cur.synthetic ? `${srcLabel} · 示例` : srcLabel;
    $("diffSourceBadge").className = `badge ${cur.synthetic ? "warn" : cur.source === "llm" ? "accent" : "neutral"}`;
    $("diffRiskPill").textContent = risk;
    $("diffRiskPill").className = `badge ${risk}`;
    $("diffStats").innerHTML = `<span class="d-add">+${cur.added || 0}</span> <span class="d-del">-${cur.removed || 0}</span>`;
    $("diffSummary").textContent = [cur.summary || "基于诊断证据生成的变更建议", cur.note || ""].filter(Boolean).join(" · ");
    $("applySandboxBtn").textContent = cur.applied ? "已写入沙盒" : "写入沙盒";
    $("applySandboxBtn").disabled = Boolean(cur.applied || risk === "deny");
    renderDiffCode(cur.hunks, cur.language, cur.diff);
  }

  async function loadSandbox() {
    try {
      const data = await api("/api/sandbox");
      const files = data.files || [];
      state.sandboxFiles = files;
      const el = $("sandboxList");
      if (!files.length) {
        el.innerHTML = `<div class="muted">尚无写入沙盒的文件。</div>`;
        return;
      }
      el.innerHTML = files.map((f) =>
        `<button type="button" class="file-row" data-sb-path="${esc(f.path)}">` +
          `<span class="fpath">${esc(f.path)}</span>` +
          `<span class="file-row-meta"><span class="badge ${esc(f.risk || "confirm")}">${esc(f.risk || "confirm")}</span><span class="muted">${f.size_bytes ?? 0} B</span></span>` +
        `</button>`
      ).join("");
      el.querySelectorAll("[data-sb-path]").forEach((row) => {
        row.addEventListener("click", async () => {
          const p = row.dataset.sbPath;
          try {
            const data = await api(`/api/workspace-file?path=${encodeURIComponent(`.coagent/sandbox/${p}`)}`);
            state.workspacePreview = { ...data, path: `.coagent/sandbox/${p}`, summary: "沙盒文件只读预览" };
            renderDiffDrawer();
          } catch (err) {
            toast(`预览沙盒文件失败：${err.message}`, "warn");
          }
        });
      });
    } catch (_) {}
  }

  async function verifySandbox() {
    const banner = $("sandboxVerifyBanner");
    if (!state.currentSessionId) {
      toast("请先打开或创建一个会话", "warn");
      return;
    }
    banner.className = "verify-banner warn";
    banner.textContent = "正在静态校验沙盒文件…";
    try {
      const res = await api(`/api/sessions/${encodeURIComponent(state.currentSessionId)}/verify-sandbox`, { method: "POST" });
      const results = res.results || res.checks || [];
      const okAll = res.ok !== false && results.every((r) => r.ok !== false && r.status !== "FAIL");
      banner.className = `verify-banner ${okAll ? "ok" : "err"}`;
      if (results.length) {
        const hdr = res.total != null
          ? `<div style="margin-bottom:4px"><strong>静态校验汇总：</strong>通过 ${res.passed ?? 0}/${res.total} · 失败 ${res.failed ?? 0} · 跳过 ${res.skipped ?? 0}</div>`
          : "";
        banner.innerHTML = hdr + results.map((r) => {
          const st = String(r.status || (r.ok === false ? "FAIL" : "PASS")).toUpperCase();
          const sym = st === "FAIL" ? "✕" : st === "SKIP" ? "–" : "✓";
          const verTag = r.verifier ? ` [${esc(r.verifier)}]` : "";
          return `<div>${sym} <strong>${esc(r.path || r.file || r.name || "文件")}</strong>${verTag}：${esc(r.detail || r.message || st)}</div>`;
        }).join("");
      } else {
        banner.textContent = res.message || (okAll ? "沙盒静态校验通过" : "沙盒校验未通过");
      }
      toast(okAll ? "沙盒校验通过" : "沙盒校验发现问题", okAll ? "success" : "warn");
    } catch (err) {
      banner.className = "verify-banner warn";
      banner.textContent = err.status === 404 || err.status === 405
        ? "当前后端暂未启用 verify-sandbox 接口"
        : `校验失败：${err.message}`;
      toast(banner.textContent, "warn");
    }
  }

  async function rollbackSandbox() {
    if (!state.currentSessionId) {
      toast("请先打开或创建一个会话", "warn");
      return;
    }
    try {
      const res = await api(`/api/sessions/${encodeURIComponent(state.currentSessionId)}/rollback`, { method: "POST" });
      if (Array.isArray(res.diffs) && state.currentSession) {
        state.currentSession.latest_diffs = res.diffs;
      } else if (state.currentSession?.latest_diffs) {
        state.currentSession.latest_diffs = state.currentSession.latest_diffs.map((d) => ({ ...d, applied: false }));
      }
      state.workspacePreview = null;
      renderDiffDrawer();
      renderAllMessages();
      await loadSandbox();
      const restored = (res.restored || res.rolled_back || []).length;
      const deleted = (res.deleted || []).length;
      const totalChanged = restored + deleted;
      toast(
        totalChanged
          ? `已回滚 ${totalChanged} 个沙盒文件（恢复 ${restored} / 移除 ${deleted}）`
          : (res.message || "已完成沙盒回滚"),
        (res.errors || []).length ? "warn" : "success"
      );
    } catch (err) {
      toast(err.status === 404 || err.status === 405 ? "当前后端暂未启用 rollback 接口" : `回滚失败：${err.message}`, "error");
    }
  }

  // ── Trace / DAG / Gantt / Matrix (100% CSS-Token Driven SVG Colors) ─────────
  function renderDag() {
    const byId = Object.fromEntries(DAG_NODES.map((n) => [n.id, n]));
    const bg = cssVar("--viz-node-bg");
    const idle = cssVar("--viz-node-idle");
    const edgeCol = cssVar("--viz-edge");
    const fg = cssVar("--viz-fg");
    const sub = cssVar("--viz-sub");
    const okCol = cssVar("--ok");
    const warnCol = cssVar("--warn");
    const runCol = cssVar("--accent-solid");
    const errCol = cssVar("--err");

    let svg =
      `<svg viewBox="0 0 558 216" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="多智能体协作 DAG">` +
      `<defs>` +
        `<marker id="dag-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">` +
          `<path d="M 0 1 L 9 5 L 0 9 z" fill="${esc(edgeCol)}"/>` +
        `</marker>` +
        `<marker id="dag-arrow-back" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">` +
          `<path d="M 0 1 L 9 5 L 0 9 z" fill="${esc(warnCol)}"/>` +
        `</marker>` +
      `</defs>`;

    for (const [a, b] of DAG_EDGES) {
      const na = byId[a], nb = byId[b];
      if (!na || !nb) continue;
      if (a === "t_review" && b === "t_diag") {
        const sx = na.x + na.w / 2, sy = na.y + na.h;
        const tx = nb.x + nb.w / 2, ty = nb.y + nb.h;
        const d = `M ${sx} ${sy} C ${sx} ${sy + 34}, ${tx} ${ty + 34}, ${tx} ${ty + 2}`;
        svg +=
          `<path d="${d}" fill="none" stroke="${esc(warnCol)}" stroke-width="1.35" stroke-dasharray="4 3" marker-end="url(#dag-arrow-back)"/>` +
          `<text x="${(sx + tx) / 2}" y="${sy + 35}" text-anchor="middle" font-size="10.5" font-weight="500" fill="${esc(warnCol)}">approve / notes</text>`;
      } else {
        const sx = na.x + na.w, sy = na.y + na.h / 2, tx = nb.x - 2, ty = nb.y + nb.h / 2, mx = (sx + tx) / 2;
        const d = `M ${sx} ${sy} C ${mx} ${sy}, ${mx} ${ty}, ${tx} ${ty}`;
        svg += `<path d="${d}" fill="none" stroke="${esc(edgeCol)}" stroke-width="1.25" marker-end="url(#dag-arrow)"/>`;
      }
    }

    for (const n of DAG_NODES) {
      const st = state.nodeStates[n.id] || "idle";
      const isSelected = state.activeRoleFilter === n.role;
      const stroke = isSelected ? runCol : st === "done" ? okCol : st === "running" ? runCol : st === "failed" ? errCol : idle;
      const dotCol = cssVar(n.colorVar, stroke);
      const pulseCls = st === "running" ? " dag-pulse" : "";
      svg +=
        `<g class="dag-node" data-role="${esc(n.role)}" role="button" tabindex="0" aria-label="筛选 ${esc(n.label)} 步骤">` +
          `<rect class="${pulseCls.trim()}" x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="7" fill="${esc(bg)}" stroke="${esc(stroke)}" stroke-width="${st === "idle" && !isSelected ? 1.15 : 1.9}"/>` +
          `<circle cx="${n.x + 10}" cy="${n.y + n.h / 2}" r="3" fill="${esc(dotCol)}"/>` +
          `<text x="${n.x + n.w / 2 + 4}" y="${n.y + n.h / 2 + 4}" text-anchor="middle" font-size="11" font-weight="600" fill="${esc(fg)}">${esc(n.label)}</text>` +
        `</g>`;
    }
    svg += `<text x="10" y="209" font-size="11" fill="${esc(sub)}">虚线回边：Reviewer 审查反馈</text></svg>`;

    const box = $("dagContainer");
    box.innerHTML = svg;
    box.querySelectorAll(".dag-node").forEach((g) => {
      const toggle = () => {
        const role = g.dataset.role;
        state.activeRoleFilter = state.activeRoleFilter === role ? null : role;
        applyStepRoleFilter();
        renderDag();
      };
      g.addEventListener("click", toggle);
      g.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); }
      });
    });

    const peak = state.lastBundle?.primary?.metrics?.peak_parallel;
    $("dagSummary").textContent = peak ? `8 角色 · 峰值并发 ${peak}` : "8 角色 · 4 路并行";
    updatePerfettoExportBtn();
  }

  /** Point Perfetto export link at the active run_id (or latest archived overview run_id if any). */
  function updatePerfettoExportBtn() {
    const btn = $("exportPerfettoBtn");
    if (!btn) return;
    const runId = state.lastBundle?.run_id
      || state.currentSession?.last_bundle_id
      || state.overview?.last_run_summary?.run_id
      || "";
    if (!runId) {
      btn.classList.add("hidden");
      btn.setAttribute("href", "#");
      return;
    }
    btn.classList.remove("hidden");
    btn.setAttribute("href", `/api/runs/${encodeURIComponent(runId)}/perfetto?download=1`);
  }

  /** Render Round 4 Context Engineering & real KV cache telemetry chips without faking missing values. */
  function renderContextMetrics() {
    const section = $("contextMetricsSection");
    const badge = $("kvCacheBadge");
    const chipsEl = $("contextMetricsChips");
    if (!section || !badge || !chipsEl) return;

    const cm = state.lastBundle?.primary?.metrics?.context_stats
      || state.overview?.context_metrics
      || null;
    if (!cm || typeof cm !== "object") {
      section.classList.add("hidden");
      return;
    }

    const chips = [];
    const savedPct = cm.context_saved_pct;
    if (typeof savedPct === "number" && Number.isFinite(savedPct)) {
      chips.push(`<span class="eff-stat-chip">裁剪节省 <strong>${savedPct.toFixed(1)}%</strong></span>`);
    }
    const realPrompt = cm.prompt_tokens_real_total;
    const estPrompt = cm.prompt_tokens_est_total;
    if (typeof realPrompt === "number" && realPrompt > 0) {
      chips.push(`<span class="eff-stat-chip">实测 Prompt <strong>${realPrompt.toLocaleString()}</strong> tok</span>`);
    } else if (typeof estPrompt === "number" && estPrompt > 0) {
      chips.push(`<span class="eff-stat-chip">估算 Prompt <strong>~${estPrompt.toLocaleString()}</strong> tok</span>`);
    }
    const cachedTok = cm.cached_tokens_total;
    const kvRatio = cm.kv_cache_hit_ratio;
    if (typeof kvRatio === "number" && Number.isFinite(kvRatio)) {
      badge.textContent = `KV 命中 ${(kvRatio * 100).toFixed(1)}%`;
      badge.className = `badge ${kvRatio >= 0.4 ? "pass" : "accent"}`;
      if (typeof cachedTok === "number" && cachedTok >= 0) {
        chips.push(`<span class="eff-stat-chip">Cached <strong>${cachedTok.toLocaleString()}</strong> tok</span>`);
      }
    } else {
      // Never fabricate 0% when backend has not returned real cached_tokens telemetry.
      badge.textContent = "待 GPU 实测";
      badge.className = "badge neutral";
    }
    const uniqPrefix = cm.unique_prefix_hashes;
    if (typeof uniqPrefix === "number" && uniqPrefix > 0) {
      chips.push(`<span class="eff-stat-chip">Prefix Hash <strong>${uniqPrefix}</strong></span>`);
    }
    const calls = cm.llm_calls;
    if (typeof calls === "number" && calls > 0) {
      chips.push(`<span class="eff-stat-chip">LLM 调用 <strong>${calls}</strong></span>`);
    }

    section.classList.toggle("hidden", chips.length === 0);
    chipsEl.innerHTML = chips.join("");
  }

  function renderEfficiency() {
    const arch = state.overview?.archived || {};
    let sMs = 0, pMs = 0, sp = 0, red = 0, hint = "赛题要求耗时减少 ≥ 20%", sTasks = null, pTasks = null, statsObj = null;

    const badge = $("effSourceBadge");
    if (state.effSrc === "latest") {
      if (state.lastBundle?.efficiency) {
        const e = state.lastBundle.efficiency;
        sMs = e.serial_ms; pMs = e.parallel_ms; sp = e.speedup; red = e.time_reduction_pct;
        hint = (state.lastBundle.simulated ? "本次模拟对照 · " : "本次真实测量 · ") + `Amdahl 上限 ${e.amdahl_max_4x ?? "—"}×`;
        sTasks = state.lastBundle.serial?.intervals;
        pTasks = state.lastBundle.primary?.intervals;
        statsObj = e;
      } else {
        hint = "本次会话未启用「串/并行对比」；打开后重跑即可生成";
      }
      if (badge) {
        const hasLatest = Boolean(state.lastBundle?.efficiency);
        badge.textContent = hasLatest ? "本次实测" : "本次 · 暂无数据";
        badge.className = hasLatest ? "badge accent" : "badge warn";
      }
    } else if (state.effSrc === "live_bench" && arch.live_bench) {
      const b = arch.live_bench, t = arch.live_bench_timeline;
      sMs = b.serial_mean_ms; pMs = b.parallel_mean_ms; sp = b.speedup; red = b.time_reduction_pct;
      hint = `历史归档 · 非本次运行：T4 固定回放（${b.ok?.parallel ?? 3} 轮均值，Qwen3-8B-GPTQ-Int4）· Amdahl 上限 ${t?.efficiency?.amdahl_max_4x ?? "—"}×`;
      sTasks = t?.serial_tasks;
      pTasks = t?.parallel_tasks;
      statsObj = b;
      if (badge) {
        badge.textContent = "历史归档";
        badge.className = "badge neutral";
      }
    } else if (arch.live_direct) {
      const b = arch.live_direct, t = arch.live_direct_timeline;
      sMs = b.serial_mean_ms; pMs = b.parallel_mean_ms; sp = b.speedup; red = b.time_reduction_pct;
      hint = `历史归档 · 非本次运行：Qwen3-8B-GPTQ-Int4 T4 真机（${b.ok?.parallel ?? 3} 轮均值）· Amdahl 上限 ${t?.efficiency?.amdahl_max_4x ?? "—"}×`;
      sTasks = t?.serial_tasks;
      pTasks = t?.parallel_tasks;
      statsObj = b;
      if (badge) {
        badge.textContent = "历史归档";
        badge.className = "badge neutral";
      }
    }

    $("effSerial").textContent = sMs ? `${(sMs / 1000).toFixed(2)}s` : "—";
    $("effParallel").textContent = pMs ? `${(pMs / 1000).toFixed(2)}s` : "—";
    $("effSpeedup").textContent = sp ? `${sp.toFixed(2)}×` : "—";
    const redLabel = $("effReductionLabel");
    if (redLabel) redLabel.textContent = red < 0 ? "耗时增加" : "耗时减少";
    const redEl = $("effReduction");
    redEl.textContent = red ? `${Math.abs(red).toFixed(1)}%` : "—";
    redEl.className = red >= 20 ? "ok-text" : "warn-text";
    $("effThresholdFill").style.width = `${Math.min(100, Math.max(0, red))}%`;
    $("effThresholdFill").style.background = red >= 20 ? cssVar("--ok") : cssVar("--warn");
    $("effThresholdLabel").textContent = red
      ? (red >= 20 ? `达标 (${red.toFixed(1)}%)` : red < 0 ? `未达标（耗时增加 ${Math.abs(red).toFixed(1)}%）` : `未达标 (${red.toFixed(1)}%)`)
      : "—";
    $("effMetaHint").textContent = hint;

    // Render Round 2 statistical rigor chips (interleaved ABBA / p-value / CI95 / cold-vs-warm) when present
    const statsEl = $("effStatsRow");
    if (statsEl) {
      const chips = [];
      if (statsObj?.interleaved) {
        const order = Array.isArray(statsObj.schedule_order) && statsObj.schedule_order.length
          ? statsObj.schedule_order.join("-")
          : "ABBA";
        chips.push(`<span class="eff-stat-chip">调度 <strong>${esc(order)}</strong></span>`);
      }
      const pVal = statsObj?.mann_whitney_u?.p_value;
      if (typeof pVal === "number" && Number.isFinite(pVal)) {
        const pTxt = pVal < 0.001 ? pVal.toExponential(1) : pVal.toFixed(4);
        chips.push(`<span class="eff-stat-chip">MW-U p=<strong>${esc(pTxt)}</strong></span>`);
      }
      const ci = statsObj?.reduction_ci95_pct;
      if (ci && typeof ci.low_pct === "number" && typeof ci.high_pct === "number") {
        chips.push(`<span class="eff-stat-chip">CI95 <strong>[${ci.low_pct.toFixed(1)}%, ${ci.high_pct.toFixed(1)}%]</strong></span>`);
      }
      const cw = statsObj?.cold_warm;
      if (cw) {
        const coldSp = cw.cold?.speedup;
        const warmSp = cw.warm?.speedup;
        if (typeof coldSp === "number" || typeof warmSp === "number") {
          const parts = [];
          if (typeof coldSp === "number") parts.push(`冷 ${coldSp.toFixed(2)}×`);
          if (typeof warmSp === "number") parts.push(`热 ${warmSp.toFixed(2)}×`);
          chips.push(`<span class="eff-stat-chip">${esc(parts.join(" / "))}</span>`);
        }
      }
      statsEl.classList.toggle("hidden", chips.length === 0);
      statsEl.innerHTML = chips.join("");
    }

    document.querySelectorAll("#effSourceGroup .seg").forEach((b) => {
      b.classList.toggle("active", b.dataset.src === state.effSrc);
    });
    renderGantt(sTasks, pTasks);

    // Single-Agent Comparison Table with dedicated 说明 column (never misleading "OOM")
    const rows = arch.single_vs_multi?.rows || [];
    $("singleCompareBody").innerHTML = rows.map((r) => {
      const desc = r.status || (r.avg_s == null ? "Token 超限 (13,509/8,192)" : "—");
      const timeTxt = r.avg_s != null ? `${r.avg_s.toFixed(2)}s` : "超限";
      return (
        `<tr>` +
          `<td><strong>${esc(r.name)}</strong></td>` +
          `<td class="mono">${esc(timeTxt)}</td>` +
          `<td class="mono">${esc(r.correct_pct)}%</td>` +
          `<td class="mono">${esc(r.coverage_pct)}%</td>` +
          `<td>${esc(desc)}</td>` +
        `</tr>`
      );
    }).join("") || `<tr><td colspan="5" class="muted">暂无归档对照数据</td></tr>`;
  }

  function renderGantt(serialTasks, parallelTasks) {
    if (!serialTasks?.length || !parallelTasks?.length) {
      $("ganttContainer").innerHTML = `<div class="empty-muted">暂无对照时间线</div>`;
      return;
    }
    const order = ["t_resource", "t_disk", "t_network", "t_log", "t_diag", "t_review", "t_report"];
    const names = { t_resource: "CPU", t_disk: "Disk", t_network: "Net", t_log: "Log", t_diag: "Diag", t_review: "Rev", t_report: "Rep" };
    const colVars = {
      t_resource: "--gantt-cpu",
      t_disk: "--gantt-disk",
      t_network: "--gantt-net",
      t_log: "--gantt-log",
      t_diag: "--gantt-diag",
      t_review: "--gantt-rev",
      t_report: "--gantt-rep",
    };

    const fg = cssVar("--viz-fg");
    const sub = cssVar("--viz-sub");
    const gridCol = cssVar("--viz-grid");
    const zebraCol = cssVar("--viz-zebra");
    const okCol = cssVar("--ok");

    const sMax = Math.max(...serialTasks.map((t) => t.end_ms), 1);
    const pMax = Math.max(...parallelTasks.map((t) => t.end_ms), 1);
    const xMax = Math.max(sMax, pMax) * 1.08;
    const W = 440, L = 44, R = 14, rowH = 18, gap = 24, top = 24, plotW = W - L - R;
    const ph = order.length * rowH + 18;
    const H = top + ph * 2 + gap + 22;
    const sc = plotW / xMax;

    let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="串行与并行甘特图">`;

    // Vertical gridlines & ms axis ticks
    const tickCount = 4;
    for (let k = 0; k <= tickCount; k++) {
      const ms = (xMax / tickCount) * k;
      const x = L + ms * sc;
      svg +=
        `<line x1="${x}" y1="${top + 10}" x2="${x}" y2="${H - 18}" stroke="${esc(gridCol)}" stroke-width="1"/>` +
        `<text x="${x}" y="${H - 4}" text-anchor="${k === tickCount ? "end" : k === 0 ? "start" : "middle"}" font-size="10.5" fill="${esc(sub)}" font-family="monospace">${Math.round(ms)}ms</text>`;
    }

    const panel = (lbl, tasks, y0, tot) => {
      const mp = Object.fromEntries(tasks.map((t) => [t.task, t]));
      svg +=
        `<text x="2" y="${y0 + 10}" font-size="11.5" font-weight="600" fill="${esc(fg)}">${esc(lbl)}</text>` +
        `<text x="${W - R}" y="${y0 + 10}" text-anchor="end" font-size="10.5" fill="${esc(sub)}" font-family="monospace">区间 ${tot.toFixed(0)}ms</text>`;
      order.forEach((tid, i) => {
        const y = y0 + 16 + i * rowH;
        if (i % 2 === 1) {
          svg += `<rect x="${L}" y="${y}" width="${plotW}" height="${rowH}" fill="${esc(zebraCol)}"/>`;
        }
        svg += `<text x="${L - 6}" y="${y + 12}" text-anchor="end" font-size="10.5" fill="${esc(sub)}">${esc(names[tid])}</text>`;
        const t = mp[tid];
        if (!t) return;
        const barCol = cssVar(colVars[tid]);
        const tip = `${names[tid]}: ${t.start_ms.toFixed(0)}ms → ${t.end_ms.toFixed(0)}ms (${t.duration_ms.toFixed(1)}ms)`;
        svg += `<rect class="gbar" x="${L + t.start_ms * sc}" y="${y + 3}" width="${Math.max(t.duration_ms * sc, 3)}" height="12" rx="2.5" fill="${esc(barCol)}" data-tip="${esc(tip)}"/>`;
      });
    };

    panel("串行 Serial", serialTasks, top, sMax);
    panel("并行 Parallel", parallelTasks, top + ph + gap, pMax);

    // Parallel completion reference line + explicit label
    const px = L + pMax * sc;
    const labelAnchor = px > W - 108 ? "end" : "start";
    const labelX = px > W - 108 ? px - 4 : px + 4;
    svg +=
      `<line x1="${px}" y1="${top + 8}" x2="${px}" y2="${H - 18}" stroke="${esc(okCol)}" stroke-width="1.3" stroke-dasharray="3 3"/>` +
      `<text x="${labelX}" y="${top - 8}" text-anchor="${labelAnchor}" font-size="11" font-weight="600" fill="${esc(okCol)}">并行完成 ${pMax.toFixed(0)}ms</text>` +
      `</svg>`;

    const box = $("ganttContainer");
    box.innerHTML = svg;
    const tipEl = $("ganttTooltip");
    box.querySelectorAll(".gbar").forEach((bar) => {
      bar.addEventListener("mouseenter", () => {
        tipEl.textContent = bar.dataset.tip;
        tipEl.classList.remove("hidden");
      });
      bar.addEventListener("mousemove", (e) => {
        const rect = tipEl.getBoundingClientRect();
        const pad = 12;
        const left = Math.min(window.innerWidth - rect.width - pad, Math.max(pad, e.clientX + 12));
        const topPos = e.clientY - rect.height - 10 < pad ? e.clientY + 14 : e.clientY - rect.height - 10;
        tipEl.style.left = `${left}px`;
        tipEl.style.top = `${topPos}px`;
      });
      bar.addEventListener("mouseleave", () => tipEl.classList.add("hidden"));
    });
  }

  function renderMatrix() {
    const matrix = state.overview?.archived?.matrix;
    const summaryEl = $("matrixSummary");
    const bodyEl = $("matrixBody");
    if (!matrix?.rows?.length) {
      summaryEl.textContent = "—";
      bodyEl.innerHTML = `<tr><td colspan="5" class="muted">暂无矩阵归档数据</td></tr>`;
      return;
    }
    const passed = matrix.correct ?? matrix.rows.filter((r) => r.correct).length;
    const total = matrix.scenarios ?? matrix.rows.length;
    summaryEl.textContent = `${passed}/${total} 通过`;
    summaryEl.className = `badge ${passed === total ? "pass" : "warn"}`;
    bodyEl.innerHTML = matrix.rows.map((r) => {
      const checks = r.checks || [];
      const chkOk = checks.filter((c) => c.ok).length;
      return (
        `<tr>` +
          `<td><strong class="mono-sm">${esc(r.name)}</strong><div class="muted">${esc(r.note || "")}</div></td>` +
          `<td><span class="badge ${r.correct ? "pass" : "fail"}">${r.correct ? "PASS" : "FAIL"}</span></td>` +
          `<td class="mono">${r.duration_ms != null ? Number(r.duration_ms).toFixed(0) + "ms" : "—"}</td>` +
          `<td class="mono">${esc(r.peak_parallel ?? "—")}×</td>` +
          `<td class="mono">${checks.length ? `${chkOk}/${checks.length}` : "—"}</td>` +
        `</tr>`
      );
    }).join("");
  }

  function renderGuardrailMatrix() {
    const section = $("guardrailSection");
    if (!section) return;
    const gm = state.overview?.guardrail_matrix ?? state.overview?.archived?.guardrail_matrix;
    if (!gm || !Array.isArray(gm.cases) || !gm.cases.length) {
      section.classList.add("hidden");
      return;
    }
    section.classList.remove("hidden");
    const passed = gm.passed ?? gm.cases.filter((c) => c.passed).length;
    const total = gm.total ?? gm.cases.length;
    const allOk = gm.all_passed === true || passed === total;
    const sumEl = $("guardrailSummary");
    sumEl.textContent = `${passed}/${total} PASS`;
    sumEl.className = `badge ${allOk ? "pass" : "fail"}`;

    const catLabels = {
      command_guard: "命令护栏",
      secret_and_traversal: "机密与越界",
      fault_injection: "故障注入",
    };
    const cats = gm.categories || {};
    $("guardrailCats").innerHTML = Object.entries(cats).map(([k, v]) => {
      const ok = v.passed === v.total;
      return `<span class="badge ${ok ? "pass" : "warn"}">${esc(catLabels[k] || k)} ${esc(v.passed)}/${esc(v.total)}</span>`;
    }).join("");

    const noteParts = [];
    if (gm.sysprobe_binary_present === false) noteParts.push("未检测到 Linux sysprobe 二进制，当前命令护栏由 Python 严格回退验证");
    if (gm.generated_at_utc) noteParts.push(`生成于 ${String(gm.generated_at_utc).replace("T", " ").slice(0, 19)} UTC`);
    $("guardrailNote").textContent = noteParts.join(" · ");

    $("guardrailBody").innerHTML = gm.cases.map((c) =>
      `<tr>` +
        `<td><strong>${esc(c.name || c.id)}</strong>${c.note ? `<div class="muted">${esc(c.note)}</div>` : ""}</td>` +
        `<td>${esc(catLabels[c.category] || c.category || "—")}</td>` +
        `<td><span class="badge ${c.passed ? "pass" : "fail"}">${c.passed ? "PASS" : "FAIL"}</span></td>` +
        `<td class="mono-sm">${esc(c.expected ?? "—")} / ${esc(c.actual ?? "—")}</td>` +
      `</tr>`
    ).join("");
  }

  function renderReportDrawer() {
    const md = state.currentSession?.latest_report_md || "";
    const board = state.currentSession?.latest_board || {};
    $("inspectorReport").innerHTML = md ? renderMd(md) : `<div class="empty-muted">暂无诊断报告。</div>`;
    $("boardJsonBox").textContent = JSON.stringify(board, null, 2);

    const p = state.lastBundle?.primary;
    if (p) {
      const reqs = (p.requirements || []).map((r) =>
        `<li><span class="chk ${r.passed ? "pass" : "fail"}">${r.passed ? "✓" : "✕"}</span><div><strong>${esc(r.name)}</strong><div class="muted">${esc(r.detail)}</div></div></li>`
      ).join("");
      const cors = (p.correctness || []).map((c) =>
        `<li><span class="chk ${c.ok ? "pass" : "fail"}">${c.ok ? "✓" : "✕"}</span><div>${esc(c.text)}</div></li>`
      ).join("");
      $("inspectorAudit").innerHTML =
        `<strong class="sub-label">赛题 5 项硬性检查</strong><ul class="check-list" style="margin:8px 0 14px">${reqs}</ul>` +
        `<strong class="sub-label">正确性与防幻觉审计</strong><ul class="check-list" style="margin-top:8px">${cors}</ul>`;
    } else {
      $("inspectorAudit").innerHTML = `<div class="empty-muted">运行诊断后自动核验。</div>`;
    }

    document.querySelectorAll("#reportModeGroup .seg").forEach((b) => {
      b.classList.toggle("active", b.dataset.rm === state.reportMode);
    });
    $("inspectorReport").classList.toggle("hidden", state.reportMode !== "md");
    $("inspectorAudit").classList.toggle("hidden", state.reportMode !== "audit");
    $("boardJsonBox").classList.toggle("hidden", state.reportMode !== "board");
  }

  // ── Dedicated Logs Tab ──────────────────────────────────────────────────────
  function formatLogMessage(entry) {
    const d = entry.data || {};
    if (typeof d === "string") return d;
    if (d.message) return d.message;
    if (d.ev === "msg") return `${d.frm} → ${d.to} (${d.kind})`;
    if (d.ev === "probe_done") return `sysprobe ${d.sub}: ${d.items ?? 0} 项 / ${d.anomalies ?? 0} 异常 (${d.latency_ms ?? 0}ms)`;
    if (d.ev === "llm_call_end") return `${d.agent} ${d.schema}: ${d.latency_ms ?? 0}ms in=${d.prompt_tokens_est ?? 0} out=${d.completion_tokens_est ?? 0}`;
    if (d.ev) return `${d.ev} ${JSON.stringify(d).slice(0, 180)}`;
    return JSON.stringify(d).slice(0, 200);
  }

  function renderLogsTab(forceScroll = false) {
    const src = $("logSourceSelect").value || "all";
    const q = $("logSearchInput").value.trim().toLowerCase();
    const filtered = state.liveLogs.filter((e) => {
      if (src !== "all" && e.source !== src && e.channel !== src) return false;
      if (q) {
        const hay = `${e.source} ${e.channel} ${formatLogMessage(e)}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    $("logCountLabel").textContent = `${filtered.length} / ${state.liveLogs.length} 条事件`;
    const list = $("logsTableBody");
    if (!filtered.length) {
      list.innerHTML = `<div class="empty-muted">暂无匹配事件日志</div>`;
      return;
    }
    list.innerHTML = filtered.slice(-240).map((e) => {
      const lvl = e.level === "error" ? "error" : e.level === "warn" ? "warn" : "";
      return (
        `<div class="log-row ${lvl}">` +
          `<span class="log-ts">${esc(formatTime(e.ts))}</span>` +
          `<span class="log-src">${esc(e.source || e.channel || "sys")}</span>` +
          `<span class="log-msg">${esc(formatLogMessage(e))}</span>` +
        `</div>`
      );
    }).join("");
    if (forceScroll || state.logAutoScroll) {
      list.scrollTop = list.scrollHeight;
    }
  }

  // ── Two-Column Settings Modal (Models, Compliance Groups, Verify, Env) ──────
  function openSettings(tab = "endpoint") {
    const dlg = $("settingsModal");
    if (!dlg.open) dlg.showModal();
    switchModalTab(tab);
  }

  function switchModalTab(tab) {
    $("modalPaneTitle").textContent = MODAL_TITLES[tab] || "设置";
    document.querySelectorAll(".m-tab").forEach((b) => b.classList.toggle("active", b.dataset.mtab === tab));
    ["wizard", "endpoint", "download", "env"].forEach((t) => $(`mtab-${t}`)?.classList.toggle("hidden", t !== tab));
    if ((tab === "endpoint" || tab === "download" || tab === "wizard") && !state.modelsLoaded) loadModels();
    if (tab === "wizard") loadWizardEnvironment();
    if (tab === "env") loadEnv();
  }

  // ── Guided Two-Path Setup Wizard (Auto-Detect -> Local or Cloud) ────────────
  function switchWizardStep(step) {
    document.querySelectorAll(".wiz-step").forEach((b) => b.classList.toggle("active", b.dataset.wstep === step));
    ["detect", "local", "cloud"].forEach((s) => $(`wstep-${s}`)?.classList.toggle("hidden", s !== step));
    if (step === "local") refreshWizardLocalCommand();
    if (step === "cloud") renderWizardCloudCards();
  }

  async function loadWizardEnvironment() {
    const grid = $("wizHwGrid");
    if (grid) grid.innerHTML = `<div class="empty-muted">正在检测主机环境…</div>`;
    try {
      const rep = await api("/api/env");
      state.envReport = rep;
      state.envLoaded = true;
      renderWizardHardware(rep);
      renderDeployRecommendation(rep.deploy_recommendation);
      if (state.modelsData) renderModelCatalog(state.modelsData);
    } catch (err) {
      if (grid) grid.innerHTML = `<div class="env-hint">检测失败：${esc(err.message)}</div>`;
    }
  }

  function renderWizardHardware(rep) {
    const grid = $("wizHwGrid");
    if (!grid || !rep) return;
    const osLabel = rep.linux_distro || rep.platform || rep.os || "未知系统";
    const ramTxt = rep.ram_total_gb != null ? `${Number(rep.ram_total_gb).toFixed(1)} GB (可用 ${Number(rep.ram_avail_gb ?? 0).toFixed(1)})` : "—";
    const gpus = rep.gpu?.gpus || [];
    const gpuTxt = gpus.length ? `${gpus[0].name} (${(Number(gpus[0].memory_total_mb) / 1024).toFixed(1)} GB)` : "未检测到独立显卡";
    const cudaTxt = rep.gpu?.cuda_version || (rep.runtimes?.torch_cuda_version || "—");
    const pyTxt = rep.python?.version || "—";
    const rt = rep.runtimes || {};
    const engList = [];
    if (rt.vllm_installed || (rep.packages?.vllm?.installed)) engList.push("vLLM");
    if (rt.ollama_installed) engList.push(rt.ollama_online ? "Ollama(在线)" : "Ollama");
    if (rt.llama_server_installed) engList.push("llama.cpp");
    const engTxt = engList.join(" / ") || "暂未安装";
    const diskTxt = rep.disk?.free_gb != null ? `${Number(rep.disk.free_gb).toFixed(1)} GB 可用` : "—";

    const cells = [
      ["操作系统", osLabel],
      ["内存 RAM", ramTxt],
      ["GPU / 显存", gpuTxt],
      ["CUDA", cudaTxt],
      ["Python / 引擎", `${pyTxt} · ${engTxt}`],
      ["磁盘余量", diskTxt],
    ];
    grid.innerHTML = cells.map(([k, v]) => `<div class="wiz-hw-item"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`).join("");

    // Pre-select matched GPU preset and recommended engine
    const preset = rep.matched_gpu_preset;
    if (preset && preset !== "none" && $("wizGpuSelect") && [...$("wizGpuSelect").options].some((o) => o.value === preset)) {
      $("wizGpuSelect").value = preset;
    }
    const eng = rep.recommended_engine;
    if (eng && $("wizBackendSelect") && [...$("wizBackendSelect").options].some((o) => o.value === eng)) {
      $("wizBackendSelect").value = eng;
    }
    const banner = $("wizRecBanner");
    if (banner) {
      const rec = rep.deploy_recommendation || {};
      const isCloudOrLight = rec.recommended_mode === "local_light_or_cloud" || eng === "cloud";
      banner.className = `deploy-rec-card ${isCloudOrLight ? "warn" : "ok"}`;
      $("wizRecTitle").textContent = `自动推荐：${eng || rec.recommended_mode || "local"}`;
      $("wizRecBadge").textContent = preset && preset !== "none" ? preset : (eng || "auto");
      $("wizRecBadge").className = `badge ${isCloudOrLight ? "warn" : "pass"}`;
      $("wizRecText").textContent = rec.reason || "已根据本机显存、内存与运行时状态自动匹配推荐档位。";
    }
  }

  async function refreshWizardLocalCommand() {
    const out = $("wizLocalCmdBox");
    if (!out) return;
    const modelInput = $("wizLocalModelInput")?.value.trim() || "qwen3-8b-awq";
    const gpu = $("wizGpuSelect")?.value || "t4";
    const backend = $("wizBackendSelect")?.value || "auto";
    const kv = $("wizKvSelect")?.value || "auto";
    const src = $("dlSourceSelect")?.value || "modelscope";
    const metaEl = $("wizLocalMeta");
    const warnEl = $("wizLocalWarnings");
    const detailsEl = $("wizRecDetails");
    const envBox = $("wizEnvPreviewBox");
    const cfgBox = $("wizConfigPreviewBox");
    const listEl = $("wizChecklist");
    const payload = {
      mode: "local",
      gpu_preset: gpu,
      backend,
      kv_cache: kv,
      source: src,
    };
    if (modelInput.includes("/")) payload.hf_repo = modelInput;
    else payload.model_id = modelInput;

    try {
      const res = await api("/api/setup/recommend", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      const usedBackend = res.backend || backend;
      const warnings = Array.isArray(res.warnings) ? res.warnings.filter(Boolean) : [];
      if (metaEl) {
        const fitMap = {
          comfortable: ["pass", "显存充裕"],
          tight: ["warn", "显存偏紧"],
          too_large: ["fail", "显存不足"],
          unknown: ["neutral", "显存待确认"],
        };
        const [fitCls, fitTxt] = fitMap[res.vram_fit] || fitMap.unknown;
        metaEl.innerHTML =
          `<span class="badge accent">引擎 ${esc(usedBackend)}</span>` +
          `<span class="badge neutral">CUDA wheel ${esc(res.cuda_wheel_index || "cpu")}</span>` +
          `<span class="badge neutral">KV ${esc(res.kv_cache || kv)}</span>` +
          `<span class="badge ${fitCls}">${esc(fitTxt)}</span>`;
        metaEl.classList.remove("hidden");
      }
      if (warnEl) {
        if (warnings.length) {
          warnEl.textContent = warnings.join(" ");
          warnEl.classList.remove("hidden");
        } else {
          warnEl.textContent = "";
          warnEl.classList.add("hidden");
        }
      }
      const setupCmd = res.setup_cmd || `bash scripts/linux_setup.sh --profile local --backend ${usedBackend} --model ${modelInput} --source ${src} --skip-start`;
      out.textContent = `# 1) Linux 一键环境准备\n${setupCmd}\n\n# 2) 启动推理服务 (${usedBackend})\n${res.launch_cmd || "—"}`;
      if (envBox) envBox.textContent = res.env_preview || "";
      if (cfgBox) cfgBox.textContent = res.config_preview || "";
      if (listEl) {
        const items = Array.isArray(res.checklist) ? res.checklist : [];
        listEl.innerHTML = items.map((c) =>
          `<li><label><input type="checkbox" ${c.done ? "checked" : ""} /> <span>${esc(c.label || c.id || "")}</span></label></li>`
        ).join("");
      }
      if (detailsEl) detailsEl.classList.remove("hidden");
    } catch (recErr) {
      // 兼容旧版仅暴露 /api/vllm-command 的后端
      const actualBackend = backend === "auto" ? (gpu.startsWith("rtx3050") ? "ollama" : "vllm") : backend;
      if (metaEl) metaEl.classList.add("hidden");
      if (detailsEl) detailsEl.classList.add("hidden");
      try {
        const res = await api(
          `/api/vllm-command?model_id=${encodeURIComponent(modelInput)}&gpu=${encodeURIComponent(gpu)}` +
          `&source=${encodeURIComponent(src)}&backend=${encodeURIComponent(actualBackend)}&kv_cache=${encodeURIComponent(kv)}`
        );
        const linuxCmd = `bash scripts/linux_setup.sh --profile local --backend ${actualBackend} --model ${modelInput} --source ${src}`;
        if (warnEl) {
          if (res.vram_warning) {
            warnEl.textContent = res.vram_warning;
            warnEl.classList.remove("hidden");
          } else {
            warnEl.classList.add("hidden");
          }
        }
        out.textContent = `# 1) Linux 一键环境准备\n${linuxCmd}\n\n# 2) 启动推理服务 (${actualBackend})\n${res.command || "—"}`;
      } catch (err) {
        out.textContent = `生成命令失败：${err.message || recErr.message}`;
      }
    }
  }

  async function runWizardValidate() {
    const box = $("wizValidateResult");
    if (!box) return;
    box.innerHTML = `<div class="muted">正在校验本地配置…</div>`;
    try {
      const res = await api("/api/setup/validate", { method: "POST", body: "{}" });
      const checks = res.checks || [];
      const badgeCls = res.overall === "ready" ? "pass" : res.overall === "warn" ? "warn" : "fail";
      box.innerHTML =
        `<div class="env-row"><div class="env-row-top"><strong>校验总评</strong><span class="badge ${badgeCls}">${esc(res.overall || "done")}</span></div>` +
        (res.next_action ? `<div class="env-detail">${esc(res.next_action)}</div>` : "") + `</div>` +
        checks.map((c) => {
          const st = String(c.status || (c.ok ? "PASS" : "FAIL")).toUpperCase();
          return `<div class="env-row"><div class="env-row-top"><strong>${esc(c.label || c.id || c.name)}</strong><span class="badge ${st === "PASS" ? "pass" : st === "WARN" ? "warn" : "fail"}">${esc(st)}</span></div>` +
            `<div class="env-detail">${esc(c.detail || c.message || "")}</div></div>`;
        }).join("");
      toast(`配置校验：${res.overall || "完成"}`, res.overall === "ready" ? "success" : "warn");
    } catch (err) {
      box.innerHTML = `<div class="env-hint">校验失败：${esc(err.message)}</div>`;
      toast(`配置校验失败：${err.message}`, "error");
    }
  }

  function renderWizardCloudCards() {
    const box = $("wizCloudCards");
    if (!box) return;
    const providers = state.modelsData?.cloud_providers || state.modelsData?.catalog?.cloud_providers || [];
    if (!providers.length) {
      box.innerHTML = `<div class="empty-muted">暂未加载云厂商预设</div>`;
      return;
    }
    const curUrl = $("wizCloudUrl").value.trim() || $("cfgBaseUrl").value.trim();
    box.innerHTML = providers.map((p) =>
      `<button type="button" class="cloud-card ${p.base_url && curUrl === p.base_url ? "active" : ""}" data-wiz-cloud="${esc(p.id)}">` +
        `<strong>${esc(p.label || p.id)}</strong>` +
        `<span>${esc(p.default_model || p.base_url || "自定义端点")}</span>` +
      `</button>`
    ).join("");
    box.querySelectorAll("[data-wiz-cloud]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = providers.find((x) => x.id === btn.dataset.wizCloud);
        if (!p) return;
        $("wizCloudUrl").value = p.base_url || "";
        if (p.default_model) $("wizCloudModel").value = p.default_model;
        box.querySelectorAll(".cloud-card").forEach((c) => c.classList.toggle("active", c === btn));
      });
    });
  }

  async function applyAndProbeWizardCloud() {
    const out = $("wizCloudProbeOut");
    const base_url = $("wizCloudUrl").value.trim();
    const model = $("wizCloudModel").value.trim();
    const api_key = $("wizCloudKey").value.trim();
    if (!base_url || !model) {
      toast("请先填写 Base URL 与模型名", "warn");
      return;
    }
    try {
      const cfg = await api("/api/config", {
        method: "POST",
        body: JSON.stringify({
          llm_base_url: base_url,
          llm_model: model,
          llm_api_key: api_key || undefined,
          save_env_local: true,
        }),
      });
      $("cfgBaseUrl").value = base_url;
      $("cfgModel").value = model;
      $("modelChipLabel").textContent = cfg.llm_model;
      updateWelcomeStatus();
      out.innerHTML = `<div class="muted">已保存，正在体检连通性…</div>`;
      const probe = await api("/api/probe", {
        method: "POST",
        body: JSON.stringify({ base_url, model, api_key: api_key || "" }),
      });
      out.innerHTML = (probe.results || []).map((r) =>
        `<div class="env-row"><div class="env-row-top"><strong>${esc(r.stage)}</strong><span class="badge ${r.status === "PASS" ? "pass" : r.status === "FAIL" ? "fail" : "neutral"}">${esc(r.status)}</span></div>` +
        `<div class="env-detail">${esc(r.detail)}</div></div>`
      ).join("");
      toast(probe.all_ok ? "云端点保存并体检通过" : "已保存，但连通性体检有异常", probe.all_ok ? "success" : "warn");
    } catch (err) {
      out.innerHTML = `<div class="env-hint">操作失败：${esc(err.message)}</div>`;
      toast(`云端点配置失败：${err.message}`, "error");
    }
  }

  // ── Hugging Face Live Search & VRAM Fit Panel ───────────────────────────────
  async function searchHfModels() {
    const q = $("hfSearchInput")?.value.trim() || "";
    const source = $("hfSourceSelect")?.value || "hf-mirror";
    const list = $("hfResultsList");
    if (!q) { toast("请输入要搜索的模型关键词", "warn"); return; }
    list.innerHTML = `<div class="muted">正在搜索 ${esc(source)}…</div>`;
    try {
      const res = await api(`/api/hf/search?q=${encodeURIComponent(q)}&source=${encodeURIComponent(source)}&limit=10`);
      const models = res.models || [];
      if (res.error) {
        list.innerHTML = `<div class="env-hint">${esc(res.error)}</div>`;
        return;
      }
      if (!models.length) {
        list.innerHTML = `<div class="empty-muted">未找到匹配仓库</div>`;
        return;
      }
      list.innerHTML = models.map((m) =>
        `<div class="hf-row" data-hf-repo="${esc(m.repo_id)}">` +
          `<div class="hf-row-top">` +
            `<strong>${esc(m.repo_id)}</strong>` +
            `<span class="inline-actions">` +
              (m.quant_hint ? `<span class="badge neutral">${esc(m.quant_hint)}</span>` : "") +
              (m.backend_hint ? `<span class="badge accent">${esc(m.backend_hint)}</span>` : "") +
              (m.gated ? `<span class="badge warn">需 Token</span>` : "") +
            `</span>` +
          `</div>` +
          `<div class="hf-row-meta">` +
            `<span>↓ ${Number(m.downloads || 0).toLocaleString()}</span>` +
            `<span>♥ ${Number(m.likes || 0).toLocaleString()}</span>` +
            `<button type="button" class="btn sm" data-hf-inspect="${esc(m.repo_id)}">显存预检</button>` +
            `<button type="button" class="btn sm primary" data-hf-dl="${esc(m.repo_id)}">下载</button>` +
          `</div>` +
          `<div class="hf-inspect-slot hidden"></div>` +
        `</div>`
      ).join("");
      list.querySelectorAll("[data-hf-inspect]").forEach((btn) => {
        btn.addEventListener("click", () => inspectHfRepo(btn.dataset.hfInspect, source, btn.closest(".hf-row")));
      });
      list.querySelectorAll("[data-hf-dl]").forEach((btn) => {
        btn.addEventListener("click", () => {
          $("dlRepoInput").value = btn.dataset.hfDl;
          $("dlSourceSelect").value = source;
          startDownload(false);
        });
      });
    } catch (err) {
      list.innerHTML = `<div class="env-hint">搜索失败：${esc(err.message)}</div>`;
      toast(`HF 搜索失败：${err.message}`, "error");
    }
  }

  async function inspectHfRepo(repoId, source, rowEl) {
    const slot = rowEl?.querySelector(".hf-inspect-slot");
    if (!slot) return;
    slot.classList.remove("hidden");
    slot.innerHTML = `<div class="hf-inspect-box">正在分析文件体积与量化格式…</div>`;
    const vram = detectedGpuVramGb() || 0;
    try {
      const info = await api(`/api/hf/inspect?repo_id=${encodeURIComponent(repoId)}&source=${encodeURIComponent(source)}&vram_gb=${encodeURIComponent(vram.toFixed(1))}`);
      const fitMap = {
        comfortable: ["舒适 · 可直接运行", "pass"],
        tight: ["紧凑 · 建议缩减上下文/用 q8_0 KV", "warn"],
        too_large: ["超出显存 · 建议换量化或云端", "fail"],
        unknown: ["未知体积", "neutral"],
      };
      const [fitTxt, fitCls] = fitMap[info.fit] || fitMap.unknown;
      slot.innerHTML =
        `<div class="hf-inspect-box">` +
          `<div class="inline-actions"><span class="badge ${fitCls}">${esc(fitTxt)}</span>` +
          `<span class="mono-sm">${info.size_gb ?? "?"} GB · 估算显存 ≥${info.min_vram_gb ?? "?"} GB · 推荐 ${esc(info.recommended_backend || "—")}</span></div>` +
          (info.suggested_flags?.length ? `<div class="mono-sm muted">${esc(info.suggested_flags.join(" "))}</div>` : "") +
        `</div>`;
    } catch (err) {
      slot.innerHTML = `<div class="env-hint">预检失败：${esc(err.message)}</div>`;
    }
  }

  // ── Pure-SVG Charts Gallery & 2x PNG Export ─────────────────────────────────
  let _cachedCharts = [];
  async function renderChartsGallery(openModal = false) {
    if (!window.CoCharts) return;
    const grid = $("chartsGalleryGrid");
    try {
      const summary = await api("/api/benchmarks/summary");
      _cachedCharts = window.CoCharts.renderAll(summary);
      const banner = `<div class="mini-hint" style="grid-column:1/-1">以下图表均为历史归档基准（Qwen3-8B-GPTQ-Int4 · Tesla T4 实测/回放与确定性离线基准），不是本次运行的结果。</div>`;
      const tileHtml = (c, modal) =>
        `<div class="chart-tile">` +
          `<div class="chart-tile-head"><strong>${esc(c.title)}</strong>` +
            `<div class="inline-actions">` +
              (modal
                ? `<button type="button" class="btn sm" data-chart-svg="${esc(c.id)}">导出 SVG</button>` +
                  `<button type="button" class="btn sm primary" data-chart-png="${esc(c.id)}">导出 2× PNG</button>`
                : `<button type="button" class="link-btn" data-chart-svg="${esc(c.id)}">SVG</button>` +
                  `<button type="button" class="link-btn" data-chart-png="${esc(c.id)}">PNG</button>`) +
            `</div>` +
          `</div>` +
          `<div class="chart-tile-svg">${c.svg}</div>` +
        `</div>`;
      if (grid) {
        grid.innerHTML = banner + _cachedCharts.map((c) => tileHtml(c, false)).join("");
        bindChartExportButtons(grid);
      }
      if (openModal) {
        const body = $("chartModalBody");
        if (body) {
          body.innerHTML = banner + _cachedCharts.map((c) => tileHtml(c, true)).join("");
          bindChartExportButtons(body);
        }
        if (!$("chartModal").open) $("chartModal").showModal();
      }
    } catch (err) {
      if (grid) grid.innerHTML = `<div class="empty-muted">图表汇总加载失败：${esc(err.message)}</div>`;
    }
  }

  function bindChartExportButtons(root) {
    root.querySelectorAll("[data-chart-svg]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const item = _cachedCharts.find((x) => x.id === btn.dataset.chartSvg);
        if (item) { window.CoCharts.downloadSvg(item.svg, `coagentos-${item.id}.svg`); toast(`已导出 ${item.id}.svg`, "success", 2000); }
      });
    });
    root.querySelectorAll("[data-chart-png]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const item = _cachedCharts.find((x) => x.id === btn.dataset.chartPng);
        if (!item) return;
        try {
          await window.CoCharts.downloadPng2x(item.svg, `coagentos-${item.id}.png`);
          toast(`已导出 ${item.id}.png (2×)`, "success", 2000);
        } catch (err) {
          toast(`PNG 导出失败：${err.message}`, "error");
        }
      });
    });
  }

  function detectedGpuVramGb() {
    const gpus = state.envReport?.gpu?.gpus || [];
    if (!gpus.length) return null;
    const maxMb = Math.max(...gpus.map((g) => Number(g.memory_total_mb) || 0));
    return maxMb > 0 ? maxMb / 1024 : null;
  }

  function vramFitInfo(minVramGb) {
    const vram = detectedGpuVramGb();
    if (vram == null) return { cls: "", title: "未检测到本地 GPU（以云端显存为准）" };
    if (vram + 0.5 >= minVramGb) return { cls: "ok", title: `本机 ${vram.toFixed(0)}GB 显存可运行` };
    if (vram >= minVramGb * 0.75) return { cls: "warn", title: `本机 ${vram.toFixed(0)}GB 显存偏紧` };
    return { cls: "err", title: `本机 ${vram.toFixed(0)}GB 显存不足（需 ≥${minVramGb}GB）` };
  }

  async function loadModels() {
    try {
      const data = await api("/api/models");
      state.modelsData = data;
      state.modelsLoaded = true;
      renderCloudAndGpuPresets(data);
      renderModelCatalog(data);
      updateDownloadUI(data.download);
      updateWelcomeStatus();
      loadVllmCmd();
      if (!state.envLoaded) {
        api("/api/env").then((rep) => {
          state.envReport = rep;
          state.envLoaded = true;
          renderDeployRecommendation(rep.deploy_recommendation);
          if (state.modelsData) renderModelCatalog(state.modelsData);
        }).catch(() => {});
      } else {
        renderDeployRecommendation(state.envReport?.deploy_recommendation);
      }
    } catch (err) {
      toast(`加载模型目录失败：${err.message}`, "error");
    }
  }

  function renderDeployRecommendation(rec) {
    const card = $("deployRecCard");
    if (!card) return;
    if (!rec || !rec.recommended_mode) {
      card.classList.add("hidden");
      return;
    }
    const isLow = rec.recommended_mode === "local_light_or_cloud";
    card.className = `deploy-rec-card ${isLow ? "warn" : "ok"}`;
    const vramGb = rec.vram_mb ? `${(Number(rec.vram_mb) / 1024).toFixed(1)} GB` : "未检测到独立显卡";
    $("deployRecTitle").textContent = isLow ? "建议：本机轻量化 ≤4B，或切换云算力 / 云 API" : "建议：本机可直接部署目标模型";
    $("deployRecBadge").textContent = `VRAM ${vramGb}`;
    $("deployRecBadge").className = `badge ${isLow ? "warn" : "pass"}`;
    $("deployRecReason").textContent = rec.reason || (isLow
      ? `当前显存不足以运行 ${rec.selected_model_id || "目标模型"}（需 ≥${rec.min_vram_gb ?? "?"}GB），建议改用 ≤4B 本地量化或连接云 GPU / OpenAI 兼容 API。`
      : `当前显存满足 ${rec.selected_model_id || "目标模型"} 部署需求。`);

    const actions = $("deployRecActions");
    const btns = [];
    for (const cid of (rec.local_light_candidates || []).slice(0, 3)) {
      btns.push(`<button type="button" class="btn sm" data-rec-model="${esc(cid)}">切换轻量化 ${esc(cid)}</button>`);
    }
    if (isLow) {
      btns.push(`<button type="button" class="btn sm primary" data-rec-cloud="1">查看云端预设 ↓</button>`);
    }
    actions.innerHTML = btns.join("");
    actions.querySelectorAll("[data-rec-model]").forEach((b) => {
      b.addEventListener("click", () => {
        const id = b.dataset.recModel;
        const modelObj = (state.modelsData?.catalog?.models || []).find((m) => m.id === id);
        $("dlRepoInput").value = id;
        $("cfgModel").value = modelObj?.served_name || id;
        loadVllmCmd();
        toast(`已填入轻量化模型 ${modelObj?.served_name || id}（保存后生效）`, "info");
      });
    });
    actions.querySelector("[data-rec-cloud]")?.addEventListener("click", () => {
      $("cloudPresetsWrap")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  }

  function renderCloudAndGpuPresets(data) {
    // Hydrate 7-tier GPU selector from catalog presets if available
    const gpuPresets = data.gpu_presets || data.catalog?.gpu_presets;
    const gpuSel = $("gpuProfileSelect");
    if (Array.isArray(gpuPresets) && gpuPresets.length && gpuSel) {
      const prev = gpuSel.value || "t4";
      gpuSel.innerHTML = gpuPresets.map((g) => {
        const id = g.id || g.key || "";
        const label = g.label || g.name || `${id.toUpperCase()} (${g.vram_gb ?? "?"}GB)`;
        return `<option value="${esc(id)}">${esc(label)}</option>`;
      }).join("");
      if ([...gpuSel.options].some((o) => o.value === prev)) gpuSel.value = prev;
      else if ([...gpuSel.options].some((o) => o.value === "t4")) gpuSel.value = "t4";
    }

    // Hydrate local/cloud provider preset chips (never overwrites API Key)
    const providers = data.cloud_providers || data.catalog?.cloud_providers;
    const wrap = $("cloudPresetsWrap");
    const grid = $("cloudPresetGrid");
    const noteEl = $("cloudComplianceNote");
    if (!Array.isArray(providers) || !providers.length || !wrap || !grid) {
      wrap?.classList.add("hidden");
      return;
    }
    wrap.classList.remove("hidden");
    const curUrl = $("cfgBaseUrl").value.trim();
    grid.innerHTML = providers.map((p) => {
      const pid = p.id || "";
      const active = p.base_url && curUrl === p.base_url;
      return `<button type="button" class="cloud-preset-btn ${active ? "active" : ""}" data-cloud-id="${esc(pid)}" title="${esc(p.note || p.compliance_note || "")}">${esc(p.label || p.name || pid)}</button>`;
    }).join("");

    grid.querySelectorAll("[data-cloud-id]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = providers.find((x) => (x.id || "") === btn.dataset.cloudId);
        if (!p) return;
        if (typeof p.base_url === "string") $("cfgBaseUrl").value = p.base_url;
        if (typeof p.default_model === "string" && p.default_model) $("cfgModel").value = p.default_model;
        else if (typeof p.model === "string" && p.model) $("cfgModel").value = p.model;
        grid.querySelectorAll(".cloud-preset-btn").forEach((b) => b.classList.toggle("active", b === btn));
        const note = p.note || p.compliance_note || "";
        if (noteEl) {
          noteEl.textContent = note;
          noteEl.classList.toggle("hidden", !note);
        }
        toast(`已应用「${p.label || p.name || p.id}」预设（未修改 API Key）`, "info", 2600);
      });
    });
  }

  function renderModelCatalog(data) {
    const models = data.catalog?.models || [];
    const local = data.local_models || [];
    const curId = $("dlRepoInput").value.trim();

    const isDownloaded = (m) => local.some((lm) => {
      const name = String(lm.name || "").toLowerCase();
      const repoTail = (m.ms_repo || m.hf_repo || "").split("/").pop()?.toLowerCase() || "";
      return name.includes(m.id.toLowerCase()) || (repoTail && name.includes(repoTail));
    });

    // Group by compliance / compliance_label gracefully
    const groups = new Map();
    for (const m of models) {
      const key = m.compliance || "other";
      const label = m.compliance_label || (key === "compliant_8b" ? "≤8B 合规" : key === "compliant_light" ? "≤4B 轻量化·本机可跑" : key === "upgrade_9b" ? "9B 升级·需确认赛题原文" : "可选模型");
      if (!groups.has(key)) groups.set(key, { key, label, items: [] });
      groups.get(key).items.push(m);
    }
    const orderedGroups = [...groups.values()].sort((a, b) => {
      const ia = COMPLIANCE_ORDER.indexOf(a.key);
      const ib = COMPLIANCE_ORDER.indexOf(b.key);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });

    $("modelCatalog").innerHTML = orderedGroups.map((g) => {
      const badgeCls = g.key === "upgrade_9b" ? "warn" : g.key === "compliant_light" ? "accent" : "pass";
      return (
        `<section class="catalog-group">` +
          `<div class="catalog-group-title"><span class="badge ${badgeCls}">${esc(g.label)}</span><span class="muted">${g.items.length} 个预设</span></div>` +
          `<div class="model-grid">` +
            g.items.map((m) => {
              const fit = vramFitInfo(Number(m.min_vram_gb || 0));
              const downloaded = isDownloaded(m);
              return (
                `<div class="model-card ${curId === m.id ? "active" : ""}" data-id="${esc(m.id)}" data-served="${esc(m.served_name || m.id)}">` +
                  `<div class="model-card-top">` +
                    `<strong>${esc(m.name)}</strong>` +
                    `<span class="inline-actions">` +
                      (m.role_tag ? `<span class="badge neutral">${esc(m.role_tag)}</span>` : "") +
                      (downloaded ? `<span class="badge pass">已下载</span>` : (m.default ? `<span class="badge accent">默认</span>` : "")) +
                    `</span>` +
                  `</div>` +
                  `<div class="model-card-meta">` +
                    `<span class="dot ${fit.cls}" title="${esc(fit.title)}"></span>` +
                    `<span class="mono-sm">${esc(m.quant || "")}</span>` +
                    `<span class="mono-sm">${m.size_gb ?? "?"} ${esc(data.catalog?.size_unit || "GiB")}</span>` +
                    `<span class="mono-sm">VRAM ≥${m.min_vram_gb ?? "?"}GB</span>` +
                  `</div>` +
                  (m.summary ? `<div class="model-card-summary">${esc(m.summary)}</div>` : "") +
                  `<div class="model-card-actions">` +
                    `<button type="button" class="btn sm primary" data-pick-model="${esc(m.id)}" data-pick-served="${esc(m.served_name || m.id)}">选用</button>` +
                    `<button type="button" class="btn sm" data-dl-model="${esc(m.id)}">下载</button>` +
                    (downloaded ? `<button type="button" class="btn sm" data-verify-model="${esc(m.id)}">校验完整性</button>` : "") +
                  `</div>` +
                `</div>`
              );
            }).join("") +
          `</div>` +
        `</section>`
      );
    }).join("") || `<div class="empty-muted">模型目录为空</div>`;

    $("modelCatalog").querySelectorAll("[data-pick-model]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.pickModel;
        const served = btn.dataset.pickServed;
        $("dlRepoInput").value = id;
        $("cfgModel").value = served;
        $("modelCatalog").querySelectorAll(".model-card").forEach((c) => c.classList.toggle("active", c.dataset.id === id));
        loadVllmCmd();
        toast(`已选中 ${served}（保存端点后生效）`, "info", 2400);
      });
    });
    $("modelCatalog").querySelectorAll("[data-dl-model]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("dlRepoInput").value = btn.dataset.dlModel;
        $("modelCatalog").querySelectorAll(".model-card").forEach((c) => c.classList.toggle("active", c.dataset.id === btn.dataset.dlModel));
        startDownload(false);
      });
    });
    $("modelCatalog").querySelectorAll("[data-verify-model]").forEach((btn) => {
      btn.addEventListener("click", () => verifyModel(btn.dataset.verifyModel));
    });

    // Local models list with verify button
    const localEl = $("localModelsList");
    if (!local.length) {
      localEl.innerHTML = `<div class="muted">未检测到本地权重（默认目录：${esc(data.models_dir || ".coagent/models")}）</div>`;
    } else {
      localEl.innerHTML = local.map((m) =>
        `<div class="env-row">` +
          `<div class="env-row-top">` +
            `<strong>${esc(m.name)}</strong>` +
            `<div class="inline-actions">` +
              `<span class="badge ${m.ready ? "pass" : "warn"}">${m.ready ? "就绪" : "待完成"} · ${m.size_gb ?? 0} GB</span>` +
              `<button type="button" class="btn sm" data-verify-dir="${esc(m.path || m.name)}">校验完整性</button>` +
            `</div>` +
          `</div>` +
          (m.path ? `<div class="muted mono-sm">${esc(m.path)}</div>` : "") +
        `</div>`
      ).join("");
      localEl.querySelectorAll("[data-verify-dir]").forEach((b) => {
        b.addEventListener("click", () => verifyModel(b.dataset.verifyDir));
      });
    }
  }

  async function verifyModel(target) {
    toast("正在校验模型权重完整性…", "info", 2200);
    try {
      const isPath = /[\\/]/.test(String(target || ""));
      const payload = isPath ? { path: target, target_dir: target } : { model_id: target };
      const res = await api("/api/models/verify", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      const ok = res.ok !== false && res.status !== "error" && res.valid !== false;
      toast(ok ? `完整性校验通过：${target}` : `校验发现问题：${res.error || res.message || target}`, ok ? "success" : "warn", 4200);
    } catch (err) {
      toast(err.status === 404 || err.status === 405 ? "当前后端暂未启用 /api/models/verify 接口" : `校验失败：${err.message}`, "error");
    }
  }

  async function loadVllmCmd() {
    const warnEl = $("vllmVramWarning");
    try {
      const modelId = $("dlRepoInput").value.trim() || "qwen3-8b-awq";
      const gpu = $("gpuProfileSelect").value || "t4";
      const src = $("vllmSourceSelect")?.value || "modelscope";
      const res = await api(`/api/vllm-command?model_id=${encodeURIComponent(modelId)}&gpu=${encodeURIComponent(gpu)}&source=${encodeURIComponent(src)}`);
      if (warnEl) {
        warnEl.textContent = res.vram_warning || "";
        warnEl.classList.toggle("hidden", !res.vram_warning);
      }
      $("vllmCmdBox").textContent = (res.source_warning ? `# ⚠ ${res.source_warning}\n` : "") + (res.command || "—");
      if (res.source_warning) toast(res.source_warning, "warn", 4500);
    } catch (err) {
      if (warnEl) warnEl.classList.add("hidden");
      $("vllmCmdBox").textContent = `加载失败：${err.message}`;
    }
  }

  function formatEta(downloadedMb, totalMb, speedMbS) {
    if (!totalMb || !speedMbS || speedMbS <= 0.01) return "";
    const remSec = Math.max(0, (totalMb - downloadedMb) / speedMbS);
    if (remSec < 60) return `剩余 ${Math.ceil(remSec)}s`;
    const m = Math.floor(remSec / 60);
    const s = Math.floor(remSec % 60);
    return `剩余 ${m}m${String(s).padStart(2, "0")}s`;
  }

  function updateDownloadUI(st) {
    if (!st) return;
    const status = st.status || (st.ev === "state" ? "idle" : null);
    const effectiveStatus = status || (st.downloaded_mb != null ? "downloading" : "idle");
    const badgeLabels = {
      downloading: ["下载中", "accent"],
      done: ["已完成", "pass"],
      error: ["失败", "fail"],
      cancelled: ["已取消", "warn"],
      dry_run: ["预检完成", "ok"],
      idle: ["空闲", "neutral"],
    };
    const [bTxt, bCls] = badgeLabels[effectiveStatus] || ["空闲", "neutral"];
    $("dlStatusBadge").textContent = bTxt;
    $("dlStatusBadge").className = `badge ${bCls}`;
    $("dlCancelBtn").classList.toggle("hidden", effectiveStatus !== "downloading");

    if (effectiveStatus !== "idle") {
      $("dlProgressPanel").classList.remove("hidden");
      $("dlProgressMsg").textContent = st.message || "处理中…";
      const pct = Number(st.pct || 0);
      const fill = $("dlProgressFill");
      fill.style.width = `${Math.min(100, Math.max(0, pct))}%`;
      fill.classList.toggle("indeterminate", effectiveStatus === "downloading" && pct < 2);
      const dlMb = Number(st.downloaded_mb || 0);
      const totMb = Number(st.total_mb || 0);
      $("dlProgressStats").textContent = totMb ? `${pct.toFixed(1)}% · ${dlMb.toFixed(0)}/${totMb.toFixed(0)} MB` : `${pct.toFixed(1)}%`;

      const speed = Number(st.speed_mb_s || 0);
      const metaParts = [];
      if (speed > 0) metaParts.push(`${speed.toFixed(1)} MB/s`);
      const eta = formatEta(dlMb, totMb, speed);
      if (eta && effectiveStatus === "downloading") metaParts.push(eta);
      if (st.file) metaParts.push(st.file);
      $("dlProgressMeta").textContent = metaParts.join(" · ");
    }

    if (effectiveStatus === "done" && state.modelsLoaded) {
      // Auto-refresh local models list after download finishes
      setTimeout(() => { loadModels(); }, 400);
    }
  }

  async function startDownload(dryRun) {
    try {
      await api("/api/models/download", {
        method: "POST",
        body: JSON.stringify({
          model: $("dlRepoInput").value.trim(),
          source: $("dlSourceSelect").value,
          target_dir: $("dlTargetInput").value.trim(),
          token: $("dlTokenInput").value.trim(),
          dry_run: dryRun,
        }),
      });
      toast(dryRun ? "正在预检文件大小…" : "已开始后台断点续传下载", "info");
    } catch (err) {
      toast(`下载启动失败：${err.message}`, "error");
    }
  }

  async function loadEnv() {
    try {
      const rep = await api("/api/env");
      state.envReport = rep;
      state.envLoaded = true;
      const cls = { PASS: "pass", WARN: "warn", FAIL: "fail", SKIP: "neutral" };
      const sum = rep.summary || {};
      const counts = {
        PASS: sum.PASS ?? (rep.checks || []).filter((c) => c.status === "PASS").length,
        WARN: sum.WARN ?? (rep.checks || []).filter((c) => c.status === "WARN").length,
        FAIL: sum.FAIL ?? (rep.checks || []).filter((c) => c.status === "FAIL").length,
      };
      $("envSummaryBar").classList.remove("hidden");
      $("envSummaryBar").innerHTML =
        `<strong>自检汇总</strong>` +
        `<span class="badge pass">PASS ${counts.PASS}</span>` +
        `<span class="badge warn">WARN ${counts.WARN}</span>` +
        `<span class="badge ${counts.FAIL ? "fail" : "neutral"}">FAIL ${counts.FAIL}</span>`;
      $("envChecksList").innerHTML = (rep.checks || []).map((c) =>
        `<div class="env-row">` +
          `<div class="env-row-top"><strong>${esc(c.label)}</strong><span class="badge ${cls[c.status] || "neutral"}">${esc(c.status)}</span></div>` +
          `<div class="env-detail">${esc(c.detail)}</div>` +
          (c.hint ? `<div class="env-hint">↳ ${esc(c.hint)}</div>` : "") +
        `</div>`
      ).join("") || `<div class="empty-muted">无检测项</div>`;
      if (state.modelsData) renderModelCatalog(state.modelsData);
      renderDeployRecommendation(rep.deploy_recommendation);
    } catch (err) {
      toast(`环境自检失败：${err.message}`, "error");
    }
  }

  // ── Command Palette (⌘K) ────────────────────────────────────────────────────
  function buildPaletteCommands() {
    const cmds = [
      { id: "new", label: "新建诊断任务", group: "会话", kbd: "⌘N", run: createNewSession },
      { id: "theme", label: "切换浅色 / 深色主题", group: "外观", kbd: "", run: toggleTheme },
      { id: "sb", label: "显示 / 隐藏侧边栏", group: "布局", kbd: "⌘B", run: () => toggleSidebar(!state.sidebarCollapsed) },
      { id: "dr", label: "显示 / 隐藏审查面板", group: "布局", kbd: "⌘J", run: () => setDrawer(!state.drawerOpen) },
      { id: "zen", label: "切换宽屏审查模式", group: "布局", kbd: "", run: () => { if (!state.drawerOpen) setDrawer(true); toggleDrawerZen(); } },
      { id: "tab-diff", label: "打开「变更 Diff」面板", group: "面板", kbd: "", run: () => setDrawer(true, "diff") },
      { id: "tab-trace", label: "打开「轨迹与性能」面板", group: "面板", kbd: "", run: () => setDrawer(true, "trace") },
      { id: "tab-report", label: "打开「报告与审计」面板", group: "面板", kbd: "", run: () => setDrawer(true, "report") },
      { id: "tab-logs", label: "打开「事件日志」面板", group: "面板", kbd: "", run: () => setDrawer(true, "logs") },
      { id: "set-ep", label: "设置：模型与端点", group: "设置", kbd: "", run: () => openSettings("endpoint") },
      { id: "set-dl", label: "设置：模型权重与下载", group: "设置", kbd: "", run: () => openSettings("download") },
      { id: "set-env", label: "设置：环境与自检", group: "设置", kbd: "", run: () => openSettings("env") },
    ];
    for (const s of state.sessions.slice(0, 8)) {
      cmds.push({ id: `s:${s.id}`, label: s.title || "未命名会话", group: "会话", kbd: "", run: () => openSession(s.id) });
    }
    return cmds;
  }

  function renderPaletteList() {
    const q = $("cmdSearchInput").value.trim().toLowerCase();
    const all = buildPaletteCommands();
    state.paletteItems = q ? all.filter((c) => `${c.label} ${c.group}`.toLowerCase().includes(q)) : all;
    if (state.paletteIndex >= state.paletteItems.length) state.paletteIndex = 0;
    const list = $("cmdList");
    if (!state.paletteItems.length) {
      list.innerHTML = `<div class="empty-muted">无匹配命令</div>`;
      return;
    }
    list.innerHTML = state.paletteItems.map((c, i) =>
      `<button type="button" class="palette-item ${i === state.paletteIndex ? "selected" : ""}" role="option" data-pidx="${i}">` +
        `<span>${esc(c.label)}</span>` +
        `<span class="inline-actions"><span class="p-group">${esc(c.group)}</span>${c.kbd ? `<kbd class="kbd-hint">${esc(c.kbd)}</kbd>` : ""}</span>` +
      `</button>`
    ).join("");
    list.querySelectorAll("[data-pidx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const item = state.paletteItems[Number(btn.dataset.pidx)];
        $("cmdPalette").close();
        item?.run();
      });
    });
  }

  function openPalette() {
    const dlg = $("cmdPalette");
    if (dlg.open) { dlg.close(); return; }
    $("cmdSearchInput").value = "";
    state.paletteIndex = 0;
    renderPaletteList();
    dlg.showModal();
    $("cmdSearchInput").focus();
  }

  function toggleTheme() {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    safeStorageSet(STORAGE_KEYS.theme, next);
    renderDag();
    renderEfficiency();
  }

  // ── Live EventSource (Global Log / Download Stream) ─────────────────────────
  function connectSSE() {
    if (state.sse) state.sse.close();
    const es = new EventSource("/api/events");
    state.sse = es;
    es.onopen = () => {
      $("sseDot").className = "dot online";
      $("sseLabel").textContent = "已连接";
    };
    es.onerror = () => {
      $("sseDot").className = "dot err";
      $("sseLabel").textContent = "重连中";
    };
    es.onmessage = (e) => {
      try {
        const entry = JSON.parse(e.data);
        if (entry.channel === "hello") return;
        state.liveLogs.push(entry);
        if (state.liveLogs.length > 500) state.liveLogs.shift();
        if (state.drawerOpen && state.drawerTab === "logs") renderLogsTab(false);
        if (entry.channel === "download") updateDownloadUI(entry.data);
      } catch (_) {}
    };
  }

  // ── Event Bindings & Keyboard Shortcuts ─────────────────────────────────────
  function bindEvents() {
    bindRichContentDelegation($("messages"));
    bindRichContentDelegation($("inspectorReport"));

    // Sidebar / Topbar / Scrim
    $("collapseSidebarBtn").addEventListener("click", () => toggleSidebar(true));
    $("expandSidebarBtn").addEventListener("click", () => toggleSidebar(false));
    $("brandHome").addEventListener("click", createNewSession);
    $("newSessionBtn").addEventListener("click", createNewSession);
    $("sessionSearchInput").addEventListener("input", (e) => {
      state.sessionQuery = e.target.value;
      renderSessionList();
    });
    $("themeToggle").addEventListener("click", toggleTheme);
    $("backdropScrim").addEventListener("click", () => {
      if (state.drawerOpen) setDrawer(false);
      if (!state.sidebarCollapsed && isMobile()) toggleSidebar(true);
    });

    $("modelChipBtn").addEventListener("click", () => openSettings("endpoint"));
    $("openSettingsBtn").addEventListener("click", () => openSettings("endpoint"));
    $("cmdHintBtn").addEventListener("click", openPalette);
    $("drawerToggleBtn").addEventListener("click", () => setDrawer(!state.drawerOpen));
    $("expandDrawerBtn").addEventListener("click", toggleDrawerZen);
    $("closeDrawerBtn").addEventListener("click", () => setDrawer(false));
    document.querySelectorAll(".dr-tab").forEach((b) => {
      b.addEventListener("click", () => switchDrawerTab(b.dataset.dtab));
    });

    // Starter cards (Shift+Click inserts without sending)
    document.querySelectorAll(".starter").forEach((b) => {
      b.addEventListener("click", (e) => {
        const prompt = b.dataset.prompt || "";
        const scenario = b.dataset.scenario;
        const compare = b.dataset.compare === "1";
        if (scenario) $("scenarioSelect").value = scenario;
        state.compareEnabled = compare;
        $("comparePillBtn").setAttribute("aria-pressed", String(compare));
        updateContextPill();

        if (e.shiftKey) {
          const inp = $("composerInput");
          inp.value = prompt;
          inp.style.height = "auto";
          inp.style.height = `${Math.min(inp.scrollHeight, 200)}px`;
          inp.focus();
          return;
        }
        sendPrompt(prompt, {
          scenario,
          compare,
          force_intent: compare ? "compare" : "diagnose",
        });
      });
    });

    // Scroll-to-bottom tracking
    $("threadScroll").addEventListener("scroll", () => {
      $("scrollBottomBtn").classList.toggle("hidden", isNearBottom());
    });
    $("scrollBottomBtn").addEventListener("click", () => scrollThreadToBottom(true));

    // Composer & popover
    const input = $("composerInput");
    input.addEventListener("input", () => {
      input.style.height = "auto";
      input.style.height = `${Math.min(input.scrollHeight, 200)}px`;
    });
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        if (!state.streaming) sendPrompt();
      }
    });
    $("sendBtn").addEventListener("click", () => sendPrompt());
    $("contextPillBtn").addEventListener("click", (e) => {
      e.stopPropagation();
      const pop = $("contextPopover");
      const open = pop.classList.toggle("hidden") === false;
      $("contextPillBtn").setAttribute("aria-expanded", String(open));
    });
    document.addEventListener("click", (e) => {
      if (!e.target.closest(".popover-anchor")) {
        $("contextPopover").classList.add("hidden");
        $("contextPillBtn").setAttribute("aria-expanded", "false");
      }
    });
    $("modeSelect").addEventListener("change", updateContextPill);
    $("scenarioSelect").addEventListener("change", updateContextPill);
    document.querySelectorAll("#parallelSegGroup .seg").forEach((b) => {
      b.addEventListener("click", () => {
        state.maxParallel = Number(b.dataset.par) || 4;
        safeStorageSet(STORAGE_KEYS.maxParallel, String(state.maxParallel));
        updateContextPill();
      });
    });
    $("comparePillBtn").addEventListener("click", () => {
      state.compareEnabled = !state.compareEnabled;
      $("comparePillBtn").setAttribute("aria-pressed", String(state.compareEnabled));
    });

    // Diff & Sandbox controls
    $("backToPatchBtn").addEventListener("click", () => {
      state.workspacePreview = null;
      renderDiffDrawer();
    });
    document.querySelectorAll("#diffModeGroup .seg").forEach((b) => {
      b.addEventListener("click", () => {
        state.diffMode = b.dataset.dmode;
        const cur = (state.currentSession?.latest_diffs || []).find((d) => d.path === state.selectedDiffPath);
        if (cur) renderDiffCode(cur.hunks, cur.language, cur.diff);
      });
    });
    $("diffWrapBtn").addEventListener("click", () => {
      state.diffWrap = !state.diffWrap;
      if (state.workspacePreview) renderDiffDrawer();
      else {
        const cur = (state.currentSession?.latest_diffs || []).find((d) => d.path === state.selectedDiffPath);
        if (cur) renderDiffCode(cur.hunks, cur.language, cur.diff);
      }
    });
    $("copyDiffBtn").addEventListener("click", async () => {
      if (state.workspacePreview) return copyText(state.workspacePreview.content || "", "已复制文件内容");
      const cur = (state.currentSession?.latest_diffs || []).find((d) => d.path === state.selectedDiffPath);
      if (cur) await copyText(cur.diff || cur.after || "", "已复制 Diff");
    });
    $("applySandboxBtn").addEventListener("click", async () => {
      if (!state.currentSessionId || !state.selectedDiffPath) return;
      try {
        const res = await api(`/api/sessions/${encodeURIComponent(state.currentSessionId)}/apply-patch`, {
          method: "POST",
          body: JSON.stringify({ path: state.selectedDiffPath }),
        });
        state.currentSession.latest_diffs = res.diffs;
        renderDiffDrawer();
        renderAllMessages();
        loadSandbox();
        toast(`已安全写入沙盒：${res.path}`, "success");
      } catch (err) {
        toast(`写入沙盒失败：${err.message}`, "error");
      }
    });
    $("verifySandboxBtn").addEventListener("click", verifySandbox);
    $("rollbackSandboxBtn").addEventListener("click", rollbackSandbox);
    $("browseConfigBtn").addEventListener("click", async () => {
      try {
        const data = await api("/api/workspace-file?path=config/aios.config.yaml");
        state.workspacePreview = { ...data, summary: "仓库配置模板（只读浏览）" };
        renderDiffDrawer();
      } catch (err) {
        toast(`读取 config/aios.config.yaml 失败：${err.message}`, "error");
      }
    });

    // Trace / Report / Logs controls
    $("dagFilterClearBtn").addEventListener("click", () => {
      state.activeRoleFilter = null;
      applyStepRoleFilter();
      renderDag();
    });
    document.querySelectorAll("#effSourceGroup .seg").forEach((b) => {
      b.addEventListener("click", () => { state.effSrc = b.dataset.src; renderEfficiency(); });
    });
    document.querySelectorAll("#reportModeGroup .seg").forEach((b) => {
      b.addEventListener("click", () => { state.reportMode = b.dataset.rm; renderReportDrawer(); });
    });
    $("copyBoardBtn").addEventListener("click", () => {
      const jsonTxt = $("boardJsonBox").textContent || "{}";
      copyText(jsonTxt, "已复制黑板 JSON");
    });
    $("exportReportBtn").addEventListener("click", () => {
      const md = state.currentSession?.latest_report_md;
      if (!md) return toast("暂无诊断报告", "warn");
      downloadBlob(md, "sysdoctor-report.md", "text/markdown;charset=utf-8");
    });
    $("logSourceSelect").addEventListener("change", () => renderLogsTab(true));
    $("logSearchInput").addEventListener("input", () => renderLogsTab(false));
    $("logAutoScrollBtn").addEventListener("click", () => {
      state.logAutoScroll = !state.logAutoScroll;
      $("logAutoScrollBtn").setAttribute("aria-pressed", String(state.logAutoScroll));
      if (state.logAutoScroll) renderLogsTab(true);
    });
    $("clearLogsBtn").addEventListener("click", () => {
      state.liveLogs = [];
      renderLogsTab(false);
    });
    $("exportLogsBtn").addEventListener("click", () => {
      if (!state.liveLogs.length) return toast("暂无日志可导出", "warn");
      downloadBlob(state.liveLogs.map((l) => JSON.stringify(l)).join("\n"), "coagentos-trace.jsonl", "application/jsonl;charset=utf-8");
    });

    // Settings Modal (backdrop click + Esc + tabs + API key eye)
    const settingsDlg = $("settingsModal");
    $("closeSettingsBtn").addEventListener("click", () => settingsDlg.close());
    settingsDlg.addEventListener("click", (e) => {
      if (e.target === settingsDlg) settingsDlg.close();
    });
    document.querySelectorAll(".m-tab").forEach((b) => b.addEventListener("click", () => switchModalTab(b.dataset.mtab)));
    $("toggleApiKeyBtn").addEventListener("click", () => {
      const inp = $("cfgApiKey");
      const show = inp.type === "password";
      inp.type = show ? "text" : "password";
      $("toggleApiKeyBtn").textContent = show ? "隐藏" : "显示";
    });
    $("gpuProfileSelect").addEventListener("change", loadVllmCmd);
    $("vllmSourceSelect").addEventListener("change", loadVllmCmd);
    $("copyVllmBtn").addEventListener("click", () => copyText($("vllmCmdBox").textContent, "已复制 vLLM 命令"));
    $("saveCfgBtn").addEventListener("click", async () => {
      try {
        const res = await api("/api/config", {
          method: "POST",
          body: JSON.stringify({
            llm_model: $("cfgModel").value.trim(),
            llm_base_url: $("cfgBaseUrl").value.trim(),
            kernel_url: $("cfgKernelUrl").value.trim(),
            llm_api_key: $("cfgApiKey").value.trim() || undefined,
            max_parallel: Math.max(1, Math.min(8, Number($("cfgMaxParallel").value) || 4)),
            no_think: $("cfgNoThink").checked,
            strict_json: $("cfgStrictJson").checked,
            save_env_local: $("cfgSaveEnv").checked,
          }),
        });
        $("modelChipLabel").textContent = res.llm_model;
        updateWelcomeStatus();
        toast("配置已保存并实时生效", "success");
      } catch (err) {
        toast(`保存配置失败：${err.message}`, "error");
      }
    });
    $("renderCfgBtn").addEventListener("click", async () => {
      try {
        const r = await api("/api/config/render", { method: "POST" });
        toast(`已渲染 AIOS 配置：${r.path}`, "success");
      } catch (err) {
        toast(`渲染失败：${err.message}`, "error");
      }
    });
    $("probeBtn").addEventListener("click", async () => {
      $("probeResults").innerHTML = `<div class="muted">正在执行三层链路体检…</div>`;
      try {
        const res = await api("/api/probe", {
          method: "POST",
          body: JSON.stringify({
            base_url: $("cfgBaseUrl").value.trim(),
            api_key: $("cfgApiKey").value.trim(),
            model: $("cfgModel").value.trim(),
            kernel_url: $("cfgKernelUrl").value.trim(),
          }),
        });
        $("probeResults").innerHTML =
          (res.results || []).map((r) =>
            `<div class="env-row">` +
              `<div class="env-row-top"><strong>${esc(r.stage)}</strong><span class="badge ${r.status === "PASS" ? "pass" : r.status === "FAIL" ? "fail" : "neutral"}">${esc(r.status)}</span></div>` +
              `<div class="env-detail">${esc(r.detail)}</div>` +
              (r.hint ? `<div class="env-hint">↳ ${esc(r.hint)}</div>` : "") +
            `</div>`
          ).join("") +
          (res.comparison ? `<div class="muted" style="margin-top:4px">${esc(res.comparison)}</div>` : "");
        toast(res.all_ok ? "三层链路体检通过" : "体检发现异常，请查看详情", res.all_ok ? "success" : "warn");
      } catch (err) {
        $("probeResults").innerHTML = `<div class="env-hint">体检失败：${esc(err.message)}</div>`;
        toast(`体检失败：${err.message}`, "error");
      }
    });

    // Download & Env actions
    $("dlStartBtn").addEventListener("click", () => startDownload(false));
    $("dlDryRunBtn").addEventListener("click", () => startDownload(true));
    $("dlCancelBtn").addEventListener("click", async () => {
      try {
        await api("/api/models/cancel", { method: "POST" });
        toast("已请求取消下载", "info");
      } catch (err) {
        toast(`取消失败：${err.message}`, "error");
      }
    });
    $("recheckEnvBtn").addEventListener("click", loadEnv);
    $("initCacheBtn").addEventListener("click", async () => {
      try {
        await api("/api/setup/init-cache", { method: "POST" });
        toast("已初始化 .coagent 缓存目录", "success");
      } catch (err) {
        toast(`初始化失败：${err.message}`, "error");
      }
    });

    // Guided Wizard, HF Search & Chart Export Gallery bindings
    $("openWizardBtn")?.addEventListener("click", () => openSettings("wizard"));
    $("welcomeWizardBtn")?.addEventListener("click", () => openSettings("wizard"));
    $("welcomeChartsBtn")?.addEventListener("click", () => { setDrawer(true, "trace"); renderChartsGallery(true); });
    document.querySelectorAll(".wiz-step").forEach((b) => b.addEventListener("click", () => switchWizardStep(b.dataset.wstep)));
    $("wizGoLocalBtn")?.addEventListener("click", () => switchWizardStep("local"));
    $("wizGoCloudBtn")?.addEventListener("click", () => switchWizardStep("cloud"));
    $("wizRedetectBtn")?.addEventListener("click", loadWizardEnvironment);
    $("wizGpuSelect")?.addEventListener("change", refreshWizardLocalCommand);
    $("wizBackendSelect")?.addEventListener("change", refreshWizardLocalCommand);
    $("wizKvSelect")?.addEventListener("change", refreshWizardLocalCommand);
    $("wizLocalModelInput")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); refreshWizardLocalCommand(); }
    });
    $("wizGenLocalBtn")?.addEventListener("click", refreshWizardLocalCommand);
    $("wizValidateBtn")?.addEventListener("click", runWizardValidate);
    $("wizOpenHfBtn")?.addEventListener("click", () => switchModalTab("download"));
    $("wizCopyCmdBtn")?.addEventListener("click", () => copyText($("wizLocalCmdBox").textContent, "已复制部署命令"));
    $("wizCopyEnvBtn")?.addEventListener("click", () => copyText($("wizEnvPreviewBox").textContent, "已复制 .env.local 预览"));
    $("wizApplyCloudBtn")?.addEventListener("click", applyAndProbeWizardCloud);

    $("hfSearchBtn")?.addEventListener("click", searchHfModels);
    $("hfSearchInput")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); searchHfModels(); }
    });

    $("refreshChartsBtn")?.addEventListener("click", () => renderChartsGallery(false));
    $("openChartModalBtn")?.addEventListener("click", () => renderChartsGallery(true));
    $("closeChartModalBtn")?.addEventListener("click", () => $("chartModal").close());
    $("chartModal")?.addEventListener("click", (e) => { if (e.target === $("chartModal")) $("chartModal").close(); });

    // Command Palette Modal
    const palDlg = $("cmdPalette");
    palDlg.addEventListener("click", (e) => { if (e.target === palDlg) palDlg.close(); });
    $("cmdSearchInput").addEventListener("input", () => { state.paletteIndex = 0; renderPaletteList(); });
    $("cmdSearchInput").addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        state.paletteIndex = (state.paletteIndex + 1) % Math.max(1, state.paletteItems.length);
        renderPaletteList();
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        state.paletteIndex = (state.paletteIndex - 1 + Math.max(1, state.paletteItems.length)) % Math.max(1, state.paletteItems.length);
        renderPaletteList();
      } else if (e.key === "Enter") {
        e.preventDefault();
        const item = state.paletteItems[state.paletteIndex];
        palDlg.close();
        item?.run();
      }
    });

    // Global Keyboard Shortcuts
    document.addEventListener("keydown", (e) => {
      const mod = e.metaKey || e.ctrlKey;
      const key = e.key.toLowerCase();
      if (mod && key === "k") {
        e.preventDefault();
        openPalette();
      } else if (mod && key === "n") {
        e.preventDefault();
        createNewSession();
      } else if (mod && key === "b") {
        e.preventDefault();
        toggleSidebar(!state.sidebarCollapsed);
      } else if (mod && key === "j") {
        e.preventDefault();
        setDrawer(!state.drawerOpen);
      } else if (key === "escape") {
        if (state.confirmDeleteSid) {
          state.confirmDeleteSid = null;
          renderSessionList();
        }
        $("contextPopover").classList.add("hidden");
        $("contextPillBtn").setAttribute("aria-expanded", "false");
        if (isMobile() && (state.drawerOpen || !state.sidebarCollapsed)) {
          setDrawer(false);
          toggleSidebar(true);
        }
      }
    });

    window.addEventListener("resize", updateBackdrop);
  }

  // ── Boot ────────────────────────────────────────────────────────────────────
  async function boot() {
    if (state.sidebarCollapsed || isMobile()) {
      state.sidebarCollapsed = true;
      $("appShell").classList.add("sb-collapsed");
      $("expandSidebarBtn").classList.remove("hidden");
    }
    if (![1, 2, 4, 8].includes(state.maxParallel)) state.maxParallel = 4;
    $("expandDrawerBtn")?.setAttribute("aria-pressed", String(state.drawerZen));

    initDrawerResizer();
    initComposerResizeObserver();
    window.CoIcons?.hydrate(document);
    bindEvents();
    connectSSE();

    try {
      const ov = await api("/api/overview");
      state.overview = ov;
      const cfg = ov.config || {};
      $("modelChipLabel").textContent = cfg.llm_model || "qwen3-8b";
      $("scenarioSelect").innerHTML = (ov.scenarios || []).map((s) =>
        `<option value="${esc(s.id)}">${esc(s.label)}</option>`
      ).join("");
      $("cfgModel").value = cfg.llm_model || "qwen3-8b";
      $("cfgBaseUrl").value = cfg.llm_base_url || "http://127.0.0.1:8091/v1";
      $("cfgKernelUrl").value = cfg.kernel_url || "http://127.0.0.1:8000";
      $("cfgMaxParallel").value = Math.max(1, Math.min(8, Number(cfg.max_parallel) || 4));
      $("cfgNoThink").checked = cfg.no_think !== false;
      $("cfgStrictJson").checked = Boolean(cfg.strict_json);
      state.sessions = ov.sessions || [];
      if (ov.download) updateDownloadUI(ov.download);
    } catch (err) {
      toast(`初始化概览失败：${err.message}`, "error");
    }

    // Hydrate dedicated logs tab from persisted hub buffer
    try {
      const logsData = await api("/api/logs?limit=120");
      if (Array.isArray(logsData.items)) {
        state.liveLogs = logsData.items;
      }
    } catch (_) {}

    updateContextPill();
    renderSessionList();
    renderDag();
    renderEfficiency();
    renderMatrix();
    renderGuardrailMatrix();
    renderContextMetrics();
    renderChartsGallery(false);
    renderLogsTab(false);
    updateDrawerToggleLabel();
  }

  boot().catch((err) => toast(`初始化失败：${err.message}`, "error"));
})();
