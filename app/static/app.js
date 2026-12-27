(() => {
  const STORAGE_KEYS = {
    theme: "youtubeai-theme",
    viewMode: "youtubeai-view-mode",
    saved: "youtubeai-saved",
    seen: "youtubeai-seen",
    hideSeen: "youtubeai-hide-seen",
    interests: "youtubeai-interests",
    notInterested: "youtubeai-not-interested",
  };

  const BRIEF_SECTION_ORDER = ["Models", "Agents", "Engineering", "Research", "Systems"];

  // ---------------------------------------------------------------------------
  // Safe DOM & Formatting Helpers
  // ---------------------------------------------------------------------------
  function safeHttpUrl(rawUrl) {
    if (!rawUrl) return "#";
    try {
      const parsed = new URL(String(rawUrl), window.location.origin);
      if (parsed.protocol === "http:" || parsed.protocol === "https:") {
        return parsed.href;
      }
    } catch {
      // invalid URL
    }
    return "#";
  }

  function el(tag, className = "", text = null) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== null && text !== undefined) node.textContent = String(text);
    return node;
  }

  function createSvgIcon(paths, className = "h-3.5 w-3.5", fill = "none") {
    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("class", className);
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", fill);
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    paths.forEach((d) => {
      const path = document.createElementNS(svgNS, "path");
      path.setAttribute("d", d);
      svg.appendChild(path);
    });
    return svg;
  }

  let toastTimer = null;
  function showToast(message, isError = false, actionLabel = "", onAction = null) {
    const banner = document.getElementById("toast-banner");
    const inner = document.getElementById("toast-inner");
    if (!banner || !inner) return;
    inner.replaceChildren();
    inner.className = isError
      ? "flex items-center justify-between gap-3 rounded-lg border border-rose-500/40 bg-rose-50 px-4 py-2.5 text-xs text-rose-800 dark:bg-rose-950/60 dark:text-rose-200"
      : "flex items-center justify-between gap-3 rounded-lg border border-blue-500/30 bg-white px-4 py-2.5 text-xs text-zinc-800 shadow-sm dark:bg-zinc-900 dark:text-zinc-100";

    const msgSpan = el("span", "", message);
    inner.appendChild(msgSpan);

    if (actionLabel && typeof onAction === "function") {
      const actionBtn = el(
        "button",
        "shrink-0 rounded-md border border-zinc-200 px-2 py-0.5 text-[11px] font-semibold text-blue-600 hover:bg-zinc-100 dark:border-zinc-700 dark:text-blue-400 dark:hover:bg-zinc-800",
        actionLabel
      );
      actionBtn.type = "button";
      actionBtn.addEventListener("click", () => {
        onAction();
        banner.classList.add("hidden");
      });
      inner.appendChild(actionBtn);
    }

    banner.classList.remove("hidden");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      banner.classList.add("hidden");
    }, 5000);
  }

  const rtf = new Intl.RelativeTimeFormat("en", { numeric: "auto" });
  function formatRelativeTimes(root = document) {
    root.querySelectorAll("time.relative-time").forEach((timeEl) => {
      const iso = timeEl.getAttribute("datetime");
      if (!iso) return;
      const date = new Date(iso);
      if (Number.isNaN(date.getTime())) return;
      const diffSec = Math.round((date.getTime() - Date.now()) / 1000);
      const absSec = Math.abs(diffSec);
      const isShort = timeEl.getAttribute("data-time-style") === "short";
      if (absSec < 60) {
        timeEl.textContent = isShort ? "now" : "just now";
      } else if (absSec < 3600) {
        const mins = Math.max(1, Math.round(absSec / 60));
        timeEl.textContent = isShort ? `${mins}m` : rtf.format(Math.round(diffSec / 60), "minute");
      } else if (absSec < 86400) {
        const hrs = Math.max(1, Math.round(absSec / 3600));
        timeEl.textContent = isShort ? `${hrs}h` : rtf.format(Math.round(diffSec / 3600), "hour");
      } else {
        const days = Math.max(1, Math.round(absSec / 86400));
        timeEl.textContent = isShort ? `${days}d` : rtf.format(Math.round(diffSec / 86400), "day");
      }
      timeEl.title = date.toLocaleString();
    });
  }

  function formatShortDate(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "";
    return d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
  }

  // ---------------------------------------------------------------------------
  // Personalization State in localStorage (no login, client-side only)
  // ---------------------------------------------------------------------------
  function readJsonStorage(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      if (raw === null) return fallback;
      return JSON.parse(raw);
    } catch {
      return fallback;
    }
  }

  function readViewMode() {
    const val = localStorage.getItem(STORAGE_KEYS.viewMode);
    if (val === "compact" || val === "cards") return val;
    return typeof window !== "undefined" && Number(window.innerWidth) >= 1024 ? "compact" : "cards";
  }

  function writeViewMode(mode) {
    const next = mode === "compact" ? "compact" : "cards";
    localStorage.setItem(STORAGE_KEYS.viewMode, next);
    return next;
  }

  function readIdList(key) {
    const arr = readJsonStorage(key, []);
    if (!Array.isArray(arr)) return [];
    const seen = new Set();
    const out = [];
    for (const v of arr) {
      const n = Number(v);
      if (Number.isInteger(n) && n > 0 && !seen.has(n)) {
        seen.add(n);
        out.push(n);
      }
    }
    return out;
  }

  function writeIdList(key, ids) {
    localStorage.setItem(key, JSON.stringify(Array.from(new Set(ids))));
  }

  function readHideSeen() {
    const raw = localStorage.getItem(STORAGE_KEYS.hideSeen);
    return raw === "true";
  }

  function writeHideSeen(flag) {
    localStorage.setItem(STORAGE_KEYS.hideSeen, flag ? "true" : "false");
  }

  function readInterests() {
    const arr = readJsonStorage(STORAGE_KEYS.interests, []);
    if (!Array.isArray(arr)) return [];
    return arr.map((t) => String(t).trim()).filter(Boolean);
  }

  function writeInterests(topics) {
    localStorage.setItem(STORAGE_KEYS.interests, JSON.stringify(topics));
  }

  function readNotInterested() {
    const obj = readJsonStorage(STORAGE_KEYS.notInterested, {});
    const ids = Array.isArray(obj?.ids)
      ? obj.ids.map((n) => Number(n)).filter((n) => Number.isInteger(n) && n > 0)
      : [];
    const sources = Array.isArray(obj?.sources)
      ? obj.sources.map((s) => String(s).trim()).filter(Boolean)
      : [];
    const tags = Array.isArray(obj?.tags)
      ? obj.tags.map((t) => String(t).trim()).filter(Boolean)
      : [];
    return { ids: Array.from(new Set(ids)), sources, tags };
  }

  function writeNotInterested(state) {
    localStorage.setItem(
      STORAGE_KEYS.notInterested,
      JSON.stringify({
        ids: Array.from(new Set(state.ids || [])),
        sources: Array.from(new Set(state.sources || [])),
        tags: Array.from(new Set(state.tags || [])),
      })
    );
  }

  function updateSavedCountBadge() {
    const badge = document.getElementById("saved-count-badge");
    if (!badge) return;
    const saved = readIdList(STORAGE_KEYS.saved);
    if (saved.length > 0) {
      badge.textContent = String(saved.length);
      badge.classList.remove("hidden");
    } else {
      badge.classList.add("hidden");
    }
  }

  updateSavedCountBadge();

  // ---------------------------------------------------------------------------
  // 1. Light / Dark Theme Toggle
  // ---------------------------------------------------------------------------
  const themeBtn = document.getElementById("theme-toggle-btn");
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const isDark = document.documentElement.classList.toggle("dark");
      localStorage.setItem(STORAGE_KEYS.theme, isDark ? "dark" : "light");
      document.documentElement.style.colorScheme = isDark ? "dark" : "light";
    });
  }

  // ---------------------------------------------------------------------------
  // 2. Search Bar Clear & Clean Tab Switching
  // ---------------------------------------------------------------------------
  const searchInputs = document.querySelectorAll('input[type="search"][name="q"]');
  const urlParams = new URLSearchParams(window.location.search);
  const activeQuery = (urlParams.get("q") || "").trim();

  searchInputs.forEach((input) => {
    input.addEventListener("search", () => {
      if (input.value.trim() === "" && activeQuery !== "") {
        const tab = urlParams.get("tab") || "videos";
        window.location.href = tab === "videos" ? "/" : `/?tab=${encodeURIComponent(tab)}`;
      }
    });
  });

  document.querySelectorAll("a[data-tab-link]").forEach((tabLink) => {
    tabLink.addEventListener("click", (e) => {
      const desktopSearch = document.getElementById("global-search");
      const currentVal = desktopSearch ? desktopSearch.value.trim() : "";
      const targetTab = tabLink.getAttribute("data-tab-link") || "videos";
      if (currentVal) {
        e.preventDefault();
        window.location.href = `/?tab=${encodeURIComponent(targetTab)}&q=${encodeURIComponent(currentVal)}`;
      }
    });
  });

  // ---------------------------------------------------------------------------
  // 3. Structured Today's Brief Modal (GET /api/brief, zero LLM calls)
  // ---------------------------------------------------------------------------
  const briefDialog = document.getElementById("daily-brief-dialog");
  const briefDialogMeta = document.getElementById("brief-dialog-meta");
  const briefDialogBadge = document.getElementById("brief-dialog-badge");
  const briefDialogBody = document.getElementById("brief-dialog-body");
  const briefDialogDist = document.getElementById("brief-dialog-distribution");
  const briefDialogCloseBtn = document.getElementById("brief-dialog-close-btn");

  if (briefDialog && briefDialogCloseBtn) {
    briefDialogCloseBtn.addEventListener("click", () => briefDialog.close());
    briefDialog.addEventListener("click", (e) => {
      if (e.target === briefDialog) briefDialog.close();
    });
  }

  function renderBriefSection(title, items, isTrending = false) {
    const section = el("section", "space-y-2.5");
    const header = el("div", "flex items-center justify-between gap-2 border-b border-zinc-200/80 pb-1.5 dark:border-zinc-800");
    const heading = el(
      "h3",
      isTrending
        ? "text-xs font-bold uppercase tracking-wider text-amber-600 dark:text-amber-400"
        : "text-xs font-bold uppercase tracking-wider text-zinc-700 dark:text-zinc-200",
      title
    );
    const countPill = el(
      "span",
      "rounded-full bg-zinc-100 px-2 py-0.5 font-mono text-[10px] font-medium text-zinc-600 dark:bg-zinc-900 dark:text-zinc-400",
      `${items.length} ${items.length === 1 ? "item" : "items"}`
    );
    header.appendChild(heading);
    header.appendChild(countPill);
    section.appendChild(header);

    const list = el("div", "space-y-2.5");
    items.forEach((item) => {
      const card = el(
        "div",
        "rounded-xl border border-zinc-200/80 bg-zinc-50/70 p-3 dark:border-zinc-800/80 dark:bg-zinc-900/50"
      );

      const topRow = el("div", "flex flex-wrap items-center justify-between gap-2");
      const titleLink = el(
        "a",
        "text-[13px] font-semibold leading-snug text-zinc-950 hover:text-blue-600 dark:text-zinc-100 dark:hover:text-blue-400",
        item.title || "Untitled"
      );
      titleLink.href = safeHttpUrl(item.url);
      titleLink.target = "_blank";
      titleLink.rel = "noopener noreferrer";

      const metaRight = el("div", "flex shrink-0 items-center gap-1.5");
      const srcLink = el(
        "a",
        "font-mono text-[11px] font-medium text-blue-600 hover:underline dark:text-blue-400",
        item.source_name || "Source"
      );
      srcLink.href = safeHttpUrl(item.url);
      srcLink.target = "_blank";
      srcLink.rel = "noopener noreferrer";
      metaRight.appendChild(srcLink);

      const srcCount = Number(item.source_count || 1);
      if (srcCount >= 2 || isTrending) {
        const srcBadge = el(
          "span",
          "rounded-full bg-amber-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-amber-700 dark:text-amber-300",
          `${srcCount} sources`
        );
        metaRight.appendChild(srcBadge);
      }

      topRow.appendChild(titleLink);
      topRow.appendChild(metaRight);
      card.appendChild(topRow);

      if (item.what_changed) {
        const whatP = el("p", "mt-1.5 text-xs leading-relaxed text-zinc-700 dark:text-zinc-300");
        whatP.appendChild(el("span", "font-semibold text-zinc-900 dark:text-zinc-100", "What changed: "));
        whatP.appendChild(document.createTextNode(item.what_changed));
        card.appendChild(whatP);
      }

      if (item.why_it_matters) {
        const whyP = el("p", "mt-1 text-xs leading-relaxed text-zinc-600 dark:text-zinc-400");
        whyP.appendChild(el("span", "font-semibold text-zinc-800 dark:text-zinc-200", "Why it matters: "));
        whyP.appendChild(document.createTextNode(item.why_it_matters));
        card.appendChild(whyP);
      }

      list.appendChild(card);
    });

    section.appendChild(list);
    return section;
  }

  async function openDailyBriefDialog() {
    if (!briefDialog || !briefDialogBody) return;
    if (briefDialogMeta) briefDialogMeta.textContent = "Loading stored daily brief...";
    if (briefDialogBadge) briefDialogBadge.classList.add("hidden");
    if (briefDialogDist) briefDialogDist.replaceChildren();
    briefDialogBody.replaceChildren(
      el("p", "py-6 text-center text-xs text-zinc-500 dark:text-zinc-400", "Loading today's structured AI brief...")
    );
    briefDialog.showModal();

    try {
      const res = await fetch("/api/brief", { method: "GET" });
      if (!res.ok) throw new Error(`Could not load Today's Brief (${res.status})`);
      const data = await res.json();

      const metaParts = [data.window_label || "Last 24 hours", `${data.item_count || 0} items`];
      if (data.brief_date) metaParts.push(String(data.brief_date));
      if (briefDialogMeta) briefDialogMeta.textContent = metaParts.join(" · ");

      if (briefDialogBadge) {
        briefDialogBadge.textContent = data.cached ? "Cached brief" : (data.provider || "Brief");
        briefDialogBadge.classList.remove("hidden");
      }

      briefDialogBody.replaceChildren();
      let renderedSections = 0;

      // 1. Trending (3+ sources) FIRST
      if (Array.isArray(data.trending) && data.trending.length > 0) {
        briefDialogBody.appendChild(renderBriefSection("Trending (3+ sources)", data.trending, true));
        renderedSections += 1;
      }

      // 2. Five tag sections in exact order: Models, Agents, Engineering, Research, Systems
      const sectionsMap = data.sections && typeof data.sections === "object" ? data.sections : {};
      BRIEF_SECTION_ORDER.forEach((sectionName) => {
        const sectionItems = sectionsMap[sectionName];
        if (Array.isArray(sectionItems) && sectionItems.length > 0) {
          briefDialogBody.appendChild(renderBriefSection(sectionName, sectionItems, false));
          renderedSections += 1;
        }
      });

      if (renderedSections === 0) {
        briefDialogBody.appendChild(
          el(
            "div",
            "whitespace-pre-line text-sm leading-relaxed text-zinc-700 dark:text-zinc-200",
            data.brief || "No brief items available yet. Run a feed sync to generate today's brief."
          )
        );
      }

      if (briefDialogDist && data.source_distribution && typeof data.source_distribution === "object") {
        briefDialogDist.replaceChildren();
        Object.entries(data.source_distribution).forEach(([kind, count]) => {
          briefDialogDist.appendChild(
            el(
              "span",
              "rounded-md border border-zinc-200 bg-zinc-50 px-1.5 py-0.5 text-[10px] dark:border-zinc-800 dark:bg-zinc-900",
              `${kind}: ${count}`
            )
          );
        });
      }
    } catch (err) {
      briefDialogBody.replaceChildren(
        el("p", "text-xs text-rose-600 dark:text-rose-400", err.message || "Failed to load Today's Brief.")
      );
    }
  }

  ["daily-brief-btn", "mobile-daily-brief-btn"].forEach((btnId) => {
    const btn = document.getElementById(btnId);
    if (btn) btn.addEventListener("click", openDailyBriefDialog);
  });

  // ---------------------------------------------------------------------------
  // 4. Ask the Feed UI (POST /api/ask with Verified Citations & 429 Handling)
  // ---------------------------------------------------------------------------
  const askToggleBtn = document.getElementById("ask-feed-toggle-btn");
  const askPanel = document.getElementById("ask-feed-panel");
  const askCloseBtn = document.getElementById("ask-feed-close-btn");
  const askForm = document.getElementById("ask-feed-form");
  const askInput = document.getElementById("ask-question-input");
  const askSubmitBtn = document.getElementById("ask-submit-btn");
  const askQuotaBadge = document.getElementById("ask-quota-badge");
  const askErrorBanner = document.getElementById("ask-error-banner");
  const askResultBox = document.getElementById("ask-result-box");
  const askAnswerText = document.getElementById("ask-answer-text");
  const askCitationsWrap = document.getElementById("ask-citations-wrap");
  const askCitationsList = document.getElementById("ask-citations-list");

  function setAskPanelOpen(open) {
    if (!askPanel || !askToggleBtn) return;
    askPanel.classList.toggle("hidden", !open);
    askToggleBtn.setAttribute("aria-expanded", open ? "true" : "false");
    if (open && askInput) askInput.focus();
  }

  if (askToggleBtn && askPanel) {
    askToggleBtn.addEventListener("click", () => {
      const isCurrentlyHidden = askPanel.classList.contains("hidden");
      setAskPanelOpen(isCurrentlyHidden);
    });
  }
  if (askCloseBtn) {
    askCloseBtn.addEventListener("click", () => setAskPanelOpen(false));
  }

  function formatRetryAfter(retryHeader) {
    const seconds = Number(retryHeader);
    if (!Number.isFinite(seconds) || seconds <= 0) return "later";
    if (seconds < 60) return `in ${Math.ceil(seconds)} seconds`;
    const mins = Math.ceil(seconds / 60);
    return `in ${mins} ${mins === 1 ? "minute" : "minutes"}`;
  }

  function renderAnswerWithVerifiedCitations(answerText, citations) {
    if (!askAnswerText) return;
    askAnswerText.replaceChildren();
    const citeMap = new Map();
    (citations || []).forEach((c) => citeMap.set(Number(c.id), c));

    const tokenRegex = /\[(?:id\s*:\s*)?(\d+(?:\s*,\s*\d+)*)\]/gi;
    let lastIdx = 0;
    let match;

    while ((match = tokenRegex.exec(answerText)) !== null) {
      if (match.index > lastIdx) {
        askAnswerText.appendChild(document.createTextNode(answerText.slice(lastIdx, match.index)));
      }
      const rawNums = match[1].split(",").map((s) => Number(s.trim()));
      const validIds = rawNums.filter((id) => citeMap.has(id));
      if (validIds.length > 0) {
        const span = el("span", "inline-flex items-center gap-0.5");
        span.appendChild(document.createTextNode("["));
        validIds.forEach((cid, idx) => {
          const cite = citeMap.get(cid);
          const link = el(
            "a",
            "font-mono text-[11px] font-semibold text-blue-600 underline decoration-blue-400/60 hover:text-blue-500 dark:text-blue-400",
            String(cid)
          );
          link.href = safeHttpUrl(cite.url);
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          link.title = `${cite.title} (${cite.source_name})`;
          span.appendChild(link);
          if (idx < validIds.length - 1) span.appendChild(document.createTextNode(", "));
        });
        span.appendChild(document.createTextNode("]"));
        askAnswerText.appendChild(span);
      } else {
        askAnswerText.appendChild(document.createTextNode(match[0]));
      }
      lastIdx = tokenRegex.lastIndex;
    }

    if (lastIdx < answerText.length) {
      askAnswerText.appendChild(document.createTextNode(answerText.slice(lastIdx)));
    }
  }

  if (askForm && askInput) {
    askForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const question = askInput.value.trim();
      if (question.length < 3) {
        if (askErrorBanner) {
          askErrorBanner.textContent = "Please enter a question of at least 3 characters.";
          askErrorBanner.classList.remove("hidden");
        }
        return;
      }

      if (askErrorBanner) askErrorBanner.classList.add("hidden");
      if (askSubmitBtn) {
        askSubmitBtn.disabled = true;
        askSubmitBtn.textContent = "Asking...";
      }

      try {
        const res = await fetch("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question }),
        });

        if (res.status === 429) {
          const retryAfter = res.headers.get("Retry-After");
          const errData = await res.json().catch(() => ({}));
          const waitText = formatRetryAfter(retryAfter);
          const detail = errData.detail || "Hourly question limit reached.";
          if (askErrorBanner) {
            askErrorBanner.textContent = `Rate limit exceeded (429): ${detail} Try again ${waitText}.`;
            askErrorBanner.classList.remove("hidden");
          }
          if (askQuotaBadge) {
            askQuotaBadge.textContent = "0 remaining";
            askQuotaBadge.classList.remove("hidden");
          }
          return;
        }

        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          throw new Error(errData.detail || `Ask request failed (${res.status})`);
        }

        const data = await res.json();
        if (askQuotaBadge && typeof data.remaining_quota === "number") {
          askQuotaBadge.textContent = `${data.remaining_quota} remaining`;
          askQuotaBadge.classList.remove("hidden");
        }

        renderAnswerWithVerifiedCitations(data.answer || "", data.citations || []);

        if (askCitationsList && askCitationsWrap) {
          askCitationsList.replaceChildren();
          const citations = Array.isArray(data.citations) ? data.citations : [];
          if (citations.length > 0) {
            citations.forEach((cite) => {
              const chip = el(
                "a",
                "inline-flex max-w-full items-center gap-1.5 rounded-lg border border-zinc-200 bg-zinc-50 px-2.5 py-1 text-[11px] text-zinc-700 transition hover:border-blue-500 hover:text-blue-600 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300 dark:hover:border-blue-400 dark:hover:text-blue-400"
              );
              chip.href = safeHttpUrl(cite.url);
              chip.target = "_blank";
              chip.rel = "noopener noreferrer";
              chip.appendChild(el("span", "font-mono font-semibold text-blue-600 dark:text-blue-400", `[${cite.id}]`));
              chip.appendChild(el("span", "max-w-[18rem] truncate font-medium", cite.title));
              chip.appendChild(el("span", "shrink-0 text-zinc-400 dark:text-zinc-500", `· ${cite.source_name}`));
              askCitationsList.appendChild(chip);
            });
            askCitationsWrap.classList.remove("hidden");
          } else {
            askCitationsWrap.classList.add("hidden");
          }
        }

        if (askResultBox) askResultBox.classList.remove("hidden");
      } catch (err) {
        if (askErrorBanner) {
          askErrorBanner.textContent = err.message || "Failed to ask the feed.";
          askErrorBanner.classList.remove("hidden");
        }
      } finally {
        if (askSubmitBtn) {
          askSubmitBtn.disabled = false;
          askSubmitBtn.textContent = "Ask";
        }
      }
    });
  }

  // ---------------------------------------------------------------------------
  // 5. Feed Personalization, Ranking & Cards/Compact Renderer (Index Page)
  // ---------------------------------------------------------------------------
  const feedRoot = document.getElementById("feed-root");
  const feedList = document.getElementById("feed-list");
  const feedEmptyState = document.getElementById("feed-empty-state");
  const feedEmptyText = document.getElementById("feed-empty-text");
  const feedCountLabel = document.getElementById("feed-count-label");
  const resetNotInterestedBtn = document.getElementById("reset-not-interested-btn");

  // Preserve any pre-rendered AI summaries across dynamic re-renders
  const cachedSummaries = new Map();
  document.querySelectorAll('[id^="summary-text-"]').forEach((node) => {
    const id = Number(node.id.replace("summary-text-", ""));
    const txt = node.textContent.trim();
    if (id && txt) cachedSummaries.set(id, txt);
  });

  function parseSsrFeedItems() {
    if (!feedList) return [];
    const items = [];
    feedList.querySelectorAll("article.feed-card[data-item-id]").forEach((card) => {
      const id = Number(card.getAttribute("data-item-id"));
      if (!id) return;
      const tagsRaw = card.getAttribute("data-tags") || "";
      items.push({
        id,
        item_type: card.getAttribute("data-item-type") || "blog",
        title: card.getAttribute("data-title") || "",
        url: card.getAttribute("data-url") || "#",
        source_name: card.getAttribute("data-source-name") || "Unknown",
        source_kind: card.getAttribute("data-source-kind") || "blog",
        thumbnail_url: card.getAttribute("data-thumbnail-url") || null,
        short_summary: card.getAttribute("data-short-summary") || "",
        description: card.getAttribute("data-short-summary") || "",
        ai_summary: cachedSummaries.get(id) || null,
        tags: tagsRaw ? tagsRaw.split(",").map((s) => s.trim()).filter(Boolean) : [],
        cluster_size: Number(card.getAttribute("data-cluster-size") || 1),
        trending_sources: Number(card.getAttribute("data-cluster-size") || 0),
        published_at: card.getAttribute("data-published-at") || new Date().toISOString(),
        is_bookmarked: card.querySelector(".bookmark-btn")?.getAttribute("data-bookmarked") === "true",
        is_seen: card.querySelector(".seen-btn")?.getAttribute("data-seen") === "true",
      });
    });
    return items;
  }

  function fallbackRecencyScore(publishedAt) {
    const ts = new Date(publishedAt || 0).getTime();
    if (!Number.isFinite(ts) || ts <= 0) return 0.1;
    const ageHours = Math.max(0, (Date.now() - ts) / 3600000);
    return Math.pow(0.5, ageHours / 24);
  }

  if (feedRoot && feedList) {
      const activeTab = feedRoot.getAttribute("data-active-tab") || "today";
    const STACK_STORAGE_KEY = "youtubeai_tech_stack";
    const LAST_VISIT_STORAGE_KEY = "youtubeai_last_visit";
    const DEFAULT_PAGE_SIZE = 15;
    let visibleLimit = DEFAULT_PAGE_SIZE;
    let sinceLastVisitOnly = false;

    function readSelectedStacks() {
      try {
        const raw = localStorage.getItem(STACK_STORAGE_KEY);
        const parsed = raw ? JSON.parse(raw) : [];
        return Array.isArray(parsed) ? parsed.filter((s) => typeof s === "string" && s.trim()) : [];
      } catch {
        return [];
      }
    }

    function writeSelectedStacks(stacks) {
      try {
        if (!stacks.length) localStorage.removeItem(STACK_STORAGE_KEY);
        else localStorage.setItem(STACK_STORAGE_KEY, JSON.stringify(stacks));
      } catch {
        // ignore storage errors
      }
    }

    const previousVisitMs = (() => {
      try {
        const raw = localStorage.getItem(LAST_VISIT_STORAGE_KEY);
        const ts = raw ? Number(raw) : 0;
        return Number.isFinite(ts) && ts > 0 ? ts : 0;
      } catch {
        return 0;
      }
      // ---------------------------------------------------------------------------
  // 11. Global Helpers (work on /, /models, /brief/*, and /sources)
  // ---------------------------------------------------------------------------
  const globalMobileSearchToggle = document.getElementById("mobile-search-toggle-btn");
  const globalMobileSearchRow = document.getElementById("mobile-search-row");
  const globalMobileSearchInput = document.getElementById("mobile-search-input");
  if (globalMobileSearchToggle && globalMobileSearchRow) {
    globalMobileSearchToggle.addEventListener("click", () => {
      const isHidden = globalMobileSearchRow.classList.toggle("hidden");
      globalMobileSearchToggle.setAttribute("aria-expanded", isHidden ? "false" : "true");
      if (!isHidden && globalMobileSearchInput) {
        globalMobileSearchInput.focus();
      }
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      document.querySelectorAll("details[open]").forEach((d) => {
        d.open = false;
      });
      return;
    }
    if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey) return;
    const tag = (document.activeElement?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select" || document.activeElement?.isContentEditable) {
      return;
    }
    const searchInputs = Array.from(document.querySelectorAll('input[name="q"]'));
    const visible = searchInputs.find((inp) => inp.offsetParent !== null) || document.getElementById("global-search");
    if (visible) {
      e.preventDefault();
      visible.focus();
      if (typeof visible.select === "function") visible.select();
    }
  });

  document.addEventListener("click", async (e) => {
    // Close open <details> menus (Filters, header overflow) on outside click
    document.querySelectorAll("details[open]").forEach((d) => {
      if (!d.contains(e.target)) d.open = false;
    });

    const starterBtn = e.target.closest(".ask-starter-btn");
    if (starterBtn) {
      const promptText = starterBtn.getAttribute("data-ask-starter") || "";
      const inputEl = document.getElementById("ask-question-input");
      const formEl = document.getElementById("ask-feed-form");
      if (inputEl && formEl && promptText) {
        inputEl.value = promptText;
        formEl.requestSubmit();
      }
      return;
    }

    const copyBtn = e.target.closest(".copy-cmd-btn");
    if (!copyBtn) return;
    const cmd = copyBtn.getAttribute("data-copy-cmd") || "";
    if (!cmd) return;
    try {
      await navigator.clipboard.writeText(cmd);
      const prev = copyBtn.textContent;
      copyBtn.textContent = "Copied!";
      setTimeout(() => {
        copyBtn.textContent = prev || "Copy";
      }, 1200);
      showToast("Copied to clipboard.");
    } catch {
      showToast("Copy failed—select and copy manually.", true);
    }
  });
})();

    // Record visit timestamp after user spends a few seconds on the page
    setTimeout(() => {
      try {
        localStorage.setItem(LAST_VISIT_STORAGE_KEY, String(Date.now()));
      } catch {
        // ignore storage errors
      }
    }, 8000);
    const initialDays = Number(feedRoot.getAttribute("data-days") || 7);
    let currentDays = initialDays;
    const currentQuery = (feedRoot.getAttribute("data-q") || "").trim();
    const ssrItems = parseSsrFeedItems();

    // Keep localStorage authoritative and pure client-side without touching DB.
    let rawFeedItems = ssrItems;

    function syncControlButtons() {
      const viewMode = readViewMode();
      const cardsBtn = document.getElementById("view-mode-cards-btn");
      const compactBtn = document.getElementById("view-mode-compact-btn");
      [
        [cardsBtn, viewMode === "cards"],
        [compactBtn, viewMode === "compact"],
      ].forEach(([btn, active]) => {
        if (!btn) return;
        btn.setAttribute("aria-pressed", active ? "true" : "false");
        btn.className = active
          ? "view-mode-btn rounded-md bg-white px-2.5 py-1 text-zinc-950 shadow-sm transition dark:bg-zinc-800 dark:text-white"
          : "view-mode-btn rounded-md px-2.5 py-1 text-zinc-500 transition hover:text-zinc-950 dark:text-zinc-400 dark:hover:text-white";
      });

      const hideSeen = readHideSeen();
      const hideSeenBtn = document.getElementById("hide-seen-btn");
      if (hideSeenBtn) {
        hideSeenBtn.setAttribute("data-hide-seen", hideSeen ? "true" : "false");
        hideSeenBtn.setAttribute("aria-pressed", hideSeen ? "true" : "false");
        hideSeenBtn.textContent = hideSeen ? "Hiding seen" : "Hide seen";
        hideSeenBtn.className = hideSeen
          ? "rounded-md px-2 py-1 text-[11px] font-medium transition bg-blue-500/10 text-blue-600 dark:bg-blue-500/15 dark:text-blue-300"
          : "rounded-md px-2 py-1 text-[11px] font-medium transition text-zinc-500 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100";
      }

      const interests = readInterests();
      document.querySelectorAll(".topic-btn").forEach((btn) => {
        const topic = btn.getAttribute("data-topic-btn") || "";
        const selected = interests.includes(topic);
        btn.setAttribute("aria-pressed", selected ? "true" : "false");
        btn.className = selected
          ? "topic-btn rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition border-blue-500 bg-blue-500/10 text-blue-600 dark:border-blue-400 dark:bg-blue-500/15 dark:text-blue-300"
          : "topic-btn rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition border-zinc-200/90 text-zinc-500 hover:border-zinc-300 hover:text-zinc-900 dark:border-zinc-800 dark:text-zinc-400 dark:hover:border-zinc-700 dark:hover:text-zinc-200";
      });

      const clearBtn = document.getElementById("clear-topics-btn");
      if (clearBtn) clearBtn.classList.toggle("hidden", interests.length === 0);

      document.querySelectorAll(".days-btn").forEach((btn) => {
        const d = Number(btn.getAttribute("data-days-btn") || 7);
        const active = d === currentDays;
        btn.setAttribute("aria-pressed", active ? "true" : "false");
        btn.className = active
          ? "days-btn rounded-md px-2.5 py-1 font-mono text-[11px] font-medium transition bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950"
          : "days-btn rounded-md px-2.5 py-1 font-mono text-[11px] font-medium transition text-zinc-500 hover:bg-zinc-200/70 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100";
      });

      const ni = readNotInterested();
      const hiddenCount = ni.ids.length + ni.sources.length + ni.tags.length;
      if (resetNotInterestedBtn) {
        if (hiddenCount > 0) {
          resetNotInterestedBtn.textContent = `Reset hidden (${ni.ids.length})`;
          resetNotInterestedBtn.classList.remove("hidden");
        } else {
          resetNotInterestedBtn.classList.add("hidden");
        }
      }
    }

    function computePersonalizedItems(items) {
      const savedSet = new Set(readIdList(STORAGE_KEYS.saved).map((n) => String(n)));
      const seenSet = new Set(readIdList(STORAGE_KEYS.seen));
      const hideSeen = readHideSeen();
      const interests = readInterests().map((t) => t.toLowerCase());
      const notInterested = readNotInterested();
      const hiddenIds = new Set(notInterested.ids);
      const downSources = new Set(notInterested.sources.map((s) => s.toLowerCase()));
      const downTags = new Set(notInterested.tags.map((t) => t.toLowerCase()));

      const queryLower = currentQuery.toLowerCase();
      const selectedStacks = readSelectedStacks().map((s) => s.toLowerCase());

      // Update Since Last Visit badge count
      const sinceBtn = document.getElementById("since-last-visit-btn");
      const sinceBadge = document.getElementById("since-last-visit-count");
      if (sinceBtn && sinceBadge) {
        const missedCount = previousVisitMs
          ? items.filter((it) => new Date(it.published_at || 0).getTime() > previousVisitMs).length
          : 0;
        if (missedCount > 0) {
          sinceBadge.textContent = String(missedCount);
          sinceBadge.classList.remove("hidden");
        } else {
          sinceBadge.classList.add("hidden");
        }
        sinceBtn.setAttribute("aria-pressed", sinceLastVisitOnly ? "true" : "false");
        sinceBtn.className = sinceLastVisitOnly
          ? "inline-flex items-center gap-1.5 rounded-md border border-blue-500 bg-blue-500/10 px-2.5 py-1 text-[11px] font-semibold text-blue-700 transition dark:border-blue-400 dark:bg-blue-500/15 dark:text-blue-300"
          : "inline-flex items-center gap-1.5 rounded-md border border-zinc-200 bg-white px-2.5 py-1 text-[11px] font-medium text-zinc-600 transition hover:border-blue-500 hover:text-blue-600 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300 dark:hover:border-blue-400 dark:hover:text-blue-400";
      }

      // Sync My Tech Stack chip styling
      document.querySelectorAll(".stack-btn").forEach((btn) => {
        const st = (btn.getAttribute("data-stack-btn") || "").toLowerCase();
        const active = selectedStacks.includes(st);
        btn.setAttribute("aria-pressed", active ? "true" : "false");
        btn.className = active
          ? "stack-btn rounded-full border border-blue-500 bg-blue-500/10 px-2.5 py-0.5 text-[11px] font-semibold text-blue-700 transition dark:border-blue-400 dark:bg-blue-500/15 dark:text-blue-300"
          : "stack-btn rounded-full border border-zinc-200/90 bg-white px-2.5 py-0.5 text-[11px] font-medium text-zinc-600 transition hover:border-blue-500 hover:text-blue-600 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-400 dark:hover:border-blue-400 dark:hover:text-blue-300";
      });
      const clearStackBtn = document.getElementById("clear-stack-btn");
      if (clearStackBtn) {
        clearStackBtn.classList.toggle("hidden", selectedStacks.length === 0);
      }

      // Sync Must Know Today with active search / since-last-visit (hide on search; filter dynamically on My Stack)
      const mustKnowSection = document.getElementById("must-know-section");
      if (mustKnowSection) {
        const hideHero = Boolean(queryLower) || sinceLastVisitOnly;
        mustKnowSection.classList.toggle("hidden", hideHero);
      }

      const IMPACT_BOOST = {
        BREAKING: 0.25,
        SECURITY: 0.22,
        "NEW MODEL": 0.18,
        "PRICE / API": 0.12,
      };
      const isDefaultToday =
        activeTab === "today" &&
        !queryLower &&
        selectedStacks.length === 0 &&
        !sinceLastVisitOnly &&
        !interests.includes("research");

      const scored = [];
      for (const item of items) {
        const id = Number(item.id);
        if (!id || hiddenIds.has(id)) continue;
        if (activeTab === "saved" && !savedSet.has(String(id))) continue;

        // Keep raw arXiv firehose out of the default Today developer feed
        if (isDefaultToday && item.source_kind === "arxiv") continue;

        const isSeen = seenSet.has(id);
        if (hideSeen && isSeen && activeTab !== "saved") continue;

        if (sinceLastVisitOnly && previousVisitMs > 0) {
          const pubMs = new Date(item.published_at || 0).getTime();
          if (pubMs <= previousVisitMs) continue;
        }

        const tags = Array.isArray(item.tags) ? item.tags : [];
        const tagsLower = tags.map((t) => String(t).toLowerCase());
        const itemStacks = Array.isArray(item.dev_brief?.stack_tags)
          ? item.dev_brief.stack_tags.map((s) => String(s).toLowerCase())
          : [];

        if (
          activeTab === "breaking" &&
          !(item.dev_brief && (item.dev_brief.is_breaking || item.dev_brief.impact_label === "SECURITY"))
        ) {
          continue;
        }
        if (activeTab === "repos" && !["github_trending", "github_release"].includes(item.source_kind || "")) {
          continue;
        }
        if (activeTab === "coding") {
          const hayCoding = `${item.title || ""} ${item.source_name || ""} ${item.source_category || ""} ${item.short_summary || ""}`.toLowerCase();
          const isCodingTool =
            (item.source_category || "").toLowerCase() === "ai coding tools" ||
            ["cursor", "claude code", "codex", "copilot", "aider", "cline", "windsurf", "gemini cli"].some((kw) => hayCoding.includes(kw));
          if (!isCodingTool) continue;
        }

        if (selectedStacks.length > 0 && activeTab !== "saved") {
          const stackHit = selectedStacks.some((st) => itemStacks.includes(st));
          if (!stackHit) continue;
        }

        if (activeTab === "saved" && queryLower) {
          const hay = `${item.title || ""} ${item.short_summary || ""} ${item.description || ""} ${item.source_name || ""} ${tags.join(" ")}`.toLowerCase();
          if (!hay.includes(queryLower)) continue;
        }

        let score =
          typeof item.final_score === "number"
            ? item.final_score
            : fallbackRecencyScore(item.published_at);

        const impLabel = item.dev_brief && item.dev_brief.impact_label ? item.dev_brief.impact_label : "";
        if (impLabel && IMPACT_BOOST[impLabel]) {
          score += IMPACT_BOOST[impLabel];
        }

        for (const topic of interests) {
          if (tagsLower.includes(topic)) {
            score += 0.25;
          }
        }

        const srcLower = String(item.source_name || "").toLowerCase();
        if (downSources.has(srcLower)) {
          score -= 0.30;
        }
        if (tagsLower.some((t) => downTags.has(t))) {
          score -= 0.30;
        }

        scored.push({
          ...item,
          id,
          _saved: savedSet.has(String(id)),
          _seen: isSeen,
          _score: score,
        });
      }

      scored.sort((a, b) => {
        if (b._score !== a._score) return b._score - a._score;
        return new Date(b.published_at || 0).getTime() - new Date(a.published_at || 0).getTime();
      });

      if (isDefaultToday) {
        const perSource = new Map();
        const capped = [];
        for (const it of scored) {
          const srcKey = String(it.source_name || "").trim().toLowerCase();
          const count = perSource.get(srcKey) || 0;
          if (srcKey && count >= 2) continue;
          if (srcKey) perSource.set(srcKey, count + 1);
          capped.push(it);
        }
        return capped;
      }

      return scored;
    }

    function createActionButtons(item, compact = false) {
      const wrap = el("div", compact ? "flex shrink-0 items-center gap-1.5" : "flex shrink-0 items-center gap-2");
      const primaryTag = Array.isArray(item.tags) && item.tags.length > 0 ? item.tags[0] : "";

      // Save
      const saveBtn = el(
        "button",
        `bookmark-btn rounded p-1 transition ${
          item._saved
            ? "text-blue-600 dark:text-blue-400"
            : "text-zinc-400 hover:text-zinc-900 dark:text-zinc-500 dark:hover:text-zinc-200"
        }`
      );
      saveBtn.type = "button";
      saveBtn.setAttribute("data-bookmark-id", String(item.id));
      saveBtn.setAttribute("data-bookmarked", item._saved ? "true" : "false");
      saveBtn.setAttribute("aria-pressed", item._saved ? "true" : "false");
      saveBtn.setAttribute("aria-label", item._saved ? "Remove from Saved" : "Save for later");
      saveBtn.title = item._saved ? "Remove from Saved" : "Save for later";
      saveBtn.appendChild(
        createSvgIcon(
          ["m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"],
          "h-3.5 w-3.5",
          item._saved ? "currentColor" : "none"
        )
      );
      wrap.appendChild(saveBtn);

      // Seen
      const seenBtn = el(
        "button",
        `seen-btn rounded p-1 transition ${
          item._seen
            ? "text-emerald-600 dark:text-emerald-400"
            : "text-zinc-400 hover:text-zinc-900 dark:text-zinc-500 dark:hover:text-zinc-200"
        }`
      );
      seenBtn.type = "button";
      seenBtn.setAttribute("data-seen-id", String(item.id));
      seenBtn.setAttribute("data-seen", item._seen ? "true" : "false");
      seenBtn.setAttribute("aria-pressed", item._seen ? "true" : "false");
      seenBtn.setAttribute("aria-label", item._seen ? "Mark as unseen" : "Mark as seen");
      seenBtn.title = item._seen ? "Mark as unseen" : "Mark as seen";
      seenBtn.appendChild(createSvgIcon(["M20 6 9 17l-5-5"], "h-3.5 w-3.5"));
      wrap.appendChild(seenBtn);

      // Not interested
      const niBtn = el(
        "button",
        "not-interested-btn rounded p-1 text-zinc-400 transition hover:text-rose-600 dark:text-zinc-500 dark:hover:text-rose-400"
      );
      niBtn.type = "button";
      niBtn.setAttribute("data-not-interested-id", String(item.id));
      niBtn.setAttribute("data-source-name", item.source_name || "");
      niBtn.setAttribute("data-primary-tag", primaryTag);
      niBtn.setAttribute("aria-label", "Not interested");
      niBtn.title = "Not interested (hide item)";
      niBtn.appendChild(createSvgIcon(["M18 6 6 18", "m6 6 12 12"], "h-3.5 w-3.5"));
      wrap.appendChild(niBtn);

      if (!compact) {
        const sumBtn = el(
          "button",
          "summarize-btn text-[11px] font-medium text-zinc-500 transition hover:text-blue-600 dark:text-zinc-400 dark:hover:text-blue-400",
          "Summarize"
        );
        sumBtn.type = "button";
        sumBtn.setAttribute("data-summarize-id", String(item.id));
        sumBtn.setAttribute("data-kind", item.item_type === "video" ? "video" : "blog");
        wrap.appendChild(sumBtn);
      }

      return wrap;
    }

    function createSummaryBox(item, isVideo) {
      const box = el(
        "div",
        isVideo
          ? "absolute inset-0 z-10 hidden flex-col justify-between bg-white/95 p-3.5 text-zinc-800 backdrop-blur-md dark:bg-[#0D0D10]/95 dark:text-zinc-200"
          : "mt-3 hidden rounded-lg border border-zinc-200/80 bg-zinc-50 p-3 text-xs text-zinc-700 dark:border-zinc-800 dark:bg-zinc-900/70 dark:text-zinc-300"
      );
      box.id = `summary-overlay-${item.id}`;

      const head = el("div", "mb-1.5 flex items-center justify-between gap-2 border-b border-zinc-200/70 pb-1.5 dark:border-zinc-800");
      head.appendChild(el("span", "text-[10px] font-semibold uppercase tracking-wider text-blue-600 dark:text-blue-400", "Summary"));

      const headBtns = el("div", "flex items-center gap-2");
      const refreshBtn = el("button", "refresh-summary-btn text-[11px] font-medium text-zinc-500 hover:text-blue-600 dark:text-zinc-400 dark:hover:text-blue-400", "Refresh");
      refreshBtn.type = "button";
      refreshBtn.setAttribute("data-refresh-id", String(item.id));
      const hideBtn = el("button", "hide-summary-btn text-[11px] font-medium text-zinc-500 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-white", "Hide");
      hideBtn.type = "button";
      hideBtn.setAttribute("data-hide-id", String(item.id));
      headBtns.appendChild(refreshBtn);
      headBtns.appendChild(hideBtn);
      head.appendChild(headBtns);
      box.appendChild(head);

      const savedTxt = cachedSummaries.get(item.id) || item.ai_summary || "";
      const body = el(
        "div",
        isVideo ? "flex-1 overflow-hidden text-xs leading-relaxed whitespace-pre-line" : "max-h-28 overflow-hidden leading-relaxed whitespace-pre-line",
        savedTxt
      );
      body.id = `summary-text-${item.id}`;
      box.appendChild(body);

      const foot = el("div", "mt-2 flex items-center justify-end border-t border-zinc-200/70 pt-1.5 dark:border-zinc-800");
      const readMore = el("button", "readmore-summary-btn text-[11px] font-semibold text-blue-600 transition hover:text-blue-500 dark:text-blue-400 dark:hover:text-blue-300", "Read more →");
      readMore.type = "button";
      readMore.setAttribute("data-readmore-id", String(item.id));
      readMore.setAttribute("data-title", item.title || "");
      readMore.setAttribute("data-source", item.source_name || "");
      readMore.setAttribute("data-url", safeHttpUrl(item.url));
      foot.appendChild(readMore);
      box.appendChild(foot);

      return box;
    }

    function buildCompactRow(item) {
      const clusterCount = Math.max(Number(item.cluster_size || 1), Number(item.trending_sources || 0));
      const impLabel = item.dev_brief && item.dev_brief.impact_label ? item.dev_brief.impact_label : "";

      const row = el(
        "article",
        `feed-card compact-row flex items-center justify-between gap-3 px-4 py-2.5 transition hover:bg-zinc-50/80 dark:hover:bg-zinc-900/50 ${
          item._seen ? "opacity-55" : ""
        }`
      );
      row.setAttribute("data-item-card", String(item.id));

      const left = el("div", "flex min-w-0 flex-1 items-center gap-2.5");

      if (impLabel) {
        const impClass =
          impLabel === "BREAKING"
            ? "bg-rose-500/15 text-rose-700 dark:text-rose-300"
            : impLabel === "SECURITY"
              ? "bg-amber-500/15 text-amber-800 dark:text-amber-300"
              : impLabel === "NEW MODEL"
                ? "bg-violet-500/15 text-violet-700 dark:text-violet-300"
                : "bg-blue-500/15 text-blue-700 dark:text-blue-300";
        left.appendChild(
          el("span", `shrink-0 rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${impClass}`, impLabel)
        );
      }

      // Prefix bare semver release titles (e.g. "v2.25.0") with short repo name for scannability
      let displayTitle = item.title || "Untitled";
      if (
        item.source_kind === "github_release" &&
        /^v?\d+\.\d+/i.test(displayTitle.trim()) &&
        item.source_name
      ) {
        const repoShort = String(item.source_name).split("/").pop();
        if (repoShort && !displayTitle.toLowerCase().includes(repoShort.toLowerCase())) {
          displayTitle = `${repoShort} · ${displayTitle}`;
        }
      }

      const titleLink = el(
        "a",
        "card-link min-w-0 flex-1 truncate text-sm font-medium text-zinc-950 hover:text-blue-600 dark:text-zinc-100 dark:hover:text-blue-400",
        displayTitle
      );
      titleLink.href = safeHttpUrl(item.url);
      titleLink.target = "_blank";
      titleLink.rel = "noopener noreferrer";
      titleLink.title = displayTitle;
      left.appendChild(titleLink);

      const meta = el("div", "hidden shrink-0 items-center gap-2 sm:flex");
      meta.appendChild(
        el(
          "span",
          "max-w-[140px] truncate text-xs font-medium text-zinc-600 dark:text-zinc-300",
          item.source_name || "Source"
        )
      );

      if (item.hn_points) {
        meta.appendChild(
          el(
            "span",
            "shrink-0 rounded-full bg-orange-500/10 px-1.5 py-0.5 font-mono text-[11px] font-medium text-orange-700 dark:text-orange-300",
            `▲ ${item.hn_points}`
          )
        );
      }

      if (clusterCount >= 2) {
        const clusterBadge = el(
          "span",
          `shrink-0 rounded-full px-2 py-0.5 font-mono text-[10px] font-medium ${
            clusterCount >= 3
              ? "bg-amber-500/15 text-amber-700 dark:text-amber-300"
              : "bg-zinc-500/10 text-zinc-600 dark:text-zinc-300"
          }`,
          `${clusterCount} src`
        );
        if (Array.isArray(item.cluster_source_names) && item.cluster_source_names.length > 0) {
          clusterBadge.title = item.cluster_source_names.join(", ");
        }
        meta.appendChild(clusterBadge);
      }

      const compactTime = el(
        "time",
        "relative-time shrink-0 whitespace-nowrap text-right font-mono text-xs text-zinc-600 dark:text-zinc-300",
        formatShortDate(item.published_at)
      );
      compactTime.setAttribute("data-time-style", "short");
      if (item.published_at) compactTime.setAttribute("datetime", item.published_at);
      meta.appendChild(compactTime);

      left.appendChild(meta);

      row.appendChild(left);
      row.appendChild(createActionButtons(item, true));
      return row;
    }

    function buildCardItem(item) {
      const isVideo = item.item_type === "video";
      const clusterCount = Math.max(Number(item.cluster_size || 1), Number(item.trending_sources || 0));
      const primaryTag = Array.isArray(item.tags) && item.tags.length > 0 ? item.tags[0] : "";
      const blurb = (item.short_summary || item.description || "").trim();

      if (isVideo) {
        const card = el(
          "article",
          `feed-card group flex flex-col overflow-hidden rounded-xl border border-zinc-200/90 bg-white transition duration-200 hover:border-zinc-300 dark:border-zinc-800/80 dark:bg-[#111113] dark:hover:border-zinc-700 ${
            item._seen ? "opacity-55" : ""
          }`
        );
        card.setAttribute("data-item-card", String(item.id));

        const mediaWrap = el("div", "relative aspect-video overflow-hidden bg-zinc-100 dark:bg-zinc-950");
        const mediaLink = el("a", "card-link block h-full w-full");
        mediaLink.href = safeHttpUrl(item.url);
        mediaLink.target = "_blank";
        mediaLink.rel = "noopener noreferrer";
        if (item.thumbnail_url) {
          const img = document.createElement("img");
          img.src = safeHttpUrl(item.thumbnail_url);
          img.alt = item.title || "";
          img.loading = "lazy";
          img.className = "h-full w-full object-cover transition duration-300 group-hover:scale-[1.02]";
          mediaLink.appendChild(img);
        }
        mediaWrap.appendChild(mediaLink);

        if (clusterCount >= 2) {
          const pill = el(
            "span",
            `pointer-events-none absolute left-2.5 top-2.5 rounded-full bg-zinc-950/85 px-2.5 py-0.5 font-mono text-[10px] font-medium backdrop-blur ${
              clusterCount >= 3 ? "text-amber-300" : "text-zinc-200"
            }`,
            clusterCount >= 3 ? `Trending · ${clusterCount} sources` : `${clusterCount} sources`
          );
          mediaWrap.appendChild(pill);
        }

        mediaWrap.appendChild(createSummaryBox(item, true));
        card.appendChild(mediaWrap);

        const body = el("div", "flex flex-1 flex-col p-4");
        const h2 = el("h2", "line-clamp-2 text-[14px] font-semibold leading-snug text-zinc-950 dark:text-zinc-50");
        const titleLink = el("a", "card-link inline-block hover:text-blue-600 dark:hover:text-blue-400", item.title || "Untitled");
        titleLink.href = safeHttpUrl(item.url);
        titleLink.target = "_blank";
        titleLink.rel = "noopener noreferrer";
        h2.appendChild(titleLink);
        body.appendChild(h2);

        if (item.short_summary) {
          body.appendChild(el("p", "mt-1.5 line-clamp-2 text-xs leading-relaxed text-zinc-600 dark:text-zinc-400", item.short_summary));
        }

        const footer = el("div", "mt-auto flex items-center justify-between gap-2 pt-3 text-xs text-zinc-500 dark:text-zinc-400");
        const metaLeft = el("div", "flex min-w-0 items-center gap-1.5");
        metaLeft.appendChild(el("span", "truncate font-medium text-zinc-700 dark:text-zinc-300", item.source_name || "Source"));
        const dot = el("span", "", "·");
        dot.setAttribute("aria-hidden", "true");
        metaLeft.appendChild(dot);
        const timeEl = el("time", "relative-time shrink-0 font-mono text-[11px]", formatShortDate(item.published_at));
        if (item.published_at) timeEl.setAttribute("datetime", item.published_at);
        metaLeft.appendChild(timeEl);
        if (primaryTag) {
          metaLeft.appendChild(
            el(
              "span",
              "hidden shrink-0 rounded-full border border-zinc-200 px-1.5 py-0.5 text-[10px] font-medium text-zinc-600 dark:border-zinc-800 dark:text-zinc-400 sm:inline-block",
              primaryTag
            )
          );
        }
        footer.appendChild(metaLeft);
        footer.appendChild(createActionButtons(item, false));
        body.appendChild(footer);
        card.appendChild(body);
        return card;
      }

      // Blog / Wire Card
      const card = el(
        "article",
        `feed-card flex h-full flex-col rounded-xl border border-zinc-200/90 bg-white p-4 transition duration-200 hover:border-zinc-300 dark:border-zinc-800/80 dark:bg-[#111113] dark:hover:border-zinc-700 ${
          item._seen ? "opacity-55" : ""
        }`
      );
      card.setAttribute("data-item-card", String(item.id));

      const top = el("div", "mb-1.5 flex items-center justify-between gap-2");
      const topLeft = el("div", "flex min-w-0 items-center gap-1.5");
      topLeft.appendChild(el("span", "truncate text-xs font-medium text-zinc-700 dark:text-zinc-300", item.source_name || "Source"));
      const impLabel = item.dev_brief && item.dev_brief.impact_label ? item.dev_brief.impact_label : "";
      if (impLabel) {
        const impClass =
          impLabel === "BREAKING"
            ? "bg-rose-500/15 text-rose-700 dark:text-rose-300"
            : impLabel === "SECURITY"
              ? "bg-amber-500/15 text-amber-800 dark:text-amber-300"
              : impLabel === "NEW MODEL"
                ? "bg-violet-500/15 text-violet-700 dark:text-violet-300"
                : "bg-blue-500/15 text-blue-700 dark:text-blue-300";
        topLeft.appendChild(
          el("span", `shrink-0 rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${impClass}`, impLabel)
        );
      }
      if (item.hn_points) {
        topLeft.appendChild(
          el("span", "shrink-0 rounded-full bg-orange-500/10 px-1.5 py-0.5 font-mono text-[10px] font-medium text-orange-700 dark:text-orange-300", `▲ ${item.hn_points}`)
        );
      }
      if (item.hn_comments) {
        topLeft.appendChild(
          el("span", "shrink-0 rounded-full bg-zinc-500/10 px-1.5 py-0.5 font-mono text-[10px] font-medium text-zinc-600 dark:text-zinc-400", `💬 ${item.hn_comments}`)
        );
      }
      if (clusterCount >= 2) {
        topLeft.appendChild(
          el(
            "span",
            `shrink-0 rounded-full px-2 py-0.5 font-mono text-[10px] font-medium ${
              clusterCount >= 3
                ? "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                : "bg-zinc-500/10 text-zinc-600 dark:text-zinc-300"
            }`,
            clusterCount >= 3 ? `Trending · ${clusterCount} sources` : `${clusterCount} sources`
          )
        );
      }
      if (primaryTag) {
        topLeft.appendChild(
          el(
            "span",
            "shrink-0 rounded-full border border-zinc-200 px-2 py-0.5 text-[10px] font-medium text-zinc-600 dark:border-zinc-800 dark:text-zinc-400",
            primaryTag
          )
        );
      }
      top.appendChild(topLeft);

      const timeEl = el("time", "relative-time shrink-0 font-mono text-xs text-zinc-600 dark:text-zinc-300", formatShortDate(item.published_at));
      if (item.published_at) timeEl.setAttribute("datetime", item.published_at);
      top.appendChild(timeEl);
      card.appendChild(top);

      const h3 = el("h3", "text-[16px] font-semibold leading-snug text-zinc-950 dark:text-zinc-50");
      const titleLink = el("a", "card-link inline-block hover:text-blue-600 dark:hover:text-blue-400", item.title || "Untitled");
      titleLink.href = safeHttpUrl(item.url);
      titleLink.target = "_blank";
      titleLink.rel = "noopener noreferrer";
      h3.appendChild(titleLink);
      card.appendChild(h3);

      const effectLine = (item.dev_brief && item.dev_brief.why_care) || blurb;
      if (effectLine) {
        card.appendChild(el("p", "mt-1.5 line-clamp-2 text-xs leading-relaxed text-zinc-600 dark:text-zinc-400", effectLine));
      }

      if (
        ["github_trending", "github_release"].includes(item.source_kind || "") &&
        item.dev_brief &&
        item.dev_brief.install_cmd
      ) {
        const cmdWrap = el("div", "mt-2 flex items-center justify-between gap-2 rounded-lg border border-zinc-200 bg-zinc-50 px-2.5 py-1 font-mono text-[10px] dark:border-zinc-800 dark:bg-zinc-950");
        cmdWrap.appendChild(el("code", "truncate text-zinc-800 dark:text-zinc-200", item.dev_brief.install_cmd));
        const copyBtn = el("button", "copy-cmd-btn shrink-0 rounded bg-zinc-900 px-1.5 py-0.5 text-[10px] font-semibold text-white hover:bg-zinc-700 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-300", "Copy");
        copyBtn.type = "button";
        copyBtn.setAttribute("data-copy-cmd", item.dev_brief.install_cmd);
        cmdWrap.appendChild(copyBtn);
        card.appendChild(cmdWrap);
      }

      card.appendChild(createSummaryBox(item, false));

      const bottom = el("div", "mt-auto flex items-center justify-end gap-2.5 pt-3");
      bottom.appendChild(createActionButtons(item, false));
      card.appendChild(bottom);

      return card;
    }

    const initialMustKnowNodes = (() => {
      const list = document.getElementById("must-know-list");
      return list ? Array.from(list.children).map((node) => node.cloneNode(true)) : [];
      // ---------------------------------------------------------------------------
  // 11. Global Helpers (work on /, /models, /brief/*, and /sources)
  // ---------------------------------------------------------------------------
  const globalMobileSearchToggle = document.getElementById("mobile-search-toggle-btn");
  const globalMobileSearchRow = document.getElementById("mobile-search-row");
  const globalMobileSearchInput = document.getElementById("mobile-search-input");
  if (globalMobileSearchToggle && globalMobileSearchRow) {
    globalMobileSearchToggle.addEventListener("click", () => {
      const isHidden = globalMobileSearchRow.classList.toggle("hidden");
      globalMobileSearchToggle.setAttribute("aria-expanded", isHidden ? "false" : "true");
      if (!isHidden && globalMobileSearchInput) {
        globalMobileSearchInput.focus();
      }
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      document.querySelectorAll("details[open]").forEach((d) => {
        d.open = false;
      });
      return;
    }
    if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey) return;
    const tag = (document.activeElement?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select" || document.activeElement?.isContentEditable) {
      return;
    }
    const searchInputs = Array.from(document.querySelectorAll('input[name="q"]'));
    const visible = searchInputs.find((inp) => inp.offsetParent !== null) || document.getElementById("global-search");
    if (visible) {
      e.preventDefault();
      visible.focus();
      if (typeof visible.select === "function") visible.select();
    }
  });

  document.addEventListener("click", async (e) => {
    // Close open <details> menus (Filters, header overflow) on outside click
    document.querySelectorAll("details[open]").forEach((d) => {
      if (!d.contains(e.target)) d.open = false;
    });

    const starterBtn = e.target.closest(".ask-starter-btn");
    if (starterBtn) {
      const promptText = starterBtn.getAttribute("data-ask-starter") || "";
      const inputEl = document.getElementById("ask-question-input");
      const formEl = document.getElementById("ask-feed-form");
      if (inputEl && formEl && promptText) {
        inputEl.value = promptText;
        formEl.requestSubmit();
      }
      return;
    }

    const copyBtn = e.target.closest(".copy-cmd-btn");
    if (!copyBtn) return;
    const cmd = copyBtn.getAttribute("data-copy-cmd") || "";
    if (!cmd) return;
    try {
      await navigator.clipboard.writeText(cmd);
      const prev = copyBtn.textContent;
      copyBtn.textContent = "Copied!";
      setTimeout(() => {
        copyBtn.textContent = prev || "Copy";
      }, 1200);
      showToast("Copied to clipboard.");
    } catch {
      showToast("Copy failed—select and copy manually.", true);
    }
  });
})();

    function updateMustKnowForStack(personalized) {
      const mustKnowSection = document.getElementById("must-know-section");
      const mustKnowList = document.getElementById("must-know-list");
      const mustKnowHeading = document.getElementById("must-know-heading");
      if (!mustKnowList || !mustKnowHeading) return new Set();

      const stacks = readSelectedStacks();
      if (stacks.length === 0) {
        mustKnowHeading.textContent = "🔥 Must Know Today";
        if (initialMustKnowNodes.length > 0) {
          mustKnowList.replaceChildren(...initialMustKnowNodes.map((n) => n.cloneNode(true)));
          const ids = new Set();
          initialMustKnowNodes.forEach((n) => {
            const rawId = Number(n.getAttribute && n.getAttribute("data-item-id"));
            if (rawId) ids.add(rawId);
          });
          if (mustKnowSection && !currentQuery && !sinceLastVisitOnly) {
            mustKnowSection.classList.remove("hidden");
          }
          return ids;
        }
        return new Set();
      }

      mustKnowHeading.textContent = `🔥 Must Know Today · ${stacks.join(", ")}`;
      const picked = [];
      const seenSources = new Set();
      for (const it of personalized) {
        const src = String(it.source_name || "").toLowerCase();
        if (src && seenSources.has(src)) continue;
        if (src) seenSources.add(src);
        picked.push(it);
        if (picked.length >= 5) break;
      }

      if (picked.length === 0) {
        if (mustKnowSection) mustKnowSection.classList.add("hidden");
        return new Set();
      }
      if (mustKnowSection && !currentQuery && !sinceLastVisitOnly) {
        mustKnowSection.classList.remove("hidden");
      }

      const ids = new Set();
      const frag = document.createDocumentFragment();
      picked.forEach((mk, idx) => {
        if (mk.id) ids.add(Number(mk.id));
        const li = el("li", "flex items-start gap-2.5 rounded-lg border border-zinc-100 bg-zinc-50/70 p-2.5 transition hover:border-zinc-200 dark:border-zinc-800/70 dark:bg-zinc-900/40 dark:hover:border-zinc-700");
        li.setAttribute("data-item-id", String(mk.id || ""));
        li.appendChild(el("span", "mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-md bg-blue-500/10 font-mono text-[11px] font-bold text-blue-600 dark:text-blue-400", String(idx + 1)));
        const body = el("div", "min-w-0 flex-1");
        const topRow = el("div", "flex flex-wrap items-center gap-1.5");
        const imp = mk.dev_brief && mk.dev_brief.impact_label ? mk.dev_brief.impact_label : "";
        if (imp) {
          const impCls =
            imp === "BREAKING" ? "bg-rose-500/15 text-rose-700 dark:text-rose-300" :
            imp === "SECURITY" ? "bg-amber-500/15 text-amber-800 dark:text-amber-300" :
            imp === "NEW MODEL" ? "bg-violet-500/15 text-violet-700 dark:text-violet-300" :
            "bg-blue-500/15 text-blue-700 dark:text-blue-300";
          topRow.appendChild(el("span", `rounded-full px-1.5 py-0.5 font-mono text-[9px] font-semibold ${impCls}`, imp));
        }
        const a = el("a", "text-sm font-semibold text-zinc-950 hover:text-blue-600 dark:text-zinc-100 dark:hover:text-blue-400", mk.title || "Untitled");
        a.href = safeHttpUrl(mk.url);
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        topRow.appendChild(a);
        topRow.appendChild(el("span", "font-mono text-xs text-zinc-600 dark:text-zinc-300", `· ${mk.source_name || ""}`));
        body.appendChild(topRow);
        const line = (mk.dev_brief && mk.dev_brief.why_care) || mk.short_summary || mk.description || "";
        if (line) {
          body.appendChild(el("p", "mt-0.5 line-clamp-1 text-[11px] leading-snug text-zinc-600 dark:text-zinc-400", line));
        }
        li.appendChild(body);
        frag.appendChild(li);
      });
      mustKnowList.replaceChildren(frag);
      return ids;
    }

    function renderFeed() {
      const viewMode = readViewMode();
      const personalized = computePersonalizedItems(rawFeedItems);
      const mustKnowIds = updateMustKnowForStack(personalized);
      const mustKnowSection = document.getElementById("must-know-section");
      const heroVisible = Boolean(
        activeTab === "today" &&
        mustKnowSection &&
        !mustKnowSection.classList.contains("hidden") &&
        mustKnowIds.size > 0
      );
      const feedItems = heroVisible
        ? personalized.filter((it) => !mustKnowIds.has(Number(it.id)))
        : personalized;

      syncControlButtons();
      updateSavedCountBadge();

      const loadMoreWrap = document.getElementById("load-more-wrap");
      const loadMoreBtn = document.getElementById("load-more-btn");

      if (feedCountLabel) {
        if (feedItems.length > visibleLimit) {
          feedCountLabel.textContent = `${visibleLimit} of ${feedItems.length}`;
        } else {
          feedCountLabel.textContent = `${feedItems.length} ${feedItems.length === 1 ? "item" : "items"}`;
        }
      }

      if (feedItems.length === 0) {
        feedList.replaceChildren();
        feedList.classList.add("hidden");
        if (loadMoreWrap) loadMoreWrap.classList.add("hidden");
        if (feedEmptyState) {
          feedEmptyState.classList.remove("hidden");
          if (feedEmptyText) {
            if (activeTab === "saved") {
              feedEmptyText.textContent = "No saved items yet. Click the bookmark icon on any card or row to save it locally.";
            } else if (activeTab === "breaking") {
              const winLabel = currentDays === 1 ? "24 hours" : `${currentDays} days`;
              feedEmptyText.textContent = `No breaking changes in the last ${winLabel}.`;
            } else if (heroVisible && personalized.length > 0) {
              feedEmptyText.textContent = "All matching items are highlighted in Must Know Today above.";
            } else {
              feedEmptyText.textContent = "No items match your current filters. Try expanding the time window or resetting hidden items.";
            }
          }
        }
        return;
      }

      feedList.classList.remove("hidden");
      if (feedEmptyState) feedEmptyState.classList.add("hidden");

      if (viewMode === "compact") {
        feedList.className =
          "flex flex-col divide-y divide-zinc-200/80 overflow-hidden rounded-xl border border-zinc-200/90 bg-white dark:divide-zinc-800/80 dark:border-zinc-800/80 dark:bg-[#111113]";
      } else if (activeTab === "videos") {
        feedList.className = "grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3";
      } else {
        feedList.className = "grid grid-cols-1 gap-4 md:grid-cols-2";
      }

      const visibleItems = feedItems.slice(0, visibleLimit);
      const frag = document.createDocumentFragment();
      visibleItems.forEach((item) => {
        frag.appendChild(viewMode === "compact" ? buildCompactRow(item) : buildCardItem(item));
      });
      feedList.replaceChildren(frag);
      formatRelativeTimes(feedList);

      if (loadMoreWrap && loadMoreBtn) {
        const remaining = feedItems.length - visibleItems.length;
        if (remaining > 0) {
          loadMoreBtn.textContent = `Show more (${remaining} more)`;
          loadMoreWrap.classList.remove("hidden");
        } else {
          loadMoreWrap.classList.add("hidden");
        }
      }
    }

    async function fetchAndRenderFeed() {
      if (activeTab === "saved") {
        const savedIds = readIdList(STORAGE_KEYS.saved);
        if (savedIds.length === 0) {
          rawFeedItems = [];
          renderFeed();
          return;
        }
        try {
          const res = await fetch(`/api/items?ids=${encodeURIComponent(savedIds.join(","))}&limit=200`);
          if (res.ok) {
            const data = await res.json();
            if (Array.isArray(data)) {
              rawFeedItems = data;
              renderFeed();
              return;
            }
          }
        } catch {
          // fallback to SSR if available
        }
        renderFeed();
        return;
      }

      const params = new URLSearchParams({ days: String(currentDays), limit: "100" });
      if (activeTab === "videos") params.set("item_type", "video");
      else if (activeTab === "blogs") params.set("item_type", "blog");
      if (currentQuery) params.set("q", currentQuery);

      try {
        const rankedRes = await fetch(`/api/feed/ranked?${params.toString()}`);
        if (rankedRes.ok) {
          const rankedData = await rankedRes.json();
          if (Array.isArray(rankedData) && rankedData.length > 0) {
            rawFeedItems = rankedData;
            renderFeed();
            return;
          }
        }
      } catch {
        // fallback below
      }

      try {
        const itemsRes = await fetch(`/api/items?${params.toString()}`);
        if (itemsRes.ok) {
          const itemsData = await itemsRes.json();
          if (Array.isArray(itemsData)) {
            if (itemsData.length > 0 || currentDays !== initialDays || ssrItems.length === 0) {
              rawFeedItems = itemsData;
            }
            renderFeed();
            return;
          }
        }
      } catch {
        // fallback to SSR
      }

      if (currentDays !== initialDays) {
        rawFeedItems = [];
      }
      renderFeed();
    }

    // Controls Event Listeners (purely client-side localStorage, zero server redirects)
    document.querySelectorAll(".view-mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.getAttribute("data-view-mode") || "cards";
        writeViewMode(mode);
        renderFeed();
      });
    });

    document.querySelectorAll(".days-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextDays = Number(btn.getAttribute("data-days-btn") || 7);
        if (nextDays === currentDays) return;
        currentDays = nextDays;
        visibleLimit = DEFAULT_PAGE_SIZE;
        const nextParams = new URLSearchParams(window.location.search);
        if (currentDays === 7) nextParams.delete("days");
        else nextParams.set("days", String(currentDays));
        const qs = nextParams.toString();
        window.history.replaceState({}, "", qs ? `/?${qs}` : "/");
        fetchAndRenderFeed();
      });
    });

    document.querySelectorAll(".topic-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const topic = btn.getAttribute("data-topic-btn");
        if (!topic) return;
        const current = readInterests();
        const next = current.includes(topic)
          ? current.filter((t) => t !== topic)
          : [...current, topic];
        writeInterests(next);
        visibleLimit = DEFAULT_PAGE_SIZE;
        renderFeed();
      });
    });

    const clearTopicsBtn = document.getElementById("clear-topics-btn");
    if (clearTopicsBtn) {
      clearTopicsBtn.addEventListener("click", () => {
        localStorage.removeItem(STORAGE_KEYS.interests);
        visibleLimit = DEFAULT_PAGE_SIZE;
        renderFeed();
      });
    }

    const hideSeenBtn = document.getElementById("hide-seen-btn");
    if (hideSeenBtn) {
      hideSeenBtn.addEventListener("click", () => {
        writeHideSeen(!readHideSeen());
        visibleLimit = DEFAULT_PAGE_SIZE;
        renderFeed();
      });
    }

    const sinceLastVisitBtn = document.getElementById("since-last-visit-btn");
    if (sinceLastVisitBtn) {
      sinceLastVisitBtn.addEventListener("click", () => {
        if (!previousVisitMs) {
          showToast("Welcome! Your visit timestamp is now saved—next time you return, this shows only new items.");
          return;
        }
        sinceLastVisitOnly = !sinceLastVisitOnly;
        visibleLimit = DEFAULT_PAGE_SIZE;
        renderFeed();
      });
    }

    document.querySelectorAll(".stack-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const st = btn.getAttribute("data-stack-btn");
        if (!st) return;
        const current = readSelectedStacks();
        const next = current.includes(st)
          ? current.filter((x) => x !== st)
          : [...current, st];
        writeSelectedStacks(next);
        visibleLimit = DEFAULT_PAGE_SIZE;
        renderFeed();
      });
    });

    const clearStackBtn = document.getElementById("clear-stack-btn");
    if (clearStackBtn) {
      clearStackBtn.addEventListener("click", () => {
        writeSelectedStacks([]);
        visibleLimit = DEFAULT_PAGE_SIZE;
        renderFeed();
      });
    }

    // Mobile expandable search, Escape/outside-click menus, '/' shortcut, Ask starters & Copy buttons live globally below
    const loadMoreBtn = document.getElementById("load-more-btn");
    if (loadMoreBtn) {
      loadMoreBtn.addEventListener("click", () => {
        visibleLimit += DEFAULT_PAGE_SIZE;
        renderFeed();
      });
    }

    if (resetNotInterestedBtn) {
      resetNotInterestedBtn.addEventListener("click", () => {
        writeNotInterested({ ids: [], sources: [], tags: [] });
        visibleLimit = DEFAULT_PAGE_SIZE;
        renderFeed();
        showToast("Cleared hidden items.");
      });
    }

    // Event delegation on #feed-list for Save, Seen, Not interested, Summarize, Hide, Refresh, Read more
    feedList.addEventListener("click", (e) => {
      const saveBtn = e.target.closest(".bookmark-btn");
      if (saveBtn) {
        const id = Number(saveBtn.getAttribute("data-bookmark-id"));
        if (!id) return;
        const current = readIdList(STORAGE_KEYS.saved);
        const isSaved = current.includes(id);
        const next = isSaved ? current.filter((x) => x !== id) : [...current, id];
        writeIdList(STORAGE_KEYS.saved, next);
        renderFeed();
        showToast(isSaved ? "Removed from Saved." : "Saved locally.");
        return;
      }

      const seenBtn = e.target.closest(".seen-btn");
      if (seenBtn) {
        const id = Number(seenBtn.getAttribute("data-seen-id"));
        if (!id) return;
        const current = readIdList(STORAGE_KEYS.seen);
        const isSeen = current.includes(id);
        const next = isSeen ? current.filter((x) => x !== id) : [...current, id];
        writeIdList(STORAGE_KEYS.seen, next);
        renderFeed();
        return;
      }

      const niBtn = e.target.closest(".not-interested-btn");
      if (niBtn) {
        const id = Number(niBtn.getAttribute("data-not-interested-id"));
        if (!id) return;
        const state = readNotInterested();
        if (!state.ids.includes(id)) {
          state.ids.push(id);
          writeNotInterested(state);
        }
        renderFeed();
        showToast("Item hidden from your feed.", false, "Undo", () => {
          const cur = readNotInterested();
          cur.ids = cur.ids.filter((x) => x !== id);
          writeNotInterested(cur);
          renderFeed();
        });
        return;
      }

      const sumBtn = e.target.closest(".summarize-btn");
      if (sumBtn) {
        const itemId = sumBtn.getAttribute("data-summarize-id");
        const overlay = document.getElementById(`summary-overlay-${itemId}`);
        if (!itemId || !overlay) return;
        if (!overlay.classList.contains("hidden")) {
          hideSummary(itemId);
        } else {
          loadSummary(itemId, false);
        }
        return;
      }

      const hideBtn = e.target.closest(".hide-summary-btn");
      if (hideBtn) {
        const itemId = hideBtn.getAttribute("data-hide-id");
        if (itemId) hideSummary(itemId);
        return;
      }

      const refreshBtn = e.target.closest(".refresh-summary-btn");
      if (refreshBtn) {
        const itemId = refreshBtn.getAttribute("data-refresh-id");
        if (itemId) loadSummary(itemId, true);
        return;
      }

      const readMoreBtn = e.target.closest(".readmore-summary-btn");
      if (readMoreBtn) {
        openReadMoreDialog(readMoreBtn);
      }
    });

    // Initial render & API hydration
    renderFeed();
    fetchAndRenderFeed();
  }

  // ---------------------------------------------------------------------------
  // 6. Link Click Highlight & Relative Timestamps
  // ---------------------------------------------------------------------------
  document.addEventListener("click", (e) => {
    const link = e.target.closest("a");
    if (!link) return;
    link.classList.add("link-clicked");
    const card = link.closest(".feed-card");
    if (card) {
      card.classList.add("card-clicked");
      setTimeout(() => card.classList.remove("card-clicked"), 650);
    }
    setTimeout(() => link.classList.remove("link-clicked"), 650);
  });

  formatRelativeTimes(document);

  // ---------------------------------------------------------------------------
  // 7. Background Polling for New Updates
  // ---------------------------------------------------------------------------
  const mainEl = document.querySelector("main[data-page-loaded-at]");
  const pillWrap = document.getElementById("live-update-pill-wrap");
  const pillBtn = document.getElementById("live-update-pill");
  const pillText = document.getElementById("live-update-text");

  if (mainEl && pillWrap && pillBtn && pillText) {
    const loadedAt = mainEl.getAttribute("data-page-loaded-at");
    pillBtn.addEventListener("click", () => window.location.reload());

    async function checkUpdates() {
      if (document.visibilityState !== "visible" || !loadedAt) return;
      try {
        const res = await fetch(`/api/updates/check?since=${encodeURIComponent(loadedAt)}`);
        if (!res.ok) return;
        const data = await res.json();
        if (data.new_count > 0) {
          const label = data.new_count === 1 ? "update" : "updates";
          pillText.textContent = `${data.new_count} new ${label} available —`;
          pillWrap.classList.remove("hidden");
          pillWrap.classList.add("flex");
        }
      } catch {
        // Ignore transient errors
      }
    }

    setInterval(checkUpdates, 60000);
  }

  // ---------------------------------------------------------------------------
  // 8. Admin Auth Helper & Manual Sync Button
  // ---------------------------------------------------------------------------
  const ADMIN_SECRET_STORAGE_KEY = "youtubeai_admin_secret";

  function getStoredAdminSecret() {
    try {
      return (localStorage.getItem(ADMIN_SECRET_STORAGE_KEY) || "").trim();
    } catch {
      return "";
    }
  }

  function setStoredAdminSecret(secret) {
    try {
      if (secret) {
        localStorage.setItem(ADMIN_SECRET_STORAGE_KEY, secret);
      } else {
        localStorage.removeItem(ADMIN_SECRET_STORAGE_KEY);
      }
    } catch {
      // Ignore storage errors (private mode / quota)
    }
  }

  async function adminFetch(url, options = {}) {
    const buildInit = (secret) => {
      const headers = new Headers(options.headers || {});
      if (secret) {
        headers.set("X-Sync-Secret", secret);
      }
      return { ...options, headers };
    };

    const existingSecret = getStoredAdminSecret();
    let res = await fetch(url, buildInit(existingSecret));
    if (res.status !== 401) {
      return res;
    }

    if (existingSecret) {
      setStoredAdminSecret("");
    }

    const entered = window.prompt(
      "This action requires your SYNC_SECRET (or CRON_SECRET). Enter it once to save in this browser:"
    );
    if (!entered || !entered.trim()) {
      return res;
    }

    const trimmed = entered.trim();
    res = await fetch(url, buildInit(trimmed));
    if (res.status === 401) {
      setStoredAdminSecret("");
      return res;
    }

    setStoredAdminSecret(trimmed);
    return res;
  }

  const syncBtn = document.getElementById("sync-now-btn");
  const syncIcon = document.getElementById("sync-icon");
  if (syncBtn) {
    syncBtn.addEventListener("click", async () => {
      syncBtn.disabled = true;
      if (syncIcon) syncIcon.classList.add("animate-spin-sync");
      try {
        const res = await adminFetch("/api/sync", { method: "POST" });
        if (res.status === 401) {
          throw new Error("Unauthorized — enter your Vercel SYNC_SECRET / CRON_SECRET to sync.");
        }
        if (!res.ok) throw new Error(`Sync failed (${res.status})`);
        const data = await res.json();
        showToast(
          `Synced ${data.sources_succeeded}/${data.sources_checked} feeds — ${data.new_items} new, ${data.updated_items} updated.`
        );
        setTimeout(() => window.location.reload(), 700);
      } catch (err) {
        showToast(err.message || "Failed to sync feeds", true);
        syncBtn.disabled = false;
        if (syncIcon) syncIcon.classList.remove("animate-spin-sync");
      }
    });
  }

  // ---------------------------------------------------------------------------
  // 9. On-demand AI Summary (Card Overlay / Inline) & Full Summary Reader Modal
  // ---------------------------------------------------------------------------
  async function loadSummary(itemId, force = false) {
    const overlay = document.getElementById(`summary-overlay-${itemId}`);
    const textEl = document.getElementById(`summary-text-${itemId}`);
    const triggerBtn = document.querySelector(`.summarize-btn[data-summarize-id="${itemId}"]`);
    if (!overlay || !textEl) return;

    const isVideo = triggerBtn && triggerBtn.getAttribute("data-kind") === "video";
    overlay.classList.remove("hidden");
    if (isVideo) overlay.classList.add("flex");

    if (!force && textEl.textContent.trim().length > 0) {
      if (triggerBtn) triggerBtn.textContent = "Hide";
      return;
    }

    textEl.textContent = "Generating summary...";
    if (triggerBtn) {
      triggerBtn.disabled = true;
      triggerBtn.textContent = "Summarizing...";
    }

    try {
      const res = await fetch(
        `/api/items/${itemId}/summarize?force=${force ? "true" : "false"}`,
        { method: "POST" }
      );
      if (!res.ok) throw new Error("Summary request failed");
      const data = await res.json();
      textEl.textContent = data.ai_summary;
      cachedSummaries.set(Number(itemId), data.ai_summary);
      if (triggerBtn) triggerBtn.textContent = "Hide";
    } catch (err) {
      textEl.textContent = "Could not load summary. Please try again.";
      showToast(err.message || "Could not summarize item", true);
      if (triggerBtn) triggerBtn.textContent = "Summarize";
    } finally {
      if (triggerBtn) triggerBtn.disabled = false;
    }
  }

  function hideSummary(itemId) {
    const overlay = document.getElementById(`summary-overlay-${itemId}`);
    const triggerBtn = document.querySelector(`.summarize-btn[data-summarize-id="${itemId}"]`);
    if (overlay) {
      overlay.classList.add("hidden");
      overlay.classList.remove("flex");
    }
    if (triggerBtn) triggerBtn.textContent = "Summarize";
  }

  const dialog = document.getElementById("summary-dialog");
  const dialogTitle = document.getElementById("dialog-title");
  const dialogMeta = document.getElementById("dialog-meta");
  const dialogBody = document.getElementById("dialog-body");
  const dialogOpenLink = document.getElementById("dialog-open-link");
  const dialogCloseBtn = document.getElementById("dialog-close-btn");
  const dialogRefreshBtn = document.getElementById("dialog-refresh-btn");
  let activeDialogItemId = null;

  function openReadMoreDialog(btn) {
    const itemId = btn.getAttribute("data-readmore-id");
    const textEl = document.getElementById(`summary-text-${itemId}`);
    if (!dialog || !itemId || !textEl) return;

    activeDialogItemId = itemId;
    if (dialogTitle) dialogTitle.textContent = btn.getAttribute("data-title") || "";
    if (dialogMeta) dialogMeta.textContent = `${btn.getAttribute("data-source") || ""} · Summary`;
    if (dialogBody) dialogBody.textContent = textEl.textContent.trim();
    if (dialogOpenLink) {
      dialogOpenLink.href = safeHttpUrl(btn.getAttribute("data-url"));
      dialogOpenLink.classList.remove("hidden");
    }
    if (dialogRefreshBtn) dialogRefreshBtn.classList.remove("hidden");
    dialog.showModal();
  }

  if (dialog && dialogCloseBtn) {
    dialogCloseBtn.addEventListener("click", () => dialog.close());
    dialog.addEventListener("click", (e) => {
      if (e.target === dialog) dialog.close();
    });
  }

  if (dialogRefreshBtn && dialogBody) {
    dialogRefreshBtn.addEventListener("click", async () => {
      if (!activeDialogItemId) return;
      dialogRefreshBtn.disabled = true;
      dialogRefreshBtn.textContent = "Refreshing...";
      await loadSummary(activeDialogItemId, true);
      const textEl = document.getElementById(`summary-text-${activeDialogItemId}`);
      if (textEl) dialogBody.textContent = textEl.textContent;
      dialogRefreshBtn.disabled = false;
      dialogRefreshBtn.textContent = "Refresh summary";
    });
  }

  // ---------------------------------------------------------------------------
  // 10. Manage Sources Page: Add / Toggle / Delete
  // ---------------------------------------------------------------------------
  const addForm = document.getElementById("add-source-form");
  if (addForm) {
    addForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const fd = new FormData(addForm);
      const sourceType = fd.get("source_type");
      const sourceKind = String(fd.get("source_kind") || "").trim();
      const identifier = String(fd.get("identifier") || "").trim();
      const payload = {
        name: String(fd.get("name") || "").trim(),
        source_type: sourceType,
        category: String(fd.get("category") || "AI & ML").trim(),
      };
      if (sourceKind) {
        payload.source_kind = sourceKind;
      }
      if (sourceType === "youtube" && !identifier.startsWith("http")) {
        payload.channel_id = identifier;
      } else {
        payload.feed_url = identifier;
      }

      try {
        const res = await adminFetch("/api/sources", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          throw new Error(errData.detail || "Failed to add source");
        }
        showToast("Source added.");
        setTimeout(() => window.location.reload(), 500);
      } catch (err) {
        showToast(err.message, true);
      }
    });
  }

  document.querySelectorAll(".toggle-source-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.getAttribute("data-toggle-id");
      const currentlyActive = btn.getAttribute("data-active") === "true";
      try {
        const res = await adminFetch(`/api/sources/${id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ is_active: !currentlyActive }),
        });
        if (!res.ok) throw new Error("Failed to update source");
        window.location.reload();
      } catch (err) {
        showToast(err.message, true);
      }
    });
  });

  document.querySelectorAll(".delete-source-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.getAttribute("data-delete-id");
      if (!window.confirm("Remove this source and its cached items?")) return;
      try {
        const res = await adminFetch(`/api/sources/${id}`, { method: "DELETE" });
        if (!res.ok) throw new Error("Failed to remove source");
        window.location.reload();
      } catch (err) {
        showToast(err.message, true);
      }
    });
  });
  // ---------------------------------------------------------------------------
  // 11. Global Helpers (work on /, /models, /brief/*, and /sources)
  // ---------------------------------------------------------------------------
  const globalMobileSearchToggle = document.getElementById("mobile-search-toggle-btn");
  const globalMobileSearchRow = document.getElementById("mobile-search-row");
  const globalMobileSearchInput = document.getElementById("mobile-search-input");
  if (globalMobileSearchToggle && globalMobileSearchRow) {
    globalMobileSearchToggle.addEventListener("click", () => {
      const isHidden = globalMobileSearchRow.classList.toggle("hidden");
      globalMobileSearchToggle.setAttribute("aria-expanded", isHidden ? "false" : "true");
      if (!isHidden && globalMobileSearchInput) {
        globalMobileSearchInput.focus();
      }
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      document.querySelectorAll("details[open]").forEach((d) => {
        d.open = false;
      });
      return;
    }
    if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey) return;
    const tag = (document.activeElement?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select" || document.activeElement?.isContentEditable) {
      return;
    }
    const searchInputs = Array.from(document.querySelectorAll('input[name="q"]'));
    const visible = searchInputs.find((inp) => inp.offsetParent !== null) || document.getElementById("global-search");
    if (visible) {
      e.preventDefault();
      visible.focus();
      if (typeof visible.select === "function") visible.select();
    }
  });

  document.addEventListener("click", async (e) => {
    // Close open <details> menus (Filters, header overflow) on outside click
    document.querySelectorAll("details[open]").forEach((d) => {
      if (!d.contains(e.target)) d.open = false;
    });

    const starterBtn = e.target.closest(".ask-starter-btn");
    if (starterBtn) {
      const promptText = starterBtn.getAttribute("data-ask-starter") || "";
      const inputEl = document.getElementById("ask-question-input");
      const formEl = document.getElementById("ask-feed-form");
      if (inputEl && formEl && promptText) {
        inputEl.value = promptText;
        formEl.requestSubmit();
      }
      return;
    }

    const copyBtn = e.target.closest(".copy-cmd-btn");
    if (!copyBtn) return;
    const cmd = copyBtn.getAttribute("data-copy-cmd") || "";
    if (!cmd) return;
    try {
      await navigator.clipboard.writeText(cmd);
      const prev = copyBtn.textContent;
      copyBtn.textContent = "Copied!";
      setTimeout(() => {
        copyBtn.textContent = prev || "Copy";
      }, 1200);
      showToast("Copied to clipboard.");
    } catch {
      showToast("Copy failed—select and copy manually.", true);
    }
  });
})();
