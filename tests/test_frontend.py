from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from jinja2 import Environment, FileSystemLoader, select_autoescape

from app.schemas import BriefItemOut, DailyBriefResponse, TryTodayOut

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_JS_PATH = PROJECT_ROOT / "app" / "static" / "app.js"
TEMPLATES_DIR = PROJECT_ROOT / "app" / "templates"


def _run_node_app_js_probe(test_script_body: str) -> dict:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node executable not available")

    harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const appJsSource = fs.readFileSync(process.env.APP_JS_PATH, "utf8");

function createDomEnv(options = {}) {
  const {
    activeTab = "videos",
    days = 7,
    q = "",
    initialStorage = {},
    ssrCards = [],
    mustKnowIds = [],
    fetchHandler = async () => ({ ok: true, status: 200, json: async () => [], headers: new Map() }),
    locationSearch = "",
  } = options;

  const storageMap = new Map(
    Object.entries(initialStorage).map(([k, v]) => [String(k), String(v)])
  );
  const localStorage = {
    getItem(k) { return storageMap.has(String(k)) ? storageMap.get(String(k)) : null; },
    setItem(k, v) { storageMap.set(String(k), String(v)); },
    removeItem(k) { storageMap.delete(String(k)); },
    clear() { storageMap.clear(); },
  };

  class ClassList {
    constructor(el) { this.el = el; }
    _set(arr) { this.el._attrs.set("class", arr.join(" ")); }
    _get() { return (this.el._attrs.get("class") || "").split(/\s+/).filter(Boolean); }
    add(...cls) {
      const set = new Set(this._get());
      cls.forEach((c) => c && set.add(c));
      this._set([...set]);
    }
    remove(...cls) {
      const rm = new Set(cls);
      this._set(this._get().filter((c) => !rm.has(c)));
    }
    contains(c) { return this._get().includes(c); }
    toggle(c, force) {
      const next = force !== undefined ? Boolean(force) : !this.contains(c);
      if (next) this.add(c); else this.remove(c);
      return next;
    }
  }

  function matchSimpleSelector(node, selector) {
    if (!node || node.nodeType !== 1) return false;
    if (selector.includes(",")) {
      return selector.split(",").some((s) => matchSimpleSelector(node, s.trim()));
    }
    let rest = selector.trim();
    const tagMatch = rest.match(/^[a-zA-Z0-9_-]+/);
    if (tagMatch) {
      if (node.tagName !== tagMatch[0].toUpperCase()) return false;
      rest = rest.slice(tagMatch[0].length);
    }
    while (rest.length > 0) {
      if (rest[0] === "#") {
        const m = rest.match(/^#([a-zA-Z0-9_-]+)/);
        if (!m || node.id !== m[1]) return false;
        rest = rest.slice(m[0].length);
      } else if (rest[0] === ".") {
        const m = rest.match(/^\.([a-zA-Z0-9_-]+)/);
        if (!m || !node.classList.contains(m[1])) return false;
        rest = rest.slice(m[0].length);
      } else if (rest[0] === "[") {
        const end = rest.indexOf("]");
        if (end === -1) return false;
        const expr = rest.slice(1, end);
        rest = rest.slice(end + 1);
        const opMatch = expr.match(/^([a-zA-Z0-9_-]+)(\^=|=)"?([^"]*)"?$/);
        if (opMatch) {
          const [, attr, op, val] = opMatch;
          const actual = node.getAttribute(attr);
          if (actual === null) return false;
          if (op === "=" && actual !== val) return false;
          if (op === "^=" && !actual.startsWith(val)) return false;
        } else if (!node.hasAttribute(expr)) {
          return false;
        }
      } else {
        return false;
      }
    }
    return true;
  }

  class NodeMock {
    constructor(nodeType, tagName = null, text = "") {
      this.nodeType = nodeType;
      this.tagName = tagName ? tagName.toUpperCase() : null;
      this.parentNode = null;
      this.childNodes = [];
      this._attrs = new Map();
      this._listeners = new Map();
      this._text = text;
      this.style = {};
      this.disabled = false;
      this.value = "";
      this.classList = new ClassList(this);
    }
    get id() { return this._attrs.get("id") || ""; }
    set id(v) { this.setAttribute("id", v); }
    get className() { return this._attrs.get("class") || ""; }
    set className(v) { this.setAttribute("class", v); }
    get href() { return this._attrs.get("href") || ""; }
    set href(v) { this.setAttribute("href", v); }
    get src() { return this._attrs.get("src") || ""; }
    set src(v) { this.setAttribute("src", v); }
    get alt() { return this._attrs.get("alt") || ""; }
    set alt(v) { this.setAttribute("alt", v); }
    get title() { return this._attrs.get("title") || ""; }
    set title(v) { this.setAttribute("title", v); }
    get target() { return this._attrs.get("target") || ""; }
    set target(v) { this.setAttribute("target", v); }
    get rel() { return this._attrs.get("rel") || ""; }
    set rel(v) { this.setAttribute("rel", v); }
    get type() { return this._attrs.get("type") || ""; }
    set type(v) { this.setAttribute("type", v); }
    get loading() { return this._attrs.get("loading") || ""; }
    set loading(v) { this.setAttribute("loading", v); }
    get textContent() {
      if (this.nodeType === 3) return this._text;
      return this.childNodes.map((c) => c.textContent).join("");
    }
    set textContent(val) {
      if (this.nodeType === 3) { this._text = String(val ?? ""); return; }
      this.childNodes = [];
      if (val !== null && val !== undefined && String(val) !== "") {
        this.appendChild(new NodeMock(3, null, String(val)));
      }
    }
    set innerHTML(_v) { throw new Error("innerHTML is forbidden in app.js"); }
    insertAdjacentHTML() { throw new Error("insertAdjacentHTML is forbidden in app.js"); }
    setAttribute(k, v) { this._attrs.set(String(k), String(v)); }
    getAttribute(k) { return this._attrs.has(String(k)) ? this._attrs.get(String(k)) : null; }
    hasAttribute(k) { return this._attrs.has(String(k)); }
    appendChild(child) {
      if (child.nodeType === 11) {
        for (const grand of [...child.childNodes]) this.appendChild(grand);
        child.childNodes = [];
        return child;
      }
      if (child.parentNode) child.parentNode.childNodes = child.parentNode.childNodes.filter((n) => n !== child);
      child.parentNode = this;
      this.childNodes.push(child);
      return child;
    }
    replaceChildren(...nodes) {
      this.childNodes.forEach((c) => { c.parentNode = null; });
      this.childNodes = [];
      for (const n of nodes) this.appendChild(n);
    }
    addEventListener(type, fn) {
      if (!this._listeners.has(type)) this._listeners.set(type, []);
      this._listeners.get(type).push(fn);
    }
    dispatchEvent(event) {
      event.target = event.target || this;
      event.preventDefault = event.preventDefault || (() => { event.defaultPrevented = true; });
      let cur = this;
      while (cur) {
        event.currentTarget = cur;
        for (const fn of cur._listeners.get(event.type) || []) fn(event);
        cur = cur.parentNode;
      }
    }
    get children() { return this.childNodes.filter((n) => n.nodeType === 1); }
    cloneNode() {
      const copy = new NodeMock(this.nodeType, this.tagName, this._text);
      this._attrs.forEach((v, k) => copy._attrs.set(k, v));
      this.childNodes.forEach((c) => copy.appendChild(c.cloneNode()));
      return copy;
    }
    click() { this.dispatchEvent({ type: "click", target: this }); }
    focus() { document.activeElement = this; }
    replaceWith(node) {
      const kids = this.parentNode.childNodes;
      if (node.parentNode) node.parentNode.childNodes = node.parentNode.childNodes.filter((n) => n !== node);
      node.parentNode = this.parentNode;
      kids[kids.indexOf(this)] = node;
    }
    showModal() { this.open = true; }
    close() { this.open = false; }
    matches(selector) { return matchSimpleSelector(this, selector); }
    closest(selector) {
      let cur = this;
      while (cur && cur.nodeType === 1) {
        if (cur.matches(selector)) return cur;
        cur = cur.parentNode;
      }
      return null;
    }
    querySelectorAll(selector) {
      const out = [];
      const visit = (node) => {
        for (const child of node.childNodes) {
          if (child.nodeType === 1) {
            if (matchSimpleSelector(child, selector)) out.push(child);
            visit(child);
          }
        }
      };
      visit(this);
      return out;
    }
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  }

  const docRoot = new NodeMock(1, "html");
  const body = new NodeMock(1, "body");
  docRoot.appendChild(body);
  const mk = (tag, attrs = {}, text = null) => {
    const el = new NodeMock(1, tag);
    for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined) el.setAttribute(k, v);
    if (text !== null) el.textContent = text;
    return el;
  };

  const savedBadge = mk("span", { id: "saved-count-badge", class: "hidden" }, "0");
  const toastBanner = mk("div", { id: "toast-banner", class: "hidden" });
  toastBanner.appendChild(mk("div", { id: "toast-inner" }));

  const askToggleBtn = mk("button", { id: "ask-feed-toggle-btn", "aria-expanded": "false" }, "Ask the Feed");
  const askPanel = mk("section", { id: "ask-feed-panel", class: "hidden" });
  const askForm = mk("form", { id: "ask-feed-form" });
  const askInput = mk("input", { id: "ask-question-input", name: "question" });
  const askSubmitBtn = mk("button", { id: "ask-submit-btn", type: "submit" }, "Ask");
  const askQuotaBadge = mk("span", { id: "ask-quota-badge", class: "hidden" });
  const askErrorBanner = mk("div", { id: "ask-error-banner", class: "hidden" });
  const askResultBox = mk("div", { id: "ask-result-box", class: "hidden" });
  const askAnswerText = mk("div", { id: "ask-answer-text" });
  const askCitationsWrap = mk("div", { id: "ask-citations-wrap", class: "hidden" });
  const askCitationsList = mk("div", { id: "ask-citations-list" });
  askForm.appendChild(askInput);
  askForm.appendChild(askSubmitBtn);
  askCitationsWrap.appendChild(askCitationsList);
  askResultBox.appendChild(askAnswerText);
  askResultBox.appendChild(askCitationsWrap);
  askPanel.appendChild(askForm);
  askPanel.appendChild(askQuotaBadge);
  askPanel.appendChild(askErrorBanner);
  askPanel.appendChild(askResultBox);

  const viewCardsBtn = mk("button", { id: "view-mode-cards-btn", class: "view-mode-btn", "data-view-mode": "cards" }, "Cards");
  const viewCompactBtn = mk("button", { id: "view-mode-compact-btn", class: "view-mode-btn", "data-view-mode": "compact" }, "Compact");
  const hideSeenBtn = mk("button", { id: "hide-seen-btn", "data-hide-seen": "false" }, "Hide seen");
  const clearTopicsBtn = mk("button", { id: "clear-topics-btn", class: "hidden" }, "Clear");
  const feedCountLabel = mk("span", { id: "feed-count-label" });
  const resetNotInterestedBtn = mk("button", { id: "reset-not-interested-btn", class: "hidden" });
  const topicBtns = ["Models", "Agents", "Engineering", "Research", "Systems"].map((t) =>
    mk("button", { class: "topic-btn", "data-topic-btn": t, "aria-pressed": "false" }, t)
  );

  const feedRoot = mk("section", { id: "feed-root", "data-active-tab": activeTab, "data-days": String(days), "data-q": q });
  const feedList = mk("div", { id: "feed-list" });
  const feedEmptyState = mk("div", { id: "feed-empty-state", class: "hidden" });
  feedEmptyState.appendChild(mk("p", { id: "feed-empty-text" }));
  feedRoot.appendChild(feedList);
  feedRoot.appendChild(feedEmptyState);

  const sinceBadge = mk("span", { id: "since-last-visit-count", class: "hidden" });
  const sinceBtn = mk("button", { id: "since-last-visit-btn" });
  sinceBtn.appendChild(sinceBadge);
  const mustKnowSection = mk("div", { id: "must-know-section" });
  const mustKnowList = mk("ol", { id: "must-know-list" });
  mustKnowSection.appendChild(mk("h1", { id: "must-know-heading" }));
  mustKnowSection.appendChild(mustKnowList);
  mustKnowIds.forEach((id) => mustKnowList.appendChild(mk("li", { "data-item-id": String(id) })));

  for (const cardSpec of ssrCards) {
    const card = mk("article", {
      class: "feed-card",
      "data-item-card": String(cardSpec.id),
      "data-item-id": String(cardSpec.id),
      "data-item-type": cardSpec.item_type || "blog",
      "data-title": cardSpec.title || "",
      "data-url": cardSpec.url || "#",
      "data-source-name": cardSpec.source_name || "Unknown",
      "data-source-kind": cardSpec.source_kind || "blog",
      "data-thumbnail-url": cardSpec.thumbnail_url || "",
      "data-short-summary": cardSpec.short_summary || "",
      "data-dev-brief": cardSpec.dev_brief ? JSON.stringify(cardSpec.dev_brief) : "",
      "data-tags": (cardSpec.tags || []).join(","),
      "data-cluster-size": String(cardSpec.cluster_size || 1),
      "data-published-at": cardSpec.published_at || new Date().toISOString(),
    });
    card.appendChild(mk("button", { class: "bookmark-btn", "data-bookmark-id": String(cardSpec.id), "data-bookmarked": cardSpec.is_bookmarked ? "true" : "false" }));
    card.appendChild(mk("button", { class: "seen-btn", "data-seen-id": String(cardSpec.id), "data-seen": cardSpec.is_seen ? "true" : "false" }));
    feedList.appendChild(card);
  }

  [
    savedBadge, toastBanner, askToggleBtn, askPanel, viewCardsBtn, viewCompactBtn,
    hideSeenBtn, clearTopicsBtn, feedCountLabel, resetNotInterestedBtn, ...topicBtns, sinceBtn, mustKnowSection, feedRoot,
  ].forEach((n) => body.appendChild(n));

  const document = {
    documentElement: docRoot,
    visibilityState: "visible",
    createElement: (tag) => new NodeMock(1, tag),
    createElementNS: (_ns, tag) => new NodeMock(1, tag),
    createTextNode: (txt) => new NodeMock(3, null, String(txt ?? "")),
    createDocumentFragment: () => new NodeMock(11, null),
    getElementById: (id) => docRoot.querySelector("#" + id),
    querySelector: (sel) => docRoot.querySelector(sel),
    querySelectorAll: (sel) => docRoot.querySelectorAll(sel),
    addEventListener: () => {},
  };

  const window = {
    location: {
      origin: "http://localhost:8000",
      search: locationSearch,
      href: "http://localhost:8000/" + locationSearch,
      reload() { window._reloaded = true; },
      replace(url) { window._replacedTo = url; },
    },
    history: { replaceState() {} },
    confirm: () => true,
  };

  const fetchCalls = [];
  const wrappedFetch = async (url, init) => {
    fetchCalls.push({ url, init });
    return fetchHandler(url, init);
  };

  const sandbox = {
    window, document, localStorage, fetch: wrappedFetch, URL, URLSearchParams, Intl,
    FormData: class {}, setTimeout: () => 1, clearTimeout: () => {}, setInterval: () => 1, clearInterval: () => {},
    console, Number, String, Array, Set, Map, Date, Math, JSON, encodeURIComponent, decodeURIComponent,
  };
  sandbox.globalThis = sandbox;
  vm.runInNewContext(appJsSource, sandbox);

  return {
    window, document, localStorage, fetchCalls, feedList, feedCountLabel, savedBadge, sinceBadge, mustKnowList,
    viewCardsBtn, viewCompactBtn, hideSeenBtn, topicBtns, askForm, askInput, askAnswerText, askCitationsList,
  };
}

async function flush() {
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
}

(async () => {
""" + test_script_body + """
})().catch((err) => { console.error(err); process.exit(1); });
"""
    proc = subprocess.run(
        [node_bin, "-e", harness],
        env={"APP_JS_PATH": str(APP_JS_PATH)},
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Node probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return json.loads(proc.stdout.strip() or "{}")


def test_frontend_personalization_ranking_compact_and_xss():
    out = _run_node_app_js_probe(
        r"""
  // 1. Followed topics +0.25/topic boost & reorder without location.replace
  const items = [
    { id: 1, item_type: "blog", title: "Systems Post", url: "https://e.com/1", source_name: "S1", short_summary: "S", tags: ["Systems"], final_score: 0.70, published_at: "2026-12-03T10:00:00Z" },
    { id: 2, item_type: "blog", title: "Agents Post", url: "https://e.com/2", source_name: "S2", short_summary: "A", tags: ["Agents", "Engineering"], final_score: 0.55, published_at: "2026-12-03T09:00:00Z" },
  ];
  const env1 = createDomEnv({
    activeTab: "blogs",
    fetchHandler: async (u) => ({ ok: true, status: 200, json: async () => (u.startsWith("/api/feed/ranked") ? items : []) }),
  });
  await flush();
  const before = env1.feedList.querySelectorAll("article.feed-card").map((n) => n.getAttribute("data-item-card"));
  assert.deepStrictEqual(before, ["1", "2"]);
  env1.topicBtns.find((b) => b.getAttribute("data-topic-btn") === "Agents").click();
  assert.strictEqual(env1.window._replacedTo, undefined);
  const after = env1.feedList.querySelectorAll("article.feed-card").map((n) => n.getAttribute("data-item-card"));
  assert.deepStrictEqual(after, ["2", "1"]);

  // 2. Not interested hides ID & downranks source/tag without DB API mutation
  const items2 = [
    { id: 10, item_type: "blog", title: "Good", url: "https://e.com/10", source_name: "GoodSrc", short_summary: "G", tags: ["Models"], final_score: 0.80, published_at: "2026-12-03T10:00:00Z" },
    { id: 11, item_type: "blog", title: "BadSrc", url: "https://e.com/11", source_name: "BadSrc", short_summary: "B", tags: ["Models"], final_score: 0.85, published_at: "2026-12-03T10:00:00Z" },
    { id: 12, item_type: "blog", title: "BadTag", url: "https://e.com/12", source_name: "Other", short_summary: "T", tags: ["NoisyTag"], final_score: 0.84, published_at: "2026-12-03T10:00:00Z" },
  ];
  const env2 = createDomEnv({
    activeTab: "blogs",
    initialStorage: { "youtubeai-not-interested": JSON.stringify({ ids: [], sources: ["BadSrc"], tags: ["NoisyTag"] }) },
    fetchHandler: async (u) => ({ ok: true, status: 200, json: async () => (u.startsWith("/api/feed/ranked") ? items2 : []) }),
  });
  await flush();
  assert.deepStrictEqual(env2.feedList.querySelectorAll("article.feed-card").map((n) => n.getAttribute("data-item-card")), ["10", "11", "12"]);
  const fetchesBeforeNi = env2.fetchCalls.length;
  env2.feedList.querySelector('.not-interested-btn[data-not-interested-id="10"]').click();
  assert.strictEqual(env2.fetchCalls.length, fetchesBeforeNi);
  assert.deepStrictEqual(env2.feedList.querySelectorAll("article.feed-card").map((n) => n.getAttribute("data-item-card")), ["11", "12"]);

  // 3. Hide seen filters out youtubeai-seen
  const env3 = createDomEnv({
    activeTab: "blogs",
    initialStorage: { "youtubeai-seen": JSON.stringify([10]) },
    fetchHandler: async (u) => ({ ok: true, status: 200, json: async () => (u.startsWith("/api/feed/ranked") ? items2 : []) }),
  });
  await flush();
  env3.hideSeenBtn.click();
  assert.strictEqual(env3.localStorage.getItem("youtubeai-hide-seen"), "true");
  assert(!env3.feedList.querySelectorAll("article.feed-card").some((n) => n.getAttribute("data-item-card") === "10"));

  // 4. Compact view persists and re-renders the feed as rows
  const env4 = createDomEnv({
    activeTab: "blogs",
    fetchHandler: async (u) => ({ ok: true, status: 200, json: async () => (u.startsWith("/api/feed/ranked") ? [{
      id: 31, item_type: "blog", title: "RowTitle", url: "https://e.com/31", source_name: "OpenAI",
      short_summary: "Line1\nLine2", tags: ["Models"], cluster_size: 3, final_score: 0.9, published_at: "2026-12-03T10:00:00Z"
    }] : []) }),
  });
  await flush();
  env4.viewCompactBtn.click();
  assert.strictEqual(env4.localStorage.getItem("youtubeai-view-mode"), "compact");
  assert(env4.feedList.querySelector("article.compact-row").textContent.includes("RowTitle"));

  // 5. XSS payloads in app.js DOM rendering & citations
  const env5 = createDomEnv({
    activeTab: "videos",
    fetchHandler: async (u) => {
      if (u.startsWith("/api/feed/ranked")) {
        return { ok: true, status: 200, json: async () => ([{
          id: 41, item_type: "video", title: "<script>xss1</script><img src=x onerror=alert(1)>",
          url: "javascript:alert(1)", thumbnail_url: "javascript:alert(2)",
          source_name: "<script>bad</script>", short_summary: "<img onerror=alert(3)>", tags: ["Models"],
          final_score: 0.9, published_at: "2026-12-03T10:00:00Z"
        }]) };
      }
      if (u === "/api/ask") {
        return { ok: true, status: 200, json: async () => ({
          answer: "See [41] <script>alert(9)</script>",
          citations: [{ id: 41, title: "<script>c</script>", url: "javascript:alert(4)", source_name: "S", published_at: "2026-12-03T10:00:00Z" }],
          retrieved_count: 1, remaining_quota: 9,
        }) };
      }
      return { ok: true, status: 200, json: async () => [] };
    },
  });
  await flush();
  for (const a of env5.feedList.querySelectorAll("a")) assert.strictEqual(a.href, "#");
  for (const img of env5.feedList.querySelectorAll("img")) assert.strictEqual(img.src, "#");
  assert.strictEqual(env5.feedList.querySelectorAll("script").length, 0);
  env5.askInput.value = "Question?";
  env5.askForm.dispatchEvent({ type: "submit" });
  await flush();
  for (const a of env5.askCitationsList.querySelectorAll("a")) assert.strictEqual(a.href, "#");
  for (const a of env5.askAnswerText.querySelectorAll("a")) assert.strictEqual(a.href, "#");
  assert.strictEqual(env5.askAnswerText.querySelectorAll("script").length, 0);

  console.log(JSON.stringify({ ok: true }));
"""
    )
    assert out["ok"] is True


def test_saved_tab_unsaving_and_ssr_leak_uses_localstorage_authoritatively():
    out = _run_node_app_js_probe(
        r"""
  const env = createDomEnv({
    activeTab: "saved",
    initialStorage: { "youtubeai-saved": JSON.stringify([999]) },
    ssrCards: [{ id: 888, title: "Server Bookmarked", url: "https://e.com/888", is_bookmarked: true }],
    fetchHandler: async (u) => {
      if (u.startsWith("/api/items?ids=999")) {
        return {
          ok: true, status: 200,
          json: async () => ([{
            id: 999, item_type: "blog", title: "Saved 999", url: "https://e.com/999",
            source_name: "Archive", short_summary: "Old", tags: ["Research"],
            published_at: "2026-10-01T00:00:00Z"
          }]),
        };
      }
      return { ok: true, status: 200, json: async () => [] };
    },
  });
  await flush();
  const loadedCards = env.feedList.querySelectorAll("article.feed-card").map((n) => n.getAttribute("data-item-card"));
  assert.deepStrictEqual(loadedCards, ["999"]);

  // User unsaves item 999 while on Saved tab
  env.feedList.querySelector('.bookmark-btn[data-bookmark-id="999"]').click();
  const remainingCards = env.feedList.querySelectorAll("article.feed-card").map((n) => n.getAttribute("data-item-card"));
  console.log(JSON.stringify({
    savedInStorage: JSON.parse(env.localStorage.getItem("youtubeai-saved")),
    remainingCards,
    countLabel: env.feedCountLabel.textContent,
  }));
"""
    )
    assert out["savedInStorage"] == []
    assert out["remainingCards"] == [], (
        f"Unsaved item remained rendered on Saved tab: {out['remainingCards']} "
        f"(feedCountLabel={out['countLabel']!r})"
    )


def test_since_last_visit_survives_tab_switches_and_advances_after_a_break():
    out = _run_node_app_js_probe(
        r"""
  const MIN = 60000, now = Date.now();
  const items = [30, 90, 60 * 24 * 2].map((minutesAgo, i) => ({
    id: i + 1, title: "T" + i, url: "https://e.com/" + i, source_name: "S" + i, final_score: 0.5,
    published_at: new Date(now - minutesAgo * MIN).toISOString(),
  }));
  const newCount = async (previousMin, lastMin) => {
    const env = createDomEnv({
      activeTab: "blogs",
      initialStorage: {
        "youtubeai_previous_visit": now - previousMin * MIN,
        "youtubeai_last_visit": now - lastMin * MIN,
      },
      fetchHandler: async () => ({ ok: true, json: async () => items }),
    });
    await flush();
    return env.sinceBadge.classList.contains("hidden") ? 0 : Number(env.sinceBadge.textContent);
  };
  console.log(JSON.stringify({ sameVisit: await newCount(60 * 24 * 3, 1), afterBreak: await newCount(60 * 24 * 3, 60) }));
"""
    )
    assert out == {"sameVisit": 3, "afterBreak": 1}


def test_must_know_hides_dismissed_items_and_saved_stack_works_before_api_responds():
    out = _run_node_app_js_probe(
        r"""
  const items = [1, 2, 3, 4].map((id) => ({
    id, title: "T" + id, url: "https://e.com/" + id, source_name: "S" + id, final_score: 1 - id / 10,
    published_at: new Date().toISOString(),
  }));
  const hidden = createDomEnv({
    activeTab: "today",
    mustKnowIds: [1, 2],
    initialStorage: { "youtubeai-not-interested": JSON.stringify({ ids: [1, 2], sources: [], tags: [] }) },
    fetchHandler: async () => ({ ok: true, json: async () => items }),
  });
  await flush();

  const offline = createDomEnv({
    activeTab: "blogs",
    ssrCards: [{ id: 7, title: "Py", dev_brief: { stack_tags: ["Python"] } }, { id: 8, title: "Other" }],
    initialStorage: { "youtubeai_tech_stack": JSON.stringify(["Python"]) },
    fetchHandler: async () => { throw new Error("offline"); },
  });
  await flush();

  const savedOffline = createDomEnv({
    activeTab: "saved",
    initialStorage: { "youtubeai-saved": "[5]" },
    fetchHandler: async () => { throw new Error("offline"); },
  });
  await flush();

  console.log(JSON.stringify({
    mustKnow: hidden.mustKnowList.children.map((n) => n.getAttribute("data-item-id")),
    offlineCards: offline.feedList.children.map((n) => n.getAttribute("data-item-card")),
    savedMessage: savedOffline.document.getElementById("feed-empty-text").textContent,
  }));
"""
    )
    assert out["mustKnow"] == ["3", "4"]
    assert out["offlineCards"] == ["7"]
    assert out["savedMessage"].startswith("Couldn't load")


def test_ssr_templates_neutralize_javascript_urls():
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    bad_source = SimpleNamespace(
        id=1,
        name="Malicious Source",
        source_type="blog",
        source_kind="blog",
        rank=1,
        is_active=True,
        site_url="javascript:alert('xss')",
        feed_url="javascript:alert('xss')",
        channel_id=None,
    )
    sources_html = env.get_template("sources.html").render(
        request=SimpleNamespace(url=SimpleNamespace(path="/sources")),
        yt_sources=[],
        blog_sources=[bad_source],
    )
    assert "Malicious Source" in sources_html
    assert 'href="javascript:' not in sources_html.lower()

    bad_video = SimpleNamespace(
        id=1,
        title="Malicious Video",
        url="javascript:alert('vid')",
        thumbnail_url="javascript:alert('thumb')",
        source_name="YT",
        source_kind="youtube",
        short_summary="Summary",
        description="",
        ai_summary="",
        tags=["Models"],
        cluster_size=1,
        trending_sources=0,
        published_at=datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc),
        is_bookmarked=False,
        is_seen=False,
    )
    bad_blog = SimpleNamespace(**{**vars(bad_video), "title": "Malicious Blog", "source_kind": "blog", "dev_brief": None})
    bad_must_know = SimpleNamespace(**{**vars(bad_blog), "title": "Malicious Must Know"})
    bad_entry = BriefItemOut(
        title="Malicious Entry",
        what_changed="x",
        why_it_matters="y",
        url="javascript:alert('entry')",
        source_name="S",
        source_kind="blog",
        tag="Models",
    )
    bad_brief = DailyBriefResponse(
        brief="",
        provider="fallback",
        item_count=2,
        window_label="Last 24 hours",
        trending=[bad_entry.model_copy(update={"title": "Malicious Trending"})],
        sections={"Models": [bad_entry]},
        try_today=TryTodayOut(title="Malicious Try", why="z", url="javascript:alert('try')"),
    )

    def _render_index(**overrides) -> str:
        context = {
            "request": SimpleNamespace(url=SimpleNamespace(path="/")),
            "days": 7,
            "q": "",
            "hide_seen": False,
            "interest_topics": ["Models"],
            "selected_topics": [],
            "page_loaded_at": "2026-12-03T12:00:00Z",
        }
        return env.get_template("index.html").render(**context, **overrides)

    pages = [
        (_render_index(active_tab="videos", videos=[bad_video]), ["Malicious Video"]),
        (_render_index(active_tab="blogs", blogs=[bad_blog]), ["Malicious Blog"]),
        (
            _render_index(active_tab="today", today_items=[], must_know=[bad_must_know], brief=bad_brief),
            ["Malicious Must Know", "Malicious Try"],
        ),
        (
            env.get_template("brief_page.html").render(
                request=SimpleNamespace(url=SimpleNamespace(path="/brief/latest")),
                brief=bad_brief,
                recent_dates=[],
                slack_markdown="",
            ),
            ["Malicious Try", "Malicious Trending", "Malicious Entry"],
        ),
    ]
    for html, expected_titles in pages:
        for title in expected_titles:
            assert title in html, f"{title} was not rendered, so its link is untested"
        assert 'href="javascript:' not in html.lower()
        assert 'src="javascript:' not in html.lower()


def test_saving_an_item_keeps_open_summaries_and_keyboard_focus():
    out = _run_node_app_js_probe(
        """
  const items = [1, 2].map((id) => ({
    id, title: "T" + id, url: "https://e.com/" + id, source_name: "S" + id, item_type: "blog",
    source_kind: "blog", tags: [], final_score: 1 - id / 10, published_at: new Date().toISOString(),
  }));
  let finishSummary;
  const env = createDomEnv({
    activeTab: "blogs",
    fetchHandler: (url) => String(url).includes("/summarize")
      ? new Promise((r) => { finishSummary = () => r({ ok: true, json: async () => ({ ai_summary: "Done." }) }); })
      : Promise.resolve({ ok: true, status: 200, json: async () => items, headers: new Map() }),
  });
  await flush();
  const { document, feedList } = env;
  feedList.querySelector('.summarize-btn[data-summarize-id="1"]').click();
  const save = feedList.querySelector('[data-bookmark-id="2"]');
  save.focus();
  save.click();
  finishSummary();
  await flush();
  console.log(JSON.stringify({
    open: !document.getElementById("summary-overlay-1").classList.contains("hidden"),
    text: document.getElementById("summary-text-1").textContent,
    label: feedList.querySelector('.summarize-btn[data-summarize-id="1"]').textContent,
    focusIsNewNode: document.activeElement !== save,
    focused: document.activeElement.getAttribute("data-bookmark-id"),
  }));
"""
    )
    assert out == {"open": True, "text": "Done.", "label": "Hide", "focusIsNewNode": True, "focused": "2"}


def test_today_hides_off_topic_items_but_search_still_finds_them():
    out = _run_node_app_js_probe(
        """
  const items = [0, 1, 2, null].map((rel, i) => ({
    id: i + 1, title: "T" + i, url: "https://e.com/" + i, source_name: "S" + i, item_type: "blog",
    source_kind: "blog", tags: [], final_score: 1 - i / 10, published_at: new Date().toISOString(),
    dev_brief: { dev_relevance: rel, stack_tags: [], impact_label: "" },
  }));
  const idsFor = async (q) => {
    const env = createDomEnv({
      activeTab: "today", q,
      fetchHandler: async () => ({ ok: true, status: 200, json: async () => items, headers: new Map() }),
    });
    await flush();
    const ids = (root, attr) => root.querySelectorAll("[" + attr + "]").map((n) => Number(n.getAttribute(attr)));
    return { feed: ids(env.feedList, "data-item-card"), must: ids(env.mustKnowList, "data-item-id") };
  };
  console.log(JSON.stringify({ today: await idsFor(""), search: (await idsFor("t")).feed }));
"""
    )
    assert out["today"] == {"feed": [2], "must": [3, 4]}  # rated 2, then the unrated one
    assert out["search"] == [1, 2, 3, 4]
