"use strict";

const DEFAULT_FONT = 56;
const MIN_FONT = 24;
const MAX_FONT = 128;
const FONT_STEP = 8;

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
// A URL parameter wins over the stored value, so a caption screen can be set up from a bookmark.
const stored = (key, fallback) => params.get(key) ?? localStorage.getItem(`lc.${key}`) ?? fallback;

const settings = {
  size: Math.min(MAX_FONT, Math.max(MIN_FONT, Number(stored("size", DEFAULT_FONT)) || DEFAULT_FONT)),
  theme: stored("theme", matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark"),
  partials: stored("partials", "1") !== "0",
};

function save() {
  localStorage.setItem("lc.size", String(settings.size));
  localStorage.setItem("lc.theme", settings.theme);
  localStorage.setItem("lc.partials", settings.partials ? "1" : "0");
}

function apply() {
  document.documentElement.style.setProperty("--font-size", `${settings.size}px`);
  $("size").textContent = `${settings.size} px`;
  document.body.dataset.theme = settings.theme;
  $("theme").textContent = settings.theme === "dark" ? "Light mode" : "Dark mode";
  $("theme").setAttribute("aria-pressed", String(settings.theme === "light"));
  document.body.classList.toggle("no-partials", !settings.partials);
  $("partials").textContent = `Unconfirmed words: ${settings.partials ? "on" : "off"}`;
  $("partials").setAttribute("aria-pressed", String(settings.partials));
}

function resize(step) {
  settings.size = Math.min(MAX_FONT, Math.max(MIN_FONT, settings.size + step));
  apply();
  save();
}

$("bigger").addEventListener("click", () => resize(FONT_STEP));
$("smaller").addEventListener("click", () => resize(-FONT_STEP));
$("theme").addEventListener("click", () => {
  settings.theme = settings.theme === "dark" ? "light" : "dark";
  apply();
  save();
});
$("partials").addEventListener("click", () => {
  settings.partials = !settings.partials;
  apply();
  save();
});
$("hide").addEventListener("click", () => {
  $("controls").hidden = true;
});

document.addEventListener("keydown", (event) => {
  if (event.target instanceof HTMLInputElement || event.ctrlKey || event.metaKey || event.altKey) return;
  const actions = {
    "+": () => resize(FONT_STEP),
    "=": () => resize(FONT_STEP),
    "-": () => resize(-FONT_STEP),
    t: () => $("theme").click(),
    p: () => $("partials").click(),
    h: () => {
      $("controls").hidden = !$("controls").hidden;
    },
    f: () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()),
  };
  const action = actions[event.key.toLowerCase()];
  if (action) {
    event.preventDefault();
    action();
  }
});

// Partial words change several times a second and would flood a screen reader or braille display, so the log
// gets committed text only, one entry per utterance.
let pendingLog = "";
function logCommitted(text, final) {
  if (text) pendingLog = pendingLog ? `${pendingLog} ${text}` : text;
  if (final && pendingLog) {
    const entry = document.createElement("p");
    entry.textContent = pendingLog;
    $("log").append(entry);
    while ($("log").childElementCount > 20) $("log").children[0].remove();
    pendingLog = "";
  }
}

let lastSeq = -1;
let snapshot = true; // the state sent on (re)connect is already in the log
function render(message) {
  if (message.seq <= lastSeq) return;
  lastSeq = message.seq;
  $("committed").textContent = message.committed;
  $("partial").textContent = message.partial;
  $("language").textContent = message.language ? message.language.toUpperCase() : "–";
  if (!snapshot) logCommitted(message.new_committed, message.final);
  snapshot = false;
}

let retry = 500;
function connect() {
  const socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  socket.addEventListener("open", () => {
    retry = 500;
    $("notice").hidden = true;
    $("status").textContent = "Connected";
  });
  socket.addEventListener("message", (event) => {
    const message = JSON.parse(event.data);
    if (message.type === "caption") render(message);
    if (message.type === "status") {
      $("status").textContent = message.state === "stopped" ? "Stopped" : `Listening (${message.source})`;
    }
  });
  socket.addEventListener("close", () => {
    $("notice").textContent = "Captions paused, reconnecting…";
    $("notice").hidden = false;
    $("status").textContent = "Reconnecting…";
    lastSeq = -1;
    snapshot = true;
    setTimeout(connect, retry);
    retry = Math.min(retry * 2, 8000);
  });
}

apply();
connect();
