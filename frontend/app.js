"use strict";
// Browser client for the Ava demo.
//  - Patient side: mic capture, voice-activity detection, playback, barge-in, animated orb.
//  - Surgery side: live activity, requests, latency, call notes, dropped-call text, recent calls.

const $ = (id) => document.getElementById(id);
const el = {
  call: $("call"), drop: $("drop"), lang: $("lang"), status: $("status"), alert: $("alert"), error: $("error"),
  timer: $("timer"), capUser: $("cap-user"), capAgent: $("cap-agent"), orb: $("orb"), liveText: $("live-text"),
  avatar: $("avatar"), callerName: $("caller-name"), callerMeta: $("caller-meta"),
  badgeVerified: $("badge-verified"), badgeUrgency: $("badge-urgency"),
  latAvg: $("lat-avg"), latBars: $("lat-bars"), latLast: $("lat-last"),
  activity: $("activity"), requests: $("requests"), transcript: $("transcript"),
  notes: $("notes"), notesBody: $("notes-body"), sms: $("sms"), smsText: $("sms-text"),
  smsReply: $("sms-reply"), smsStatus: $("sms-status"), recent: $("recent"), clearRecent: $("clear-recent"), testPatients: $("test-patients"),
};

// Names come from the server (.env: AGENT_NAME, SURGERY_NAME); these are only the defaults until it answers.
let AGENT = "Ava", SURGERY = "Elmwood Surgery";
function bindNames() {
  document.querySelectorAll('[data-bind="agent"]').forEach((n) => { n.textContent = AGENT; });
  document.querySelectorAll('[data-bind="surgery"]').forEach((n) => { n.textContent = SURGERY; });
  document.title = `${AGENT} | AI reception for ${SURGERY}`;
}

const EMPTY = {
  activity: "What Ava does appears here as it happens: identity checks, slots, bookings, safety actions.",
  requests: "Appointments, prescriptions and fit notes appear here.",
  transcript: "The transcript appears here once the call starts.",
  recent: "Finished calls are listed here. Select one to reopen its notes.",
};

const VAD = {
  MIN_THRESHOLD: 0.012,   // absolute floor for "this is speech" (RMS, 0..1)
  NOISE_MULT: 3,          // speech must exceed the measured room noise by this factor
  START_MS: 120,          // sustained loudness needed to start an utterance
  BARGE_MS: 380,          // longer, because the agent's own voice can leak into the mic
  PLAYBACK_MULT: 2.4,     // raise the bar while the agent is talking
  END_SILENCE_MS: 900,    // silence that ends an utterance
  MIN_UTTERANCE_MS: 450,  // ignore clicks and coughs
  MAX_UTTERANCE_MS: 20000,
  PREROLL_MS: 300,        // audio kept from just before speech was detected
};

let ws = null, ctx = null, stream = null, workletNode = null;
let callActive = false, awaitingNotes = false, notesTimer = null, phase = "idle"; // idle | running | ended | dropped
let serverState = "idle", maxTurnSeen = 0, dropTurnsUpTo = -1, pendingAudioHeader = null;
let audioQueue = [], currentAudio = null, browserPending = 0;
let noiseFloor = 0.01, inSpeech = false, loudRun = 0, silenceMs = 0, speechMs = 0;
let preRoll = [], speechChunks = [], level = 0;
let callStartedAt = 0, timerHandle = null, notesReceived = false;
const firstAudios = [];

// ------------------------------------------------------------------ helpers
function h(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}
function clearList(node, emptyText) { node.replaceChildren(); if (emptyText) node.appendChild(h(node.tagName === "OL" || node.tagName === "UL" ? "li" : "p", "empty", emptyText)); }
function dropEmpty(node) { const e = node.querySelector(".empty"); if (e) e.remove(); }
function fmtMs(ms) { return ms == null ? "n/a" : ms >= 1000 ? (ms / 1000).toFixed(1) + " s" : ms + " ms"; }
function mmss(sec) { return String(Math.floor(sec / 60)).padStart(2, "0") + ":" + String(Math.floor(sec % 60)).padStart(2, "0"); }
function elapsed() { return callStartedAt ? (Date.now() - callStartedAt) / 1000 : 0; }

function clientId() {
  try {
    let id = localStorage.getItem("ava_client_id");
    if (!id) {
      id = (crypto.randomUUID ? crypto.randomUUID() : Date.now().toString(16) + Math.random().toString(16).slice(2)).replace(/[^A-Za-z0-9-]/g, "");
      localStorage.setItem("ava_client_id", id);
    }
    return id;
  } catch (_) { return "anon-" + Math.random().toString(16).slice(2, 14); }
}

// -------------------------------------------------------------------- UI state
function isPlaying() { return !!currentAudio || audioQueue.length > 0 || browserPending > 0; }

function refreshUi() {
  let key = "idle", text = `Tap to call ${SURGERY}`;
  if (phase === "dropped") { key = "dropped"; text = "Call dropped"; }
  else if (awaitingNotes) { key = "thinking"; text = "Writing call notes"; }
  else if (callActive) {
    if (isPlaying()) { key = "speaking"; text = `${AGENT} is speaking. Talk to interrupt.`; }
    else if (inSpeech) { key = "hearing"; text = "Hearing you"; }
    else if (serverState === "thinking") { key = "thinking"; text = "Thinking"; }
    else if (serverState === "connecting") { key = "thinking"; text = "Connecting"; }
    else { key = "listening"; text = "Listening"; }
  } else if (phase === "ended") text = "Call ended. Tap to call again";
  document.body.dataset.state = key;
  document.body.classList.toggle("on-call", callActive);
  el.status.textContent = text;
  el.call.disabled = awaitingNotes;
  el.call.setAttribute("aria-label", callActive ? "End call" : "Start call");
  el.drop.disabled = !callActive;
  el.liveText.textContent = callActive ? "Call in progress" : awaitingNotes ? "Writing notes" : phase === "dropped" ? "Call dropped" : "Waiting for a call";
}

function showError(msg) { el.error.textContent = msg; el.error.hidden = !msg; }
function showAlert(msg) { el.alert.textContent = msg; el.alert.hidden = !msg; }

function startTimer() {
  callStartedAt = Date.now();
  clearInterval(timerHandle);
  timerHandle = setInterval(() => { el.timer.textContent = mmss(elapsed()); }, 500);
}
function stopTimer() { clearInterval(timerHandle); timerHandle = null; }

function resetConsole() {
  maxTurnSeen = 0; dropTurnsUpTo = -1; pendingAudioHeader = null; notesReceived = false;
  clearList(el.activity, EMPTY.activity); clearList(el.requests, EMPTY.requests); clearList(el.transcript, EMPTY.transcript);
  el.notes.hidden = true; el.notesBody.replaceChildren(); el.sms.hidden = true;
  el.capUser.textContent = ""; el.capAgent.textContent = "";
  el.timer.textContent = "00:00";
  setCaller(null, false);
  setUrgency(null);
  showError(""); showAlert("");
}

function setCaller(name, verified) {
  el.callerName.textContent = name || "Unidentified caller";
  el.avatar.textContent = name ? name.trim()[0].toUpperCase() : "?";
  el.badgeVerified.hidden = !verified;
  el.callerMeta.textContent = callActive ? "Call in progress" : "No call in progress";
}
function setUrgency(kind) {
  if (!kind) { el.badgeUrgency.hidden = true; return; }
  el.badgeUrgency.hidden = false;
  el.badgeUrgency.textContent = kind === "emergency" ? "Emergency" : kind === "urgent" ? "Urgent" : "Routine";
  el.badgeUrgency.className = "badge " + (kind === "emergency" ? "danger" : kind === "urgent" ? "warn" : "");
}

// ------------------------------------------------------------------- call flow
async function startCall() {
  resetConsole(); phase = "running";
  callActive = true; serverState = "connecting"; refreshUi();
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
  } catch (e) {
    return failStart("Microphone access was blocked. Allow the microphone for this site, then tap the call button again.");
  }
  try {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    await ctx.resume();
    await ctx.audioWorklet.addModule("/vad-worklet.js");
    const src = ctx.createMediaStreamSource(stream);
    workletNode = new AudioWorkletNode(ctx, "frame-tap");
    const mute = ctx.createGain();
    mute.gain.value = 0; // keeps the node in the audio graph without playing the mic back
    src.connect(workletNode); workletNode.connect(mute); mute.connect(ctx.destination);
    workletNode.port.onmessage = (e) => onFrame(e.data);
  } catch (e) {
    return failStart("This browser could not start audio capture. Try a recent Chrome, Edge or Firefox.");
  }
  openSocket();
}

function failStart(msg) { showError(msg); teardown("idle"); }

function openSocket() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/call`);
  ws.onopen = () => {
    ws.send(JSON.stringify({ type: "start", language: el.lang.value, client_id: clientId() }));
    startTimer(); serverState = "thinking"; setCaller(null, false); refreshUi();
  };
  ws.onmessage = onMessage;
  ws.onerror = () => showError("Could not reach the server. Check your connection and try again.");
  ws.onclose = () => {
    if (callActive && !notesReceived) handleDrop(false); // lost without hanging up
    else if (callActive || awaitingNotes) teardown("ended");
  };
}

function stopCapture() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  if (ctx) ctx.close().catch(() => {});
  stream = ctx = workletNode = null;
  inSpeech = false; loudRun = 0; speechChunks = []; preRoll = [];
}

function closeSocket() {
  if (ws) { ws.onclose = null; try { ws.close(); } catch (_) {} }
  ws = null;
}

function teardown(nextPhase) {
  callActive = false; awaitingNotes = false; clearTimeout(notesTimer);
  phase = nextPhase; serverState = "idle";
  stopPlayback(); stopCapture(); closeSocket(); stopTimer();
  refreshUi();
}

// Hang up: stop the mic and playback now, but keep the socket open until the server has sent
// the structured call notes (or 12 seconds pass).
function endCall() {
  if (!ws || ws.readyState !== WebSocket.OPEN) return teardown("ended");
  callActive = false; awaitingNotes = true;
  stopPlayback(); stopCapture(); stopTimer();
  ws.send(JSON.stringify({ type: "end" }));
  notesTimer = setTimeout(() => teardown("ended"), 12000);
  refreshUi();
}

// Cut the connection without hanging up. The server sees a dropped call and prepares a text message.
function handleDrop(closeIt = true) {
  callActive = false; awaitingNotes = false; clearTimeout(notesTimer);
  phase = "dropped";
  stopPlayback(); stopCapture(); stopTimer();
  if (closeIt) closeSocket(); else ws = null;
  el.capAgent.textContent = ""; el.capUser.textContent = "";
  showError("The connection was lost before the call finished.");
  refreshUi();
  pollFollowUp(0);
}

function pollFollowUp(attempt) {
  fetch(`/api/followup/${encodeURIComponent(clientId())}`)
    .then((r) => r.json())
    .then((d) => {
      if (d.followup) showFollowUp(d.followup);
      else if (attempt < 6) setTimeout(() => pollFollowUp(attempt + 1), 700);
    })
    .catch(() => {});
}

function showFollowUp(item) {
  el.smsText.textContent = item.sms;
  el.smsStatus.textContent = "";
  el.smsReply.disabled = false;
  el.sms.hidden = false;
  if (item.notes) { renderNotes(item.notes); saveRecent(item.notes); }
  el.sms.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

el.call.addEventListener("click", () => { if (callActive) endCall(); else if (!awaitingNotes) startCall(); });
el.drop.addEventListener("click", () => { if (callActive) handleDrop(true); });
el.smsReply.addEventListener("click", () => {
  el.smsReply.disabled = true;
  el.smsStatus.textContent = "Reply received: YES. A callback has been queued for the reception team.";
});
el.lang.addEventListener("change", () => {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "set_language", language: el.lang.value }));
});

// ------------------------------------------------------------- server messages
function onMessage(ev) {
  if (typeof ev.data === "string") return onJson(JSON.parse(ev.data));
  const header = pendingAudioHeader;
  pendingAudioHeader = null;
  if (!header || header.drop) return;
  const blob = ev.data.slice(0, ev.data.size, header.mime);
  audioQueue.push({ url: URL.createObjectURL(blob), turn: header.turn });
  playNext();
}

function onJson(m) {
  if (typeof m.turn === "number") maxTurnSeen = Math.max(maxTurnSeen, m.turn);
  switch (m.type) {
    case "status": serverState = m.state; break;
    case "transcript": onTranscript(m); break;
    case "audio": pendingAudioHeader = { ...m, drop: m.turn <= dropTurnsUpTo }; break;
    case "browser_tts": if (m.turn > dropTurnsUpTo) speakInBrowser(m); break;
    case "metrics": onMetrics(m); break;
    case "tool_event": onToolEvent(m); break;
    case "emergency": showAlert("Emergency guidance given. In a real emergency, call 999."); setUrgency("emergency"); break;
    case "call_notes": notesReceived = true; renderNotes(m.notes); saveRecent(m.notes); setUrgency(m.notes.urgency); teardown("ended"); break;
    case "error": showError(m.message); break;
  }
  refreshUi();
}

function onTranscript(m) {
  dropEmpty(el.transcript);
  const id = `line-${m.role}-${m.turn}`;
  let li = document.getElementById(id);
  if (!li) {
    li = h("li", `line ${m.role}`); li.id = id;
    li.append(h("span", "who", m.role === "user" ? "Caller" : AGENT), h("p"));
    el.transcript.appendChild(li);
  }
  li.querySelector("p").textContent = m.text;
  if (m.uncertain) { li.classList.add("uncertain"); if (!li.querySelector(".hint")) li.append(h("span", "hint", "Not sure this was heard correctly, so Ava asked again")); }
  el.transcript.scrollTop = el.transcript.scrollHeight;
  if (m.role === "user") {
    el.capUser.textContent = m.text;
    if (m.lang) el.callerMeta.textContent = `Call in progress, speaking ${m.lang === "hi" ? "Hindi" : "English"}`;
  } else el.capAgent.textContent = m.text;
}

function onToolEvent(m) {
  dropEmpty(el.activity);
  const li = h("li", m.ok ? "" : "fail");
  li.append(h("time", "", mmss(elapsed())), document.createTextNode((m.ok ? "" : "Blocked: ") + m.summary));
  el.activity.appendChild(li);
  el.activity.scrollTop = el.activity.scrollHeight;
  const c = m.card;
  if (!c) return;
  if (c.kind === "identity") { setCaller(c.name, true); return; }
  dropEmpty(el.requests);
  const danger = c.kind === "emergency";
  const warn = !danger && /review|urgent|pending|awaiting/i.test(c.status);
  const card = h("div", "card" + (danger ? " danger" : warn ? " warn" : ""));
  card.append(h("h3", "", c.title), h("p", "", c.detail), h("span", "badge" + (danger ? " danger" : warn ? " warn" : ""), c.status));
  el.requests.appendChild(card);
  if (danger) setUrgency("emergency");
}

function onMetrics(m) {
  if (m.first_audio_ms != null) firstAudios.push(m.first_audio_ms);
  const avg = firstAudios.length ? Math.round(firstAudios.reduce((a, b) => a + b, 0) / firstAudios.length) : null;
  el.latAvg.textContent = fmtMs(avg);
  el.latLast.textContent = `Last reply: transcription ${fmtMs(m.stt_ms)}, model ${fmtMs(m.llm_first_token_ms)}, first audio ${fmtMs(m.first_audio_ms)}`;
  el.latBars.replaceChildren();
  firstAudios.slice(-24).forEach((ms) => {
    const b = h("i", ms > 3000 ? "slow" : "");
    b.style.height = Math.max(8, Math.min(100, (ms / 4000) * 100)) + "%";
    el.latBars.appendChild(b);
  });
}

// --------------------------------------------------------------- call notes
function renderNotes(n) {
  el.notesBody.replaceChildren();
  el.notesBody.appendChild(h("p", "summary", n.summary));
  const facts = h("dl", "facts");
  const row = (k, v) => facts.append(h("dt", "", k), h("dd", "", v));
  row("Caller", n.caller.name ? `${n.caller.name} (identity verified)` : "Not identified");
  row("Urgency", n.urgency[0].toUpperCase() + n.urgency.slice(1));
  row("Reason for call", n.intents.length ? n.intents.join(", ").replaceAll("_", " ") : "not stated");
  row("Follow-up needed", n.follow_up_required ? "Yes" : "No");
  row("Caller mood", n.caller_sentiment);
  row("Language", String(n.language).replace("+", " and ").replace("hi", "Hindi").replace("en", "English"));
  row("Length", `${n.turns} turns, ${n.duration_seconds} seconds`);
  if (n.dropped_call) row("Ended", "Call was cut off");
  if (n.guardrail_events) row("Safety guard", `${n.guardrail_events} reply blocked`);
  el.notesBody.appendChild(facts);
  if (n.follow_up_actions && n.follow_up_actions.length) {
    el.notesBody.appendChild(h("p", "small", "For the team:"));
    const ul = h("ul");
    n.follow_up_actions.forEach((t) => ul.appendChild(h("li", "", t)));
    el.notesBody.appendChild(ul);
  }
  const done = (n.actions || []).filter((a) => a.type !== "identity_verified");
  if (done.length) {
    el.notesBody.appendChild(h("p", "small", "What was done on the call:"));
    const ul = h("ul");
    done.forEach((a) => ul.appendChild(h("li", "", a.detail.charAt(0).toUpperCase() + a.detail.slice(1))));
    el.notesBody.appendChild(ul);
  }
  setCaller(n.caller.name, n.caller.verified);
  el.callerMeta.textContent = n.dropped_call ? "Call was cut off" : "Call finished";
  el.notes.hidden = false;
  el.notes.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// ---------------------------------------------------------- recent calls (local)
// Stored only in this browser (last 8 calls). Each row shows what actually happened and whether staff still
// need to act; "Mark handled" is the worklist step.
const FOLLOW_UP_ACTIONS = ["prescription_requested", "fit_note_requested", "callback_requested", "transfer_requested"];

function outcomeLabel(n) {
  if (n.urgency === "emergency") return "Emergency advice given";
  const t = (n.actions || []).map((a) => a.type);
  const parts = [];
  if (t.includes("appointment_booked")) parts.push("Appointment booked");
  if (t.includes("appointment_cancelled")) parts.push("Appointment cancelled");
  if (t.includes("prescription_requested")) parts.push("Prescription requested");
  if (t.includes("fit_note_requested")) parts.push("Fit note requested");
  if (t.includes("callback_requested")) parts.push("Callback requested");
  if (t.includes("transfer_requested")) parts.push("Handed to reception");
  if (n.dropped_call) parts.push("Call dropped");
  return parts.length ? parts.join(", ") : "No action taken";
}
function needsFollowUp(n) {
  return !!(n.dropped_call || n.follow_up_required || (n.actions || []).some((a) => FOLLOW_UP_ACTIONS.includes(a.type)));
}
function loadRecent() { try { return JSON.parse(localStorage.getItem("ava_calls_v1") || "[]"); } catch (_) { return []; } }
function storeRecent(list) { try { localStorage.setItem("ava_calls_v1", JSON.stringify(list.slice(0, 8))); } catch (_) {} }
function saveRecent(notes) {
  const list = loadRecent();
  list.unshift({ at: Date.now(), notes, handled: false });
  storeRecent(list);
  renderRecent();
}
function renderRecent() {
  const list = loadRecent();
  el.recent.replaceChildren();
  el.clearRecent.hidden = !list.length;
  if (!list.length) return clearList(el.recent, EMPTY.recent);
  list.forEach((item) => {
    const n = item.notes;
    const li = h("li"); li.tabIndex = 0;
    const left = h("div");
    left.append(h("strong", "", n.caller.name || "Unidentified caller"),
      h("div", "small", new Date(item.at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) + " · " + outcomeLabel(n)));
    const right = h("div", "right");
    if (n.urgency === "emergency") right.append(h("span", "badge danger", "Emergency"));
    else if (needsFollowUp(n) && !item.handled) {
      right.append(h("span", "badge warn", "Needs follow-up"));
      const done = h("button", "mini-btn", "Mark handled"); done.type = "button";
      done.addEventListener("click", (e) => {
        e.stopPropagation();
        const all = loadRecent(); const hit = all.find((x) => x.at === item.at);
        if (hit) { hit.handled = true; storeRecent(all); renderRecent(); }
      });
      right.append(done);
    } else right.append(h("span", "badge", item.handled ? "Handled" : "Complete"));
    li.append(left, right);
    const open = () => renderNotes(n);
    li.addEventListener("click", open);
    li.addEventListener("keydown", (e) => { if (e.target === li && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); open(); } });
    el.recent.appendChild(li);
  });
}
el.clearRecent.addEventListener("click", () => { try { localStorage.removeItem("ava_calls_v1"); } catch (_) {} renderRecent(); });

// ------------------------------------------------------------------- playback
function playNext() {
  if (currentAudio) return;
  while (audioQueue.length) {
    const item = audioQueue.shift();
    if (item.turn <= dropTurnsUpTo) { URL.revokeObjectURL(item.url); continue; }
    const a = new Audio(item.url);
    currentAudio = a;
    const done = () => { URL.revokeObjectURL(item.url); if (currentAudio === a) currentAudio = null; playNext(); refreshUi(); };
    a.onended = done; a.onerror = done;
    a.play().catch(done);
    refreshUi();
    return;
  }
  refreshUi();
}

function speakInBrowser(m) {
  const u = new SpeechSynthesisUtterance(m.text);
  u.lang = m.lang;
  const voices = speechSynthesis.getVoices();
  const voice = voices.find((v) => v.lang === m.lang) || voices.find((v) => v.lang.startsWith(m.lang.slice(0, 2)));
  if (voice) u.voice = voice;
  browserPending++;
  const done = () => { browserPending = Math.max(0, browserPending - 1); refreshUi(); };
  u.onend = done; u.onerror = done;
  speechSynthesis.speak(u);
}

function stopPlayback() {
  audioQueue.forEach((i) => URL.revokeObjectURL(i.url));
  audioQueue = [];
  if (currentAudio) { currentAudio.onended = currentAudio.onerror = null; currentAudio.pause(); currentAudio = null; }
  if ("speechSynthesis" in window) speechSynthesis.cancel();
  browserPending = 0;
}

function bargeIn() {
  stopPlayback();
  dropTurnsUpTo = maxTurnSeen;
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "barge_in" }));
}

// ------------------------------------------------------- voice activity detect
function rmsOf(frame) {
  let s = 0;
  for (let i = 0; i < frame.length; i++) s += frame[i] * frame[i];
  return Math.sqrt(s / frame.length);
}

function onFrame(frame) {
  if (!callActive || !ctx) return;
  const frameMs = (frame.length / ctx.sampleRate) * 1000;
  const rms = rmsOf(frame);
  level = level * 0.7 + rms * 0.3;

  const playing = isPlaying();
  const base = Math.max(VAD.MIN_THRESHOLD, noiseFloor * VAD.NOISE_MULT);
  const threshold = playing ? base * VAD.PLAYBACK_MULT : base;
  const loud = rms > threshold;

  if (!inSpeech) {
    preRoll.push(frame);
    while (preRoll.length * frameMs > VAD.PREROLL_MS) preRoll.shift();
    if (loud) loudRun += frameMs;
    else { loudRun = 0; noiseFloor = noiseFloor * 0.95 + rms * 0.05; }
    const needed = playing ? VAD.BARGE_MS : VAD.START_MS;
    if (loudRun >= needed) {
      if (playing) bargeIn();
      inSpeech = true; silenceMs = 0;
      speechChunks = preRoll.slice(); speechMs = speechChunks.length * frameMs;
      preRoll = []; loudRun = 0;
      refreshUi();
    }
    return;
  }

  speechChunks.push(frame);
  speechMs += frameMs;
  silenceMs = loud ? 0 : silenceMs + frameMs;
  if (silenceMs >= VAD.END_SILENCE_MS || speechMs >= VAD.MAX_UTTERANCE_MS) finishUtterance();
}

function finishUtterance() {
  const chunks = speechChunks;
  const voicedMs = speechMs - silenceMs;
  inSpeech = false; speechChunks = []; speechMs = 0; silenceMs = 0; loudRun = 0;
  refreshUi();
  if (voicedMs < VAD.MIN_UTTERANCE_MS) return;
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  dropTurnsUpTo = maxTurnSeen; // anything still in flight from an older turn is stale now
  ws.send(encodeWav(chunks, ctx.sampleRate));
  serverState = "thinking"; refreshUi();
}

// 16 kHz mono 16-bit WAV, averaging samples when downsampling from the mic's native rate.
function encodeWav(chunks, srcRate) {
  let len = 0;
  for (const c of chunks) len += c.length;
  const all = new Float32Array(len);
  let o = 0;
  for (const c of chunks) { all.set(c, o); o += c.length; }
  const ratio = srcRate / 16000;
  const outLen = Math.floor(len / ratio);
  const buf = new ArrayBuffer(44 + outLen * 2);
  const v = new DataView(buf);
  const w = (off, s) => { for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + outLen * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, 16000, true); v.setUint32(28, 32000, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, "data"); v.setUint32(40, outLen * 2, true);
  for (let i = 0; i < outLen; i++) {
    const s = Math.floor(i * ratio), e = Math.min(len, Math.floor((i + 1) * ratio));
    let sum = 0;
    for (let j = s; j < e; j++) sum += all[j];
    const x = sum / Math.max(1, e - s);
    v.setInt16(44 + i * 2, Math.max(-32768, Math.min(32767, Math.round(x * 32767))), true);
  }
  return buf;
}

// ------------------------------------------------------------------------ orb
const octx = el.orb.getContext("2d");
// Orb colours come from the CSS theme variables, so the page and the canvas always agree.
let COLORS = {};
function readPalette() {
  const cs = getComputedStyle(document.documentElement);
  const rgb = (name, fallback) => {
    const v = cs.getPropertyValue(name).trim().split(/\s+/).map(Number);
    return v.length === 3 && v.every((n) => Number.isFinite(n)) ? v : fallback;
  };
  COLORS = { idle: rgb("--c-idle", [143, 176, 165]), listening: rgb("--c-listen", [43, 196, 164]), hearing: rgb("--c-hear", [59, 123, 255]),
             thinking: rgb("--c-think", [242, 168, 29]), speaking: rgb("--c-speak", [18, 162, 131]), dropped: [224, 72, 91] };
}
readPalette();

function setTheme(name) {
  document.documentElement.dataset.theme = name;
  try { localStorage.setItem("ava_theme_v2", name); } catch (_) {}
  document.querySelectorAll(".swatch").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.themeName === name)));
  readPalette();
}
document.querySelectorAll(".swatch").forEach((b) => b.addEventListener("click", () => setTheme(b.dataset.themeName)));
setTheme(document.documentElement.dataset.theme || "graphite");
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
let cur = COLORS.idle.slice(), amp = 0.03;

function sizeOrb() {
  const r = el.orb.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  el.orb.width = Math.max(2, Math.round(r.width * dpr));
  el.orb.height = Math.max(2, Math.round(r.height * dpr));
}
new ResizeObserver(sizeOrb).observe(el.orb);
sizeOrb();

function drawOrb(ts) {
  const t = (ts / 1000) * (reduceMotion.matches ? 0.15 : 1);
  const key = document.body.dataset.state || "idle";
  const target = COLORS[key] || COLORS.idle;
  for (let i = 0; i < 3; i++) cur[i] += (target[i] - cur[i]) * 0.06;
  const targetAmp = {
    idle: 0.03, listening: 0.05 + Math.min(0.08, level * 3), hearing: 0.1 + Math.min(0.22, level * 6),
    thinking: 0.09, speaking: 0.12 + 0.07 * Math.abs(Math.sin(t * 4.3) * Math.cos(t * 1.7)), dropped: 0.015,
  }[key] ?? 0.03;
  amp += (targetAmp - amp) * 0.12;

  const w = el.orb.width, hgt = el.orb.height, cx = w / 2, cy = hgt / 2;
  const base = Math.min(w, hgt) * 0.2 * (1 + (key === "speaking" ? 0.08 : 0.03) * Math.sin(t * 2));
  const spin = key === "thinking" ? t * 2.4 : t * 0.5;
  octx.clearRect(0, 0, w, hgt);
  const [r, g, b] = cur.map(Math.round);
  for (let k = 2; k >= 0; k--) {
    const scale = 1 + k * 0.24, alpha = [0.95, 0.32, 0.14][k];
    octx.beginPath();
    for (let i = 0; i <= 120; i++) {
      const a = (i / 120) * Math.PI * 2;
      const wob = Math.sin(a * 3 + spin + k) + 0.6 * Math.sin(a * 5 - spin * 1.4 + k * 2) + 0.4 * Math.sin(a * 2 + t * 0.8);
      const rad = base * scale * (1 + amp * wob);
      const x = cx + Math.cos(a) * rad, y = cy + Math.sin(a) * rad;
      if (i) octx.lineTo(x, y); else octx.moveTo(x, y);
    }
    octx.closePath();
    const grad = octx.createRadialGradient(cx - base * 0.3, cy - base * 0.35, base * 0.1, cx, cy, base * scale * 1.35);
    grad.addColorStop(0, `rgba(${Math.min(255, r + 80)},${Math.min(255, g + 80)},${Math.min(255, b + 80)},${alpha})`);
    grad.addColorStop(1, `rgba(${r},${g},${b},${alpha * 0.85})`);
    octx.fillStyle = grad;
    octx.shadowColor = `rgba(${r},${g},${b},0.6)`;
    octx.shadowBlur = k === 0 ? Math.min(w, hgt) * 0.12 : 0;
    octx.fill();
  }
  requestAnimationFrame(drawOrb);
}
requestAnimationFrame(drawOrb);

// ----------------------------------------------------------------------- boot
renderRecent();
refreshUi();
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
fetch("/api/config").then((r) => r.json()).then((c) => {
  AGENT = c.agent_name; SURGERY = c.surgery_name; bindNames(); refreshUi();
  if (c.test_patients && c.test_patients.length) {
    el.testPatients.textContent = "Test patients: " + c.test_patients.map((p) => {
      const [y, m, d] = p.dob.split("-").map(Number);
      return `${p.name} (${d} ${MONTHS[m - 1]} ${y})`;
    }).join(", ") + ".";
  }
}).catch(() => {});
pollFollowUp(6); // a call dropped in an earlier visit may have left a text message waiting
