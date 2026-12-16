import { createLandmarker, toFeatures } from "./features.js";

const $ = (id) => document.getElementById(id);
const PREP = 5;          // 단계 사이 준비 시간(초). 이 동안은 marker 구간 밖
const KSS_MIN = 10;      // 졸림 질문 주기(분)
const KSS_WAIT = 60;     // 응답 대기(초)

// [라벨, 초, 안내]
const STEPS = [
  ["CALIBRATION_SCREEN", 5, "캘리브레이션: 평소처럼 화면을 보세요"],
  ["CALIBRATION_MATERIAL", 5, "캘리브레이션: 평소처럼 책·노트를 보세요"],
  ["FOCUSED_SCREEN", 180, "화면을 보며 작업·공부하세요"],
  ["FOCUSED_MATERIAL", 180, "책·노트를 읽고 필기하세요"],
  ["FOCUSED_SCREEN", 30, "헷갈리는 정상 행동: 턱 괴고 화면 보기"],
  ["FOCUSED_SCREEN", 30, "헷갈리는 정상 행동: 기지개 켜며 작업"],
  ["FOCUSED_SCREEN", 30, "헷갈리는 정상 행동: 물 마시기"],
  ["FOCUSED_SCREEN", 30, "헷갈리는 정상 행동: 머리 넘기기"],
  ["FOCUSED_MATERIAL", 30, "헷갈리는 정상 행동: 계산기 누르기"],
  ["FOCUSED_SCREEN", 30, "헷갈리는 정상 행동: 고개 갸웃하며 생각"],
  ["GAZE_OFF", 60, "책상 위 휴대폰을 보세요"],
  ["GAZE_OFF", 60, "손에 든 휴대폰을 보세요"],
  ["GAZE_OFF", 60, "옆·뒤를 돌아보고 창밖을 보세요"],
  ["AWAY", 60, "자리를 비우세요. 끝나는 소리가 나면 돌아오세요"],
  ["PRONE", 60, "책상에 엎드리세요. 소리가 나면 일어나세요"],
  ["UNKNOWN", 30, "손으로 얼굴을 가리거나 고개를 크게 돌리세요"],
  ["DROWSY_ACTED", 60, "졸린 척: 눈 감기, 고개 떨구기"],
];

let landmarker, stream, ticker, session, buffer = [], frames = 0, busy = false;
let natCal = null;
let step = 0, phase = "idle", remainUntil = 0, nextKss = 0, kssUntil = 0;

// --- AI 서버 (app/session.py 형식). 파일 저장은 서버와 상관없이 계속함 ---
let ws = null, retry = 0, reactionId = null, calSamples = {};
const stamp = () => new Date(Date.now() - new Date().getTimezoneOffset() * 60000).toISOString().slice(0, -1);
function send(type, data = {}) {
  if (ws?.readyState === 1) ws.send(JSON.stringify({ type, data: { ...data, timestamp: stamp() } }));
}
function sendCalibration(phase) {
  for (const features of calSamples[phase] ?? []) send("calibration.sample", { phase, features });
  if (calSamples[phase]) send("calibration.complete", { phase });
}
const status = (text) => ($("server").textContent = "서버: " + text);
function connect() {
  const token = $("token").value.trim();
  if (!token) return status("토큰 없음, 파일로만 저장");
  const sock = (ws = new WebSocket(`${$("url").value}?token=${encodeURIComponent(token)}`));
  status("연결 중…");
  sock.onopen = () => {
    status("연결됨");
    sendCalibration("SCREEN"); sendCalibration("MATERIAL"); // 재연결 때 기준값 복구
  };
  sock.onmessage = (e) => {
    const { type, data } = JSON.parse(e.data);
    if (type === "reaction") {
      reactionId = data.reactionId;
      $("reactionText").textContent = "반응: " + data.eventType;
      $("reaction").hidden = session.mode !== "자연";
    } else if (type === "reaction.clear") $("reaction").hidden = true;
    else if (type === "calibration.failed") { status(`캘리브레이션 실패 ${data.phase} (${data.reason}). 끝내고 다시 시작하세요`); beep(3); }
    else if (type === "error") status("오류: " + data.message);
  };
  sock.onclose = (e) => {
    if (ws !== sock) return; // 직접 끝낸 경우
    if (e.code === 4001 || e.code === 4009) return status(`거절됨 ${e.code} (4001 토큰 / 4009 종료된 세션)`);
    status("끊김, 5초 뒤 재연결 (파일 저장은 계속)");
    retry = setTimeout(connect, 5000);
  };
}
function disconnect() {
  clearTimeout(retry);
  send("session.end");
  ws = null; // 서버가 session.closed 를 보내고 연결을 닫음
  $("reaction").hidden = true;
}
function feedback(type, label) {
  send(type, { reactionId });
  write({ type, reactionId, label, ts: Date.now() });
  $("reaction").hidden = true;
}

// --- 저장: 탭이 죽어도 남도록 IndexedDB에 바로 적음 ---
const db = new Promise((res, rej) => {
  const r = indexedDB.open("collector", 1);
  r.onupgradeneeded = () => r.result.createObjectStore("log", { autoIncrement: true });
  r.onsuccess = () => res(r.result);
  r.onerror = () => rej(r.error);
});
async function store(mode, fn) {
  const tx = (await db).transaction("log", mode);
  const req = fn(tx.objectStore("log"));
  return new Promise((res, rej) => { tx.oncomplete = () => res(req.result); tx.onerror = () => rej(tx.error); });
}
function write(record) {
  buffer.push(record);
  store("readwrite", (s) => s.add(record)).catch((e) => ($("guide").textContent = "저장 오류: " + e));
}
function marker(kind, label = null, value = null) {
  write({ type: "collect.marker", kind, label, value, ts: Date.now() });
  send("collect.marker", { kind, label, value });
}

function download(records) {
  const meta = records.find((r) => r.type === "collect.session") ?? {};
  const date = new Date(meta.ts ?? Date.now()).toLocaleDateString("sv-SE");
  const name = `${meta.participant ?? "P00"}_${meta.mode ?? "기록"}_${date}_${meta.light ?? ""}.jsonl`;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([records.map((r) => JSON.stringify(r)).join("\n") + "\n"]));
  a.download = name;
  a.click();
}

// --- 소리: 화면을 안 보는 단계에서도 전환을 알 수 있게 ---
let audio;
function beep(times = 1) {
  audio ??= new AudioContext();
  for (let i = 0; i < times; i++) {
    const o = audio.createOscillator(), t = audio.currentTime + i * 0.3;
    o.connect(audio.destination); o.frequency.value = 880; o.start(t); o.stop(t + 0.15);
  }
}
function say(text) { speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(text); u.lang = "ko-KR"; speechSynthesis.speak(u); }

async function start(mode) {
  const pid = $("pid").value.trim().toUpperCase();
  if (!$("consent").checked) return alert("동의가 필요합니다.");
  if (!/^P\d{2}$/.test(pid)) return alert("참가자 번호는 P01 형식입니다.");
  if ((await store("readonly", (s) => s.count())) && !confirm("저장 안 한 이전 기록을 지우고 시작할까요?")) return;
  beep(); // 클릭 직후에 만들어야 브라우저가 소리를 허용함
  if (mode === "자연" && "Notification" in window) Notification.requestPermission();
  $("setup").hidden = true; $("run").hidden = false;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    $("video").srcObject = stream;
    await $("video").play();
    landmarker ??= await createLandmarker();
  } catch (e) {
    $("step").textContent = "카메라 또는 모델을 불러오지 못했어요";
    $("guide").textContent = String(e);
    return;
  }
  await store("readwrite", (s) => s.clear());
  buffer = []; frames = 0;
  session = { type: "collect.session", ts: Date.now(), participant: pid, mode,
    glasses: $("glasses").value, light: $("light").value, webcam: $("cam").value,
    place: $("place").value, writing: $("writing").value, memo: $("memo").value };
  write(session);
  calSamples = {};
  connect();
  // 숨은 탭에서는 페이지 타이머가 느려지므로 Worker가 200ms마다 깨움 (초당 5회)
  ticker = new Worker(URL.createObjectURL(new Blob(["setInterval(()=>postMessage(0),200)"])));
  ticker.onmessage = tick;
  if (mode === "연출") { $("scripted").hidden = false; step = 0; showStep(); }
  else {
    $("natural").hidden = false; nextKss = Date.now() + KSS_MIN * 60000;
    calibrateNatural();
  }
}

async function calibrateNatural() {
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const mine = session;
  calSamples = {};
  for (const [p, text] of [["SCREEN", "화면"], ["MATERIAL", "책·노트"]]) {
    $("step").textContent = "캘리브레이션"; $("guide").textContent = `${text}를 평소처럼 보세요`; say($("guide").textContent);
    await wait(PREP * 1000);
    if (session !== mine || !ticker) return;
    calSamples[p] = []; natCal = p; beep(1); marker("segment_start", "CALIBRATION_" + p);
    await wait(5000);
    if (session !== mine || !ticker) return;
    natCal = null; marker("segment_end", "CALIBRATION_" + p); send("calibration.complete", { phase: p });
  }
  beep(2);
  $("step").textContent = "자연 수집 중"; $("guide").textContent = "이 탭은 닫지 말고 평소처럼 작업하세요.";
}

function showStep() {
  phase = "idle";
  const [label, sec, text] = STEPS[step];
  $("step").textContent = `${step + 1}/${STEPS.length} ${label}`;
  $("guide").textContent = `${text} (${sec}초)`;
  $("next").hidden = false; $("redo").hidden = true;
}
function prepare() {
  phase = "prep"; remainUntil = Date.now() + PREP * 1000;
  $("next").hidden = true; $("redo").hidden = false;
  say(STEPS[step][2]);
}

function tick() {
  const now = Date.now(), video = $("video");
  if (!busy && video.readyState >= 2) {
    busy = true;
    try {
      const features = toFeatures(landmarker.detectForVideo(video, performance.now()), video.videoWidth, video.videoHeight);
      write({ type: "features", ts: now, features });
      send("features", { features });
      const phase = calPhase();
      if (phase) { calSamples[phase].push(features); send("calibration.sample", { phase, features }); }
      frames++;
      $("live").textContent = JSON.stringify(features, null, 1);
      $("count").textContent = `${frames} 프레임 · ${Math.floor((now - session.ts) / 60000)}분`;
    } catch (e) { $("guide").textContent = "인식 오류: " + e; }
    busy = false;
  }
  if (session.mode === "연출") tickScripted(now); else tickNatural(now);
}

function calPhase() {
  if (session.mode === "자연") return natCal;
  if (phase !== "record") return null;
  return STEPS[step][0].startsWith("CALIBRATION_") ? STEPS[step][0].slice(12) : null;
}

function tickScripted(now) {
  if (phase === "idle") return;
  const [label, sec, text] = STEPS[step];
  const left = Math.ceil((remainUntil - now) / 1000);
  if (left > 0) {
    $("guide").textContent = `${text} — ${phase === "prep" ? "준비" : "남은 시간"} ${left}초`;
  } else if (phase === "prep") {
    phase = "record"; remainUntil = now + sec * 1000; beep(1); marker("segment_start", label);
    if (calPhase()) calSamples[calPhase()] = [];
  } else {
    marker("segment_end", label); beep(2);
    if (calPhase()) send("calibration.complete", { phase: calPhase() });
    if (++step < STEPS.length) { showStep(); prepare(); }
    else { phase = "idle"; say("끝났습니다. 파일을 저장하세요."); $("step").textContent = "완료"; $("guide").textContent = "아래 버튼으로 저장하세요."; $("scripted").hidden = true; }
  }
}

function tickNatural(now) {
  if (now >= nextKss) {
    nextKss = now + KSS_MIN * 60000; kssUntil = now + KSS_WAIT * 1000;
    $("kss").hidden = false; beep(2);
    if (window.Notification?.permission === "granted") new Notification("지금 얼마나 졸려요?", { body: "수집 탭에서 1~9를 눌러주세요" });
  }
  if (!$("kss").hidden && now > kssUntil) $("kss").hidden = true;
}

function stop() {
  ticker?.terminate(); ticker = null; natCal = null; speechSynthesis.cancel();
  stream?.getTracks().forEach((t) => t.stop());
  if (phase === "record") marker("segment_end", STEPS[step][0], "ABORT");
  phase = "idle";
  disconnect();
  if (buffer.length) download(buffer);
  $("run").hidden = true; $("setup").hidden = false;
  $("scripted").hidden = $("natural").hidden = $("kss").hidden = true;
  checkRecover();
}
async function checkRecover() { $("recover").hidden = !(await store("readonly", (s) => s.count())); }

$("startScripted").onclick = () => start("연출");
$("startNatural").onclick = () => start("자연");
$("next").onclick = prepare;
$("redo").onclick = () => { if (phase === "record") marker("segment_end", STEPS[step][0], "ABORT"); showStep(); };
$("stop").onclick = stop;
$("fp").onclick = () => feedback("feedback.false_positive", "FOCUSED");
$("ok").onclick = () => feedback("feedback.confirm", "CONFIRMED");
$("recoverBtn").onclick = async () => download(await store("readonly", (s) => s.getAll()));
for (let i = 1; i <= 9; i++) {
  const b = document.createElement("button");
  b.textContent = i;
  b.onclick = () => { marker("self_report", "KSS", i); $("kss").hidden = true; };
  $("kssButtons").append(b);
}
document.querySelectorAll("[data-quick]").forEach((b) => (b.onclick = () => { marker("quick_label", b.dataset.quick); beep(); }));
checkRecover();
