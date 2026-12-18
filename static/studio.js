const $ = id => document.getElementById(id);
const CLASSES = [
  ["Xe đạp","#ffc800"], ["Ô tô","#3cc850"], ["Xe máy","#2890ff"], ["Xe buýt","#ff3c3c"], ["Xe tải","#c83cc8"]
];
const COLOR = Object.fromEntries(CLASSES);
const VEHICLE_ICONS = ["bike", "car-front", "motorbike", "bus-front", "truck"];
function refreshIcons() {
  for (const icon of document.querySelectorAll("i[data-lucide]")) {
    const name = icon.dataset.lucide;
    // Render a local symbol immediately, including when the demo runs offline.
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    const use = document.createElementNS(svg.namespaceURI, "use");
    use.setAttribute("href", "/static/studio-icons.svg#" + name);
    svg.append(use);
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("class", "symbol");
    if (name !== "motorbike") svg.dataset.lucide = name;
    icon.replaceWith(svg);
  }
  window.lucide?.createIcons({ attrs: { "aria-hidden": "true" } });
}
let tab = "file", file = null, sid = null, poll = null, ws = null, camStream = null, camTimer = null;

// --- khởi tạo ---
const MODEL_LABELS = {
  "vn5_v8n_e50.pt": "YOLOv8n – Cân bằng (Mặc định)",
  "vn5_v8s_e50.pt": "YOLOv8s – Độ chính xác cao",
  "vn5_y11n_e50.pt": "YOLO11n – Tốc độ cao",
  "yolov8n.pt": "YOLOv8n – COCO gốc",
};
fetch("/api/health").then(r => r.json()).then(h => {
  $("model").replaceChildren(...h.models.map(name => new Option(MODEL_LABELS[name] ?? name, name)));
}).catch(() => { setMsg("Không kết nối được backend", "err"); notify("error", "Không kết nối được tới máy chủ. Hãy kiểm tra server đang chạy."); });
renderRows({}, {});
$("conf").oninput = ({target}) => {
  $("confVal").textContent = Number(target.value).toFixed(2);
  const percent = (target.value - target.min) / (target.max - target.min) * 100;
  target.style.setProperty("--fill", percent + "%");
};

document.querySelectorAll(".tab").forEach(t => t.onclick = () => {
  tab = t.dataset.tab;
  document.querySelectorAll(".tab").forEach(x => {
    x.classList.toggle("active", x === t);
    x.setAttribute("aria-pressed", String(x === t));
  });
  for (const k of ["file","url","cam"]) $("tab-"+k).hidden = k !== tab;
});

// --- thông báo ---
function notify(level, msg, ms = 6000) {
  const el = document.createElement("div");
  el.className = "toast " + level; el.textContent = msg;
  $("toasts").appendChild(el);
  setTimeout(() => el.remove(), level === "error" ? ms * 2 : ms);
}
const STATUS = { idle:"Chưa chạy", running:"Đang xử lý", reconnecting:"Đang kết nối lại", finished:"Hoàn tất", error:"Lỗi", stopped:"Đã dừng" };
function setBadge(st) { $("badge").textContent = STATUS[st] || st; $("badge").className = "badge " + st; }
function showDownloads(id, on) {
  $("dl").classList.toggle("show", on);
  $("dlCsv").setAttribute("aria-disabled", String(!on));
  if (!on) $("dlCsv").removeAttribute("href");
  if (on) { $("dlVideo").href = `/api/result/${id}`; $("dlCsv").href = `/api/log/${id}`; }
}

// --- chọn file ---
const drop = $("drop"), MAX_MB = 500, EXTS = [".mp4", ".avi", ".mov", ".mkv", ".webm"];
drop.onclick = () => $("fileInput").click();
$("fileInput").onchange = e => pickFile(e.target.files[0]);
drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); pickFile(e.dataTransfer.files[0]); };
function pickFile(f) {
  if (!f) return;
  const ext = "." + f.name.split(".").pop().toLowerCase();
  if (!EXTS.includes(ext)) return notify("error", `Định dạng ${ext} không được hỗ trợ. Chọn MP4, AVI, MOV, MKV hoặc WEBM.`);
  if (f.size > MAX_MB * 1048576) return notify("error", `File quá lớn (${(f.size/1048576).toFixed(0)} MB). Tối đa ${MAX_MB} MB.`);
  file = f;
  $("fileTitle").textContent = f.name;
  $("fileDetail").textContent = (f.size / 1048576).toFixed(1) + " MB";
}

function setMsg(t, cls="") { $("msg").textContent = t; $("msg").className = "msg " + cls; }
function setRunning(on) { $("startBtn").disabled = on; $("stopBtn").disabled = !on; }

function renderRows(cur, uniq) {
  const rows = $("rows");
  if (!rows.children.length) {
    rows.innerHTML = CLASSES.map(([name, color], i) => `
      <tr style="--class-color:${color}">
        <td><div class="vehicle"><i data-lucide="${VEHICLE_ICONS[i]}"></i>${name}</div>
          <div class="share"><progress max="100" value="0" aria-label="Tỷ lệ ${name}"></progress></div></td>
        <td class="percent"></td>
        <td></td><td></td>
      </tr>`).join("");
    refreshIcons();
  }
  const total = CLASSES.reduce((sum, [name]) => sum + (cur[name] || 0), 0);
  CLASSES.forEach(([name], i) => {
    const cells = rows.rows[i].cells;
    const count = cur[name] || 0;
    const share = total ? Math.round(count / total * 100) : 0;
    cells[0].querySelector("progress").value = share;
    cells[1].textContent = share + "%";
    cells[2].textContent = count;
    cells[3].textContent = uniq[name] || 0;
  });
}
function resetStats() {
  ["kFps","kMs","kFrame"].forEach(k => $(k).textContent = "0"); $("kConf").textContent = "0%";
  $("progress").style.width = "0"; renderRows({}, {}); showDownloads(null, false); setBadge("idle");
}

// --- bắt đầu / dừng ---
$("startBtn").onclick = async () => {
  await stop(true);
  resetStats(); setMsg("");
  const model = $("model").value, conf = $("conf").value, imgsz = $("imgsz").value;
  if (!model) return notify("error", "Chưa có mô hình nào. Kiểm tra thư mục models/ hoặc kết nối tới máy chủ.");
  try {
    if (tab === "cam") return await startCam(model, conf, imgsz);
    const fd = new FormData();
    if (tab === "file") {
      if (!file) return notify("warn", "Hãy chọn một file video trước khi bắt đầu.");
      fd.append("file", file);
    } else {
      const u = $("urlInput").value.trim();
      if (!u) return notify("warn", "Hãy nhập URL luồng video (YouTube, RTSP hoặc HTTP).");
      fd.append("url", u);
    }
    setRunning(true); setMsg(tab === "file" ? "Đang tải video lên…" : "Đang kết nối nguồn…");
    let r;
    try { r = await fetch("/api/source", { method: "POST", body: fd }); }
    catch { throw new Error("Không kết nối được tới máy chủ. Hãy kiểm tra server còn chạy không."); }
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.detail || "Nguồn video không hợp lệ");
    sid = j.id; lastEvent = 0; pollFails = 0;
    showImage(`/api/stream/${sid}?model=${encodeURIComponent(model)}&conf=${conf}&imgsz=${imgsz}&t=${Date.now()}`);
    setMsg("Đang xử lý…", "ok"); setBadge("running");
    poll = setInterval(pollStats, 400);
  } catch (e) { notify("error", e.message); setMsg(e.message, "err"); setBadge("error"); setRunning(false); }
};
$("stopBtn").onclick = () => stop(false);

let lastEvent = 0, pollFails = 0;
function showImage(src) {
  $("stage").innerHTML = `<img id="live" alt="kết quả">`;
  $("live").onerror = () => { if (sid) notify("error", "Luồng hình ảnh bị gián đoạn."); };
  $("live").src = src;
}

async function pollStats() {
  const id = sid; if (!id) return;
  let s;
  try {
    const r = await fetch(`/api/stats/${id}`); if (!r.ok) throw 0; s = await r.json(); pollFails = 0;
  } catch {
    if (++pollFails === 3) { notify("error", "Mất kết nối tới máy chủ. Hãy kiểm tra server."); setBadge("error"); }
    return;
  }
  $("kFps").textContent = s.fps; $("kMs").textContent = s.inference_ms;
  $("kFrame").textContent = s.total_frames ? `${s.frame}/${s.total_frames}` : s.frame;
  $("kConf").textContent = Math.round(s.avg_conf * 100) + "%";
  renderRows(s.current, s.unique);
  if (s.total_frames) $("progress").style.width = Math.min(100, s.frame / s.total_frames * 100) + "%";
  setBadge(s.status);
  for (const ev of s.events) if (ev.n > lastEvent) { lastEvent = ev.n; notify(ev.level, ev.msg); }
  if (!s.running && s.status !== "idle") {
    clearInterval(poll); poll = null; setRunning(false);
    if (s.status === "error") setMsg(s.error || "Lỗi xử lý", "err");
    else setMsg(s.status === "finished" ? "Hoàn tất xử lý video" : "Đã dừng", "ok");
    showDownloads(id, s.result_ready || s.frame > 0);
    if (s.frame > 0 && !s.result_ready) $("dlVideo").style.display = "none"; else $("dlVideo").style.display = "";
  }
}

async function stop(silent) {
  if (poll) { clearInterval(poll); poll = null; }
  if (sid) { fetch(`/api/stop/${sid}`, { method: "POST" }); sid = null; }
  if (ws) { const w = ws; ws = null; w.close(); }
  if (camTimer) { clearInterval(camTimer); camTimer = null; }
  if (camStream) { camStream.getTracks().forEach(t => t.stop()); camStream = null; }
  setRunning(false);
  if (!silent) { setMsg("Đã dừng"); setBadge("stopped"); }
}

// --- webcam: gửi khung JPEG qua WebSocket, vẽ kết quả bằng canvas (hỗ trợ tiếng Việt có dấu) ---
async function startCam(model, conf, imgsz) {
  try { camStream = await navigator.mediaDevices.getUserMedia({ video: { width: 960 } }); }
  catch (e) {
    const m = e.name === "NotAllowedError" ? "Bạn đã từ chối quyền truy cập camera. Hãy cho phép camera trong trình duyệt."
            : e.name === "NotFoundError" ? "Không tìm thấy camera trên thiết bị."
            : e.name === "NotReadableError" ? "Camera đang được ứng dụng khác sử dụng."
            : "Không truy cập được camera (cần mở trang bằng localhost hoặc HTTPS).";
    notify("error", m); setBadge("error"); return setMsg(m, "err");
  }
  setRunning(true);
  $("stage").innerHTML = `<video id="cam" autoplay muted playsinline></video><canvas id="ov"></canvas>`;
  const v = $("cam"), cv = $("ov"), ctx = cv.getContext("2d");
  v.srcObject = camStream;
  await new Promise(r => v.onloadedmetadata = r);
  const grab = document.createElement("canvas");
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const sock = new WebSocket(`${proto}://${location.host}/ws/webcam?model=${encodeURIComponent(model)}&conf=${conf}&imgsz=${imgsz}`);
  ws = sock; sock.binaryType = "arraybuffer";
  let busy = false, frames = 0, last = performance.now(), ema = 0; const seen = {};
  sock.onopen = () => { setMsg("Đang nhận diện từ webcam…", "ok"); setBadge("running"); };
  sock.onerror = () => { if (ws === sock) notify("error", "Lỗi kết nối WebSocket tới máy chủ."); };
  sock.onclose = () => { if (ws === sock) { notify("error", "Mất kết nối tới máy chủ, webcam đã dừng."); setBadge("error"); stop(true); } };
  sock.onmessage = ev => {
    busy = false;
    const d = JSON.parse(ev.data);
    if (d.error) { notify("error", d.error); setBadge("error"); return stop(true); }
    cv.width = d.w; cv.height = d.h; ctx.clearRect(0, 0, d.w, d.h);
    ctx.lineWidth = Math.max(2, d.w / 400); ctx.font = `${Math.max(14, d.w / 45)}px system-ui`;
    const cur = {};
    for (const o of d.dets) {
      const [x1,y1,x2,y2] = o.box, col = COLOR[o.label] || "#fff";
      cur[o.label] = (cur[o.label]||0) + 1;
      if (o.id != null) (seen[o.label] ||= new Set()).add(o.id);
      const tag = `${o.id != null ? "#"+o.id+" " : ""}${o.label} ${Math.round(o.conf*100)}%`;
      ctx.strokeStyle = col; ctx.strokeRect(x1, y1, x2-x1, y2-y1);
      const tw = ctx.measureText(tag).width + 8, th = parseInt(ctx.font) + 6;
      ctx.fillStyle = col; ctx.fillRect(x1, Math.max(y1-th, 0), tw, th);
      ctx.fillStyle = "#fff"; ctx.fillText(tag, x1+4, Math.max(y1-th, 0) + th - 6);
    }
    const now = performance.now(); const inst = 1000 / (now - last); last = now;
    ema = ema ? 0.9*ema + 0.1*inst : inst; frames++;
    const uniq = Object.fromEntries(Object.entries(seen).map(([k,s]) => [k, s.size]));
    $("kFps").textContent = ema.toFixed(1); $("kMs").textContent = d.ms; $("kFrame").textContent = frames;
    $("kConf").textContent = d.dets.length ? Math.round(d.dets.reduce((a,o)=>a+o.conf,0)/d.dets.length*100)+"%" : "0%";
    renderRows(cur, uniq);
  };
  camTimer = setInterval(() => {
    if (busy || sock.readyState !== 1) return;   // chỉ gửi khung mới khi server đã trả lời khung trước
    busy = true;
    grab.width = v.videoWidth; grab.height = v.videoHeight;
    grab.getContext("2d").drawImage(v, 0, 0);
    grab.toBlob(b => b && sock.readyState === 1 ? b.arrayBuffer().then(buf => sock.send(buf)) : (busy = false), "image/jpeg", 0.7);
  }, 30);
}

window.addEventListener("beforeunload", () => { if (sid) navigator.sendBeacon(`/api/stop/${sid}`); });
