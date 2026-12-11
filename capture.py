"""Screen-capture component for the Live page.

Runs entirely in the browser: share a screen/window/tab (getDisplayMedia), drag a box around the
scorebug, and it reads that box with OCR (Tesseract.js) every few seconds. Only the text it reads
is sent back to Python, which parses it (src/scorebug.py) and calls the play.
"""
import base64
from pathlib import Path

import streamlit as st

SAMPLE = "data:image/png;base64," + base64.b64encode(Path("assets/sample_broadcast.png").read_bytes()).decode()

HTML = """
<div class="cap">
  <div class="row">
    <button id="share" class="primary">Share screen</button>
    <button id="sample">Use sample broadcast</button>
    <button id="stop" class="ghost" hidden>Stop sharing</button>
    <span id="status" class="status"><i></i><b>Not connected</b></span>
  </div>
  <div id="stage" class="stage">
    <canvas id="view"></canvas>
    <div id="sel" hidden></div>
    <div id="empty" class="empty">Share the window or tab showing the game, or try the sample broadcast.</div>
  </div>
  <div class="row">
    <span id="hint" class="hint">Step 2: drag a box around the scorebug.</span>
    <span class="grow"></span>
    <label class="every">Read every
      <select id="every"><option value="1">1 s</option><option value="2" selected>2 s</option>
        <option value="3">3 s</option><option value="5">5 s</option></select></label>
    <button id="read" disabled>Start auto-read</button>
  </div>
  <div class="ocr">
    <div class="k">What it reads</div>
    <canvas id="crop"></canvas>
    <code id="text">Nothing yet</code>
  </div>
</div>
"""

CSS = """
[hidden] { display: none !important; }
.cap { font-family: Inter, system-ui, sans-serif; color: #e7e9ec; display: flex; flex-direction: column; gap: 12px; }
.row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.grow { flex: 1; }
button { font: inherit; font-size: 14px; font-weight: 500; padding: 7px 14px; border-radius: 8px; cursor: pointer;
  border: 1px solid rgba(255,255,255,.14); background: #1b2129; color: #e7e9ec;
  transition: background-color 150ms ease-out, border-color 150ms ease-out; }
button:hover:not(:disabled) { border-color: rgba(255,255,255,.28); }
button:focus-visible, select:focus-visible { outline: 2px solid #f2b31d; outline-offset: 2px; }
button.primary { background: #f2b31d; color: #14110a; border-color: #f2b31d; font-weight: 600; }
button.primary:hover { background: #f5c142; }
button.ghost { background: transparent; }
button.on { background: rgba(242,179,29,.12); border-color: rgba(242,179,29,.6); color: #f2b31d; }
button:disabled { opacity: .45; cursor: not-allowed; }
.status { font-size: 13px; color: #9aa3ad; display: inline-flex; align-items: center; gap: 7px; margin-left: 6px; }
.status i { width: 8px; height: 8px; border-radius: 50%; background: #4a515b; }
.status.live i { background: #4ec27f; box-shadow: 0 0 0 3px rgba(78,194,127,.18); }
.status b { font-weight: 500; }
.stage { position: relative; border-radius: 10px; overflow: hidden; background: #0a0c10;
  border: 1px solid rgba(255,255,255,.08); aspect-ratio: 16 / 9; cursor: crosshair; touch-action: none; user-select: none; }
.stage canvas { width: 100%; height: 100%; display: block; object-fit: contain; }
.empty { position: absolute; inset: 0; display: grid; place-items: center; text-align: center; padding: 24px;
  font-size: 14px; color: #6b7480; pointer-events: none; }
#sel { position: absolute; border: 2px solid #f2b31d; background: rgba(242,179,29,.1); border-radius: 4px;
  box-shadow: 0 0 0 9999px rgba(0,0,0,.45); pointer-events: none; }
.hint { font-size: 13.5px; color: #9aa3ad; }
.every { font-size: 13px; color: #9aa3ad; display: inline-flex; align-items: center; gap: 6px; }
select { font: inherit; font-size: 13px; background: #1b2129; color: #e7e9ec; border: 1px solid rgba(255,255,255,.14);
  border-radius: 6px; padding: 5px 6px; }
.ocr { border: 1px solid rgba(255,255,255,.07); border-radius: 10px; padding: 10px 12px; background: #151a21; }
.ocr .k { font-size: 12px; color: #6b7480; margin-bottom: 6px; }
#crop { max-width: 100%; max-height: 64px; display: block; border-radius: 4px; margin-bottom: 6px; }
#crop:not([width]) { display: none; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; color: #c9ced4;
  white-space: pre-wrap; word-break: break-word; }
@media (prefers-reduced-motion: reduce) { button { transition: none; } }
"""

JS = r"""
const TESS = "https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.esm.min.js";
// Survives Streamlit reruns: the stream, the crop box and the OCR worker live on window.
const G = (window.__pcLive = window.__pcLive || { rect: JSON.parse(localStorage.getItem("pc-crop") || "null"),
                                                  reading: false, last: "" });

export default function (component) {
  const { data, setStateValue, parentElement: root } = component;
  const $ = (id) => root.querySelector("#" + id);
  const view = $("view"), stage = $("stage"), sel = $("sel"), crop = $("crop");
  const ctx = view.getContext("2d");
  let raf = 0, timer = 0, busy = false, drag = null;

  const status = (txt, live) => { $("status").querySelector("b").textContent = txt;
                                  $("status").classList.toggle("live", !!live); };
  const source = () => (G.mode === "screen" && G.video && G.video.readyState >= 2) ? G.video
                     : (G.mode === "sample" && G.img && G.img.complete) ? G.img : null;
  const dims = (src) => src instanceof HTMLVideoElement ? [src.videoWidth, src.videoHeight] : [src.naturalWidth, src.naturalHeight];

  function paint() {
    const src = source();
    $("empty").hidden = !!src;
    if (src) {
      const [w, h] = dims(src);
      if (view.width !== w || view.height !== h) { view.width = w; view.height = h; }
      ctx.drawImage(src, 0, 0, w, h);
    }
    drawSel();
    $("read").disabled = !(src && G.rect);
    $("stop").hidden = G.mode !== "screen";
    $("hint").textContent = !src ? "Step 1: share the screen showing the game."
      : !G.rect ? "Step 2: drag a box around the scorebug."
      : G.reading ? "Reading the scorebug. Drag again to move the box."
      : "Step 3: start auto-read. Drag again to move the box.";
    $("read").textContent = G.reading ? "Pause auto-read" : "Start auto-read";
    $("read").classList.toggle("on", G.reading);
    if (G.mode === "screen") raf = requestAnimationFrame(() => setTimeout(paint, 100));
  }

  // The canvas is letterboxed inside the 16:9 stage, so map between stage pixels and image fractions.
  function box() {
    const r = stage.getBoundingClientRect();
    const [w, h] = view.width ? [view.width, view.height] : [16, 9];
    const s = Math.min(r.width / w, r.height / h);
    return { r, ox: (r.width - w * s) / 2, oy: (r.height - h * s) / 2, cw: w * s, ch: h * s };
  }
  function drawSel() {
    const R = drag ? drag.rect : G.rect;
    if (!R || !source()) { sel.hidden = true; return; }
    const b = box();
    Object.assign(sel.style, { left: b.ox + R.x * b.cw + "px", top: b.oy + R.y * b.ch + "px",
                               width: R.w * b.cw + "px", height: R.h * b.ch + "px" });
    sel.hidden = false;
  }
  const frac = (e) => { const b = box();
    return [Math.min(1, Math.max(0, (e.clientX - b.r.left - b.ox) / b.cw)),
            Math.min(1, Math.max(0, (e.clientY - b.r.top - b.oy) / b.ch))]; };
  stage.onpointerdown = (e) => { if (!source()) return; stage.setPointerCapture(e.pointerId);
    const [x, y] = frac(e); drag = { x, y, rect: { x, y, w: 0, h: 0 } }; drawSel(); };
  stage.onpointermove = (e) => { if (!drag) return; const [x, y] = frac(e);
    drag.rect = { x: Math.min(x, drag.x), y: Math.min(y, drag.y), w: Math.abs(x - drag.x), h: Math.abs(y - drag.y) }; drawSel(); };
  stage.onpointerup = () => { if (!drag) return;
    if (drag.rect.w > 0.02 && drag.rect.h > 0.01) { G.rect = drag.rect; localStorage.setItem("pc-crop", JSON.stringify(G.rect)); }
    drag = null; paint(); readOnce(); };

  async function worker() {
    if (!G.worker) {
      status("Loading the text reader…", G.mode === "screen");
      const mod = await import(TESS);
      const T = mod.default || mod;
      G.worker = await T.createWorker("eng");
      await G.worker.setParameters({ tessedit_pageseg_mode: "6", preserve_interword_spaces: "1" });
    }
    return G.worker;
  }

  // Crop the scorebug, upscale, and binarize against the LOCAL background: a pixel is ink when it
  // differs sharply from the background just above and below it, light-on-dark or dark-on-light. Scorebugs mix both
  // (white on team colors, dark on a gold down-and-distance box), and this turns every panel into
  // black text on white for the reader.
  function prepared(T) {
    const src = source(); const [w, h] = dims(src); const R = G.rect;
    const sx = R.x * w, sy = R.y * h, sw = Math.max(1, R.w * w), sh = Math.max(1, R.h * h);
    const scale = Math.min(4, Math.max(2, 140 / sh));
    const c = document.createElement("canvas"); c.width = Math.round(sw * scale); c.height = Math.round(sh * scale);
    const g = c.getContext("2d"); g.imageSmoothingQuality = "high";
    g.drawImage(src, sx, sy, sw, sh, 0, 0, c.width, c.height);
    const W = c.width, H0 = c.height, full = g.getImageData(0, 0, W, H0).data;
    const v0 = new Float32Array(W * H0);
    for (let i = 0; i < W * H0; i++) v0[i] = 0.299 * full[4 * i] + 0.587 * full[4 * i + 1] + 0.114 * full[4 * i + 2];
    // Snap to the scorebug: its top and bottom are the rows where brightness jumps across the whole
    // width. Trimming the slack above/below keeps the field out of the background estimate.
    const rowJump = new Float32Array(H0);
    for (let y = 1; y < H0; y++) { let sum = 0;
      for (let x = 0; x < W; x++) sum += Math.abs(v0[y * W + x] - v0[(y - 1) * W + x]); rowJump[y] = sum / W; }
    const typical = Array.from(rowJump).sort((a, b) => a - b)[H0 >> 1] + 1;
    let top = 0, bot = H0;
    // Text rows jump too, so take the OUTERMOST strong edge on each side (the panel border).
    let peakTop = 0, peakBot = 0;
    for (let y = 1; y < H0 * 0.45; y++) peakTop = Math.max(peakTop, rowJump[y]);
    for (let y = Math.ceil(H0 * 0.55); y < H0; y++) peakBot = Math.max(peakBot, rowJump[y]);
    const strong = (j, peak) => j > 0.5 * peak && j > 4 * typical && j > 12;
    for (let y = 1; y < H0 * 0.45; y++) if (strong(rowJump[y], peakTop)) { top = y; break; }
    for (let y = H0 - 1; y >= Math.ceil(H0 * 0.55); y--) if (strong(rowJump[y], peakBot)) { bot = y; break; }
    const H = bot - top;
    c.height = H;
    const im = g.createImageData(W, H), p = im.data, v = v0.subarray(top * W, bot * W);
    const bin = (val) => Math.min(63, val >> 2);
    if (top > 0 && bot < H0) {
      // Snapped to the scorebug: each column's background is its color in the top and bottom strips
      // of the band (panel color, above and below the text). Handles tall white digits and any
      // panel color, and panel borders are exact.
      const band = Math.max(2, Math.round(H * 0.12)), col = [];
      for (let x = 0; x < W; x++) {
        col.length = 0;
        for (let y = 0; y < band; y++) { col.push(v[y * W + x]); col.push(v[(H - 1 - y) * W + x]); }
        col.sort((a, b) => a - b); const bgx = col[col.length >> 1];
        for (let y = 0; y < H; y++) {
          const ink = Math.abs(v[y * W + x] - bgx) > T;
          const k = 4 * (y * W + x); p[k] = p[k + 1] = p[k + 2] = ink ? 0 : 255; p[k + 3] = 255;
        }
      }
      g.putImageData(im, 0, 0);
      return c;
    }
    // No clear edges to snap to: background = median over a vertical window around each pixel.
    const r = Math.max(6, Math.round(H * 0.3)), hist = new Int32Array(64);
    for (let x = 0; x < W; x++) {
      hist.fill(0); let n = 0, y0 = 0, y1 = -1;
      for (let y = 0; y < H; y++) {
        while (y1 < Math.min(H - 1, y + r)) { y1++; hist[bin(v[y1 * W + x])]++; n++; }
        while (y0 < y - r) { hist[bin(v[y0 * W + x])]--; n--; y0++; }
        let acc = 0, b = 0; const half = n >> 1;
        while (b < 63 && acc + hist[b] <= half) { acc += hist[b]; b++; }
        const ink = Math.abs(v[y * W + x] - (b * 4 + 2)) > T;
        const k = 4 * (y * W + x); p[k] = p[k + 1] = p[k + 2] = ink ? 0 : 255; p[k + 3] = 255;
      }
    }
    g.putImageData(im, 0, 0);
    return c;
  }

  async function readOnce() {
    if (busy || !source() || !G.rect) return;
    busy = true;
    try {
      const w = await worker();
      // Two cleanups (strict and gentle contrast); Python keeps whichever reading parses best.
      const a = prepared(60), b = prepared(32);
      crop.width = a.width; crop.height = a.height; crop.getContext("2d").drawImage(a, 0, 0);
      const clean = (t) => t.replace(/[ \t]+/g, " ").replace(/\n\s*\n/g, "\n").trim();
      const text = [clean((await w.recognize(a)).data.text), clean((await w.recognize(b)).data.text)]
        .filter(Boolean).join("\n§\n");
      $("text").textContent = text || "(no text found; try a tighter box)";
      if (text && text !== G.last) { G.last = text; setStateValue("text", text); }
      status(G.mode === "screen" ? (G.reading ? "Live: reading" : "Screen shared") : "Sample broadcast", G.mode === "screen");
    } catch (err) {
      status("Text reader failed to load (needs internet)", false); console.error(err);
    } finally { busy = false; }
  }

  function schedule() {
    clearInterval(timer);
    if (G.reading) timer = setInterval(readOnce, 1000 * Number($("every").value));
  }
  $("read").onclick = () => { G.reading = !G.reading; schedule(); paint(); if (G.reading) readOnce(); };
  $("every").onchange = schedule;

  $("share").onclick = async () => {
    try {
      const stream = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 5 }, audio: false });
      if (G.stream) G.stream.getTracks().forEach((t) => t.stop());
      G.stream = stream;
      G.video = Object.assign(document.createElement("video"), { muted: true, playsInline: true, srcObject: stream });
      await G.video.play();
      G.mode = "screen"; status("Screen shared", true);
      stream.getVideoTracks()[0].onended = () => { G.mode = null; G.reading = false; schedule(); status("Sharing stopped"); paint(); };
      cancelAnimationFrame(raf); paint();
    } catch (err) { status(err && err.name === "NotAllowedError" ? "Sharing was cancelled" : "Screen sharing isn't available here"); }
  };
  $("stop").onclick = () => { if (G.stream) G.stream.getTracks().forEach((t) => t.stop());
    G.mode = null; G.reading = false; schedule(); status("Not connected"); paint(); };
  $("sample").onclick = () => {
    if (G.stream) G.stream.getTracks().forEach((t) => t.stop());
    G.mode = "sample"; G.img = new Image();
    G.img.onload = () => {
      if (!G.rect) { G.rect = { x: 0.1, y: 0.82, w: 0.8, h: 0.115 }; }   // a starting box around the sample's scorebug
      status("Sample broadcast"); paint(); readOnce();
    };
    G.img.src = data.sample;
  };

  if (G.mode) status(G.mode === "screen" ? "Screen shared" : "Sample broadcast", G.mode === "screen");
  paint(); schedule();
  return () => { cancelAnimationFrame(raf); clearInterval(timer); };
}
"""

_component = st.components.v2.component("pc_live_capture", html=HTML, css=CSS, js=JS)


def live_capture(key="live_capture"):
    """Mount the capture panel. Returns the latest text read off the scorebug (or None)."""
    res = _component(data={"sample": SAMPLE}, key=key, on_text_change=lambda: None)
    return getattr(res, "text", None)
