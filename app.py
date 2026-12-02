import streamlit as st
import streamlit.components.v1 as components
from rembg import remove, new_session
from PIL import Image, ImageFilter
import numpy as np
import base64
import gc
import io

# Page Configuration
st.set_page_config(
    page_title="Real-Time Photoshop Curves & Print Studio",
    page_icon="🎛️",
    layout="wide"
)

st.markdown("""
    <style>
    .block-container { padding-top: 1rem; padding-bottom: 1rem; }
    .main-header {
        text-align: center;
        padding: 0.8rem 0;
        background: linear-gradient(90deg, #0F172A 0%, #4F46E5 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    .main-header h2 { margin: 0; font-size: 1.5rem; }
    .main-header p { margin: 0.2rem 0 0 0; font-size: 0.85rem; opacity: 0.9; }
    </style>
""", unsafe_allow_html=True)

st.markdown("""
    <div class="main-header">
        <h2>🎛️ Real-Time Photoshop Curves (Ctrl + M) + Direct Print Studio</h2>
        <p>BiRefNet-Portrait HD Engine • Live RGB Curves • 1-Click Direct Print!</p>
    </div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return new_session("birefnet-portrait")

@st.cache_data(show_spinner=False, max_entries=3)
def prepare_fg_and_orig_base64(image_bytes):
    session = load_model()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    orig_size = img.size

    # 480px inference size keeps BiRefNet-Portrait within Free Cloud RAM limits while preserving full-res edges
    small_img = img.copy()
    small_img.thumbnail((480, 480), Image.Resampling.BILINEAR)
    mask = remove(small_img, session=session, only_mask=True)
    mask = mask.resize(orig_size, Image.Resampling.LANCZOS)
    mask = mask.filter(ImageFilter.MinFilter(5))
    mask = mask.filter(ImageFilter.GaussianBlur(radius=0.8))

    fg = img.copy()
    fg.putalpha(mask)
    bbox = fg.getbbox()
    if bbox:
        fg = fg.crop(bbox)

    alpha_np = np.array(fg.split()[3]) > 128
    ycbcr = np.array(fg.convert("YCbCr"))
    Y, Cb, Cr = ycbcr[:, :, 0], ycbcr[:, :, 1], ycbcr[:, :, 2]
    skin = alpha_np & (Y > 60) & (Cb >= 77) & (Cb <= 127) & (Cr >= 133) & (Cr <= 173)
    upper_h = max(1, int(fg.height * 0.55))
    _, fx = np.where(skin[:upper_h, :])
    face_center_ratio = float(np.median(fx) / fg.width) if len(fx) > 80 else 0.5

    if fg.height > 900:
        ratio = 900 / fg.height
        fg = fg.resize((int(fg.width * ratio), 900), Image.Resampling.LANCZOS)

    buf_fg = io.BytesIO()
    fg.save(buf_fg, format="PNG")
    fg_b64 = base64.b64encode(buf_fg.getvalue()).decode("utf-8")

    orig_thumb = img.convert("RGB")
    orig_thumb.thumbnail((400, 500), Image.Resampling.LANCZOS)
    buf_orig = io.BytesIO()
    orig_thumb.save(buf_orig, format="JPEG", quality=85)
    orig_b64 = base64.b64encode(buf_orig.getvalue()).decode("utf-8")

    # Free temporary arrays immediately for cloud memory safety
    del small_img, mask, fg, alpha_np, ycbcr, skin
    gc.collect()

    return fg_b64, orig_b64, face_center_ratio

uploaded_file = st.file_uploader("📤 Apni Photo Upload Karein (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    with st.spinner("BiRefNet-Portrait HD cutout ban raha hai (Pehli baar model load hone mein ~15 sec lag sakte hain)..."):
        fg_b64, orig_b64, face_center_ratio = prepare_fg_and_orig_base64(uploaded_file.getvalue())

    html_template = """<!DOCTYPE html>
<html>
<head>
<style>
  * { box-sizing: border-box; font-family: 'Segoe UI', sans-serif; }
  body { margin: 0; background: #0f172a; color: #f8fafc; padding: 12px; }
  .layout { display: grid; grid-template-columns: 310px 1fr; gap: 16px; }
  .panel { background: #1e293b; border-radius: 12px; padding: 14px; border: 1px solid #334155; }
  h3 { margin: 0 0 10px 0; font-size: 15px; color: #38bdf8; display: flex; justify-content: space-between; align-items: center; }
  .channel-bar { display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; gap: 8px; }
  .channel-bar label { font-size: 12px; color: #cbd5e1; font-weight: 600; }
  select#channelSelect { flex: 1; background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 5px 8px; font-size: 13px; font-weight: 600; cursor: pointer; }
  .curve-box { position: relative; width: 260px; height: 260px; margin: 0 auto 8px auto; background: #111827; border: 1px solid #475569; border-radius: 8px; cursor: crosshair; }
  canvas#curveCanvas { display: block; border-radius: 8px; }
  .hint { font-size: 11px; color: #94a3b8; text-align: center; margin-bottom: 10px; line-height: 1.4; }
  .btn-row { display: flex; gap: 6px; margin-bottom: 12px; }
  button { cursor: pointer; border: none; border-radius: 6px; padding: 7px 10px; font-weight: 600; font-size: 12px; transition: 0.15s; }
  .btn-reset { background: #475569; color: white; flex: 1; }
  .btn-reset:hover { background: #64748b; }
  .btn-glow { background: #2563eb; color: white; flex: 1; }
  .btn-glow:hover { background: #1d4ed8; }
  .control-group { margin-bottom: 10px; }
  .control-group label { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 3px; color: #cbd5e1; }
  input[type=range] { width: 100%; accent-color: #38bdf8; cursor: pointer; }
  .colors { display: flex; gap: 8px; margin-top: 6px; align-items: center; }
  .swatch { width: 26px; height: 26px; border-radius: 50%; border: 2px solid #fff; cursor: pointer; }
  .preview-grid { display: grid; grid-template-columns: 200px 230px 1fr; gap: 14px; align-items: start; }
  .card { background: #1e293b; border-radius: 12px; padding: 12px; border: 1px solid #334155; text-align: center; }
  .card img, .card canvas { max-width: 100%; height: auto; border-radius: 6px; background: #fff; }
  .action-row { display: flex; gap: 8px; margin-top: 10px; }
  .dl-btn { flex: 1; padding: 9px 6px; background: #10b981; color: white; font-size: 12px; border-radius: 8px; font-weight: 700; }
  .dl-btn:hover { background: #059669; }
  .print-btn { flex: 1; padding: 9px 6px; background: #f59e0b; color: #0f172a; font-size: 12px; border-radius: 8px; font-weight: 800; }
  .print-btn:hover { background: #d97706; color: #ffffff; }
  .sheets-col { display: flex; flex-direction: column; gap: 12px; }
  .save-tip { font-size: 11px; color: #94a3b8; margin-top: 6px; }
</style>
</head>
<body>
<div class="layout">
  <div class="panel">
    <h3>🎛️ Curves (Ctrl + M) <span style="font-size:11px;color:#10b981;">● LIVE</span></h3>

    <div class="channel-bar">
      <label for="channelSelect">Channel:</label>
      <select id="channelSelect" onchange="switchChannel(this.value)">
        <option value="RGB">RGB (Master Light/Dark)</option>
        <option value="R">Red (R)</option>
        <option value="G">Green (G)</option>
        <option value="B">Blue (B)</option>
      </select>
    </div>

    <div class="curve-box"><canvas id="curveCanvas" width="260" height="260"></canvas></div>
    <div class="hint">👆 Line par kahin bhi click karke upar (Light) ya neeche (Dark) khinchein.<br>Point hatane ke liye Double-Click karein.</div>

    <div class="btn-row">
      <button class="btn-glow" onclick="applyAutoGlow()">✨ Auto Glow</button>
      <button class="btn-reset" onclick="resetCurrentChannel()">↺ Reset Ch</button>
      <button class="btn-reset" onclick="resetAllChannels()">↺ Reset All</button>
    </div>

    <div class="control-group">
      <label><span>Background Color:</span></label>
      <div class="colors">
        <div class="swatch" style="background:#FFFFFF;" onclick="setBg('#FFFFFF')"></div>
        <div class="swatch" style="background:#2563EB;" onclick="setBg('#2563EB')"></div>
        <div class="swatch" style="background:#38BDF8;" onclick="setBg('#38BDF8')"></div>
        <div class="swatch" style="background:#E5E7EB;" onclick="setBg('#E5E7EB')"></div>
        <input type="color" id="bgPicker" value="#FFFFFF" oninput="setBg(this.value)" style="width:36px;height:26px;border:none;background:none;cursor:pointer;">
      </div>
    </div>
    <div class="control-group">
      <label><span>Live Zoom:</span><span id="zoomVal">100%</span></label>
      <input type="range" id="zoomSlider" min="0.70" max="1.45" step="0.01" value="1.00" oninput="updateLive()">
    </div>
    <div class="control-group">
      <label><span>Left / Right Move:</span><span id="xVal">0</span></label>
      <input type="range" id="xSlider" min="-120" max="120" step="1" value="0" oninput="updateLive()">
    </div>
    <div class="control-group">
      <label><span>Up / Down Move:</span><span id="yVal">0</span></label>
      <input type="range" id="ySlider" min="-150" max="150" step="1" value="0" oninput="updateLive()">
    </div>
    <div class="control-group">
      <label><input type="checkbox" id="borderCheck" checked onchange="updateLive()"> Black Cutting Border</label>
    </div>
  </div>

  <div class="preview-grid">
    <div class="card"><h3>📸 Original</h3><img src="data:image/jpeg;base64,__ORIG_B64__"></div>
    <div class="card">
      <h3>🪪 Live Passport (3.5×4.5cm)</h3>
      <canvas id="passportCanvas" width="413" height="531"></canvas>
      <div class="action-row">
        <button class="print-btn" onclick="printCanvas('passportCanvas', '3.5cm 4.5cm')">🖨️ Print</button>
        <button class="dl-btn" onclick="downloadCanvas('passportCanvas', 'Live_Passport_300DPI.jpg')">⬇️ Save</button>
      </div>
    </div>
    <div class="sheets-col">
      <div class="card">
        <h3>🖨️ Live 4×6 Sheet (8 Photos @ 300 DPI)</h3>
        <canvas id="sheet4x6Canvas" width="1800" height="1200" style="max-height:210px;"></canvas>
        <div class="action-row">
          <button class="print-btn" onclick="printCanvas('sheet4x6Canvas', '6in 4in')">🖨️ Print 4×6 Sheet</button>
          <button class="dl-btn" onclick="downloadCanvas('sheet4x6Canvas', 'Live_4x6_Sheet_8_Photos.jpg')">⬇️ Save 4×6</button>
        </div>
      </div>
      <div class="card">
        <h3>📄 Live A4 Sheet (12 Photos @ 300 DPI)</h3>
        <canvas id="sheetA4Canvas" width="2480" height="3508" style="max-height:230px;"></canvas>
        <div class="action-row">
          <button class="print-btn" onclick="printCanvas('sheetA4Canvas', 'A4 portrait')">🖨️ Print A4 Sheet</button>
          <button class="dl-btn" onclick="downloadCanvas('sheetA4Canvas', 'Live_A4_Sheet_12_Photos.jpg')">⬇️ Save A4</button>
        </div>
      </div>
      <div class="save-tip">💡 Tip: Kisi bhi photo/sheet par <b>Right-Click → Save image as...</b> se bhi direct save kar sakte hain.</div>
    </div>
  </div>
</div>

<script>
  const fgImg = new Image();
  fgImg.src = "data:image/png;base64,__FG_B64__";
  const faceCenterRatio = __FACE_CENTER__;
  let bgColor = "#FFFFFF";

  let currentChannel = "RGB";
  const channelPoints = {
    RGB: [{x: 0, y: 0}, {x: 255, y: 255}],
    R:   [{x: 0, y: 0}, {x: 255, y: 255}],
    G:   [{x: 0, y: 0}, {x: 255, y: 255}],
    B:   [{x: 0, y: 0}, {x: 255, y: 255}]
  };
  const channelColors = { RGB: "#ffffff", R: "#ef4444", G: "#22c55e", B: "#3b82f6" };
  let draggingIdx = -1;

  const curveCanvas = document.getElementById("curveCanvas"), cCtx = curveCanvas.getContext("2d");
  const passCanvas = document.getElementById("passportCanvas"), pCtx = passCanvas.getContext("2d");
  const s4x6Canvas = document.getElementById("sheet4x6Canvas"), s4Ctx = s4x6Canvas.getContext("2d");
  const sA4Canvas = document.getElementById("sheetA4Canvas"), sA4Ctx = sA4Canvas.getContext("2d");
  const offCanvas = document.createElement("canvas"), offCtx = offCanvas.getContext("2d");
  let origPixelData = null;

  fgImg.onload = () => {
    offCanvas.width = fgImg.width; offCanvas.height = fgImg.height;
    offCtx.drawImage(fgImg, 0, 0);
    origPixelData = offCtx.getImageData(0, 0, fgImg.width, fgImg.height);
    drawCurveUI(); updateLive();
  };

  function buildLUTForPoints(pts) {
    const n = pts.length, lut = new Uint8ClampedArray(256);
    if (n === 2 && pts[0].x === 0 && pts[0].y === 0 && pts[1].x === 255 && pts[1].y === 255) {
      for (let i = 0; i < 256; i++) lut[i] = i;
      return lut;
    }
    const xs = pts.map(p => p.x), ys = pts.map(p => p.y), dxs = [], dys = [], ms = [];
    for (let i = 0; i < n - 1; i++) {
      const dx = Math.max(1e-5, xs[i + 1] - xs[i]), dy = ys[i + 1] - ys[i];
      dxs.push(dx); dys.push(dy); ms.push(dy / dx);
    }
    const c1s = [ms[0]];
    for (let i = 0; i < dxs.length - 1; i++) {
      const m = ms[i], mNext = ms[i + 1];
      if (m * mNext <= 0) c1s.push(0);
      else {
        const dx = dxs[i], dxNext = dxs[i + 1], common = dx + dxNext;
        c1s.push((3 * common) / ((common + dxNext) / m + (common + dx) / mNext));
      }
    }
    c1s.push(ms[ms.length - 1]);
    const c2s = [], c3s = [];
    for (let i = 0; i < c1s.length - 1; i++) {
      const c1 = c1s[i], m = ms[i], invDx = 1 / dxs[i], common = c1 + c1s[i + 1] - m - m;
      c2s.push((m - c1 - common) * invDx); c3s.push(common * invDx * invDx);
    }
    for (let x = 0; x < 256; x++) {
      if (x <= xs[0]) { lut[x] = Math.max(0, Math.min(255, Math.round(ys[0]))); continue; }
      if (x >= xs[n - 1]) { lut[x] = Math.max(0, Math.min(255, Math.round(ys[n - 1]))); continue; }
      let i = 0; while (i < n - 2 && x > xs[i + 1]) i++;
      const diff = x - xs[i];
      const y = ys[i] + c1s[i] * diff + c2s[i] * diff * diff + c3s[i] * diff * diff * diff;
      lut[x] = Math.max(0, Math.min(255, Math.round(y)));
    }
    return lut;
  }

  function drawCurveUI() {
    const W = curveCanvas.width, H = curveCanvas.height;
    cCtx.fillStyle = "#111827"; cCtx.fillRect(0, 0, W, H);
    cCtx.strokeStyle = "#334155"; cCtx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      const p = (W * i) / 4;
      cCtx.beginPath(); cCtx.moveTo(p, 0); cCtx.lineTo(p, H); cCtx.stroke();
      cCtx.beginPath(); cCtx.moveTo(0, p); cCtx.lineTo(W, p); cCtx.stroke();
    }
    cCtx.strokeStyle = "#475569";
    cCtx.beginPath(); cCtx.moveTo(0, H); cCtx.lineTo(W, 0); cCtx.stroke();
    const pts = channelPoints[currentChannel], lut = buildLUTForPoints(pts), lineColor = channelColors[currentChannel];
    cCtx.strokeStyle = lineColor; cCtx.lineWidth = 2.5; cCtx.beginPath();
    for (let x = 0; x < 256; x++) {
      const cx = (x / 255) * W, cy = H - (lut[x] / 255) * H;
      if (x === 0) cCtx.moveTo(cx, cy); else cCtx.lineTo(cx, cy);
    }
    cCtx.stroke();
    pts.forEach((pt, idx) => {
      const cx = (pt.x / 255) * W, cy = H - (pt.y / 255) * H;
      cCtx.fillStyle = idx === draggingIdx ? "#facc15" : "#111827";
      cCtx.strokeStyle = lineColor; cCtx.lineWidth = 2;
      cCtx.fillRect(cx - 4, cy - 4, 8, 8); cCtx.strokeRect(cx - 4, cy - 4, 8, 8);
    });
  }

  function getMousePos(evt) {
    const rect = curveCanvas.getBoundingClientRect();
    const x = ((evt.clientX - rect.left) / rect.width) * 255;
    const y = 255 - ((evt.clientY - rect.top) / rect.height) * 255;
    return { x: Math.max(0, Math.min(255, x)), y: Math.max(0, Math.min(255, y)) };
  }

  curveCanvas.addEventListener("mousedown", (e) => {
    const pos = getMousePos(e), pts = channelPoints[currentChannel];
    let minDist = 999, foundIdx = -1;
    pts.forEach((pt, idx) => {
      const d = Math.hypot(pt.x - pos.x, pt.y - pos.y);
      if (d < 18 && d < minDist) { minDist = d; foundIdx = idx; }
    });
    if (foundIdx !== -1) draggingIdx = foundIdx;
    else if (pos.x > 8 && pos.x < 247) {
      pts.push({ x: Math.round(pos.x), y: Math.round(pos.y) });
      pts.sort((a, b) => a.x - b.x);
      draggingIdx = pts.findIndex(p => p.x === Math.round(pos.x) && p.y === Math.round(pos.y));
      drawCurveUI(); updateLive();
    }
  });

  curveCanvas.addEventListener("dblclick", (e) => {
    const pos = getMousePos(e), pts = channelPoints[currentChannel];
    for (let i = 1; i < pts.length - 1; i++) {
      if (Math.hypot(pts[i].x - pos.x, pts[i].y - pos.y) < 18) {
        pts.splice(i, 1); draggingIdx = -1; drawCurveUI(); updateLive(); break;
      }
    }
  });

  window.addEventListener("mousemove", (e) => {
    if (draggingIdx === -1) return;
    const pos = getMousePos(e), pts = channelPoints[currentChannel];
    if (draggingIdx === 0) { pts[0].x = 0; pts[0].y = pos.y; }
    else if (draggingIdx === pts.length - 1) { pts[pts.length - 1].x = 255; pts[pts.length - 1].y = pos.y; }
    else {
      pts[draggingIdx].x = Math.max(pts[draggingIdx - 1].x + 6, Math.min(pts[draggingIdx + 1].x - 6, pos.x));
      pts[draggingIdx].y = pos.y;
    }
    drawCurveUI(); updateLive();
  });

  window.addEventListener("mouseup", () => { draggingIdx = -1; drawCurveUI(); });
  function switchChannel(ch) { currentChannel = ch; draggingIdx = -1; drawCurveUI(); }
  function setBg(c) { bgColor = c; document.getElementById("bgPicker").value = c; updateLive(); }
  function resetCurrentChannel() { channelPoints[currentChannel] = [{x: 0, y: 0}, {x: 255, y: 255}]; drawCurveUI(); updateLive(); }
  function resetAllChannels() {
    ["RGB","R","G","B"].forEach(k => channelPoints[k] = [{x: 0, y: 0}, {x: 255, y: 255}]);
    drawCurveUI(); updateLive();
  }
  function applyAutoGlow() {
    channelPoints.RGB = [{x: 0, y: 0}, {x: 128, y: 152}, {x: 255, y: 255}];
    currentChannel = "RGB"; document.getElementById("channelSelect").value = "RGB";
    drawCurveUI(); updateLive();
  }

  function updateLive() {
    if (!origPixelData) return;
    const zoom = parseFloat(document.getElementById("zoomSlider").value);
    const offX = parseInt(document.getElementById("xSlider").value);
    const offY = parseInt(document.getElementById("ySlider").value);
    const hasBorder = document.getElementById("borderCheck").checked;
    document.getElementById("zoomVal").innerText = Math.round(zoom * 100) + "%";
    document.getElementById("xVal").innerText = offX;
    document.getElementById("yVal").innerText = offY;

    const lutRGB = buildLUTForPoints(channelPoints.RGB);
    const lutR = buildLUTForPoints(channelPoints.R);
    const lutG = buildLUTForPoints(channelPoints.G);
    const lutB = buildLUTForPoints(channelPoints.B);

    const newImgData = offCtx.createImageData(fgImg.width, fgImg.height);
    const src = origPixelData.data, dst = newImgData.data;
    for (let i = 0; i < src.length; i += 4) {
      dst[i] = lutRGB[lutR[src[i]]]; dst[i + 1] = lutRGB[lutG[src[i + 1]]]; dst[i + 2] = lutRGB[lutB[src[i + 2]]]; dst[i + 3] = src[i + 3];
    }
    offCtx.putImageData(newImgData, 0, 0);

    const TW = 413, TH = 531;
    pCtx.fillStyle = bgColor; pCtx.fillRect(0, 0, TW, TH);
    const scale = ((TW * 1.24) / fgImg.width) * zoom;
    const drawW = fgImg.width * scale, drawH = fgImg.height * scale;
    pCtx.drawImage(offCanvas, (TW / 2) - (drawW * faceCenterRatio) + offX, (TH * 0.07) + offY, drawW, drawH);

    if (hasBorder) { pCtx.strokeStyle = "#000000"; pCtx.lineWidth = 4; pCtx.strokeRect(2, 2, TW - 4, TH - 4); }

    s4Ctx.fillStyle = "#FFFFFF"; s4Ctx.fillRect(0, 0, 1800, 1200);
    const start4x = (1800 - (4 * TW + 72)) / 2, start4y = (1200 - (2 * TH + 40)) / 2;
    for (let r = 0; r < 2; r++) for (let c = 0; c < 4; c++) s4Ctx.drawImage(passCanvas, start4x + c * (TW + 24), start4y + r * (TH + 40));

    sA4Ctx.fillStyle = "#FFFFFF"; sA4Ctx.fillRect(0, 0, 2480, 3508);
    const startAx = (2480 - (4 * TW + 240)) / 2;
    for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) sA4Ctx.drawImage(passCanvas, startAx + c * (TW + 80), 140 + r * (TH + 80));
  }

  function printCanvas(canvasId, pageSize) {
    const canvas = document.getElementById(canvasId);
    const dataUrl = canvas.toDataURL("image/jpeg", 0.98);
    const printWin = window.open("", "_blank", "width=900,height=700");
    if (!printWin) {
      alert("Browser ne Print popup block kiya hai. Address bar ke right side mein Pop-up Allow karein.");
      return;
    }
    printWin.document.write(`
      <!DOCTYPE html>
      <html>
      <head>
        <title>Print Passport Studio</title>
        <style>
          @page { size: ${pageSize}; margin: 0; }
          body { margin: 0; padding: 0; display: flex; justify-content: center; align-items: center; background: #fff; }
          img { width: 100%; height: auto; display: block; }
        </style>
      </head>
      <body>
        <img src="${dataUrl}" onload="window.focus(); window.print(); window.close();">
      </body>
      </html>
    `);
    printWin.document.close();
  }

  function downloadCanvas(id, name) {
    const canvas = document.getElementById(id);
    canvas.toBlob((blob) => {
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = name;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 2000);
    }, "image/jpeg", 0.98);
  }
</script>
</body>
</html>"""

    html_code = (
        html_template
        .replace("__FG_B64__", fg_b64)
        .replace("__ORIG_B64__", orig_b64)
        .replace("__FACE_CENTER__", str(face_center_ratio))
    )
    components.html(html_code, height=810, scrolling=True)
else:
    st.info("Photo upload karein — BiRefNet-Portrait HD ke saath Real-Time Photoshop RGB Curves & Print Studio khulega.")