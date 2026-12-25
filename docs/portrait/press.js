import { paperGrain } from "../demo/ink.js?v=2";
import { snapshot, develop, render, inks } from "./print.js";

paperGrain();
const get = id => document.getElementById(id);
const preview = get("preview");
const original = get("original").getContext("2d");
const output = get("output").getContext("2d");
const video = document.querySelector("video");
const settings = { view: "print", style: "halftone", ink: "blood", exposure: 0 };
let worker, ready, queued, running, current;
const initialSplit = Number(get("reveal").value);
let generation = 0;
let cameraId = 0;
let fileId = 0;
let stream, requesting = false;

function message(text, retry = false) {
  get("problem").hidden = !text;
  get("problem").querySelector("span").textContent = text;
  get("retry").hidden = !retry;
}

function busy(text) {
  preview.setAttribute("aria-busy", String(!!text));
  get("busy").textContent = text;
  get("busy").hidden = !text;
  get("save").disabled = get("reveal").disabled = !current || !!text;
  if (text) {
    get("timing").textContent = ready ? "working…" : "waiting";
    get("timing").classList.remove("ready");
  }
}

function split(amount) {
  get("reveal").value = amount;
  get("reveal").setAttribute("aria-valuetext", amount + "% original");
  preview.style.setProperty("--offset", amount + "%");
  get("divider").hidden = amount === 0;
  get("compare").setAttribute("aria-pressed", String(amount !== 0));
}

function redraw() {
  if (current) render(output, current, settings);
}

function select(view) {
  settings.view = view;
  document.querySelectorAll("[data-view]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.view === view)));
  preview.classList.toggle("cutout", view === "cutout");
  get("output").setAttribute("aria-label", { print: "Screen print", mask: "Foreground probabilities", cutout: "Transparent cutout" }[view]);
  get("save").querySelector("span").textContent = "save " + view;
  split(0);
  redraw();
}

function controls() {
  document.querySelectorAll("[data-print]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.print === settings.style)));
  document.querySelectorAll("[data-ink]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.ink === settings.ink)));
  get("color").textContent = settings.ink;
  get("exposure").value = settings.exposure;
  get("exposure").style.setProperty("--level", 50 + settings.exposure + "%");
  get("value").value = (settings.exposure > 0 ? "+" : "") + settings.exposure;
  if (settings.view !== "print") select("print");
  else redraw();
}

for (const [name, color] of Object.entries(inks)) {
  const button = document.createElement("button");
  button.title = name;
  button.dataset.ink = name;
  button.setAttribute("aria-label", name);
  button.style.setProperty("--ink-color", color);
  button.onclick = () => { settings.ink = name; controls(); };
  document.querySelector(".colors").append(button);
}
for (const b of document.querySelectorAll("[data-print]")) {
  b.onclick = () => { settings.style = b.dataset.print; controls(); };
}
for (const b of document.querySelectorAll("[data-view]")) b.onclick = () => select(b.dataset.view);
get("exposure").oninput = event => {
  settings.exposure = Number(event.target.value);
  controls();
};
get("reset").onclick = () => {
  Object.assign(settings, { style: "halftone", ink: "blood", exposure: 0 });
  controls();
  split(initialSplit);
};
get("reveal").oninput = event => split(Number(event.target.value));
get("compare").onclick = () => split(Number(get("reveal").value) ? 0 : initialSplit);

function cameraButton() {
  get("capture").classList.toggle("active", !!stream || requesting);
  get("capture").querySelector("span").textContent = requesting ? "cancel" : stream ? "freeze" : "camera";
}

function stopCamera() {
  cameraId++;
  requesting = false;
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
  cameraButton();
}

// A pending image may replace another pending image. Never pair an old
// camera mask with a newer frame, even when model and camera speeds differ.
function send() {
  if (!ready || running || !queued) return;
  running = queued;
  queued = null;
  worker.postMessage({ id: running.id, pixels: running.pixels });
}

function enqueue(source, camera = false) {
  queued = { ...snapshot(source, camera), id: generation };
  if (!camera || current?.id !== generation) {
    original.putImageData(queued.photo, 0, 0);
    busy(ready ? "cutting out…" : "loading model…");
  }
  send();
}

function fail() {
  ready = false;
  worker?.terminate();
  worker = null;
  get("capture").disabled = true;
  stopCamera();
  if (!queued && running?.id === generation) queued = running;
  running = null;
  get("busy").hidden = true;
  get("timing").classList.remove("ready");
  get("timing").textContent = "offline";
  message("Couldn’t run the model. Check your connection and WebAssembly support.", true);
}

function nextFrame(id) {
  if (!stream || requesting || id !== generation) return;
  if (video.readyState >= 2) enqueue(video, true);
  else requestAnimationFrame(() => nextFrame(id));
}

function start() {
  ready = false;
  message("");
  busy("loading model…");
  try {
    worker = new Worker(new URL("../demo/worker.js?portrait", import.meta.url), { type: "module" });
    worker.onerror = fail;
    worker.onmessage = ({ data }) => {
      if (data.failed) { fail(); return; }
      if (data.ready) {
        ready = true;
        get("capture").disabled = false;
        if (!queued) busy("");
        send();
        return;
      }
      const frame = running;
      running = null;
      if (data.id !== generation) { send(); return; }
      current = { ...develop(frame.photo, data.mask), id: frame.id };
      original.putImageData(frame.photo, 0, 0);
      redraw();
      busy("");
      get("timing").textContent = (stream ? "live · " : "") + data.ms.toFixed(1) + " ms";
      get("timing").classList.add("ready");
      message(current.foreground < 256 ? "No clear subject. Try a closer, well-lit portrait." : "");
      if (stream) requestAnimationFrame(() => nextFrame(data.id));
    };
  } catch { fail(); }
}

function choose(source, sample) {
  generation++;
  fileId++;
  stopCamera();
  if (!worker) start();
  message("");
  get("sample").setAttribute("aria-pressed", String(sample));
  enqueue(source);
  if (!worker) fail();
}

const sample = get("sample").querySelector("img");
get("sample").onclick = () => choose(sample, true);
get("choose").onclick = () => get("file").click();
async function openFile(file) {
  if (!file) return;
  if (!/^image\/(jpeg|png|webp|avif|gif)$/i.test(file.type)) {
    message("Try a JPEG, PNG, WebP, AVIF or GIF photo.");
    return;
  }
  const image = new Image();
  image.src = URL.createObjectURL(file);
  const id = ++fileId;
  try {
    await image.decode();
    if (fileId === id) choose(image, false);
  } catch {
    if (fileId === id) message("Couldn’t read this photo. Try another image.");
  } finally { URL.revokeObjectURL(image.src); }
}
get("file").onchange = event => {
  openFile(event.target.files[0]);
  event.target.value = "";
};
document.addEventListener("dragover", event => {
  event.preventDefault();
  get("drop").hidden = false;
});
document.addEventListener("dragleave", event => {
  if (!event.relatedTarget) get("drop").hidden = true;
});
document.addEventListener("drop", event => {
  event.preventDefault();
  get("drop").hidden = true;
  openFile(event.dataTransfer.files[0]);
});

function freeze() {
  if (!stream && !requesting) return;
  // Keep the frame already displayed. If even the first prediction is
  // pending, allow that one to finish after the track has stopped.
  if (!requesting && current?.id === generation) {
    generation++;
    queued = null;
  }
  stopCamera();
  get("timing").textContent = get("timing").textContent.replace("live · ", "");
}

get("capture").onclick = async () => {
  if (requesting || stream) { freeze(); return; }
  const id = ++cameraId;
  fileId++;
  requesting = true;
  cameraButton();
  message("");
  try {
    const media = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: "user" } });
    if (id !== cameraId) {
      media.getTracks().forEach(track => track.stop());
      return;
    }
    stream = media;
    video.srcObject = media;
    media.getVideoTracks()[0].onended = freeze;
    await video.play();
    if (id !== cameraId) return;
    generation++;
    requesting = false;
    cameraButton();
    get("sample").setAttribute("aria-pressed", "false");
    enqueue(video, true);
  } catch {
    if (id !== cameraId) return;
    stopCamera();
    message("Camera unavailable. Allow camera access or open a photo instead.");
  }
};
document.addEventListener("visibilitychange", () => { if (document.hidden) freeze(); });
window.addEventListener("pagehide", freeze);

get("save").onclick = () => {
  freeze();
  const link = document.createElement("a");
  link.download = "blood-" + settings.view + ".png";
  let canvas = get("output");
  if (settings.view === "mask") {
    canvas = document.createElement("canvas");
    canvas.width = canvas.height = 256;
    canvas.getContext("2d").putImageData(current.matte, 0, 0);
  }
  canvas.toBlob(blob => {
    if (!blob) { message("Couldn’t save the image. Please try again."); return; }
    link.href = URL.createObjectURL(blob);
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  });
};

const details = get("details");
get("about").onclick = () => details.showModal();
get("close").onclick = () => details.close();
get("retry").onclick = start;
controls();
split(initialSplit);
start();
sample.decode().then(() => {
  if (!generation && !fileId && !requesting) {
    generation++;
    enqueue(sample);
    if (!worker) fail();
  }
}).catch(() => {
  if (!generation) {
    busy("");
    message("Couldn’t load the example. Open a photo to get started.");
  }
});
