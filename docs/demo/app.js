import { drawing } from "./drawing.js";
import { printEffects } from "./ink.js";

const get = id => document.getElementById(id);
const dialog = get("details");
get("about").onclick = () => dialog.showModal();
get("close").onclick = () => dialog.close();
dialog.addEventListener("click", event => {
  const box = dialog.getBoundingClientRect();
  if (event.clientX < box.left || event.clientX > box.right ||
      event.clientY < box.top || event.clientY > box.bottom) dialog.close();
});
const pulse = printEffects();
const bars = Array.from({ length: 10 }, (_, n) => {
  const row = document.createElement("div");
  row.className = "bar";
  row.setAttribute("role", "listitem");
  row.innerHTML = '<span>' + n + '</span><div class="track"><div class="fill"></div></div><span>–</span>';
  get("scores").append(row);
  return { row, fill: row.querySelector(".fill"), score: row.lastChild };
});

let announce;
function display(result) {
  function percentage(value) { return (100 * value).toFixed(1) + "%"; }
  const scores = result?.scores;
  get("digit").textContent = result ? result.digit : "–";
  get("confidence").textContent = result ? percentage(scores[result.digit]) : "–";
  get("time").textContent = result ? result.ms.toFixed(1) + " ms" : "–";
  bars.forEach(({ row, score, fill }, n) => {
    row.classList.toggle("winner", result?.digit === n);
    score.textContent = result ? percentage(scores[n]) : "–";
    fill.style.transform = "scaleX(" + (scores?.[n] ?? 0) + ")";
  });
  clearTimeout(announce);
  announce = setTimeout(() => {
    get("announcement").textContent = result
      ? "Prediction " + result.digit + ", confidence " + percentage(scores[result.digit])
      : "No prediction";
  }, 250);
  if (result) pulse();
}

let worker, ready, busy;
let pixels = null;
let revision = 0;

// At most one inference in flight. If a slow device falls behind a stroke,
// skip obsolete frames and never paint an earlier guess after a clear.
function predict() {
  if (!ready || busy || !pixels) return;
  busy = true;
  worker.postMessage({ id: revision, pixels });
}

function fail() {
  ready = false;
  worker?.terminate();
  display(null);
  get("status").classList.remove("live");
  get("status").textContent = "offline";
  get("error-message").textContent = "Couldn’t run the model. Check your connection and WebAssembly support.";
  get("failure").hidden = false;
}

function start() {
  ready = busy = false;
  get("failure").hidden = true;
  get("status").textContent = "loading";
  try {
    worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    worker.onerror = fail;
    worker.onmessage = ({ data }) => {
      if (data.failed) { fail(); return; }
      if (data.ready) {
        ready = true;
        get("status").textContent = "live";
        get("status").classList.add("live");
        predict();
        return;
      }
      busy = false;
      if (data.id === revision) display(data);
      else predict();
    };
  } catch (error) {
    console.error(error);
    fail();
  }
}

get("retry").onclick = start;
drawing(input => {
  pixels = input;
  revision++;
  if (pixels) predict();
  else display(null);
});
start();
