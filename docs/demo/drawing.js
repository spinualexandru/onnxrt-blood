// Paths in a 100 × 100 view box. These are drawings that take the same
// rasterization and inference path as a freehand stroke.
const samples = [
  "M55 19 C36 16 24 48 26 66 C29 88 55 87 68 64 C82 39 74 16 55 19",
  "M37 33 Q47 26 55 17 Q52 38 47 83",
  "M28 34 C32 12 77 9 67 34 C61 49 37 63 22 80 Q50 76 77 76",
  "M27 27 C54 6 84 17 61 39 L44 50 C84 41 73 84 36 83 Q27 82 22 76",
  "M46 18 Q32 35 21 55 Q47 54 78 52 M65 20 Q63 49 57 84",
  "M73 19 Q54 19 36 19 L30 47 C49 36 78 42 65 67 C56 85 34 88 22 75",
  "M67 17 C43 20 18 67 36 80 C58 96 87 49 60 46 Q45 44 31 58",
  "M23 25 Q40 21 55 21 Q68 20 77 18 C63 36 46 63 38 83",
  "M52 48 C19 32 45 9 64 19 C84 30 55 45 40 56 C8 79 56 94 66 73 Q72 60 52 48",
  "M67 34 Q66 8 40 24 C14 41 26 65 49 51 Q60 44 68 30 Q62 55 43 84"
];

// Fit the ink into a 20 pixel box and align its center of mass to the
// center of the image. Average 8 × 8 samples for each grayscale pixel.
function normalize(surface) {
  const size = surface.canvas.width;
  const rgba = surface.getImageData(0, 0, size, size).data;
  let left = size, top = size, right = 0, bottom = 0, weight = 0, xSum = 0, ySum = 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const alpha = rgba[4 * (y * size + x) + 3];
      if (!alpha) continue;
      weight += alpha;
      xSum += (x + .5) * alpha;
      ySum += (y + .5) * alpha;
      left = Math.min(left, x);
      top = Math.min(top, y);
      right = Math.max(right, x + 1);
      bottom = Math.max(bottom, y + 1);
    }
  }
  if (!weight) return null;
  const scale = 20 / Math.max(right - left, bottom - top);
  const x0 = Math.min(27 - right * scale, Math.max(1 - left * scale, 14 - xSum / weight * scale));
  const y0 = Math.min(27 - bottom * scale, Math.max(1 - top * scale, 14 - ySum / weight * scale));
  const pixels = new Float32Array(28 * 28);
  for (let y = 0; y < 224; y++) {
    const sy = Math.floor(((y + .5) / 8 - y0) / scale);
    if (sy < top || sy >= bottom) continue;
    for (let x = 0; x < 224; x++) {
      const sx = Math.floor(((x + .5) / 8 - x0) / scale);
      if (sx < left || sx >= right) continue;
      pixels[(y >> 3) * 28 + (x >> 3)] += rgba[(sy * size + sx) * 4 + 3] / (255 * 64);
    }
  }
  return pixels;
}

export function drawing(onChange) {
  const pad = document.querySelector("#pad");
  const ctx = pad.getContext("2d");
  const ink = document.createElement("canvas");
  ink.width = ink.height = 448;
  const surface = ink.getContext("2d", { willReadFrequently: true });
  const guide = document.querySelector(".guide");
  const cursor = document.querySelector(".cursor");
  const draw = document.querySelector("#draw");
  const pixels = document.querySelector("#pixels");
  const clear = document.querySelector("#clear");
  const undo = document.querySelector("#undo-stroke");
  const examples = document.querySelector("#examples");
  const size = pad.width;
  const strokes = [];
  let example = null;
  let pointer = null;
  let showPixels = false;
  let image = null;
  let frame = null;

  function paint() {
    ctx.clearRect(0, 0, size, size);
    guide.hidden = !!image;
    if (!image) return;
    if (showPixels) {
      const cell = size / 28;
      image.forEach((v, i) => {
        if (v === 0) return;
        ctx.fillStyle = "rgba(248,246,241," + v + ")";
        ctx.fillRect((i % 28) * cell + 1, Math.floor(i / 28) * cell + 1, cell - 2, cell - 2);
      });
    } else {
      ctx.drawImage(ink, 0, 0, size, size);
    }
  }

  function view(pixelView) {
    showPixels = pixelView;
    draw.setAttribute("aria-pressed", String(!showPixels));
    pixels.setAttribute("aria-pressed", String(showPixels));
    document.querySelector(".resolution").hidden = !showPixels;
    paint();
  }

  function render() {
    frame = null;
    surface.clearRect(0, 0, ink.width, ink.height);
    surface.save();
    surface.scale(ink.width / 100, ink.height / 100);
    surface.lineWidth = 8;
    surface.lineCap = surface.lineJoin = "round";
    surface.strokeStyle = "#f3f1ed";
    for (const stroke of strokes) surface.stroke(stroke);
    surface.restore();
    image = strokes.length ? normalize(surface) : null;
    clear.disabled = !strokes.length;
    undo.disabled = !strokes.length || example !== null;
    for (const button of examples.children) {
      button.setAttribute("aria-pressed", String(Number(button.textContent) === example));
    }
    paint();
    onChange(image);
  }

  function schedule() {
    if (frame === null) frame = requestAnimationFrame(render);
  }

  function select(index) {
    if (pointer !== null) return;
    example = index;
    strokes.length = 0;
    if (index !== null) strokes.push(new Path2D(samples[index]));
    schedule();
  }

  function takeBack() {
    if (pointer !== null || example !== null) return;
    strokes.pop();
    schedule();
  }

  function position(event) {
    const box = pad.getBoundingClientRect();
    const x = 100 * (event.clientX - box.left) / box.width;
    const y = 100 * (event.clientY - box.top) / box.height;
    if (event.pointerType !== "touch") {
      cursor.hidden = x < 0 || y < 0 || x > 100 || y > 100;
      cursor.style.left = x + "%";
      cursor.style.top = y + "%";
    }
    return [x, y];
  }

  pad.addEventListener("pointerdown", event => {
    if (pointer !== null || event.button !== 0) return;
    pointer = event.pointerId;
    pad.setPointerCapture(pointer);
    if (showPixels) view(false);
    if (example !== null) {
      example = null;
      strokes.length = 0;
    }
    const [x, y] = position(event);
    const stroke = new Path2D();
    stroke.moveTo(x, y);
    stroke.lineTo(x + .001, y);
    strokes.push(stroke);
    schedule();
  });

  pad.addEventListener("pointermove", event => {
    if (pointer === null) { position(event); return; }
    if (pointer !== event.pointerId) return;
    const batch = event.getCoalescedEvents?.();
    for (const point of batch?.length ? batch : [event]) strokes.at(-1).lineTo(...position(point));
    schedule();
  });

  function stop(event) {
    if (pointer !== event.pointerId) return;
    if (event.type === "pointerup") strokes.at(-1).lineTo(...position(event));
    pointer = null;
    cursor.hidden = true;
    schedule();
  }

  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) pad.addEventListener(type, stop);
  pad.addEventListener("pointerleave", () => { cursor.hidden = true; });
  // Don't let a quick stroke trigger native fling handling, which can
  // consume the next tap on clear or undo even with touch-action: none.
  pad.addEventListener("touchstart", event => event.preventDefault(), { passive: false });
  pad.addEventListener("contextmenu", event => event.preventDefault());
  draw.onclick = () => view(false);
  pixels.onclick = () => view(true);
  clear.onclick = () => { select(null); view(false); };
  undo.onclick = takeBack;
  document.addEventListener("keydown", event => {
    if (document.querySelector("dialog[open]") || event.altKey || event.shiftKey) return;
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
      event.preventDefault();
      takeBack();
    } else if (!event.metaKey && !event.ctrlKey && /^[0-9]$/.test(event.key)) {
      select(Number(event.key));
    }
  });
  for (let n = 0; n < samples.length; n++) {
    const button = document.createElement("button");
    button.textContent = n;
    button.setAttribute("aria-label", "Try " + n);
    button.onclick = () => select(n);
    examples.append(button);
  }
  select(6);
}
