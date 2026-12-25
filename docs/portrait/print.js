// The only model input is planar RGB. All printing and comparison effects
// happen after inference and use the exact square that produced the mask.
export const size = 1024;
export const inks = {
  blood: "#ed1e43", orange: "#ff712d", citron: "#d0e739",
  lagoon: "#27c9be", violet: "#ac8bf9", paper: "#f4ede0"
};

function surface(side) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = side;
  return canvas.getContext("2d", { willReadFrequently: true });
}

const small = surface(256);
const full = surface(size);

export function snapshot(image, mirror) {
  const w = image.videoWidth || image.naturalWidth;
  const h = image.videoHeight || image.naturalHeight;
  const side = Math.min(w, h);
  full.fillStyle = "#fff";
  full.fillRect(0, 0, size, size);
  full.save();
  if (mirror) {
    full.translate(size, 0);
    full.scale(-1, 1);
  }
  full.drawImage(image, (w - side) / 2, (h - side) / 2, side, side, 0, 0, size, size);
  full.restore();
  small.imageSmoothingQuality = "high";
  small.drawImage(full.canvas, 0, 0, 256, 256);
  const bytes = small.getImageData(0, 0, 256, 256).data;
  const plane = 256 * 256;
  const pixels = new Float32Array(plane * 3);
  for (let i = 0; i < plane; i++) {
    pixels[i] = bytes[4 * i] / 255;
    pixels[i + plane] = bytes[4 * i + 1] / 255;
    pixels[i + 2 * plane] = bytes[4 * i + 2] / 255;
  }
  return { photo: full.getImageData(0, 0, size, size), pixels };
}

export function develop(photo, mask) {
  const matte = small.createImageData(256, 256);
  let foreground = 0;
  for (let i = 0; i < mask.length; i++) {
    const v = mask[i];
    matte.data[4 * i] = matte.data[4 * i + 1] = matte.data[4 * i + 2] = v * 255;
    matte.data[4 * i + 3] = 255;
    if (v >= .5) foreground++;
  }
  small.putImageData(matte, 0, 0);
  full.drawImage(small.canvas, 0, 0, size, size);
  return { photo, matte, alpha: full.getImageData(0, 0, size, size).data, foreground };
}

// Keep the paper and screen fixed between camera frames. A tilted dot
// screen and a slightly bowed line screen each cover the same tonal range.
let plate;
function screens() {
  const grain = new Uint8Array(size * size);
  const halftone = new Uint8Array(size * size);
  const etching = new Uint8Array(size * size);
  let seed = 6258;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = y * size + x;
      seed = Math.imul(1664525, seed) + 1013904223 >>> 0;
      grain[i] = seed >>> 24;
      const a = Math.cos(.55 * x + .21 * y);
      const b = Math.cos(.55 * y - .21 * x);
      halftone[i] = 127 + 63 * (a + b);
      etching[i] = 127 + 126 * Math.sin(.44 * x + .84 * y + 3.2 * Math.sin(.019 * x + .004 * y));
    }
  }
  return { grain, halftone, etching };
}

const clamp = x => Math.max(0, Math.min(1, x));
const pixels = new ImageData(size, size);

function print(frame, { style, ink, exposure }) {
  plate ??= screens();
  const { grain, halftone, etching } = plate;
  const { photo, alpha } = frame;
  const src = photo.data;
  const dst = pixels.data;
  const spot = inks[ink].slice(1).match(/../g).map(hex => parseInt(hex, 16));
  const white = [249, 242, 222], dark = [14, 12, 14];
  const screen = style === "etching" ? etching : halftone;

  for (let i = 0; i < grain.length; i++) {
    const j = i * 4;
    const grit = grain[i] - 127;
    const x = i % size;
    const y = Math.floor(i / size);
    let r, g, b;
    if (alpha[j] > 115 + grit * .16) {
      // Extra weight on saturated reds keeps the character's highlights.
      const tone = .45 * src[j] + .44 * src[j + 1] + .11 * src[j + 2] + exposure * 1.65;
      const value = (tone - 100) * 1.28 + 122 + grit * .12;
      const light = style === "stencil" ? clamp((value - 166) / 6) : clamp((value - screen[i]) / 34 + .5);
      const tint = style === "stencil" ? clamp((value - 73) / 6) : clamp((value - 50) / 75) * .17;
      r = dark[0] + (white[0] - dark[0]) * light + (spot[0] - dark[0]) * tint * (1 - light);
      g = dark[1] + (white[1] - dark[1]) * light + (spot[1] - dark[1]) * tint * (1 - light);
      b = dark[2] + (white[2] - dark[2]) * light + (spot[2] - dark[2]) * tint * (1 - light);
    } else {
      // Slight misregistration around the actual inferred silhouette.
      const shadow = x > 14 && y > 10 && alpha[j - 4 * (10 * size + 14)] > 125;
      const edge = x < size - 7 && y < size - 5 && alpha[j + 4 * (5 * size + 7)] > 125;
      const paper = edge ? white : shadow ? dark : spot;
      const wash = !edge && !shadow && halftone[i] > 236 ? .82 : 1;
      r = paper[0] * wash;
      g = paper[1] * wash;
      b = paper[2] * wash;
    }
    const noise = grit * .14 + (grain[i] === 255 ? 82 : 0);
    dst[j] = r + noise;
    dst[j + 1] = g + noise;
    dst[j + 2] = b + noise;
    dst[j + 3] = 255;
  }
  return pixels;
}

export function render(ctx, frame, settings) {
  if (settings.view === "print") {
    ctx.putImageData(print(frame, settings), 0, 0);
  } else if (settings.view === "cutout") {
    pixels.data.set(frame.photo.data);
    // Discard faint background specks, keeping a soft transition at the
    // silhouette. The mask tab still exposes the unmodified probabilities.
    for (let i = 0; i < pixels.data.length; i += 4) {
      const a = clamp((frame.alpha[i] - 95) / 132);
      pixels.data[i + 3] = 255 * a * a * (3 - 2 * a);
    }
    ctx.putImageData(pixels, 0, 0);
  } else {
    small.putImageData(frame.matte, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(small.canvas, 0, 0, size, size);
  }
}
