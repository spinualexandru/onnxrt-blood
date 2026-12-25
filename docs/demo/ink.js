// The static grain and the illustration share a reproducible ink pattern.
export function paperGrain() {
  let state = 314;
  function random() {
    state = Math.imul(1664525, state) + 1013904223 >>> 0;
    return state / 4294967296;
  }

  const tile = document.createElement("canvas");
  tile.width = tile.height = 192;
  const noise = tile.getContext("2d");
  const buffer = noise.createImageData(tile.width, tile.height);
  for (let i = 0; i < buffer.data.length; i += 4) {
    buffer.data[i] = buffer.data[i + 1] = buffer.data[i + 2] = random() > .5 ? 255 : 0;
    buffer.data[i + 3] = random() * 210;
  }
  noise.putImageData(buffer, 0, 0);
  document.body.style.setProperty("--grain", "url(" + tile.toDataURL() + ")");
  return random;
}

export function printEffects() {
  const random = paperGrain();
  const canvas = document.getElementById("signals");
  const g = canvas.getContext("2d");
  const paths = Array.from({ length: 720 }, () => ({
    u: random(), row: random() * 2 - 1, len: 1 + random() ** 3 * 14,
    intensity: .14 + random() ** 2 * .78, offset: random() * 2 - 1,
    red: random() < .32
  }));
  function render(progress = -1) {
    const { width, height } = canvas.getBoundingClientRect();
    if (!width) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = width * dpr;
      canvas.height = height * dpr;
    }
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, width, height);
    for (const point of paths) {
      const t = point.u;
      if (t > .27 && t < .73) continue;
      const flare = Math.max(0, 1 - 8 * Math.abs(progress - t));
      const edge = Math.min(t, 1 - t);
      const spread = .115 + edge * 1.1;
      const y = (.5 + spread * point.row * Math.abs(point.row) + point.offset * .035) * height;
      const alpha = Math.min(1, edge * 18, (.28 - edge) * 21);
      g.fillStyle = point.red || (t > .76 && point.row > .14) || flare > .5 ? "#ff163d" : "#e4e0db";
      g.globalAlpha = Math.min(1, point.intensity + flare) * alpha * (1 - .5 * Math.abs(point.row));
      g.fillRect(t * width + flare * 5, Math.round(y), point.len * (.85 + flare * .45), point.red ? 1.15 : .85);
    }
    g.globalAlpha = 1;
  }
  new ResizeObserver(() => render()).observe(canvas);
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  let running = false;
  return function pulse() {
    if (running || reduce.matches || !canvas.clientWidth) return;
    running = true;
    const start = performance.now();
    function step(now) {
      const elapsed = (now - start) / 400;
      render(elapsed * 1.25 - .125);
      if (elapsed < 1) requestAnimationFrame(step);
      else running = false;
    }
    requestAnimationFrame(step);
  };
}
