# Handwritten digit demo

[Open the live demo](https://spinualexandru.github.io/onnxrt-blood/). Draw with a mouse, touch or pen. The number keys select examples. Ctrl+Z or ⌘+Z undoes a stroke.

## What runs in the browser

1. [The drawing pad](../docs/demo/drawing.js) fits the ink into a 20-pixel box, centers the ink by mass and makes a 28 × 28 grayscale image. **Pixels** shows the values sent to the worker.
2. [A module worker](../docs/demo/worker.js) fetches [MNIST-12](../docs/demo/mnist-12.onnx) and the [compiled Blood runtime](../docs/demo/onnxrt.wasm) once. It keeps both buffers on the device. It runs one prediction at a time and skips superseded frames.
3. [The Blood entry point](src/digit.blood) opens the model from memory, builds a float32 tensor with shape `[1, 1, 28, 28]`, runs the same CPU session as the CLI, and applies softmax to the ten logits. Each call creates a fresh session. The timing includes this setup and excludes the initial download, drawing and rendering.

The demo expects the bundled model. It has no upload endpoint or external scripts. It needs a browser with WebAssembly SIMD and module worker support.

## Rebuild and check

GitHub Pages publishes `/docs` from `main`. All asset links are relative to the project path. The WebAssembly file is checked in so Pages can serve it directly. Rebuild it after changing Blood code. Use Blood 0.0.22, Clang with WebAssembly support and `wasm-ld` on your path. For a versioned linker, set `BLOOD_WASM_LD` to its absolute path.

```sh
blood pkg fetch
make web
uv run --no-project --python 3.12 --with playwright==1.66.1 python -m playwright install --only-shell chromium
make test-browser
```

The [browser tests](../tests/browser.py) route local page requests to the files in this checkout. They compare predictions with ONNX Runtime using the exact same input pixels. After publishing, `make test-pages` runs the browser tests against GitHub Pages and checks the downloaded model against the local file.

## Artwork

[The illustration](../docs/demo/brain.webp) was created with the built-in image generation tool and encoded as WebP. The moving signals and red paths are decorative. They do not represent measured neural activity. The [credits](../docs/demo/notices.txt) list the model and font sources.

<details>
<summary>Illustration prompt</summary>

Create a single compact illustration for a scientific computing site. A human brain viewed from the left side in strict profile, front at the left, isolated on flat pure black. A meticulous 19th-century medical wood engraving reprinted in ivory-white ink on black stock, with deep black carved shadows, strong white highlights across the top left, tactile fine crosshatching, stippling, and a subtle photocopied halftone. Clear bold silhouette, beautifully dimensional swirling folds, finely striped cerebellum and short brainstem. Luminous, graphical, dramatic. Monochrome only. No skull, body, text, labels, border, vignette, leader lines, light rays, glow, embellishments or additional objects. Landscape 4:3 composition. Center the complete brain and make it fill almost the whole frame with a narrow margin of solid black on all four sides. It must remain legible as a small web illustration.

</details>
