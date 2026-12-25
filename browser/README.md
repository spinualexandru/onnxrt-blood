# Browser demos

[Watch both demos in 36 seconds](https://spinualexandru.github.io/onnxrt-blood/watch/). The video uses captures from the live pages, including the changing digit scores, the portrait mask and the three exported prints. The edit adds titles, pointer highlights and an original instrumental track generated with Sound.

## Portrait Press

[Open Portrait Press](https://spinualexandru.github.io/onnxrt-blood/portrait/). Start with the Blood character or center your head and shoulders in a photo. Camera access starts only on request. **Freeze** keeps the displayed frame and stops the camera. Leaving the tab stops it too.

Drag the divider to compare the original with the selected output. The PNG always contains the entire result.

- **Print** applies a halftone, etching or stencil to the subject on a colored background. Ink and exposure are adjustable without running the network again.
- **Cutout** uses the mask as alpha, softening the edge and suppressing low-confidence specks. Fine details like hair and gaps around accessories can be missed.
- **Mask** shows the network's full 256 × 256 probability map, with white representing the foreground. Saving it converts probabilities to 8-bit grayscale.

The [image code](../docs/portrait/print.js) crops to a centered square and prepares planar RGB values between zero and one. A [worker](../docs/demo/worker.js) sends that input to the [Blood entry point](src/portrait.blood), which runs the bundled [ONNX model](../docs/demo/selfie.onnx) on a float32 tensor of shape `[1, 3, 256, 256]`. The timer includes opening the session and running inference. Canvas handles the print effects. Each camera result is paired with its own source frame.

The model is an ONNX conversion of Google's [MediaPipe Selfie Segmentation](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Selfie%20Segmentation.pdf) square model. To reproduce it from the pinned TFLite file, run the [fixture generator](../tests/portrait_model.py) from the project root.

```sh
uv run --no-project --python 3.12 --with-requirements tests/requirements.txt --with tflite==2.18.0 python tests/portrait_model.py
```

## Handwritten digits

[Open the live demo](https://spinualexandru.github.io/onnxrt-blood/). Draw with a mouse, touch or pen. The number keys select examples. Ctrl+Z or ⌘+Z undoes a stroke.

1. [The drawing pad](../docs/demo/drawing.js) fits the ink into a 20-pixel box, centers the ink by mass and makes a 28 × 28 grayscale image. **Pixels** shows the values sent to the worker.
2. [A module worker](../docs/demo/worker.js) fetches [MNIST-12](../docs/demo/mnist-12.onnx) and the [compiled Blood runtime](../docs/demo/onnxrt.wasm) once. It keeps both buffers on the device. It runs one prediction at a time and skips superseded frames.
3. [The Blood entry point](src/digit.blood) opens the model from memory, builds a float32 tensor with shape `[1, 1, 28, 28]`, runs the same CPU session as the CLI, and applies softmax to the ten logits. Each call creates a fresh session. The timing includes this setup and excludes the initial download, drawing and rendering.

Both demos use the same WebAssembly runtime. Each fetches only its own model. They need a browser with WebAssembly SIMD and module worker support. Neither has an upload endpoint or external scripts.

## Rebuild and check

GitHub Pages publishes `/docs` from `main`. All asset links are relative to the project path. The WebAssembly file is checked in so Pages can serve it directly. Rebuild it after changing Blood code. Use Blood 0.0.22, Clang with WebAssembly support and `wasm-ld` on your path. For a versioned linker, set `BLOOD_WASM_LD` to its absolute path.

```sh
blood pkg fetch
make web
uv run --no-project --python 3.12 --with playwright==1.66.1 python -m playwright install --only-shell chromium
make test-browser
```

The [browser tests](../tests/browser.py) route local page requests to the files in this checkout. They compare both predictions with ONNX Runtime using the exact same input pixels. Camera tests use a generated video stream. After publishing, `make test-pages` checks the public site.

## Artwork

[The Blood character](../docs/portrait/blood.webp) was adapted from a supplied reference with the built-in image generation tool and encoded as WebP. The sample contains the original background. The browser generates the foreground mask each time.

<details>
<summary>Portrait prompt</summary>

Use the reference image as the exact facial identity. Create a gorgeous, playful “Blood” version of this little glossy black oval guy. A square color portrait photograph of the character on a sunlit rooftop in a city. The character is a tangible premium 3D vinyl toy mascot, with an adult-proportioned head-and-shoulders portrait silhouette filling the image, looking slightly down toward the viewer's right. Head is now a single plump glossy blood-red droplet with a softly pointed short curved peak at the top, like a teardrop, rounded black-cherry shaded edges, vivid crimson enamel center, bright white arc of reflected light on upper left and thin rim light on both sides. Faithfully keep the reference's exact endearingly awkward quiet expression. Two simple straight thick creamy-white stick eyebrows, tilted parallel down to right. Two big ivory oval eyes with flattened bottoms, round inky black pupils looking down to the right, two white glints in each pupil. Tiny delicate curved ivory smile. No nose, no ears, no hair, no human skin, no cheek marks. Simple and iconic. No blood splashes or gore. The droplet head sits directly over a white crewneck shirt and retro black leather biker jacket, chrome zips and cool detailed lapels. Big brushed silver vintage DJ headphone earcups sit on either side of the droplet head like the sides of headphones, connecting behind the head, not obscuring the silhouette of the tip. Editorial record cover photograph, warm side sunlight, real aqua-blue sky and a warm, hazy peach city skyline with a rooftop water tower behind him, softly out of focus. Strong contrast and dimensional bright highlights. Compose as a tight portrait with the clear silhouette of one head centered, full droplet tip about 7% from the top of the frame, eyes at ~42%, bottom of chin about 65%, shoulders spanning image width below. Photoreal materials with his minimal graphic face staying true to the reference. No person, lettering, badges, watermark, UI, text, frame or border.

</details>

[The illustration](../docs/demo/brain.webp) was created with the built-in image generation tool and encoded as WebP. The moving signals and red paths are decorative. They do not represent measured neural activity. The [credits](../docs/demo/notices.txt) list the model and font sources.

<details>
<summary>Illustration prompt</summary>

Create a single compact illustration for a scientific computing site. A human brain viewed from the left side in strict profile, front at the left, isolated on flat pure black. A meticulous 19th-century medical wood engraving reprinted in ivory-white ink on black stock, with deep black carved shadows, strong white highlights across the top left, tactile fine crosshatching, stippling, and a subtle photocopied halftone. Clear bold silhouette, beautifully dimensional swirling folds, finely striped cerebellum and short brainstem. Luminous, graphical, dramatic. Monochrome only. No skull, body, text, labels, border, vignette, leader lines, light rays, glow, embellishments or additional objects. Landscape 4:3 composition. Center the complete brain and make it fill almost the whole frame with a narrow margin of solid black on all four sides. It must remain legible as a small web illustration.

</details>
