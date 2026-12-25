import { bindModel } from "./runtime.js?v=2";

async function file(name) {
  const response = await fetch(new URL(name, import.meta.url));
  if (!response.ok) throw new Error(name + " returned " + response.status);
  return response;
}

async function start() {
  const portrait = new URL(self.location.href).searchParams.has("portrait");
  const [wasm, model] = await Promise.all([file("onnxrt.wasm?v=2"), file(portrait ? "selfie.onnx" : "mnist-12.onnx")]);
  const [module, weights] = await Promise.all([
    WebAssembly.instantiateStreaming && wasm.headers.get("Content-Type") === "application/wasm"
      ? WebAssembly.instantiateStreaming(wasm)
      : wasm.arrayBuffer().then(data => WebAssembly.instantiate(data)),
    model.arrayBuffer()
  ]);
  const run = bindModel(module.instance, new Uint8Array(weights), portrait);
  self.onmessage = ({ data }) => {
    const result = run(data.pixels);
    self.postMessage({ id: data.id, ...result }, [(result.mask ?? result.scores).buffer]);
  };
  self.postMessage({ ready: true });
}

start().catch(error => {
  console.error(error);
  self.postMessage({ failed: true });
});
