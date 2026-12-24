import { bindClassifier } from "./runtime.js";

async function file(name) {
  const response = await fetch(new URL(name, import.meta.url));
  if (!response.ok) throw new Error(name + " returned " + response.status);
  return response;
}

async function start() {
  const [wasm, model] = await Promise.all([file("onnxrt.wasm"), file("mnist-12.onnx")]);
  const [module, weights] = await Promise.all([
    WebAssembly.instantiateStreaming && wasm.headers.get("Content-Type") === "application/wasm"
      ? WebAssembly.instantiateStreaming(wasm)
      : wasm.arrayBuffer().then(data => WebAssembly.instantiate(data)),
    model.arrayBuffer()
  ]);
  const classify = bindClassifier(module.instance, new Uint8Array(weights));
  self.onmessage = ({ data }) => {
    const { digit, ms, scores } = classify(data.pixels);
    self.postMessage({ id: data.id, digit, ms, scores }, [scores.buffer]);
  };
  self.postMessage({ ready: true });
}

start().catch(error => {
  console.error(error);
  self.postMessage({ failed: true });
});
