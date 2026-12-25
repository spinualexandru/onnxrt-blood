// The module has no imports. Keep the model and the two tensor buffers in
// its linear memory. Blood can grow that memory during a call, detaching
// existing JavaScript views, so acquire the output view after each return.
export function bindModel(instance, model, portrait) {
  const wasm = instance.exports;
  wasm.__wasm_call_ctors?.();
  const inputs = portrait ? 3 * 256 * 256 : 784;
  const outputs = portrait ? 256 * 256 : 10;
  const run = portrait ? wasm.segment : wasm.classify;
  if (!run) throw new Error("Missing Blood entry point");
  const reserve = bytes => {
    const ptr = wasm.blood_alloc(bytes, 16) >>> 0;
    if (!ptr) throw new Error("WebAssembly allocation failed");
    return ptr;
  };
  const weights = reserve(model.byteLength);
  const input = reserve(inputs * 4);
  const output = reserve(outputs * 4);
  new Uint8Array(wasm.memory.buffer, weights, model.byteLength).set(model);

  return pixels => {
    if (!(pixels instanceof Float32Array) || pixels.length !== inputs) throw new Error("Incorrect tensor size");
    new Float32Array(wasm.memory.buffer, input, inputs).set(pixels);
    const start = performance.now();
    const result = run(weights, model.byteLength, input, inputs, output, outputs);
    const ms = performance.now() - start;
    const scores = new Float32Array(wasm.memory.buffer, output, outputs).slice();
    if (result < 0 || !scores.every(Number.isFinite) || (!portrait && !(scores[result] > 0))) {
      throw new Error("Blood inference failed (" + result + ")");
    }
    return portrait ? { mask: scores, ms } : { digit: result, ms, scores };
  };
}
