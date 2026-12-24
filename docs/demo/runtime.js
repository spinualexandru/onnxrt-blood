// The module has no imports. Keep the model and the two tensor buffers in
// its linear memory. Blood can grow that memory during a call, detaching
// existing JavaScript views, so acquire the output view after each return.
export function bindClassifier(instance, model) {
  const wasm = instance.exports;
  wasm.__wasm_call_ctors?.();
  const reserve = bytes => {
    const ptr = wasm.blood_alloc(bytes, 16) >>> 0;
    if (!ptr) throw new Error("WebAssembly allocation failed");
    return ptr;
  };
  const weights = reserve(model.byteLength);
  const input = reserve(784 * 4);
  const output = reserve(10 * 4);
  new Uint8Array(wasm.memory.buffer, weights, model.byteLength).set(model);

  return pixels => {
    if (!(pixels instanceof Float32Array) || pixels.length !== 784) throw new Error("Expected 28 × 28 pixels");
    new Float32Array(wasm.memory.buffer, input, 784).set(pixels);
    const start = performance.now();
    const digit = wasm.classify(weights, model.byteLength, input, 784, output, 10);
    const ms = performance.now() - start;
    const scores = new Float32Array(wasm.memory.buffer, output, 10).slice();
    if (digit < 0 || digit > 9 || !scores.every(Number.isFinite) || !(scores[digit] > 0)) {
      throw new Error("Blood inference failed (" + digit + ")");
    }
    return { digit, ms, scores };
  };
}
