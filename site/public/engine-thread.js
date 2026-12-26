// A helper thread: same module, same memory, its own stack. It sleeps inside worker_loop until there is work.
onmessage = async ({ data: { module, memory, sp, tls } }) => {
  const x = (await WebAssembly.instantiate(module, { env: { memory } })).exports;
  x.__stack_pointer.value = sp; if (x.__tls_size.value) x.__wasm_init_tls(tls);
  postMessage("ready"); x.worker_loop();
};
