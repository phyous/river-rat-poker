// Load the same single-threaded solver and weights as the published playground.
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";

const asset = name => readFileSync(new URL("./public/engine/" + name, import.meta.url));
const versions = JSON.parse(asset("manifest.json")).versions;

export async function loadEngine(version, level = 0, seed = 7) {
  const files = versions[version];
  if (!files?.wasm) throw Error("Unknown version. Choose " + Object.keys(versions).join(", "));
  const read = key => gunzipSync(asset(key));
  const x = (await WebAssembly.instantiate(read(files.wasm), {})).instance.exports;
  const mem = () => new Uint8Array(x.memory.buffer);
  const put = bytes => {
    const p = x.alloc(Math.max(1, bytes.length));
    mem().set(bytes, p);
    return p;
  };
  for (const [index, name] of ["pre", "flop", "turn"].entries()) {
    const bytes = read(files[name]), p = put(bytes);
    x.net_load(index, p, bytes.length);
    x.dealloc(p, bytes.length);
  }
  x.ready(level, seed);
  for (const file of files.tables || []) {
    const bytes = read(file), p = put(bytes);
    x.table_load(p, bytes.length);
    x.dealloc(p, bytes.length);
  }
  return { x, put, mem };
}
