"""Rebuild the two Population modules and update the browser asset manifest."""

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent
PUBLIC = ENGINE.parent / "site/public/engine"
TARGET = "wasm32-unknown-unknown"
WEIGHTS = "0f213695274ddc7eae678f1b86cf31f3d4652791e6a18fa7e5923736b4c4e0ee"
# Hash the uncompressed, full-precision networks read by the solver.
NETWORKS = {
    "pre": ("pre-49bec1ff33.gz", "7da0b2b2197f76b4d35844f98e51abc46f4ad3cf4ace5f6c370d04c802d5c4d5"),
    "flop": ("flop-d4087464aa.gz", "c58e5197af7589021afa8ae35a9cfc09e141a0ed2a2f8f9ecc7559ea30cc7cc0"),
    "turn": ("turn-02026088ca.gz", "d286058ce8f1043414fbcabd39aa9e89e220d668f8a1be593cef41a2482f65af"),
}


def check_inputs():
    raw = (HERE / "weights.json").read_bytes().strip()
    if len(json.loads(raw)) != 72 or hashlib.sha256(raw).hexdigest() != WEIGHTS:
        raise ValueError("Population coefficients differ from the evaluated model")
    for name, sha in NETWORKS.values():
        data = gzip.decompress((PUBLIC / name).read_bytes())
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"Unexpected network contents for {name}")


def compile_wasm(threaded):
    env = os.environ.copy()
    out = ENGINE / "target"
    args = ["cargo", "build", "--locked", "--release", "--target", TARGET,
            "--no-default-features", "--features", "population", "--lib"]
    features = "+simd128"
    flags = ["--remap-path-prefix=" + str(Path.home()) + "=/build",
             "--remap-path-prefix=" + str(ENGINE) + "=/engine"]
    if threaded:
        # Rust's shared-memory target requires an atomics-enabled stdlib.
        env["RUSTC_BOOTSTRAP"] = "1"
        out /= "threads"
        args += ["-Z", "build-std=std,panic_abort"]
        features += ",+atomics,+bulk-memory,+mutable-globals"
        for option in ["shared-memory", "import-memory", "initial-memory=67108864",
                       "max-memory=1073741824", "export=__wasm_init_tls",
                       "export=__tls_size", "export=__tls_align", "export=__stack_pointer"]:
            flags += ["-C", "link-arg=--" + option]
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(["-C", "target-feature=" + features] + flags)
    subprocess.run(args + ["--target-dir", str(out)], cwd=ENGINE, env=env, check=True)
    raw = (out / TARGET / "release/engine.wasm").read_bytes()
    if os.fsencode(Path.home()) + b"/" in raw or os.fsencode(ENGINE) in raw:
        raise ValueError("Unmapped build path in module")
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=6, mtime=0) as gz:
        gz.write(raw)
    return buf.getvalue()


def main():
    check_inputs()
    path = PUBLIC / "manifest.json"
    manifest = json.loads(path.read_text())
    version = {key: name for key, (name, _) in NETWORKS.items()}
    for key in ("wasm", "wasmt"):
        data = compile_wasm(key == "wasmt")
        version[key] = f"{key}-{hashlib.sha256(data).hexdigest()[:10]}.gz"
        (PUBLIC / version[key]).write_bytes(data)
    version["bytes"] = sum((PUBLIC / version[k]).stat().st_size for k in ("wasm", *NETWORKS))
    manifest["versions"]["population"] = version
    path.write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(version, indent=2))


if __name__ == "__main__":
    main()
