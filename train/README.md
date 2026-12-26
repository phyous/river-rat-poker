# Training the value networks

River Rat solves the current betting round. Small neural networks estimate what each hand can earn in later rounds. They start with the value of going straight to showdown and learn how future betting changes it.

Training works backward from the final round, the river. [Self-play](forge.py) generates situations for both players. The [GPU solver](gpu_solve.py) and [data collector](harvest.py) reuse each board across several pots and save multiple possible endings of each round. [The trainer](train2.py) fits a [network](net.py) to those values. The [preflop trainer](prenet.py) averages over all 22,100 possible three-card flops, grouping equivalent suit arrangements.

These are the core training scripts for Apple silicon, Python 3.12–3.13 and [MLX](https://github.com/ml-explore/mlx). [The Python bridge](rr.py) loads the native Rust library via `RR_LIB`. Build it from the repository root with `cargo build --manifest-path engine/Cargo.toml --release --lib` and set `RR_LIB` to the absolute path of `engine/target/release/libengine.dylib`.

The large self-play datasets and intermediate checkpoints are excluded from this release. For a complete local experiment with included data, [refit the Population model](../population/README.md) using Python and NumPy.
