# Build the Population player

Population estimates which starting hands the opponent could hold after the first betting round. It runs once per hand that reaches a playable flop. Its 72 [coefficients](weights.json) stay fixed. The model sees the public bets, the seat and G4's distribution over 169 starting hand types. It sees no private cards, board cards, identity or previous hands.

[The Rust implementation](../src/population.rs) adjusts G4's probabilities, keeps 10% of G4's original estimate and distributes each hand type's probability across its possible suit combinations. [The solver](../src/bot.rs) then removes hands blocked by the board and continues play. [The training example](../../population/README.md) shows how to reproduce the coefficients.

## Browser and benchmark

Both use the same three full-precision G4 networks and frozen coefficients. The browser plays heads-up with 20,000 chips per player and blinds of 50 and 100. For speed it uses [smaller betting trees and fewer solver iterations](../src/web.rs). That can change the input probabilities and the moves. The native match results do not establish the browser player's win rate.

## Rebuild

Use Python 3 and Rust with rustup. The published build used Rust 1.100.1. Run these commands at the repository root.

```sh
rustup target add wasm32-unknown-unknown
rustup component add rust-src
cd engine
cargo test --locked --lib --features population
python3 population/build.py
```

The tests check the Rust forecast against reference values from [the Python model](../../population/model.py) and verify the mapping to all 1,326 possible hands. The build script checks the coefficient and network hashes, compiles both WebAssembly variants and updates only Population in the [asset manifest](../../site/public/engine/manifest.json). The threaded build uses Cargo's experimental standard library rebuild option for shared memory. The single-threaded build works without cross-origin isolation.
