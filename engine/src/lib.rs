#![cfg_attr(all(target_arch = "wasm32", target_feature = "atomics"), feature(stdarch_wasm_atomic_wait))]
pub mod blas;
pub mod bot;
pub mod cards;
pub mod coarse;
pub mod feat;
#[cfg(feature = "native")]
pub mod ffi;
pub mod gen;
#[cfg(feature = "native")]
pub mod joint;
pub mod multi;
pub mod net;
pub mod opp;
pub mod pool;
#[cfg(feature = "population")]
mod population;
pub mod pre6;
pub mod ranges;
pub mod score;
pub mod solver;
pub mod terminal;
pub mod tree;
#[cfg(target_arch = "wasm32")]
pub mod web;
#[cfg(target_env = "musl")]
pub mod reuse;
#[cfg(target_env = "musl")]
#[global_allocator]
static ALLOC: reuse::Reuse = reuse::Reuse;
