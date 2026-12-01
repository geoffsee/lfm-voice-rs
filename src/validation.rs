//! Development-only numerical admission hooks. Not needed for synthesis.
pub use crate::codec::{Codec, Ring, istft};
pub use crate::model::{Model, sample_audio};
pub use crate::ops::{norm, permutation, rope};
pub use crate::trunk::Cache;
/// Columns `start..end` of a 2-D array.
pub fn slice_cols(x: &mlx_rs::Array, start: i32, end: i32) -> mlx_rs::Array {
    crate::ops::slice(x, 1, start, end).expect("slice")
}
