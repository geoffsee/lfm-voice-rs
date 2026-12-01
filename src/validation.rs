//! Development-only numerical admission hooks.
pub use crate::codec::{Codec, Ring, istft};
pub use crate::model::Model;
pub use crate::ops::{head_norm, inv_freq, norm, rope, rope_tables};
pub use crate::sampling::{argmax, penalized, sample_with};
pub use crate::trunk::Cache;
