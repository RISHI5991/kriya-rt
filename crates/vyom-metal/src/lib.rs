//! Vyom Metal Backend — Framework-Free Metal 4 Command Buffer Encoder.

#[cfg(target_os = "macos")]
pub mod dflash2;
#[cfg(target_os = "macos")]
pub mod encoder;
#[cfg(target_os = "macos")]
pub mod layer_streamer;
#[cfg(target_os = "macos")]
pub mod pipeline_cache;
