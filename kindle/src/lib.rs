#![warn(trivial_numeric_casts, unused_extern_crates)]

//! Dreamer learning with causal feature prediction and native visual perception.
//!
//! One shared learner can collect independent environments through batched
//! LeVJEPA inference with independent per-stream histories.
//! Environment types, configuration, metrics and encoder boundaries stay explicit.

pub mod dreamer;
pub mod env;
pub mod vision;

pub use dreamer::{
    ActionComponent, ActionIndices, ActionMode, ActionSpec, ActionValue, BehaviorMetrics,
    DreamerAgent, DreamerConfig, DreamerCore, FeatureVectorAgent, FrameFlags, LearnReport,
    LearnTiming, LossScales, ModelProvenance, ModelSize, ObservationKind, Reward,
    VectorDreamerAgent, WorldMetrics, symlog_bin_centers,
};
pub use env::{Environment, RgbFrame, Transition};

/// GPU adapter metadata recorded with measured runs.
#[derive(Clone, Debug, serde::Serialize)]
pub struct GpuDeviceInfo {
    pub device_name: String,
    pub driver_name: String,
    pub driver_info: String,
    pub is_software_emulated: bool,
    pub requested_device_id: Option<String>,
}

/// Backend estimates across device-local heaps, not physically free or peak VRAM.
/// A zero budget means that the backend does not support this query.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct GpuMemoryBudget {
    pub usage_bytes: u64,
    pub budget_bytes: u64,
}

/// Initialize the GPU selected by Meganeura's explicit environment options.
///
/// In particular, `MEGANEURA_DEVICE_ID` selects a backend-reported numeric
/// device ID when more than one Vulkan adapter is present. With no override,
/// this retains Blade's default-adapter behavior.
pub fn init_gpu_context() -> Result<blade_graphics::Context, blade_graphics::NotSupportedError> {
    meganeura::init_gpu_context_with(meganeura::GpuOptions::from_env())
}

fn gpu_device_info(information: &blade_graphics::DeviceInformation) -> GpuDeviceInfo {
    GpuDeviceInfo {
        device_name: information.device_name.clone(),
        driver_name: information.driver_name.clone(),
        driver_info: information.driver_info.clone(),
        is_software_emulated: information.is_software_emulated,
        requested_device_id: std::env::var("MEGANEURA_DEVICE_ID").ok(),
    }
}
