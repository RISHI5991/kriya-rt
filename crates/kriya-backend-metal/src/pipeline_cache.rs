//! Metal Compute Pipeline State Cache and Function-Constant Specialization.

include!(concat!(env!("OUT_DIR"), "/embedded_shaders.rs"));

use crate::encoder::MetalError;
use kriya_core::descriptor::{
    ActivationVariant, ChannelMixerDescriptor, ModelArchDescriptor, NormVariant,
    SequenceMixerDescriptor,
};
use metal::*;
use std::collections::HashMap;
use std::path::Path;

/// Compile-time configuration for Metal Function Constants specialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PipelineConstantsConfig {
    pub has_qkv_bias: bool,
    pub activation_variant: u32,
    pub head_dim: u32,
    pub gqa_ratio: u32,
    pub apply_qk_norm: bool,
    pub has_logit_softcap: bool,
    pub zero_centered: bool,
}

impl PipelineConstantsConfig {
    pub fn from_descriptor(desc: &ModelArchDescriptor) -> Self {
        let mut cfg = Self::default();
        let attn_layer = desc
            .layers
            .iter()
            .find(|l| {
                matches!(
                    l.seq_mixer,
                    SequenceMixerDescriptor::GroupedQueryAttention { .. }
                )
            })
            .or_else(|| desc.layers.first());

        if let Some(layer) = attn_layer {
            if let SequenceMixerDescriptor::GroupedQueryAttention {
                num_q_heads,
                num_kv_heads,
                head_dim,
                qk_norm,
                qkv_bias,
                attn_logit_softcap,
                ..
            } = layer.seq_mixer
            {
                cfg.has_qkv_bias = qkv_bias;
                cfg.head_dim = head_dim;
                cfg.gqa_ratio = (num_q_heads / num_kv_heads.max(1)).max(1);
                cfg.apply_qk_norm = qk_norm.is_some();
                cfg.has_logit_softcap = attn_logit_softcap.is_some();
            }
            if let NormVariant::RmsNorm {
                zero_centered_unit_offset,
                ..
            } = layer.attn_norm
            {
                cfg.zero_centered = zero_centered_unit_offset;
            }
        }

        let mlp_layer = desc
            .layers
            .iter()
            .find(|l| matches!(l.channel_mixer, ChannelMixerDescriptor::DenseMlp { .. }))
            .or_else(|| desc.layers.first());
        if let Some(layer) = mlp_layer
            && let ChannelMixerDescriptor::DenseMlp { activation, .. } = layer.channel_mixer
        {
            cfg.activation_variant = match activation {
                ActivationVariant::SwiGLU => 0,
                ActivationVariant::GeGLU => 1,
                ActivationVariant::ReLU => 2,
            };
        }
        cfg
    }

    pub fn to_constant_values(&self) -> FunctionConstantValues {
        let cv = FunctionConstantValues::new();
        cv.set_constant_value_at_index(
            &self.has_qkv_bias as *const bool as *const _,
            MTLDataType::Bool,
            0,
        );
        cv.set_constant_value_at_index(
            &self.activation_variant as *const u32 as *const _,
            MTLDataType::UInt,
            1,
        );
        cv.set_constant_value_at_index(
            &self.head_dim as *const u32 as *const _,
            MTLDataType::UInt,
            2,
        );
        cv.set_constant_value_at_index(
            &self.gqa_ratio as *const u32 as *const _,
            MTLDataType::UInt,
            3,
        );
        cv.set_constant_value_at_index(
            &self.apply_qk_norm as *const bool as *const _,
            MTLDataType::Bool,
            4,
        );
        cv.set_constant_value_at_index(
            &self.has_logit_softcap as *const bool as *const _,
            MTLDataType::Bool,
            5,
        );
        cv.set_constant_value_at_index(
            &self.zero_centered as *const bool as *const _,
            MTLDataType::Bool,
            6,
        );
        cv
    }

    pub fn cache_suffix(&self) -> String {
        format!(
            "#b{}#a{}#h{}#g{}#qn{}#sc{}#zc{}",
            u8::from(self.has_qkv_bias),
            self.activation_variant,
            self.head_dim,
            self.gqa_ratio,
            u8::from(self.apply_qk_norm),
            u8::from(self.has_logit_softcap),
            u8::from(self.zero_centered)
        )
    }
}

/// Pipeline state cache mapping kernel names to compiled `MTLComputePipelineState`.
pub struct MetalPipelineCache {
    device: Device,
    libraries: Vec<Library>,
    pipelines: HashMap<String, ComputePipelineState>,
    fast_default_pipelines: HashMap<String, ComputePipelineState>,
    default_constants: PipelineConstantsConfig,
    default_cache_suffix: String,
}

impl MetalPipelineCache {
    pub fn set_default_constants(&mut self, constants: PipelineConstantsConfig) {
        if self.default_constants != constants {
            self.default_constants = constants;
            self.default_cache_suffix = constants.cache_suffix();
            self.fast_default_pipelines.clear();
        }
    }

    pub fn from_shader_dir<P: AsRef<Path>>(
        device: Device,
        shader_dir: P,
    ) -> Result<Self, MetalError> {
        let dir = shader_dir.as_ref();
        let options = CompileOptions::new();
        let mut libraries = Vec::new();
        let shader_files = [
            "q4_gemm_and_moe.metal",
            "paged_gqa_and_deltanet.metal",
            "transformer_glue.metal",
        ];

        for file in &shader_files {
            let mut path = dir.join(file);
            if !path.exists() {
                let alt = Path::new("kernels/metal").join(file);
                if alt.exists() {
                    path = alt;
                } else {
                    let alt2 = Path::new("../../kernels/metal").join(file);
                    if alt2.exists() {
                        path = alt2;
                    }
                }
            }

            let src = if path.exists() {
                std::fs::read_to_string(&path).map_err(|e| {
                    MetalError::ShaderError(format!(
                        "Shader file '{}' not found: {}",
                        path.display(),
                        e
                    ))
                })?
            } else {
                // Fall back to embedded shader source (from build.rs)
                match *file {
                    "q4_gemm_and_moe.metal" => Q4_GEMM_AND_MOE_METAL,
                    "paged_gqa_and_deltanet.metal" => PAGED_GQA_AND_DELTANET_METAL,
                    "transformer_glue.metal" => TRANSFORMER_GLUE_METAL,
                    _ => {
                        return Err(MetalError::ShaderError(format!(
                            "No embedded shader for '{}'",
                            file
                        )));
                    }
                }
                .to_string()
            };
            let lib = device
                .new_library_with_source(&src, &options)
                .map_err(|e| {
                    MetalError::ShaderError(format!("Compilation failed for '{}': {}", file, e))
                })?;
            libraries.push(lib);
        }

        let default_constants = PipelineConstantsConfig::default();
        let default_cache_suffix = default_constants.cache_suffix();
        Ok(Self {
            device,
            libraries,
            pipelines: HashMap::new(),
            fast_default_pipelines: HashMap::new(),
            default_constants,
            default_cache_suffix,
        })
    }

    /// Compiles or fetches a specialized compute pipeline using Metal Function Constants.
    pub fn get_or_compile_specialized(
        &mut self,
        name: &str,
        constants: Option<&metal::FunctionConstantValuesRef>,
        cache_key: &str,
    ) -> Result<ComputePipelineState, MetalError> {
        if let Some(pso) = self.pipelines.get(cache_key) {
            return Ok(pso.clone());
        }

        let mut found_func = None;
        for lib in &self.libraries {
            if let Ok(func) = lib.get_function(name, constants.map(|c| c.to_owned())) {
                found_func = Some(func);
                break;
            }
        }

        let func = found_func.ok_or_else(|| {
            MetalError::ShaderError(format!(
                "Kernel '{name}' not found in any loaded Metal library (specialized key '{cache_key}')"
            ))
        })?;

        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| MetalError::PipelineError(cache_key.to_string(), e.to_string()))?;

        self.pipelines.insert(cache_key.to_string(), pso.clone());
        Ok(pso)
    }

    pub fn get_or_compile(&mut self, name: &str) -> Result<ComputePipelineState, MetalError> {
        if let Some(pso) = self.fast_default_pipelines.get(name) {
            return Ok(pso.clone());
        }
        let key = format!("{name}{}", self.default_cache_suffix);
        let pso = if let Some(cached) = self.pipelines.get(&key) {
            cached.clone()
        } else {
            let cv = self.default_constants.to_constant_values();
            if let Ok(specialized) = self.get_or_compile_specialized(name, Some(&cv), &key) {
                specialized
            } else {
                self.get_or_compile_specialized(name, None, name)?
            }
        };
        self.fast_default_pipelines
            .insert(name.to_string(), pso.clone());
        Ok(pso)
    }
}
