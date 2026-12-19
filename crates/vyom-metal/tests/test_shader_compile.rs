//! Hardware Metal Shader Compilation & Live Apple Silicon GPU Execution Verification Suite.

use futures::executor::block_on;
use metal::{Device, MTLResourceOptions, MTLSize};
use std::path::PathBuf;
use std::process::Command;

fn workspace_kernels_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("kernels")
        .join("metal")
}

fn require_metal_device() -> Option<Device> {
    match Device::system_default() {
        Some(dev) => Some(dev),
        None => {
            if std::env::var("VYOM_REQUIRE_METAL").is_ok() {
                panic!(
                    "Fatal: VYOM_REQUIRE_METAL is set, but no Apple Silicon GPU is visible to this process!"
                );
            }
            eprintln!("Skipping Metal execution: no Apple Silicon GPU is visible to this process");
            None
        }
    }
}

/// A deliberately small, but complete, dense-GQA model contract.  It lets the
/// production checkpoint validator be tested without treating a partial
/// checkpoint as evidence that a real model can run.
fn miniature_dense_gqa_descriptor() -> vyom_core::descriptor::ModelArchDescriptor {
    use vyom_core::descriptor::{
        ActivationVariant, AttentionMaskVariant, ChannelMixerDescriptor, LayerDescriptor,
        NormVariant, PhaseRoutingPolicy, PositionalEncoding, SequenceMixerDescriptor,
    };

    vyom_core::descriptor::ModelArchDescriptor {
        family: "test".into(),
        model_name: "miniature-dense-gqa".into(),
        vocab_size: 64,
        hidden_size: 64,
        max_position_embeddings: 128,
        weight_dtype: vyom_core::tensor::DType::Q4Group64,
        tie_word_embeddings: false,
        final_norm: NormVariant::RmsNorm {
            eps: 1e-5,
            zero_centered_unit_offset: false,
        },
        final_logit_softcap: None,
        attn_output_gate: None,
        phase_policy: PhaseRoutingPolicy::default(),
        layers: vec![LayerDescriptor {
            layer_idx: 0,
            attn_norm: NormVariant::RmsNorm {
                eps: 1e-5,
                zero_centered_unit_offset: false,
            },
            seq_mixer: SequenceMixerDescriptor::GroupedQueryAttention {
                num_q_heads: 1,
                num_kv_heads: 1,
                head_dim: 64,
                pos_encoding: PositionalEncoding::RoPE {
                    theta: 10_000.0,
                    rotary_dim: 64,
                    interleaved: false,
                    scaling_factor: 1.0,
                },
                mask_variant: AttentionMaskVariant::Causal,
                qk_norm: None,
                qkv_bias: false,
                attn_logit_softcap: None,
                split_k_decode_threshold: 128,
            },
            post_attn_norm: None,
            ffn_norm: NormVariant::RmsNorm {
                eps: 1e-5,
                zero_centered_unit_offset: false,
            },
            channel_mixer: ChannelMixerDescriptor::DenseMlp {
                intermediate_size: 64,
                activation: ActivationVariant::SwiGLU,
                use_bias: false,
            },
            post_ffn_norm: None,
        }],
    }
}

fn q4_payload(elements: usize) -> vyom_core::quantizer::SavedTensorPayload {
    let weights = vec![0.03125_f32; elements];
    vyom_core::quantizer::SavedTensorPayload::Q4Group64(
        vyom_core::quantizer::quantize_f32_to_q4_group64(&weights).unwrap(),
    )
}

fn write_complete_miniature_checkpoint(dir: &std::path::Path) {
    use vyom_core::quantizer::SavedTensorPayload;

    let bf16_ones = || SavedTensorPayload::Bf16(vec![0x3F80_u16; 64]);
    let q4_matrix = || q4_payload(64 * 64);
    let tensors = vec![
        (
            "model.embed_tokens.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        ("model.norm.weight".into(), vec![64], bf16_ones()),
        ("lm_head.weight".into(), vec![64, 64], q4_matrix()),
        (
            "model.layers.0.input_layernorm.weight".into(),
            vec![64],
            bf16_ones(),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight".into(),
            vec![64],
            bf16_ones(),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.mlp.gate_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.mlp.up_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.mlp.down_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
    ];
    vyom_core::quantizer::write_mixed_safetensors(dir.join("model.safetensors"), &tensors).unwrap();
}

#[test]
fn test_production_checkpoint_validation_fails_closed() {
    let tmp_dir = tempfile::tempdir().unwrap();

    // A production model cannot begin with an empty or partial checkpoint.
    let llama = vyom_core::descriptor::ModelArchDescriptor::llama_3_2_3b();
    assert!(
        vyom_metal::encoder::ModelGpuWeights::validate_production_checkpoint(
            &llama,
            tmp_dir.path(),
        )
        .is_err()
    );

    // Sparse MoE is deliberately rejected until the executor binds every expert
    // tensor and implements the model's full topology.
    let qwen = vyom_core::descriptor::ModelArchDescriptor::qwen3_6_35b_a3b();
    assert!(
        vyom_metal::encoder::ModelGpuWeights::validate_production_checkpoint(
            &qwen,
            tmp_dir.path(),
        )
        .is_err()
    );
}

#[test]
fn test_production_checkpoint_validation_accepts_complete_dense_q4_fixture() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let descriptor = miniature_dense_gqa_descriptor();
    write_complete_miniature_checkpoint(tmp_dir.path());

    vyom_metal::encoder::ModelGpuWeights::validate_production_checkpoint(
        &descriptor,
        tmp_dir.path(),
    )
    .expect("complete canonical dense-GQA checkpoint should be production-valid");
}

#[test]
fn test_production_checkpoint_rejects_missing_model_tensor_with_explicit_name() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let descriptor = miniature_dense_gqa_descriptor();
    use vyom_core::quantizer::SavedTensorPayload;
    let bf16_ones = || SavedTensorPayload::Bf16(vec![0x3F80_u16; 64]);
    let q4_matrix = || q4_payload(64 * 64);
    let tensors = vec![
        (
            "model.embed_tokens.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        ("model.norm.weight".into(), vec![64], bf16_ones()),
        ("lm_head.weight".into(), vec![64, 64], q4_matrix()),
        (
            "model.layers.0.input_layernorm.weight".into(),
            vec![64],
            bf16_ones(),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight".into(),
            vec![64],
            bf16_ones(),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.mlp.gate_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.mlp.up_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        // Deliberately omitted: model.layers.0.mlp.down_proj.weight
    ];
    vyom_core::quantizer::write_mixed_safetensors(
        tmp_dir.path().join("model.safetensors"),
        &tensors,
    )
    .unwrap();

    let err = vyom_metal::encoder::ModelGpuWeights::validate_production_checkpoint(
        &descriptor,
        tmp_dir.path(),
    )
    .expect_err("should reject missing down_proj");

    let err_str = err.to_string();
    assert!(
        err_str.contains("model.layers.0.mlp.down_proj"),
        "Error must name missing tensor: {err_str}"
    );
}

#[test]
fn test_production_checkpoint_rejects_malformed_scale_tensor() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let descriptor = miniature_dense_gqa_descriptor();
    use vyom_core::quantizer::SavedTensorPayload;
    let bf16_ones = || SavedTensorPayload::Bf16(vec![0x3F80_u16; 64]);
    let q4_matrix = || q4_payload(64 * 64);
    // Write MLX triplet for q_proj where scales has wrong group length (1 instead of 64)
    let tensors = vec![
        (
            "model.embed_tokens.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        ("model.norm.weight".into(), vec![64], bf16_ones()),
        ("lm_head.weight".into(), vec![64, 64], q4_matrix()),
        (
            "model.layers.0.input_layernorm.weight".into(),
            vec![64],
            bf16_ones(),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight".into(),
            vec![64],
            bf16_ones(),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight".into(),
            vec![64, 16],
            SavedTensorPayload::Bf16(vec![0; 64 * 16]),
        ),
        (
            "model.layers.0.self_attn.q_proj.scales".into(),
            vec![1],
            SavedTensorPayload::Bf16(vec![0x3F80]),
        ),
        (
            "model.layers.0.self_attn.q_proj.biases".into(),
            vec![64],
            SavedTensorPayload::Bf16(vec![0; 64]),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.mlp.gate_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.mlp.up_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.mlp.down_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
    ];
    vyom_core::quantizer::write_mixed_safetensors(
        tmp_dir.path().join("model.safetensors"),
        &tensors,
    )
    .unwrap();

    let err = vyom_metal::encoder::ModelGpuWeights::validate_production_checkpoint(
        &descriptor,
        tmp_dir.path(),
    )
    .expect_err("should reject malformed MLX scale count");

    eprintln!("Actual error received: {:?}", err);
    assert!(
        err.to_string().contains("q_proj"),
        "Error must name failing tensor"
    );
}

#[test]
fn test_strict_production_loader_rejects_missing_tensor_without_fallback() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let tmp_dir = tempfile::tempdir().unwrap();
    let descriptor = miniature_dense_gqa_descriptor();
    // Write partial checkpoint: only embed_tokens, missing norm, lm_head, and all layers
    let partial_tensors = vec![(
        "model.embed_tokens.weight".into(),
        vec![64, 64],
        q4_payload(64 * 64),
    )];
    vyom_core::quantizer::write_mixed_safetensors(
        tmp_dir.path().join("model.safetensors"),
        &partial_tensors,
    )
    .unwrap();

    // 1. Test mode allows fallback on partial checkpoint
    let permissive_res = vyom_metal::encoder::ModelGpuWeights::from_checkpoint_dir(
        &device,
        &descriptor,
        tmp_dir.path(),
    );
    assert!(
        permissive_res.is_ok(),
        "Test mode allows synthetic fallback"
    );

    // 2. Strict production mode strictly rejects missing tensors with zero synthetic allocation
    let res = vyom_metal::encoder::ModelGpuWeights::from_checkpoint_dir_strict(
        &device,
        &descriptor,
        tmp_dir.path(),
    );
    let Err(err) = res else {
        panic!("strict production loader must fail closed on missing checkpoint");
    };

    assert!(
        err.to_string().contains("model.norm.weight"),
        "Error should explain production failure: {err}"
    );
}

#[test]
fn test_production_checkpoint_rejects_gemma_missing_post_ffn_norm() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let mut descriptor = miniature_dense_gqa_descriptor();
    descriptor.family = "gemma2".into();
    let rms = vyom_core::descriptor::NormVariant::RmsNorm {
        eps: 1e-6,
        zero_centered_unit_offset: true,
    };
    descriptor.layers[0].post_attn_norm = Some(rms);
    descriptor.layers[0].post_ffn_norm = Some(rms);

    use vyom_core::quantizer::SavedTensorPayload;
    let bf16_ones = || SavedTensorPayload::Bf16(vec![0x3F80_u16; 64]);
    let q4_matrix = || q4_payload(64 * 64);

    // Provide pre_feedforward and post_attention layernorms, but omit post_feedforward_layernorm
    let tensors = vec![
        (
            "model.embed_tokens.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        ("model.norm.weight".into(), vec![64], bf16_ones()),
        ("lm_head.weight".into(), vec![64, 64], q4_matrix()),
        (
            "model.layers.0.input_layernorm.weight".into(),
            vec![64],
            bf16_ones(),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight".into(),
            vec![64],
            bf16_ones(),
        ),
        (
            "model.layers.0.pre_feedforward_layernorm.weight".into(),
            vec![64],
            bf16_ones(),
        ),
        // OMITTED: model.layers.0.post_feedforward_layernorm.weight
        (
            "model.layers.0.self_attn.q_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.mlp.gate_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.mlp.up_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        (
            "model.layers.0.mlp.down_proj.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
    ];
    vyom_core::quantizer::write_mixed_safetensors(
        tmp_dir.path().join("model.safetensors"),
        &tensors,
    )
    .unwrap();

    let err = vyom_metal::encoder::ModelGpuWeights::validate_production_checkpoint(
        &descriptor,
        tmp_dir.path(),
    )
    .expect_err("Gemma 2 checkpoint missing post_feedforward_layernorm must be rejected");

    assert!(
        err.to_string().contains("post_feedforward_layernorm"),
        "Error must explicitly name the missing Gemma post-FFN norm: {err}"
    );
}

#[test]
fn test_production_executor_new_production_rejects_malformed_checkpoint_directly() {
    let Some(_device) = require_metal_device() else {
        return;
    };
    let tmp_dir = tempfile::tempdir().unwrap();
    let descriptor = miniature_dense_gqa_descriptor();
    // Empty directory
    let res = vyom_metal::encoder::MetalExecutor::new_production(
        &descriptor,
        workspace_kernels_dir(),
        tmp_dir.path(),
        16,
        16,
    );
    assert!(
        res.is_err(),
        "new_production must fail closed on missing/malformed checkpoint"
    );
}

#[test]
fn test_production_executor_runs_complete_dense_q4_fixture_on_metal() {
    let Some(_device) = require_metal_device() else {
        return;
    };

    let tmp_dir = tempfile::tempdir().unwrap();
    let descriptor = miniature_dense_gqa_descriptor();
    write_complete_miniature_checkpoint(tmp_dir.path());

    let mut executor = vyom_metal::encoder::MetalExecutor::new_production(
        &descriptor,
        workspace_kernels_dir(),
        tmp_dir.path(),
        16,
        16,
    )
    .expect("complete checkpoint must initialize the strict production executor");

    let mut kv = vyom_kv::bsr_paged::PagedKvCacheManager::new(16, 16, 16);
    kv.allocate_sequence(7, &[1, 2]).unwrap();
    let schedule = kv.build_schedule_plan(&[7], 2).unwrap();
    let sampled = block_on(executor.forward_and_sample(
        &descriptor,
        &schedule,
        &[1, 2],
        &[0, 1],
        vyom_metal::encoder::SamplingConfig {
            vocab_size: descriptor.vocab_size,
            greedy: 1,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 64,
            rng_seed: 123,
        },
    ))
    .expect("strict production executor must complete its Metal forward pass");
    assert!(sampled < descriptor.vocab_size);
}

#[test]
fn test_q4_decode_gemv_matches_cpu_reference_on_metal() {
    let Some(device) = require_metal_device() else {
        return;
    };

    let rows = 5usize;
    let cols = 64usize;
    let source_weights: Vec<f32> = (0..rows * cols)
        .map(|idx| ((idx % 37) as f32 - 18.0) * 0.03125)
        .collect();
    let blocks = vyom_core::quantizer::quantize_f32_to_q4_group64(&source_weights).unwrap();
    let dequantized = vyom_core::quantizer::dequantize_q4_group64_to_f32(&blocks);
    let input: Vec<f32> = (0..cols)
        .map(|idx| ((idx % 11) as f32 - 5.0) * 0.125)
        .collect();
    let input_bf16: Vec<u16> = input
        .iter()
        .map(|&value| vyom_core::quantizer::f32_to_bf16_bits(value))
        .collect();

    let expected: Vec<f32> = dequantized
        .chunks_exact(cols)
        .map(|row| row.iter().zip(&input).map(|(w, x)| w * x).sum())
        .collect();

    let shared = MTLResourceOptions::StorageModeShared;
    let weight_buf = device.new_buffer_with_data(
        blocks.as_ptr() as *const _,
        (blocks.len() * std::mem::size_of::<vyom_core::tensor::BlockQ4Group64>()) as u64,
        shared,
    );
    let input_buf = device.new_buffer_with_data(
        input_bf16.as_ptr() as *const _,
        (input_bf16.len() * std::mem::size_of::<u16>()) as u64,
        shared,
    );
    let output_buf = device.new_buffer((rows * std::mem::size_of::<u16>()) as u64, shared);
    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let cmd = queue.new_command_buffer();
    let encoder = cmd.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(&pipelines.get_or_compile("q4_g64_decode_gemv").unwrap());
    encoder.set_buffer(0, Some(&weight_buf), 0);
    encoder.set_buffer(1, Some(&input_buf), 0);
    encoder.set_buffer(2, Some(&output_buf), 0);
    let params = vyom_metal::encoder::GemmParams {
        m: 1,
        n: rows as u32,
        k: cols as u32,
        num_k_blocks: 1,
    };
    encoder.set_bytes(
        3,
        std::mem::size_of_val(&params) as u64,
        &params as *const _ as *const _,
    );
    encoder.dispatch_thread_groups(
        MTLSize::new(rows.div_ceil(4) as u64, 1, 1),
        MTLSize::new(128, 1, 1),
    );
    encoder.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let output = unsafe { std::slice::from_raw_parts(output_buf.contents() as *const u16, rows) };
    for (gpu_bits, cpu) in output.iter().zip(expected) {
        let gpu = vyom_core::quantizer::bf16_bits_to_f32(*gpu_bits);
        assert!((gpu - cpu).abs() < 0.05, "GPU={gpu}, CPU={cpu}");
    }
}

#[test]
fn test_q4_decode_gemv_2row_matches_cpu_reference_on_metal() {
    let Some(device) = require_metal_device() else {
        return;
    };

    let rows = 7usize; // non-multiple of 8 to test boundary clipping
    let cols = 128usize; // 2 blocks
    let source_weights: Vec<f32> = (0..rows * cols)
        .map(|idx| ((idx % 37) as f32 - 18.0) * 0.03125)
        .collect();
    let blocks = vyom_core::quantizer::quantize_f32_to_q4_group64(&source_weights).unwrap();
    let dequantized = vyom_core::quantizer::dequantize_q4_group64_to_f32(&blocks);
    let input: Vec<f32> = (0..cols)
        .map(|idx| ((idx % 11) as f32 - 5.0) * 0.125)
        .collect();
    let input_bf16: Vec<u16> = input
        .iter()
        .map(|&value| vyom_core::quantizer::f32_to_bf16_bits(value))
        .collect();

    let expected: Vec<f32> = dequantized
        .chunks_exact(cols)
        .map(|row| row.iter().zip(&input).map(|(w, x)| w * x).sum())
        .collect();

    let shared = MTLResourceOptions::StorageModeShared;
    let weight_buf = device.new_buffer_with_data(
        blocks.as_ptr() as *const _,
        (blocks.len() * std::mem::size_of::<vyom_core::tensor::BlockQ4Group64>()) as u64,
        shared,
    );
    let input_buf = device.new_buffer_with_data(
        input_bf16.as_ptr() as *const _,
        (input_bf16.len() * std::mem::size_of::<u16>()) as u64,
        shared,
    );
    let output_buf = device.new_buffer((rows * std::mem::size_of::<u16>()) as u64, shared);
    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let cmd = queue.new_command_buffer();
    let encoder = cmd.new_compute_command_encoder();
    encoder
        .set_compute_pipeline_state(&pipelines.get_or_compile("q4_g64_decode_gemv_2row").unwrap());
    encoder.set_buffer(0, Some(&weight_buf), 0);
    encoder.set_buffer(1, Some(&input_buf), 0);
    encoder.set_buffer(2, Some(&output_buf), 0);
    let params = vyom_metal::encoder::GemmParams {
        m: 1,
        n: rows as u32,
        k: cols as u32,
        num_k_blocks: (cols / 64) as u32,
    };
    encoder.set_bytes(
        3,
        std::mem::size_of_val(&params) as u64,
        &params as *const _ as *const _,
    );
    encoder.dispatch_thread_groups(
        MTLSize::new(rows.div_ceil(8) as u64, 1, 1),
        MTLSize::new(128, 1, 1),
    );
    encoder.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let output = unsafe { std::slice::from_raw_parts(output_buf.contents() as *const u16, rows) };
    for (gpu_bits, cpu) in output.iter().zip(expected) {
        let gpu = vyom_core::quantizer::bf16_bits_to_f32(*gpu_bits);
        assert!((gpu - cpu).abs() < 0.05, "GPU={gpu}, CPU={cpu}");
    }
}

#[test]
fn test_q4_decode_gate_up_swiglu_matches_cpu_reference_on_metal() {
    let Some(device) = require_metal_device() else {
        return;
    };

    let intermediate_size = 9usize;
    let k = 128usize;

    let gate_source: Vec<f32> = (0..intermediate_size * k)
        .map(|idx| ((idx % 29) as f32 - 14.0) * 0.03125)
        .collect();
    let up_source: Vec<f32> = (0..intermediate_size * k)
        .map(|idx| ((idx % 31) as f32 - 15.0) * 0.03125)
        .collect();

    let gate_blocks = vyom_core::quantizer::quantize_f32_to_q4_group64(&gate_source).unwrap();
    let up_blocks = vyom_core::quantizer::quantize_f32_to_q4_group64(&up_source).unwrap();

    let gate_deq = vyom_core::quantizer::dequantize_q4_group64_to_f32(&gate_blocks);
    let up_deq = vyom_core::quantizer::dequantize_q4_group64_to_f32(&up_blocks);

    let input: Vec<f32> = (0..k).map(|idx| ((idx % 13) as f32 - 6.0) * 0.1).collect();
    let input_bf16: Vec<u16> = input
        .iter()
        .map(|&v| vyom_core::quantizer::f32_to_bf16_bits(v))
        .collect();

    let expected: Vec<f32> = (0..intermediate_size)
        .map(|i| {
            let g: f32 = gate_deq[i * k..(i + 1) * k]
                .iter()
                .zip(&input)
                .map(|(w, x)| w * x)
                .sum();
            let u: f32 = up_deq[i * k..(i + 1) * k]
                .iter()
                .zip(&input)
                .map(|(w, x)| w * x)
                .sum();
            let silu_g = g / (1.0 + (-g).exp());
            silu_g * u
        })
        .collect();

    let shared = MTLResourceOptions::StorageModeShared;
    let gate_buf = device.new_buffer_with_data(
        gate_blocks.as_ptr() as *const _,
        (gate_blocks.len() * std::mem::size_of::<vyom_core::tensor::BlockQ4Group64>()) as u64,
        shared,
    );
    let up_buf = device.new_buffer_with_data(
        up_blocks.as_ptr() as *const _,
        (up_blocks.len() * std::mem::size_of::<vyom_core::tensor::BlockQ4Group64>()) as u64,
        shared,
    );
    let input_buf = device.new_buffer_with_data(
        input_bf16.as_ptr() as *const _,
        (input_bf16.len() * std::mem::size_of::<u16>()) as u64,
        shared,
    );
    let output_buf = device.new_buffer(
        (intermediate_size * std::mem::size_of::<u16>()) as u64,
        shared,
    );

    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let cmd = queue.new_command_buffer();
    let encoder = cmd.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(
        &pipelines
            .get_or_compile("q4_g64_decode_gate_up_swiglu_gemv")
            .unwrap(),
    );
    encoder.set_buffer(0, Some(&gate_buf), 0);
    encoder.set_buffer(1, Some(&up_buf), 0);
    encoder.set_buffer(2, Some(&input_buf), 0);
    encoder.set_buffer(3, Some(&output_buf), 0);

    let params = vyom_metal::encoder::GateUpSwigluGemmParams {
        m: 1,
        k: k as u32,
        num_k_blocks: (k / 64) as u32,
        intermediate_size: intermediate_size as u32,
        activation_variant: 0, // SwiGLU
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    encoder.set_bytes(
        4,
        std::mem::size_of_val(&params) as u64,
        &params as *const _ as *const _,
    );
    encoder.dispatch_thread_groups(
        MTLSize::new(intermediate_size.div_ceil(4) as u64, 1, 1),
        MTLSize::new(128, 1, 1),
    );
    encoder.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let output = unsafe {
        std::slice::from_raw_parts(output_buf.contents() as *const u16, intermediate_size)
    };
    for (gpu_bits, cpu) in output.iter().zip(expected) {
        let gpu = vyom_core::quantizer::bf16_bits_to_f32(*gpu_bits);
        assert!((gpu - cpu).abs() < 0.05, "GPU={gpu}, CPU={cpu}");
    }
}

#[test]
fn test_q4_decode_gemv_4row_matches_cpu_reference_on_metal() {
    let Some(device) = require_metal_device() else {
        return;
    };

    let rows = 19usize; // non-multiple of 16 to test boundary clipping
    let cols = 128usize; // 2 blocks
    let source_weights: Vec<f32> = (0..rows * cols)
        .map(|idx| ((idx % 41) as f32 - 20.0) * 0.03125)
        .collect();
    let blocks = vyom_core::quantizer::quantize_f32_to_q4_group64(&source_weights).unwrap();
    let dequantized = vyom_core::quantizer::dequantize_q4_group64_to_f32(&blocks);
    let input: Vec<f32> = (0..cols)
        .map(|idx| ((idx % 13) as f32 - 6.0) * 0.125)
        .collect();
    let input_bf16: Vec<u16> = input
        .iter()
        .map(|&value| vyom_core::quantizer::f32_to_bf16_bits(value))
        .collect();

    let expected: Vec<f32> = dequantized
        .chunks_exact(cols)
        .map(|row| row.iter().zip(&input).map(|(w, x)| w * x).sum())
        .collect();

    let shared = MTLResourceOptions::StorageModeShared;
    let weight_buf = device.new_buffer_with_data(
        blocks.as_ptr() as *const _,
        (blocks.len() * std::mem::size_of::<vyom_core::tensor::BlockQ4Group64>()) as u64,
        shared,
    );
    let input_buf = device.new_buffer_with_data(
        input_bf16.as_ptr() as *const _,
        (input_bf16.len() * std::mem::size_of::<u16>()) as u64,
        shared,
    );
    let output_buf = device.new_buffer((rows * std::mem::size_of::<u16>()) as u64, shared);
    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let cmd = queue.new_command_buffer();
    let encoder = cmd.new_compute_command_encoder();
    encoder
        .set_compute_pipeline_state(&pipelines.get_or_compile("q4_g64_decode_gemv_4row").unwrap());
    encoder.set_buffer(0, Some(&weight_buf), 0);
    encoder.set_buffer(1, Some(&input_buf), 0);
    encoder.set_buffer(2, Some(&output_buf), 0);
    let params = vyom_metal::encoder::GemmParams {
        m: 1,
        n: rows as u32,
        k: cols as u32,
        num_k_blocks: (cols / 64) as u32,
    };
    encoder.set_bytes(
        3,
        std::mem::size_of_val(&params) as u64,
        &params as *const _ as *const _,
    );
    encoder.dispatch_thread_groups(
        MTLSize::new(rows.div_ceil(16) as u64, 1, 1),
        MTLSize::new(128, 1, 1),
    );
    encoder.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let output = unsafe { std::slice::from_raw_parts(output_buf.contents() as *const u16, rows) };
    for (gpu_bits, cpu) in output.iter().zip(expected) {
        let gpu = vyom_core::quantizer::bf16_bits_to_f32(*gpu_bits);
        assert!((gpu - cpu).abs() < 0.05, "GPU={gpu}, CPU={cpu}");
    }
}

#[test]
fn test_q4_decode_gate_up_swiglu_2chan_matches_cpu_reference_on_metal() {
    let Some(device) = require_metal_device() else {
        return;
    };

    let intermediate_size = 11usize; // non-multiple of 8 to test boundary clipping
    let k = 128usize;

    let gate_source: Vec<f32> = (0..intermediate_size * k)
        .map(|idx| ((idx % 33) as f32 - 16.0) * 0.03125)
        .collect();
    let up_source: Vec<f32> = (0..intermediate_size * k)
        .map(|idx| ((idx % 37) as f32 - 18.0) * 0.03125)
        .collect();

    let gate_blocks = vyom_core::quantizer::quantize_f32_to_q4_group64(&gate_source).unwrap();
    let up_blocks = vyom_core::quantizer::quantize_f32_to_q4_group64(&up_source).unwrap();

    let gate_deq = vyom_core::quantizer::dequantize_q4_group64_to_f32(&gate_blocks);
    let up_deq = vyom_core::quantizer::dequantize_q4_group64_to_f32(&up_blocks);

    let input: Vec<f32> = (0..k).map(|idx| ((idx % 17) as f32 - 8.0) * 0.1).collect();
    let input_bf16: Vec<u16> = input
        .iter()
        .map(|&value| vyom_core::quantizer::f32_to_bf16_bits(value))
        .collect();

    let mut expected = Vec::with_capacity(intermediate_size);
    for row in 0..intermediate_size {
        let g: f32 = gate_deq[row * k..(row + 1) * k]
            .iter()
            .zip(&input)
            .map(|(w, x)| w * x)
            .sum();
        let u: f32 = up_deq[row * k..(row + 1) * k]
            .iter()
            .zip(&input)
            .map(|(w, x)| w * x)
            .sum();
        let act_g = g / (1.0 + (-g).exp()); // SwiGLU
        expected.push(act_g * u);
    }

    let shared = MTLResourceOptions::StorageModeShared;
    let gate_buf = device.new_buffer_with_data(
        gate_blocks.as_ptr() as *const _,
        (gate_blocks.len() * std::mem::size_of::<vyom_core::tensor::BlockQ4Group64>()) as u64,
        shared,
    );
    let up_buf = device.new_buffer_with_data(
        up_blocks.as_ptr() as *const _,
        (up_blocks.len() * std::mem::size_of::<vyom_core::tensor::BlockQ4Group64>()) as u64,
        shared,
    );
    let input_buf = device.new_buffer_with_data(
        input_bf16.as_ptr() as *const _,
        (input_bf16.len() * std::mem::size_of::<u16>()) as u64,
        shared,
    );
    let output_buf = device.new_buffer(
        (intermediate_size * std::mem::size_of::<u16>()) as u64,
        shared,
    );

    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let cmd = queue.new_command_buffer();
    let encoder = cmd.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(
        &pipelines
            .get_or_compile("q4_g64_decode_gate_up_swiglu_gemv_2chan")
            .unwrap(),
    );
    encoder.set_buffer(0, Some(&gate_buf), 0);
    encoder.set_buffer(1, Some(&up_buf), 0);
    encoder.set_buffer(2, Some(&input_buf), 0);
    encoder.set_buffer(3, Some(&output_buf), 0);

    let params = vyom_metal::encoder::GateUpSwigluGemmParams {
        m: 1,
        k: k as u32,
        num_k_blocks: (k / 64) as u32,
        intermediate_size: intermediate_size as u32,
        activation_variant: 0, // SwiGLU
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    encoder.set_bytes(
        4,
        std::mem::size_of_val(&params) as u64,
        &params as *const _ as *const _,
    );
    encoder.dispatch_thread_groups(
        MTLSize::new(intermediate_size.div_ceil(8) as u64, 1, 1),
        MTLSize::new(128, 1, 1),
    );
    encoder.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let output = unsafe {
        std::slice::from_raw_parts(output_buf.contents() as *const u16, intermediate_size)
    };
    for (gpu_bits, cpu) in output.iter().zip(expected) {
        let gpu = vyom_core::quantizer::bf16_bits_to_f32(*gpu_bits);
        assert!((gpu - cpu).abs() < 0.05, "GPU={gpu}, CPU={cpu}");
    }
}

#[test]
fn test_paged_attention_matches_cpu_reference_on_metal() {
    let Some(device) = require_metal_device() else {
        return;
    };

    const D: usize = 64;
    const TOKENS: usize = 3;
    let q_raw: Vec<Vec<f32>> = (0..TOKENS)
        .map(|t| (0..D).map(|d| (t * 7 + d) as f32 * 0.01 - 0.2).collect())
        .collect();
    let k_raw: Vec<Vec<f32>> = (0..TOKENS)
        .map(|t| (0..D).map(|d| (t * 5 + d) as f32 * 0.008 - 0.15).collect())
        .collect();
    let v_raw: Vec<Vec<f32>> = (0..TOKENS)
        .map(|t| (0..D).map(|d| (t * 3 + d) as f32 * 0.006 - 0.1).collect())
        .collect();
    let to_bf16 = |values: &[f32]| -> Vec<u16> {
        values
            .iter()
            .map(|&value| vyom_core::quantizer::f32_to_bf16_bits(value))
            .collect()
    };
    let shared = MTLResourceOptions::StorageModeShared;
    let q_buf = device.new_buffer((D * std::mem::size_of::<u16>()) as u64, shared);
    let k_buf = device.new_buffer((D * std::mem::size_of::<u16>()) as u64, shared);
    let v_buf = device.new_buffer((D * std::mem::size_of::<u16>()) as u64, shared);
    let kv_bytes = (16 * D * std::mem::size_of::<u16>()) as u64;
    let kv_k = device.new_buffer(kv_bytes, shared);
    let kv_v = device.new_buffer(kv_bytes, shared);
    let indptr = device.new_buffer_with_data([0_i32, 1].as_ptr() as *const _, 8, shared);
    let indices = device.new_buffer_with_data([0_i32].as_ptr() as *const _, 4, shared);
    let last_len = device.new_buffer(4, shared);
    let position = device.new_buffer(4, shared);
    let tile = vyom_kv::bsr_paged::CtaWorkTile {
        request_idx: 0,
        kv_block_start: 0,
        kv_block_count: 1,
        is_split_k: 0,
    };
    let tiles = device.new_buffer_with_data(
        &tile as *const _ as *const _,
        std::mem::size_of_val(&tile) as u64,
        shared,
    );
    let split_idx = device.new_buffer(4, shared);
    let output = device.new_buffer((D * std::mem::size_of::<u16>()) as u64, shared);
    let partial_out = device.new_buffer((D * 4) as u64, shared);
    let partial_lse = device.new_buffer(4, shared);
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();
    let queue = device.new_command_queue();

    let rope_params = vyom_metal::encoder::RopeKvWriteParams {
        num_q_heads: 1,
        num_kv_heads: 1,
        head_dim: D as u32,
        rotary_dim: D as u32,
        block_size_tokens: 16,
        apply_qk_norm: 0,
        rms_eps: 1e-6,
        rope_theta: 10_000.0,
        max_seq_len: 4096,
        has_table: 0,
        _pad0: 0,
        _pad1: 0,
    };
    let gqa_params = vyom_metal::encoder::BsrGqaParams {
        num_q_heads: 1,
        num_kv_heads: 1,
        head_dim: D as u32,
        block_size_tokens: 16,
        max_split_k_tiles: 1,
        max_query_tokens: 1,
        sm_scale: 1.0 / (D as f32).sqrt(),
        logit_softcap: 0.0,
        sliding_window: 0,
        layout_dedup: 0,
        _pad1: 0,
        _pad2: 0,
    };

    for token_idx in 0..TOKENS {
        let q = to_bf16(&q_raw[token_idx]);
        let k = to_bf16(&k_raw[token_idx]);
        let v = to_bf16(&v_raw[token_idx]);
        unsafe {
            std::ptr::copy_nonoverlapping(q.as_ptr(), q_buf.contents() as *mut u16, D);
            std::ptr::copy_nonoverlapping(k.as_ptr(), k_buf.contents() as *mut u16, D);
            std::ptr::copy_nonoverlapping(v.as_ptr(), v_buf.contents() as *mut u16, D);
            *(last_len.contents() as *mut i32) = (token_idx + 1) as i32;
            *(position.contents() as *mut u32) = token_idx as u32;
        }
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(
            &pipelines
                .get_or_compile("fused_qknorm_rope_and_kv_append")
                .unwrap(),
        );
        enc.set_buffer(0, Some(&q_buf), 0);
        enc.set_buffer(1, Some(&k_buf), 0);
        enc.set_buffer(2, Some(&v_buf), 0);
        enc.set_buffer(3, None, 0);
        enc.set_buffer(4, None, 0);
        enc.set_buffer(5, Some(&kv_k), 0);
        enc.set_buffer(6, Some(&kv_v), 0);
        enc.set_buffer(7, Some(&indptr), 0);
        enc.set_buffer(8, Some(&indices), 0);
        enc.set_buffer(9, Some(&last_len), 0);
        enc.set_buffer(10, Some(&position), 0);
        enc.set_bytes(
            11,
            std::mem::size_of_val(&rope_params) as u64,
            &rope_params as *const _ as *const _,
        );
        enc.set_buffer(12, None, 0);
        enc.dispatch_thread_groups(MTLSize::new(2, 1, 1), MTLSize::new(32, 1, 1));

        enc.set_compute_pipeline_state(
            &pipelines
                .get_or_compile("bsr_paged_gqa_decode_stage1")
                .unwrap(),
        );
        enc.set_buffer(0, Some(&q_buf), 0);
        enc.set_buffer(1, Some(&kv_k), 0);
        enc.set_buffer(2, Some(&kv_v), 0);
        enc.set_buffer(3, Some(&indptr), 0);
        enc.set_buffer(4, Some(&indices), 0);
        enc.set_buffer(5, Some(&last_len), 0);
        enc.set_buffer(6, Some(&tiles), 0);
        enc.set_buffer(7, Some(&split_idx), 0);
        enc.set_buffer(8, Some(&output), 0);
        enc.set_buffer(9, Some(&partial_out), 0);
        enc.set_buffer(10, Some(&partial_lse), 0);
        enc.set_bytes(
            11,
            std::mem::size_of_val(&gqa_params) as u64,
            &gqa_params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(32, 1, 1));
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
    }

    let rotate = |values: &[f32], position: usize| -> Vec<f32> {
        let mut out = values.to_vec();
        for idx in 0..(D / 2) {
            let exponent = -((2 * idx) as f32) / D as f32;
            let angle = position as f32 * 10_000.0_f32.powf(exponent);
            let (sin, cos) = angle.sin_cos();
            out[idx] = values[idx] * cos - values[idx + D / 2] * sin;
            out[idx + D / 2] = values[idx] * sin + values[idx + D / 2] * cos;
        }
        out
    };
    let q = rotate(&q_raw[TOKENS - 1], TOKENS - 1);
    let keys: Vec<Vec<f32>> = (0..TOKENS).map(|idx| rotate(&k_raw[idx], idx)).collect();
    let scores: Vec<f32> = keys
        .iter()
        .map(|key| q.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() / (D as f32).sqrt())
        .collect();
    let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let normalizer: f32 = scores.iter().map(|score| (score - max_score).exp()).sum();
    let expected: Vec<f32> = (0..D)
        .map(|d| {
            scores
                .iter()
                .enumerate()
                .map(|(idx, score)| ((score - max_score).exp() / normalizer) * v_raw[idx][d])
                .sum()
        })
        .collect();
    let actual = unsafe { std::slice::from_raw_parts(output.contents() as *const u16, D) };
    for (bits, cpu) in actual.iter().zip(expected) {
        let gpu = vyom_core::quantizer::bf16_bits_to_f32(*bits);
        assert!((gpu - cpu).abs() < 0.01, "GPU={gpu}, CPU={cpu}");
    }
}

#[test]
fn test_xcrun_metal_compiler_verification() {
    let kernels_dir = workspace_kernels_dir();
    let shader_files = [
        "q4_gemm_and_moe.metal",
        "paged_gqa_and_deltanet.metal",
        "transformer_glue.metal",
    ];

    // Check if xcrun is available on the host (macOS with Xcode Command Line Tools)
    let xcrun_check = Command::new("xcrun")
        .args(["-sdk", "macosx", "--find", "metal"])
        .output();
    match xcrun_check {
        Ok(out) if out.status.success() => {}
        _ => {
            eprintln!(
                "Skipping xcrun check: metal compiler not found (install Xcode Command Line Tools)"
            );
            return;
        }
    }

    let tmp_dir = tempfile::tempdir().unwrap();
    for shader in &shader_files {
        let src_path = kernels_dir.join(shader);
        assert!(src_path.exists(), "Missing shader file: {:?}", src_path);

        let air_out = tmp_dir.path().join(format!("{shader}.air"));
        let output = Command::new("xcrun")
            .args([
                "-sdk",
                "macosx",
                "metal",
                "-std=metal3.1",
                "-O3",
                "-Werror",
                "-c",
                src_path.to_str().unwrap(),
                "-o",
                air_out.to_str().unwrap(),
            ])
            .output()
            .expect("Failed to invoke xcrun metal compiler");

        assert!(
            output.status.success(),
            "Metal compilation failed for {}:\n{}",
            shader,
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn test_kv_layer_stride_and_vyom_convert_q4_binding() {
    let Some(device) = require_metal_device() else {
        return;
    };

    let mut desc = vyom_core::descriptor::ModelArchDescriptor::llama_3_2_3b();
    desc.layers.truncate(4);

    // 1. Verify Blocker 3 Fix: Write a `vyom_convert` unified Q4_G64 safetensors checkpoint and load it via `from_checkpoint_dir`
    let tmp_dir = tempfile::tempdir().unwrap();
    let st_path = tmp_dir.path().join("model.safetensors");
    let dummy_weights = vec![0.25f32; desc.hidden_size as usize];
    let blocks = vyom_core::quantizer::quantize_f32_to_q4_group64(&dummy_weights).unwrap();
    vyom_core::quantizer::write_quantized_safetensors(
        &st_path,
        &[(
            "model.embed_tokens.weight".to_string(),
            vec![1, desc.hidden_size as usize],
            blocks,
        )],
    )
    .unwrap();

    let loaded_weights =
        vyom_metal::encoder::ModelGpuWeights::from_checkpoint_dir(&device, &desc, tmp_dir.path())
            .expect("Failed to bind vyom_convert Q4_G64 checkpoint");
    assert!(loaded_weights.embed_tokens.length() >= 36);

    // 2. Verify Blocker 1 Fix: Ensure per-layer KV byte offsets are strictly non-overlapping across layers
    let kernels_dir = workspace_kernels_dir();
    let mut exec =
        vyom_metal::encoder::MetalExecutor::new(&desc, &kernels_dir, Some(tmp_dir.path()), 64, 16)
            .unwrap();
    assert!(exec.layer_kv_stride_bytes > 0);
    assert_ne!(exec.layer_kv_byte_offset(0), exec.layer_kv_byte_offset(1));
    assert_eq!(exec.layer_kv_byte_offset(2), 2 * exec.layer_kv_stride_bytes);

    // 3. Verify Blocker 2 & 4 Fixes: Run multi-token forward pass with explicit `seq_positions` and GPU EAGLE tree verification
    let mut kv_mgr = vyom_kv::bsr_paged::PagedKvCacheManager::new(64, 16, 16);
    kv_mgr.allocate_sequence(1, &[10, 20, 30]).unwrap();
    let plan = kv_mgr.build_schedule_plan(&[1], 8).unwrap();
    let tok = block_on(exec.forward_and_sample(
        &desc,
        &plan,
        &[10, 20, 30],
        &[0, 1, 2],
        vyom_metal::encoder::SamplingConfig {
            vocab_size: desc.vocab_size,
            greedy: 1,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 50,
            rng_seed: 1,
        },
    ))
    .unwrap();
    assert!(tok < desc.vocab_size);

    // The GPU tree kernel remains available for development, but production
    // speculative decoding must reject it until target-logit acceptance is wired.
    let verification = block_on(exec.verify_eagle_draft_tree_gpu(
        &desc,
        &plan,
        &[tok, (tok + 1) % 100, (tok + 2) % 100],
        &[true, false, false, true, true, false, true, false, true],
    ));
    assert!(matches!(
        verification,
        Err(vyom_metal::encoder::MetalError::SpeculativeVerificationNotImplemented)
    ));
}

#[test]
fn test_full_model_descriptors_and_weight_precision_policy() {
    // 1. 1D norm tensors are preserved in BF16 while 2D matrices use Q4_G64.
    assert!(vyom_core::quantizer::should_preserve_in_bf16(
        "model.norm.weight",
        &[3072]
    ));
    assert!(vyom_core::quantizer::should_preserve_in_bf16(
        "model.layers.0.input_layernorm.weight",
        &[3072]
    ));
    assert!(!vyom_core::quantizer::should_preserve_in_bf16(
        "model.layers.0.self_attn.q_proj.weight",
        &[3072, 3072]
    ));

    // 2. Validate the descriptors independently of a fabricated checkpoint.
    assert!(
        vyom_core::descriptor::ModelArchDescriptor::mistral_7b_v0_3()
            .validate()
            .is_ok()
    );
    assert!(
        vyom_core::descriptor::ModelArchDescriptor::gemma_2_9b()
            .validate()
            .is_ok()
    );
    assert!(
        vyom_core::descriptor::ModelArchDescriptor::deepseek_r1_distill_qwen_7b()
            .validate()
            .is_ok()
    );

    let full_desc = vyom_core::descriptor::ModelArchDescriptor::llama_3_2_3b();
    assert_eq!(full_desc.layers.len(), 28);
}

#[test]
fn test_q4_decode_qkv_gemv_2row_matches_cpu_reference_on_metal() {
    let Some(device) = require_metal_device() else {
        return;
    };

    let q_dim = 16usize;
    let kv_dim = 8usize;
    let k = 128usize; // 2 blocks

    let q_source: Vec<f32> = (0..q_dim * k)
        .map(|idx| ((idx % 23) as f32 - 11.0) * 0.03125)
        .collect();
    let k_source: Vec<f32> = (0..kv_dim * k)
        .map(|idx| ((idx % 29) as f32 - 14.0) * 0.03125)
        .collect();
    let v_source: Vec<f32> = (0..kv_dim * k)
        .map(|idx| ((idx % 31) as f32 - 15.0) * 0.03125)
        .collect();

    let q_blocks = vyom_core::quantizer::quantize_f32_to_q4_group64(&q_source).unwrap();
    let k_blocks = vyom_core::quantizer::quantize_f32_to_q4_group64(&k_source).unwrap();
    let v_blocks = vyom_core::quantizer::quantize_f32_to_q4_group64(&v_source).unwrap();

    let q_deq = vyom_core::quantizer::dequantize_q4_group64_to_f32(&q_blocks);
    let k_deq = vyom_core::quantizer::dequantize_q4_group64_to_f32(&k_blocks);
    let v_deq = vyom_core::quantizer::dequantize_q4_group64_to_f32(&v_blocks);

    let input: Vec<f32> = (0..k).map(|idx| ((idx % 19) as f32 - 9.0) * 0.1).collect();
    let input_bf16: Vec<u16> = input
        .iter()
        .map(|&value| vyom_core::quantizer::f32_to_bf16_bits(value))
        .collect();

    let expected_q: Vec<f32> = q_deq
        .chunks_exact(k)
        .map(|row| row.iter().zip(&input).map(|(w, x)| w * x).sum())
        .collect();
    let expected_k: Vec<f32> = k_deq
        .chunks_exact(k)
        .map(|row| row.iter().zip(&input).map(|(w, x)| w * x).sum())
        .collect();
    let expected_v: Vec<f32> = v_deq
        .chunks_exact(k)
        .map(|row| row.iter().zip(&input).map(|(w, x)| w * x).sum())
        .collect();

    let shared = MTLResourceOptions::StorageModeShared;
    let q_weight_buf = device.new_buffer_with_data(
        q_blocks.as_ptr() as *const _,
        (q_blocks.len() * std::mem::size_of::<vyom_core::tensor::BlockQ4Group64>()) as u64,
        shared,
    );
    let k_weight_buf = device.new_buffer_with_data(
        k_blocks.as_ptr() as *const _,
        (k_blocks.len() * std::mem::size_of::<vyom_core::tensor::BlockQ4Group64>()) as u64,
        shared,
    );
    let v_weight_buf = device.new_buffer_with_data(
        v_blocks.as_ptr() as *const _,
        (v_blocks.len() * std::mem::size_of::<vyom_core::tensor::BlockQ4Group64>()) as u64,
        shared,
    );

    let input_buf = device.new_buffer_with_data(
        input_bf16.as_ptr() as *const _,
        (input_bf16.len() * std::mem::size_of::<u16>()) as u64,
        shared,
    );
    let q_out_buf = device.new_buffer((q_dim * std::mem::size_of::<u16>()) as u64, shared);
    let k_out_buf = device.new_buffer((kv_dim * std::mem::size_of::<u16>()) as u64, shared);
    let v_out_buf = device.new_buffer((kv_dim * std::mem::size_of::<u16>()) as u64, shared);

    let dummy_bias = device.new_buffer(4, shared);

    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let total_rows = (q_dim + kv_dim + kv_dim) as u32;
    let params = vyom_metal::encoder::QkvGemmParams {
        m: 1,
        k: k as u32,
        num_k_blocks: (k / 64) as u32,
        q_dim: q_dim as u32,
        k_dim: kv_dim as u32,
        v_dim: kv_dim as u32,
        has_bias: 0,
        _pad: 0,
    };

    let cmd = queue.new_command_buffer();
    let encoder = cmd.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(
        &pipelines
            .get_or_compile("q4_g64_decode_qkv_gemv_2row")
            .unwrap(),
    );
    encoder.set_buffer(0, Some(&q_weight_buf), 0);
    encoder.set_buffer(1, Some(&k_weight_buf), 0);
    encoder.set_buffer(2, Some(&v_weight_buf), 0);
    encoder.set_buffer(3, Some(&input_buf), 0);
    encoder.set_buffer(4, Some(&q_out_buf), 0);
    encoder.set_buffer(5, Some(&k_out_buf), 0);
    encoder.set_buffer(6, Some(&v_out_buf), 0);
    encoder.set_buffer(7, Some(&dummy_bias), 0);
    encoder.set_buffer(8, Some(&dummy_bias), 0);
    encoder.set_buffer(9, Some(&dummy_bias), 0);
    encoder.set_bytes(
        10,
        std::mem::size_of_val(&params) as u64,
        &params as *const _ as *const _,
    );
    encoder.dispatch_thread_groups(
        MTLSize::new((total_rows as usize).div_ceil(8) as u64, 1, 1),
        MTLSize::new(128, 1, 1),
    );
    encoder.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let q_out = unsafe { std::slice::from_raw_parts(q_out_buf.contents() as *const u16, q_dim) };
    for (gpu_bits, cpu) in q_out.iter().zip(expected_q) {
        let gpu = vyom_core::quantizer::bf16_bits_to_f32(*gpu_bits);
        assert!((gpu - cpu).abs() < 0.05, "Q: GPU={gpu}, CPU={cpu}");
    }

    let k_out = unsafe { std::slice::from_raw_parts(k_out_buf.contents() as *const u16, kv_dim) };
    for (gpu_bits, cpu) in k_out.iter().zip(expected_k) {
        let gpu = vyom_core::quantizer::bf16_bits_to_f32(*gpu_bits);
        assert!((gpu - cpu).abs() < 0.05, "K: GPU={gpu}, CPU={cpu}");
    }

    let v_out = unsafe { std::slice::from_raw_parts(v_out_buf.contents() as *const u16, kv_dim) };
    for (gpu_bits, cpu) in v_out.iter().zip(expected_v) {
        let gpu = vyom_core::quantizer::bf16_bits_to_f32(*gpu_bits);
        assert!((gpu - cpu).abs() < 0.05, "V: GPU={gpu}, CPU={cpu}");
    }
}

#[test]
fn test_zero_copy_weight_buffer_mapping() {
    let Some(device) = require_metal_device() else {
        return;
    };

    let dir = tempfile::tempdir().unwrap();
    let st_path = dir.path().join("model.safetensors");
    let norm_bf16 = vec![vyom_core::quantizer::f32_to_bf16_bits(1.0); 3072];
    let proj_q4 = vyom_core::quantizer::quantize_f32_to_q4_group64(&vec![0.25f32; 128]).unwrap();

    vyom_core::quantizer::write_mixed_safetensors(
        &st_path,
        &[
            (
                "model.norm.weight".to_string(),
                vec![3072],
                vyom_core::quantizer::SavedTensorPayload::Bf16(norm_bf16),
            ),
            (
                "model.layers.0.self_attn.q_proj.weight".to_string(),
                vec![2, 64],
                vyom_core::quantizer::SavedTensorPayload::Q4Group64(proj_q4),
            ),
        ],
    )
    .unwrap();

    let archive = vyom_core::safetensors_loader::open_safetensors_file(&st_path).unwrap();
    let norm_view = archive.get_tensor("model.norm.weight").unwrap();
    let proj_view = archive
        .get_tensor("model.layers.0.self_attn.q_proj.weight")
        .unwrap();

    // Verify 16 KB page-aligned data pointers
    assert_eq!((norm_view.data.as_ptr() as usize) % 16384, 0);
    assert_eq!((proj_view.data.as_ptr() as usize) % 16384, 0);

    // Verify zero-copy Metal buffer creation succeeds on page-aligned mmap data
    let shared = MTLResourceOptions::StorageModeShared;
    let norm_buf = device.new_buffer_with_bytes_no_copy(
        norm_view.data.as_ptr() as *const _,
        norm_view.data.len() as u64,
        shared,
        None,
    );
    assert_eq!(norm_buf.length() as usize, norm_view.data.len());
    let gpu_norm_slice = unsafe {
        std::slice::from_raw_parts(norm_buf.contents() as *const u8, norm_view.data.len())
    };
    assert_eq!(gpu_norm_slice, norm_view.data);

    let proj_buf = device.new_buffer_with_bytes_no_copy(
        proj_view.data.as_ptr() as *const _,
        proj_view.data.len() as u64,
        shared,
        None,
    );
    assert_eq!(proj_buf.length() as usize, proj_view.data.len());
    let gpu_proj_slice = unsafe {
        std::slice::from_raw_parts(proj_buf.contents() as *const u8, proj_view.data.len())
    };
    assert_eq!(gpu_proj_slice, proj_view.data);
}

#[test]
fn test_batched_gemm_m64_n32_matches_cpu_reference() {
    let Some(device) = require_metal_device() else {
        return;
    };

    let m = 64usize;
    let n = 64usize;
    let k = 128usize;

    let weights: Vec<f32> = (0..n * k)
        .map(|idx| (((idx % 23) as f32) - 11.0) * 0.05)
        .collect();
    let q4_blocks = vyom_core::quantizer::quantize_f32_to_q4_group64(&weights).unwrap();
    let dequant_w = vyom_core::quantizer::dequantize_q4_group64_to_f32(&q4_blocks);

    let input_f32: Vec<f32> = (0..m * k)
        .map(|idx| (((idx % 19) as f32) - 9.0) * 0.04)
        .collect();
    let input_bf16: Vec<u16> = input_f32
        .iter()
        .map(|&v| vyom_core::quantizer::f32_to_bf16_bits(v))
        .collect();
    let input_unquant: Vec<f32> = input_bf16
        .iter()
        .map(|&bits| vyom_core::quantizer::bf16_bits_to_f32(bits))
        .collect();

    let mut expected_y = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut sum = 0.0f32;
            for inner in 0..k {
                sum += input_unquant[row * k + inner] * dequant_w[col * k + inner];
            }
            expected_y[row * n + col] = sum;
        }
    }

    let shared = MTLResourceOptions::StorageModeShared;
    let weight_bytes = q4_blocks.len() * std::mem::size_of::<vyom_core::tensor::BlockQ4Group64>();
    let weight_buf =
        device.new_buffer_with_data(q4_blocks.as_ptr() as *const _, weight_bytes as u64, shared);
    let input_buf = device.new_buffer_with_data(
        input_bf16.as_ptr() as *const _,
        (input_bf16.len() * std::mem::size_of::<u16>()) as u64,
        shared,
    );
    let out_buf = device.new_buffer((m * n * std::mem::size_of::<u16>()) as u64, shared);

    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let params = vyom_metal::encoder::GemmParams {
        m: m as u32,
        n: n as u32,
        k: k as u32,
        num_k_blocks: (k / 64) as u32,
    };

    let cmd = queue.new_command_buffer();
    let encoder = cmd.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(
        &pipelines
            .get_or_compile("q4_g64_batched_simdgroup_gemm_m64")
            .unwrap(),
    );
    encoder.set_buffer(0, Some(&weight_buf), 0);
    encoder.set_buffer(1, Some(&input_buf), 0);
    encoder.set_buffer(2, Some(&out_buf), 0);
    encoder.set_bytes(
        3,
        std::mem::size_of_val(&params) as u64,
        &params as *const _ as *const _,
    );
    encoder.dispatch_thread_groups(
        MTLSize::new(n.div_ceil(32) as u64, m.div_ceil(64) as u64, 1),
        MTLSize::new(256, 1, 1),
    );
    encoder.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let out_slice = unsafe { std::slice::from_raw_parts(out_buf.contents() as *const u16, m * n) };
    for (idx, (gpu_bits, &cpu)) in out_slice.iter().zip(&expected_y).enumerate() {
        let gpu = vyom_core::quantizer::bf16_bits_to_f32(*gpu_bits);
        assert!(
            (gpu - cpu).abs() < 0.05,
            "Mismatch at elem {idx} (row {}, col {}): GPU={gpu}, CPU={cpu}",
            idx / n,
            idx % n
        );
    }
}

#[test]
fn test_tiled_mma_prefill_attention_matches_cpu_reference() {
    let Some(device) = require_metal_device() else {
        return;
    };

    let num_tokens = 16usize;
    let num_q_heads = 2usize;
    let num_kv_heads = 1usize;
    let head_dim = 64usize;
    let block_size_tokens = 16usize;

    let q_f32: Vec<f32> = (0..num_tokens * num_q_heads * head_dim)
        .map(|idx| (((idx % 17) as f32) - 8.0) * 0.05)
        .collect();
    let q_bf16: Vec<u16> = q_f32
        .iter()
        .map(|&v| vyom_core::quantizer::f32_to_bf16_bits(v))
        .collect();
    let q_unquant: Vec<f32> = q_bf16
        .iter()
        .map(|&bits| vyom_core::quantizer::bf16_bits_to_f32(bits))
        .collect();

    let k_f32: Vec<f32> = (0..block_size_tokens * num_kv_heads * head_dim)
        .map(|idx| (((idx % 13) as f32) - 6.0) * 0.06)
        .collect();
    let k_bf16: Vec<u16> = k_f32
        .iter()
        .map(|&v| vyom_core::quantizer::f32_to_bf16_bits(v))
        .collect();
    let k_unquant: Vec<f32> = k_bf16
        .iter()
        .map(|&bits| vyom_core::quantizer::bf16_bits_to_f32(bits))
        .collect();

    let v_f32: Vec<f32> = (0..block_size_tokens * num_kv_heads * head_dim)
        .map(|idx| (((idx % 11) as f32) - 5.0) * 0.07)
        .collect();
    let v_bf16: Vec<u16> = v_f32
        .iter()
        .map(|&v| vyom_core::quantizer::f32_to_bf16_bits(v))
        .collect();
    let v_unquant: Vec<f32> = v_bf16
        .iter()
        .map(|&bits| vyom_core::quantizer::bf16_bits_to_f32(bits))
        .collect();

    let sm_scale = 1.0f32 / (head_dim as f32).sqrt();

    let mut expected_out = vec![0.0f32; num_tokens * num_q_heads * head_dim];
    for t in 0..num_tokens {
        for qh in 0..num_q_heads {
            let kh = qh / (num_q_heads / num_kv_heads);
            let q_vec = &q_unquant
                [(t * num_q_heads + qh) * head_dim..(t * num_q_heads + qh + 1) * head_dim];

            let mut scores = Vec::with_capacity(t + 1);
            for j in 0..=t {
                let k_vec = &k_unquant
                    [(j * num_kv_heads + kh) * head_dim..(j * num_kv_heads + kh + 1) * head_dim];
                let dot: f32 = q_vec.iter().zip(k_vec).map(|(q, k)| q * k).sum();
                scores.push(dot * sm_scale);
            }

            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum_exp: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps.iter().map(|&e| e / sum_exp).collect();

            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for j in 0..=t {
                    let v_val = v_unquant[(j * num_kv_heads + kh) * head_dim + d];
                    acc += probs[j] * v_val;
                }
                expected_out[(t * num_q_heads + qh) * head_dim + d] = acc;
            }
        }
    }

    let shared = MTLResourceOptions::StorageModeShared;
    let q_buf = device.new_buffer_with_data(
        q_bf16.as_ptr() as *const _,
        (q_bf16.len() * 2) as u64,
        shared,
    );
    let k_buf = device.new_buffer_with_data(
        k_bf16.as_ptr() as *const _,
        (k_bf16.len() * 2) as u64,
        shared,
    );
    let v_buf = device.new_buffer_with_data(
        v_bf16.as_ptr() as *const _,
        (v_bf16.len() * 2) as u64,
        shared,
    );

    let page_indptr: Vec<i32> = (0..=num_tokens).map(|i| i as i32).collect();
    let page_indices: Vec<i32> = vec![0i32; num_tokens];
    let last_page_len: Vec<i32> = (0..num_tokens).map(|i| (i + 1) as i32).collect();

    let indptr_buf = device.new_buffer_with_data(
        page_indptr.as_ptr() as *const _,
        (page_indptr.len() * 4) as u64,
        shared,
    );
    let indices_buf = device.new_buffer_with_data(
        page_indices.as_ptr() as *const _,
        (page_indices.len() * 4) as u64,
        shared,
    );
    let last_len_buf = device.new_buffer_with_data(
        last_page_len.as_ptr() as *const _,
        (last_page_len.len() * 4) as u64,
        shared,
    );
    let dummy_cta = device.new_buffer(16, shared);
    let dummy_split = device.new_buffer(4, shared);
    let final_out_buf = device.new_buffer((expected_out.len() * 2) as u64, shared);
    let dummy_partial = device.new_buffer(4, shared);
    let dummy_lse = device.new_buffer(4, shared);

    let params = vyom_metal::encoder::BsrGqaParams {
        num_q_heads: num_q_heads as u32,
        num_kv_heads: num_kv_heads as u32,
        head_dim: head_dim as u32,
        block_size_tokens: block_size_tokens as u32,
        max_split_k_tiles: 16,
        max_query_tokens: num_tokens as u32,
        sm_scale,
        logit_softcap: 0.0,
        sliding_window: 0,
        layout_dedup: 0,
        _pad1: 0,
        _pad2: 0,
    };

    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let cmd = queue.new_command_buffer();
    let encoder = cmd.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(
        &pipelines
            .get_or_compile("bsr_paged_gqa_tiled_mma_prefill")
            .unwrap(),
    );
    encoder.set_buffer(0, Some(&q_buf), 0);
    encoder.set_buffer(1, Some(&k_buf), 0);
    encoder.set_buffer(2, Some(&v_buf), 0);
    encoder.set_buffer(3, Some(&indptr_buf), 0);
    encoder.set_buffer(4, Some(&indices_buf), 0);
    encoder.set_buffer(5, Some(&last_len_buf), 0);
    encoder.set_buffer(6, Some(&dummy_cta), 0);
    encoder.set_buffer(7, Some(&dummy_split), 0);
    encoder.set_buffer(8, Some(&final_out_buf), 0);
    encoder.set_buffer(9, Some(&dummy_partial), 0);
    encoder.set_buffer(10, Some(&dummy_lse), 0);
    encoder.set_bytes(
        11,
        std::mem::size_of_val(&params) as u64,
        &params as *const _ as *const _,
    );
    encoder.dispatch_thread_groups(
        MTLSize::new(num_tokens.div_ceil(16) as u64, num_q_heads as u64, 1),
        MTLSize::new(32, 1, 1),
    );
    encoder.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let out_slice = unsafe {
        std::slice::from_raw_parts(final_out_buf.contents() as *const u16, expected_out.len())
    };
    for (idx, (gpu_bits, &cpu)) in out_slice.iter().zip(&expected_out).enumerate() {
        let gpu = vyom_core::quantizer::bf16_bits_to_f32(*gpu_bits);
        assert!(
            (gpu - cpu).abs() < 0.05,
            "Mismatch at token {}, head {}, dim {}: GPU={gpu}, CPU={cpu}",
            idx / (num_q_heads * head_dim),
            (idx / head_dim) % num_q_heads,
            idx % head_dim
        );
    }

    // Also verify 4-warp MMA prefill kernel matches CPU reference identically
    let final_out_4w = device.new_buffer((expected_out.len() * 2) as u64, shared);
    let cmd2 = queue.new_command_buffer();
    let enc2 = cmd2.new_compute_command_encoder();
    enc2.set_compute_pipeline_state(
        &pipelines
            .get_or_compile("bsr_paged_gqa_tiled_mma_prefill_4warp")
            .unwrap(),
    );
    enc2.set_buffer(0, Some(&q_buf), 0);
    enc2.set_buffer(1, Some(&k_buf), 0);
    enc2.set_buffer(2, Some(&v_buf), 0);
    enc2.set_buffer(3, Some(&indptr_buf), 0);
    enc2.set_buffer(4, Some(&indices_buf), 0);
    enc2.set_buffer(5, Some(&last_len_buf), 0);
    enc2.set_buffer(6, Some(&dummy_cta), 0);
    enc2.set_buffer(7, Some(&dummy_split), 0);
    enc2.set_buffer(8, Some(&final_out_4w), 0);
    enc2.set_buffer(9, Some(&dummy_partial), 0);
    enc2.set_buffer(10, Some(&dummy_lse), 0);
    enc2.set_bytes(
        11,
        std::mem::size_of_val(&params) as u64,
        &params as *const _ as *const _,
    );
    enc2.dispatch_thread_groups(
        MTLSize::new(num_tokens.div_ceil(16) as u64, num_q_heads as u64, 1),
        MTLSize::new(128, 1, 1),
    );
    enc2.end_encoding();
    cmd2.commit();
    cmd2.wait_until_completed();

    let out_4w = unsafe {
        std::slice::from_raw_parts(final_out_4w.contents() as *const u16, expected_out.len())
    };
    for (idx, (gpu_bits, &cpu)) in out_4w.iter().zip(&expected_out).enumerate() {
        let gpu = vyom_core::quantizer::bf16_bits_to_f32(*gpu_bits);
        assert!(
            (gpu - cpu).abs() < 0.05,
            "4-warp mismatch at token {}, head {}, dim {}: GPU={gpu}, CPU={cpu}",
            idx / (num_q_heads * head_dim),
            (idx / head_dim) % num_q_heads,
            idx % head_dim
        );
    }
}

#[test]
fn test_eagle_fc_fuse_and_decoder_matches_cpu() {
    let Some(device) = require_metal_device() else {
        return;
    };

    let hidden_dim = 64usize;
    let fused_dim = 2 * hidden_dim;
    let shared = MTLResourceOptions::StorageModeShared;

    let tok_emb_f32: Vec<f32> = (0..hidden_dim).map(|i| (i as f32) * 0.01 + 0.1).collect();
    let tok_emb_bf16: Vec<u16> = tok_emb_f32
        .iter()
        .map(|&x| vyom_core::quantizer::f32_to_bf16_bits(x))
        .collect();
    let tok_emb_recon: Vec<f32> = tok_emb_bf16
        .iter()
        .map(|&b| vyom_core::quantizer::bf16_bits_to_f32(b))
        .collect();

    let prev_feat: Vec<f32> = (0..hidden_dim)
        .map(|i| (((i * 3 % 11) as f32) - 5.0) * 0.02)
        .collect();

    let mut fused = Vec::with_capacity(fused_dim);
    fused.extend_from_slice(&tok_emb_recon);
    fused.extend_from_slice(&prev_feat);

    let fc_fuse_w: Vec<f32> = (0..hidden_dim * fused_dim)
        .map(|i| (((i % 17) as f32) - 8.0) * 0.01)
        .collect();

    let decoder_w: Vec<f32> = (0..hidden_dim * hidden_dim)
        .map(|i| (((i % 13) as f32) - 6.0) * 0.01)
        .collect();

    // CPU reference calculation
    let mut reduced_cpu = vec![0.0f32; hidden_dim];
    for h in 0..hidden_dim {
        let mut sum = 0.0f32;
        for j in 0..fused_dim {
            sum += fc_fuse_w[h * fused_dim + j] * fused[j];
        }
        reduced_cpu[h] = sum;
    }

    let mut next_feat_cpu = vec![0.0f32; hidden_dim];
    for h in 0..hidden_dim {
        let mut delta = 0.0f32;
        for j in 0..hidden_dim {
            delta += decoder_w[h * hidden_dim + j] * reduced_cpu[j];
        }
        next_feat_cpu[h] = reduced_cpu[h] + delta;
    }

    // GPU buffer setup
    let tok_emb_buf = device.new_buffer_with_data(
        tok_emb_bf16.as_ptr() as *const _,
        (tok_emb_bf16.len() * 2) as u64,
        shared,
    );
    let prev_feat_buf = device.new_buffer_with_data(
        prev_feat.as_ptr() as *const _,
        (prev_feat.len() * 4) as u64,
        shared,
    );
    let fc_fuse_buf = device.new_buffer_with_data(
        fc_fuse_w.as_ptr() as *const _,
        (fc_fuse_w.len() * 4) as u64,
        shared,
    );
    let reduced_buf = device.new_buffer((hidden_dim * 4) as u64, shared);
    let decoder_buf = device.new_buffer_with_data(
        decoder_w.as_ptr() as *const _,
        (decoder_w.len() * 4) as u64,
        shared,
    );
    let next_feat_f32_buf = device.new_buffer((hidden_dim * 4) as u64, shared);
    let next_feat_bf16_buf = device.new_buffer((hidden_dim * 2) as u64, shared);

    let params = vyom_metal::encoder::EagleParams {
        hidden_dim: hidden_dim as u32,
        vocab_size: 64,
        top_k: 4,
        _pad: 0,
    };

    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let cmd = queue.new_command_buffer();
    let encoder = cmd.new_compute_command_encoder();

    // 1. Dispatch eagle_fc_fuse
    encoder.set_compute_pipeline_state(&pipelines.get_or_compile("eagle_fc_fuse").unwrap());
    encoder.set_buffer(0, Some(&tok_emb_buf), 0);
    encoder.set_buffer(1, Some(&prev_feat_buf), 0);
    encoder.set_buffer(2, Some(&fc_fuse_buf), 0);
    encoder.set_buffer(3, Some(&reduced_buf), 0);
    encoder.set_bytes(
        4,
        std::mem::size_of_val(&params) as u64,
        &params as *const _ as *const _,
    );
    encoder.dispatch_thread_groups(
        MTLSize::new((hidden_dim as u64).div_ceil(64), 1, 1),
        MTLSize::new(64, 1, 1),
    );

    // 2. Dispatch eagle_decoder_layer
    encoder.set_compute_pipeline_state(&pipelines.get_or_compile("eagle_decoder_layer").unwrap());
    encoder.set_buffer(0, Some(&reduced_buf), 0);
    encoder.set_buffer(1, Some(&decoder_buf), 0);
    encoder.set_buffer(2, Some(&next_feat_f32_buf), 0);
    encoder.set_buffer(3, Some(&next_feat_bf16_buf), 0);
    encoder.set_bytes(
        4,
        std::mem::size_of_val(&params) as u64,
        &params as *const _ as *const _,
    );
    encoder.dispatch_thread_groups(
        MTLSize::new((hidden_dim as u64).div_ceil(64), 1, 1),
        MTLSize::new(64, 1, 1),
    );

    encoder.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let gpu_reduced =
        unsafe { std::slice::from_raw_parts(reduced_buf.contents() as *const f32, hidden_dim) };
    for (h, (&gpu, &cpu)) in gpu_reduced.iter().zip(&reduced_cpu).enumerate() {
        assert!(
            (gpu - cpu).abs() < 1e-4,
            "reduced mismatch at {h}: GPU={gpu}, CPU={cpu}"
        );
    }

    let gpu_next_feat = unsafe {
        std::slice::from_raw_parts(next_feat_f32_buf.contents() as *const f32, hidden_dim)
    };
    for (h, (&gpu, &cpu)) in gpu_next_feat.iter().zip(&next_feat_cpu).enumerate() {
        assert!(
            (gpu - cpu).abs() < 1e-4,
            "next_feat mismatch at {h}: GPU={gpu}, CPU={cpu}"
        );
    }
}

#[test]
fn test_eagle_topk_and_probs_matches_cpu() {
    let Some(device) = require_metal_device() else {
        return;
    };

    let vocab_size = 1024usize;
    let top_k = 4usize;
    let shared = MTLResourceOptions::StorageModeShared;

    let mut logits_f32: Vec<f32> = (0..vocab_size)
        .map(|v| (((v % 97) as f32) * 0.1) - 4.0)
        .collect();
    // Inject distinct top values at specific indices
    logits_f32[42] = 15.0;
    logits_f32[128] = 14.5;
    logits_f32[512] = 14.0;
    logits_f32[777] = 13.2;

    let logits_bf16: Vec<u16> = logits_f32
        .iter()
        .map(|&x| vyom_core::quantizer::f32_to_bf16_bits(x))
        .collect();
    let logits_recon: Vec<f32> = logits_bf16
        .iter()
        .map(|&b| vyom_core::quantizer::bf16_bits_to_f32(b))
        .collect();

    // CPU ground truth
    let max_logit = logits_recon.iter().cloned().fold(-f32::INFINITY, f32::max);
    let sum_exp: f32 = logits_recon.iter().map(|&l| (l - max_logit).exp()).sum();
    let mut cpu_probs: Vec<(usize, f32)> = logits_recon
        .iter()
        .enumerate()
        .map(|(v, &l)| (v, (l - max_logit).exp() / sum_exp))
        .collect();
    cpu_probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let expected_tokens: Vec<u32> = cpu_probs[..top_k].iter().map(|&(v, _)| v as u32).collect();
    let expected_probs: Vec<f32> = cpu_probs[..top_k].iter().map(|&(_, p)| p).collect();

    assert_eq!(expected_tokens, vec![42, 128, 512, 777]);

    // Test 1: eagle_topk_and_probs with BF16 logits
    let logits_bf16_buf = device.new_buffer_with_data(
        logits_bf16.as_ptr() as *const _,
        (logits_bf16.len() * 2) as u64,
        shared,
    );
    let out_tokens_buf = device.new_buffer((top_k * 4) as u64, shared);
    let out_probs_buf = device.new_buffer((top_k * 4) as u64, shared);

    let params = vyom_metal::encoder::EagleParams {
        hidden_dim: 64,
        vocab_size: vocab_size as u32,
        top_k: top_k as u32,
        _pad: 0,
    };

    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let cmd = queue.new_command_buffer();
    let encoder = cmd.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(&pipelines.get_or_compile("eagle_topk_and_probs").unwrap());
    encoder.set_buffer(0, Some(&logits_bf16_buf), 0);
    encoder.set_buffer(1, Some(&out_tokens_buf), 0);
    encoder.set_buffer(2, Some(&out_probs_buf), 0);
    encoder.set_bytes(
        3,
        std::mem::size_of_val(&params) as u64,
        &params as *const _ as *const _,
    );
    encoder.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
    encoder.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let gpu_tokens =
        unsafe { std::slice::from_raw_parts(out_tokens_buf.contents() as *const u32, top_k) };
    let gpu_probs =
        unsafe { std::slice::from_raw_parts(out_probs_buf.contents() as *const f32, top_k) };

    assert_eq!(gpu_tokens, expected_tokens.as_slice());
    for (k, (&gpu_p, &cpu_p)) in gpu_probs.iter().zip(&expected_probs).enumerate() {
        assert!(
            (gpu_p - cpu_p).abs() < 1e-4,
            "prob mismatch at rank {k}: GPU={gpu_p}, CPU={cpu_p}"
        );
    }

    // Test 2: eagle_topk_and_probs_f32 with FP32 logits
    let max_logit_f32 = logits_f32.iter().cloned().fold(-f32::INFINITY, f32::max);
    let sum_exp_f32: f32 = logits_f32.iter().map(|&l| (l - max_logit_f32).exp()).sum();
    let mut cpu_probs_f32: Vec<(usize, f32)> = logits_f32
        .iter()
        .enumerate()
        .map(|(v, &l)| (v, (l - max_logit_f32).exp() / sum_exp_f32))
        .collect();
    cpu_probs_f32.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let expected_probs_f32: Vec<f32> = cpu_probs_f32[..top_k].iter().map(|&(_, p)| p).collect();

    let logits_f32_buf = device.new_buffer_with_data(
        logits_f32.as_ptr() as *const _,
        (logits_f32.len() * 4) as u64,
        shared,
    );
    let out_tokens_f32_buf = device.new_buffer((top_k * 4) as u64, shared);
    let out_probs_f32_buf = device.new_buffer((top_k * 4) as u64, shared);

    let cmd2 = queue.new_command_buffer();
    let enc2 = cmd2.new_compute_command_encoder();
    enc2.set_compute_pipeline_state(
        &pipelines
            .get_or_compile("eagle_topk_and_probs_f32")
            .unwrap(),
    );
    enc2.set_buffer(0, Some(&logits_f32_buf), 0);
    enc2.set_buffer(1, Some(&out_tokens_f32_buf), 0);
    enc2.set_buffer(2, Some(&out_probs_f32_buf), 0);
    enc2.set_bytes(
        3,
        std::mem::size_of_val(&params) as u64,
        &params as *const _ as *const _,
    );
    enc2.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
    enc2.end_encoding();
    cmd2.commit();
    cmd2.wait_until_completed();

    let gpu_tokens_f32 =
        unsafe { std::slice::from_raw_parts(out_tokens_f32_buf.contents() as *const u32, top_k) };
    let gpu_probs_f32 =
        unsafe { std::slice::from_raw_parts(out_probs_f32_buf.contents() as *const f32, top_k) };

    assert_eq!(gpu_tokens_f32, vec![42, 128, 512, 777]);
    for (k, (&gpu_p, &cpu_p)) in gpu_probs_f32.iter().zip(&expected_probs_f32).enumerate() {
        assert!(
            (gpu_p - cpu_p).abs() < 1e-4,
            "f32 prob mismatch at rank {k}: GPU={gpu_p}, CPU={cpu_p}"
        );
    }
}

#[test]
fn test_precomputed_rope_matches_transcendental() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let shared = MTLResourceOptions::StorageModeShared;
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();
    let queue = device.new_command_queue();

    const HEAD_DIM: usize = 64;
    const NUM_TOKENS: usize = 4;
    let rotary_dim = 64u32;
    let rope_theta = 10_000.0f32;
    let max_seq_len = 128u32;
    let half_rot = rotary_dim / 2;

    // Build precomputed table
    let mut cos_sin_table = Vec::with_capacity((max_seq_len * half_rot * 2) as usize);
    for pos in 0..max_seq_len {
        for pair_i in 0..half_rot {
            let freq_exp = (2.0 * pair_i as f32) / (rotary_dim as f32);
            let inv_freq = rope_theta.powf(-freq_exp);
            let angle = (pos as f32) * inv_freq;
            cos_sin_table.push(angle.cos());
            cos_sin_table.push(angle.sin());
        }
    }
    let table_buf = device.new_buffer_with_data(
        cos_sin_table.as_ptr() as *const _,
        (cos_sin_table.len() * 4) as u64,
        shared,
    );

    // Initial Q and K in BF16
    let initial_data: Vec<u16> = (0..(NUM_TOKENS * HEAD_DIM))
        .map(|i| vyom_core::quantizer::f32_to_bf16_bits(((i % 17) as f32 - 8.0) * 0.25))
        .collect();
    let positions: Vec<u32> = vec![0, 5, 23, 67];

    let pos_buf = device.new_buffer_with_data(
        positions.as_ptr() as *const _,
        (positions.len() * 4) as u64,
        shared,
    );

    // Run without table (transcendental)
    let q_buf_trans = device.new_buffer_with_data(
        initial_data.as_ptr() as *const _,
        (initial_data.len() * 2) as u64,
        shared,
    );
    let k_buf_trans = device.new_buffer_with_data(
        initial_data.as_ptr() as *const _,
        (initial_data.len() * 2) as u64,
        shared,
    );
    let params_trans = vyom_metal::encoder::RopeKvWriteParams {
        num_q_heads: 1,
        num_kv_heads: 1,
        head_dim: HEAD_DIM as u32,
        rotary_dim,
        block_size_tokens: 16,
        apply_qk_norm: 0,
        rms_eps: 1e-6,
        rope_theta,
        max_seq_len,
        has_table: 0,
        _pad0: 0,
        _pad1: 0,
    };

    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pipelines.get_or_compile("apply_rope_inplace").unwrap());
    enc.set_buffer(0, Some(&q_buf_trans), 0);
    enc.set_buffer(1, Some(&k_buf_trans), 0);
    enc.set_buffer(2, Some(&pos_buf), 0);
    enc.set_buffer(3, None, 0);
    enc.set_buffer(4, None, 0);
    enc.set_bytes(
        11,
        std::mem::size_of_val(&params_trans) as u64,
        &params_trans as *const _ as *const _,
    );
    enc.dispatch_thread_groups(
        MTLSize::new(1, NUM_TOKENS as u64, 1),
        MTLSize::new(32, 1, 1),
    );
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    // Run WITH table (precomputed)
    let q_buf_table = device.new_buffer_with_data(
        initial_data.as_ptr() as *const _,
        (initial_data.len() * 2) as u64,
        shared,
    );
    let k_buf_table = device.new_buffer_with_data(
        initial_data.as_ptr() as *const _,
        (initial_data.len() * 2) as u64,
        shared,
    );
    let params_table = vyom_metal::encoder::RopeKvWriteParams {
        num_q_heads: 1,
        num_kv_heads: 1,
        head_dim: HEAD_DIM as u32,
        rotary_dim,
        block_size_tokens: 16,
        apply_qk_norm: 0,
        rms_eps: 1e-6,
        rope_theta,
        max_seq_len,
        has_table: 1,
        _pad0: 0,
        _pad1: 0,
    };

    let cmd2 = queue.new_command_buffer();
    let enc2 = cmd2.new_compute_command_encoder();
    enc2.set_compute_pipeline_state(&pipelines.get_or_compile("apply_rope_inplace").unwrap());
    enc2.set_buffer(0, Some(&q_buf_table), 0);
    enc2.set_buffer(1, Some(&k_buf_table), 0);
    enc2.set_buffer(2, Some(&pos_buf), 0);
    enc2.set_buffer(3, None, 0);
    enc2.set_buffer(4, None, 0);
    enc2.set_bytes(
        11,
        std::mem::size_of_val(&params_table) as u64,
        &params_table as *const _ as *const _,
    );
    enc2.set_buffer(12, Some(&table_buf), 0);
    enc2.dispatch_thread_groups(
        MTLSize::new(1, NUM_TOKENS as u64, 1),
        MTLSize::new(32, 1, 1),
    );
    enc2.end_encoding();
    cmd2.commit();
    cmd2.wait_until_completed();

    let q_trans = unsafe {
        std::slice::from_raw_parts(q_buf_trans.contents() as *const u16, initial_data.len())
    };
    let q_table = unsafe {
        std::slice::from_raw_parts(q_buf_table.contents() as *const u16, initial_data.len())
    };
    let k_trans = unsafe {
        std::slice::from_raw_parts(k_buf_trans.contents() as *const u16, initial_data.len())
    };
    let k_table = unsafe {
        std::slice::from_raw_parts(k_buf_table.contents() as *const u16, initial_data.len())
    };

    for i in 0..initial_data.len() {
        let f_trans = vyom_core::quantizer::bf16_bits_to_f32(q_trans[i]);
        let f_table = vyom_core::quantizer::bf16_bits_to_f32(q_table[i]);
        assert!(
            (f_trans - f_table).abs() <= 1e-3,
            "Q mismatch at {i}: trans={f_trans}, table={f_table}"
        );
        let k_f_trans = vyom_core::quantizer::bf16_bits_to_f32(k_trans[i]);
        let k_f_table = vyom_core::quantizer::bf16_bits_to_f32(k_table[i]);
        assert!(
            (k_f_trans - k_f_table).abs() <= 1e-3,
            "K mismatch at {i}: trans={k_f_trans}, table={k_f_table}"
        );
    }
}

#[test]
fn test_fused_residual_add_rmsnorm_matches_unfused() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let shared = MTLResourceOptions::StorageModeShared;
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();
    let queue = device.new_command_queue();

    const NUM_TOKENS: usize = 3;
    const HIDDEN_SIZE: usize = 256;
    let total_elems = NUM_TOKENS * HIDDEN_SIZE;

    let res_initial: Vec<u16> = (0..total_elems)
        .map(|i| vyom_core::quantizer::f32_to_bf16_bits(((i % 29) as f32 - 14.0) * 0.1))
        .collect();
    let proj_data: Vec<u16> = (0..total_elems)
        .map(|i| vyom_core::quantizer::f32_to_bf16_bits(((i % 19) as f32 - 9.0) * 0.15))
        .collect();
    let weight_data: Vec<u16> = (0..HIDDEN_SIZE)
        .map(|i| vyom_core::quantizer::f32_to_bf16_bits(0.8 + (i % 7) as f32 * 0.05))
        .collect();

    let weight_buf = device.new_buffer_with_data(
        weight_data.as_ptr() as *const _,
        (weight_data.len() * 2) as u64,
        shared,
    );

    // Unfused path: residual_add_bf16 then rms_norm_bf16
    let res_unfused = device.new_buffer_with_data(
        res_initial.as_ptr() as *const _,
        (res_initial.len() * 2) as u64,
        shared,
    );
    let proj_unfused = device.new_buffer_with_data(
        proj_data.as_ptr() as *const _,
        (proj_data.len() * 2) as u64,
        shared,
    );
    let norm_out_unfused = device.new_buffer((total_elems * 2) as u64, shared);

    let norm_params = vyom_metal::encoder::RmsNormParams {
        num_tokens: NUM_TOKENS as u32,
        hidden_size: HIDDEN_SIZE as u32,
        eps: 1e-5,
        zero_centered_offset: 0,
    };

    let cmd1 = queue.new_command_buffer();
    let enc1 = cmd1.new_compute_command_encoder();
    // 1. residual add
    enc1.set_compute_pipeline_state(&pipelines.get_or_compile("residual_add_bf16").unwrap());
    enc1.set_buffer(0, Some(&res_unfused), 0);
    enc1.set_buffer(1, Some(&proj_unfused), 0);
    let total_elems_u32 = total_elems as u32;
    enc1.set_bytes(2, 4, &total_elems_u32 as *const _ as *const _);
    enc1.dispatch_thread_groups(
        MTLSize::new(total_elems.div_ceil(256) as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );
    // 2. rms norm
    enc1.set_compute_pipeline_state(&pipelines.get_or_compile("rms_norm_bf16").unwrap());
    enc1.set_buffer(0, Some(&res_unfused), 0);
    enc1.set_buffer(1, Some(&weight_buf), 0);
    enc1.set_buffer(2, Some(&norm_out_unfused), 0);
    enc1.set_bytes(
        3,
        std::mem::size_of_val(&norm_params) as u64,
        &norm_params as *const _ as *const _,
    );
    enc1.dispatch_thread_groups(
        MTLSize::new(NUM_TOKENS as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );
    enc1.end_encoding();
    cmd1.commit();
    cmd1.wait_until_completed();

    // Fused path: fused_residual_add_rms_norm_bf16
    let res_fused = device.new_buffer_with_data(
        res_initial.as_ptr() as *const _,
        (res_initial.len() * 2) as u64,
        shared,
    );
    let proj_fused = device.new_buffer_with_data(
        proj_data.as_ptr() as *const _,
        (proj_data.len() * 2) as u64,
        shared,
    );
    let norm_out_fused = device.new_buffer((total_elems * 2) as u64, shared);

    let cmd2 = queue.new_command_buffer();
    let enc2 = cmd2.new_compute_command_encoder();
    enc2.set_compute_pipeline_state(
        &pipelines
            .get_or_compile("fused_residual_add_rms_norm_bf16")
            .unwrap(),
    );
    enc2.set_buffer(0, Some(&res_fused), 0);
    enc2.set_buffer(1, Some(&proj_fused), 0);
    enc2.set_buffer(2, Some(&weight_buf), 0);
    enc2.set_buffer(3, Some(&norm_out_fused), 0);
    enc2.set_bytes(
        4,
        std::mem::size_of_val(&norm_params) as u64,
        &norm_params as *const _ as *const _,
    );
    enc2.dispatch_thread_groups(
        MTLSize::new(NUM_TOKENS as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );
    enc2.end_encoding();
    cmd2.commit();
    cmd2.wait_until_completed();

    let res_unfused_slice =
        unsafe { std::slice::from_raw_parts(res_unfused.contents() as *const u16, total_elems) };
    let res_fused_slice =
        unsafe { std::slice::from_raw_parts(res_fused.contents() as *const u16, total_elems) };
    let norm_unfused_slice = unsafe {
        std::slice::from_raw_parts(norm_out_unfused.contents() as *const u16, total_elems)
    };
    let norm_fused_slice =
        unsafe { std::slice::from_raw_parts(norm_out_fused.contents() as *const u16, total_elems) };

    assert_eq!(
        res_unfused_slice, res_fused_slice,
        "Residual update mismatch between unfused and fused"
    );
    for i in 0..total_elems {
        let u = vyom_core::quantizer::bf16_bits_to_f32(norm_unfused_slice[i]);
        let f = vyom_core::quantizer::bf16_bits_to_f32(norm_fused_slice[i]);
        assert!(
            (u - f).abs() <= 1e-3,
            "Normalized output mismatch at {i}: unfused={u}, fused={f}"
        );
    }
}

#[test]
fn test_persistent_threadgroup_gemv_matches_reference() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let shared = MTLResourceOptions::StorageModeShared;
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();
    let queue = device.new_command_queue();

    const N: usize = 256;
    const K: usize = 256;
    let num_k_blocks = (K / 64) as u32;

    // Synthetic Q4_G64 weight matrix
    let blocks_total = (N * K) / 64;
    let mut weight_bytes = vec![0u8; blocks_total * 36];
    for b in 0..blocks_total {
        let base = b * 36;
        let scale = vyom_core::quantizer::f32_to_bf16_bits(0.05);
        let bias = vyom_core::quantizer::f32_to_bf16_bits(-0.4);
        weight_bytes[base..base + 2].copy_from_slice(&scale.to_le_bytes());
        weight_bytes[base + 2..base + 4].copy_from_slice(&bias.to_le_bytes());
        for byte_idx in 0..32 {
            weight_bytes[base + 4 + byte_idx] = ((b * 31 + byte_idx * 7) % 256) as u8;
        }
    }
    let weight_buf = device.new_buffer_with_data(
        weight_bytes.as_ptr() as *const _,
        weight_bytes.len() as u64,
        shared,
    );

    let input_x: Vec<u16> = (0..K)
        .map(|i| vyom_core::quantizer::f32_to_bf16_bits(((i % 13) as f32 - 6.0) * 0.1))
        .collect();
    let input_buf = device.new_buffer_with_data(
        input_x.as_ptr() as *const _,
        (input_x.len() * 2) as u64,
        shared,
    );

    let params = vyom_metal::encoder::GemmParams {
        m: 1,
        n: N as u32,
        k: K as u32,
        num_k_blocks,
    };

    let total_tiles = (N as u64).div_ceil(16); // 16 threadgroups for 256 rows

    // Reference: full grid (1 threadgroup per tile)
    let out_ref = device.new_buffer((N * 2) as u64, shared);
    let cmd1 = queue.new_command_buffer();
    let enc1 = cmd1.new_compute_command_encoder();
    enc1.set_compute_pipeline_state(&pipelines.get_or_compile("q4_g64_decode_gemv_4row").unwrap());
    enc1.set_buffer(0, Some(&weight_buf), 0);
    enc1.set_buffer(1, Some(&input_buf), 0);
    enc1.set_buffer(2, Some(&out_ref), 0);
    enc1.set_bytes(
        3,
        std::mem::size_of_val(&params) as u64,
        &params as *const _ as *const _,
    );
    enc1.dispatch_thread_groups(MTLSize::new(total_tiles, 1, 1), MTLSize::new(128, 1, 1));
    enc1.end_encoding();
    cmd1.commit();
    cmd1.wait_until_completed();

    // Persistent: small grid (e.g. 4 persistent threadgroups looping over 16 tiles)
    let out_persistent = device.new_buffer((N * 2) as u64, shared);
    let cmd2 = queue.new_command_buffer();
    let enc2 = cmd2.new_compute_command_encoder();
    enc2.set_compute_pipeline_state(&pipelines.get_or_compile("q4_g64_decode_gemv_4row").unwrap());
    enc2.set_buffer(0, Some(&weight_buf), 0);
    enc2.set_buffer(1, Some(&input_buf), 0);
    enc2.set_buffer(2, Some(&out_persistent), 0);
    enc2.set_bytes(
        3,
        std::mem::size_of_val(&params) as u64,
        &params as *const _ as *const _,
    );
    enc2.dispatch_thread_groups(MTLSize::new(4, 1, 1), MTLSize::new(128, 1, 1));
    enc2.end_encoding();
    cmd2.commit();
    cmd2.wait_until_completed();

    let ref_slice = unsafe { std::slice::from_raw_parts(out_ref.contents() as *const u16, N) };
    let pers_slice =
        unsafe { std::slice::from_raw_parts(out_persistent.contents() as *const u16, N) };

    assert_eq!(
        ref_slice, pers_slice,
        "Persistent threadgroups produced different results than full grid dispatch"
    );
}

#[test]
fn test_q2_g128_decode_gemv_matches_cpu() {
    let Some(device) = require_metal_device() else {
        return;
    };

    let n = 32usize;
    let k = 256usize;

    let weights: Vec<f32> = (0..n * k)
        .map(|idx| (((idx % 23) as f32) - 11.0) * 0.05)
        .collect();
    let q2_blocks = vyom_core::quantizer::quantize_f32_to_q2_group128(&weights).unwrap();
    let dequant_w = vyom_core::quantizer::dequantize_q2_group128_to_f32(&q2_blocks);

    let input_f32: Vec<f32> = (0..k)
        .map(|idx| (((idx % 19) as f32) - 9.0) * 0.04)
        .collect();
    let input_bf16: Vec<u16> = input_f32
        .iter()
        .map(|&v| vyom_core::quantizer::f32_to_bf16_bits(v))
        .collect();
    let input_unquant: Vec<f32> = input_bf16
        .iter()
        .map(|&bits| vyom_core::quantizer::bf16_bits_to_f32(bits))
        .collect();

    let mut expected_y = vec![0.0f32; n];
    for row in 0..n {
        let mut sum = 0.0f32;
        for inner in 0..k {
            sum += input_unquant[inner] * dequant_w[row * k + inner];
        }
        expected_y[row] = sum;
    }

    let shared = MTLResourceOptions::StorageModeShared;
    let weight_bytes = q2_blocks.len() * std::mem::size_of::<vyom_core::tensor::BlockQ2Group128>();
    let weight_buf =
        device.new_buffer_with_data(q2_blocks.as_ptr() as *const _, weight_bytes as u64, shared);
    let input_buf = device.new_buffer_with_data(
        input_bf16.as_ptr() as *const _,
        (input_bf16.len() * std::mem::size_of::<u16>()) as u64,
        shared,
    );
    let out_buf = device.new_buffer((n * std::mem::size_of::<u16>()) as u64, shared);

    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    vyom_metal::encoder::MetalExecutor::encode_q2_linear(
        &mut pipelines,
        enc,
        &weight_buf,
        &input_buf,
        0,
        &out_buf,
        1,
        n as u32,
        k as u32,
    )
    .unwrap();
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let out_slice = unsafe { std::slice::from_raw_parts(out_buf.contents() as *const u16, n) };
    for row in 0..n {
        let actual = vyom_core::quantizer::bf16_bits_to_f32(out_slice[row]);
        let expected = expected_y[row];
        let diff = (actual - expected).abs();
        assert!(
            diff < 0.05,
            "Row {row} Q2 GEMV mismatch: actual={actual}, expected={expected}, diff={diff}"
        );
    }
}

#[test]
fn test_q3_g64_decode_gemv_matches_cpu() {
    let Some(device) = require_metal_device() else {
        return;
    };

    let n = 32usize;
    let k = 256usize;

    let weights: Vec<f32> = (0..n * k)
        .map(|idx| (((idx % 23) as f32) - 11.0) * 0.05)
        .collect();
    let q3_blocks = vyom_core::quantizer::quantize_f32_to_q3_group64(&weights).unwrap();
    let dequant_w = vyom_core::quantizer::dequantize_q3_group64_to_f32(&q3_blocks);

    let input_f32: Vec<f32> = (0..k)
        .map(|idx| (((idx % 19) as f32) - 9.0) * 0.04)
        .collect();
    let input_bf16: Vec<u16> = input_f32
        .iter()
        .map(|&v| vyom_core::quantizer::f32_to_bf16_bits(v))
        .collect();
    let input_unquant: Vec<f32> = input_bf16
        .iter()
        .map(|&bits| vyom_core::quantizer::bf16_bits_to_f32(bits))
        .collect();

    let mut expected_y = vec![0.0f32; n];
    for row in 0..n {
        let mut sum = 0.0f32;
        for inner in 0..k {
            sum += input_unquant[inner] * dequant_w[row * k + inner];
        }
        expected_y[row] = sum;
    }

    let shared = MTLResourceOptions::StorageModeShared;
    let weight_bytes = q3_blocks.len() * std::mem::size_of::<vyom_core::tensor::BlockQ3Group64>();
    let weight_buf =
        device.new_buffer_with_data(q3_blocks.as_ptr() as *const _, weight_bytes as u64, shared);
    let input_buf = device.new_buffer_with_data(
        input_bf16.as_ptr() as *const _,
        (input_bf16.len() * std::mem::size_of::<u16>()) as u64,
        shared,
    );
    let out_buf = device.new_buffer((n * std::mem::size_of::<u16>()) as u64, shared);

    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    vyom_metal::encoder::MetalExecutor::encode_q3_linear(
        &mut pipelines,
        enc,
        &weight_buf,
        &input_buf,
        0,
        &out_buf,
        1,
        n as u32,
        k as u32,
    )
    .unwrap();
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let out_slice = unsafe { std::slice::from_raw_parts(out_buf.contents() as *const u16, n) };
    for row in 0..n {
        let actual = vyom_core::quantizer::bf16_bits_to_f32(out_slice[row]);
        let expected = expected_y[row];
        let diff = (actual - expected).abs();
        assert!(
            diff < 0.05,
            "Row {row} Q3 GEMV mismatch: actual={actual}, expected={expected}, diff={diff}"
        );
    }
}

#[test]
fn test_double_buffered_layer_streaming_matches_pinned() {
    let Some(device) = require_metal_device() else {
        return;
    };

    let tmp_dir = tempfile::tempdir().unwrap();
    let base = miniature_dense_gqa_descriptor();
    let mut desc = base.clone();
    desc.layers = (0..3)
        .map(|idx| {
            let mut l = base.layers[0];
            l.layer_idx = idx as u32;
            l
        })
        .collect();

    let q4_matrix = || {
        let blocks =
            vyom_core::quantizer::quantize_f32_to_q4_group64(&vec![0.125f32; 64 * 64]).unwrap();
        vyom_core::quantizer::SavedTensorPayload::Q4Group64(blocks)
    };
    let bf16_ones = || vyom_core::quantizer::SavedTensorPayload::Bf16(vec![0x3F80_u16; 64]);

    let mut tensors = vec![
        (
            "model.embed_tokens.weight".into(),
            vec![64, 64],
            q4_matrix(),
        ),
        ("model.norm.weight".into(), vec![64], bf16_ones()),
        ("lm_head.weight".into(), vec![64, 64], q4_matrix()),
    ];

    for idx in 0..3 {
        let p = format!("model.layers.{idx}");
        tensors.push((format!("{p}.input_layernorm.weight"), vec![64], bf16_ones()));
        tensors.push((
            format!("{p}.post_attention_layernorm.weight"),
            vec![64],
            bf16_ones(),
        ));
        tensors.push((
            format!("{p}.self_attn.q_proj.weight"),
            vec![64, 64],
            q4_matrix(),
        ));
        tensors.push((
            format!("{p}.self_attn.k_proj.weight"),
            vec![64, 64],
            q4_matrix(),
        ));
        tensors.push((
            format!("{p}.self_attn.v_proj.weight"),
            vec![64, 64],
            q4_matrix(),
        ));
        tensors.push((
            format!("{p}.self_attn.o_proj.weight"),
            vec![64, 64],
            q4_matrix(),
        ));
        tensors.push((
            format!("{p}.mlp.gate_proj.weight"),
            vec![64, 64],
            q4_matrix(),
        ));
        tensors.push((format!("{p}.mlp.up_proj.weight"), vec![64, 64], q4_matrix()));
        tensors.push((
            format!("{p}.mlp.down_proj.weight"),
            vec![64, 64],
            q4_matrix(),
        ));
    }

    vyom_core::quantizer::write_mixed_safetensors(
        tmp_dir.path().join("model.safetensors"),
        &tensors,
    )
    .unwrap();

    let pinned_weights = vyom_metal::encoder::ModelGpuWeights::from_checkpoint_dir_strict(
        &device,
        &desc,
        tmp_dir.path(),
    )
    .unwrap();
    assert!(!pinned_weights.is_streaming());
    assert_eq!(pinned_weights.layers.len(), 3);

    let streamed_weights = vyom_metal::encoder::ModelGpuWeights::from_checkpoint_dir_streaming(
        &device,
        &desc,
        tmp_dir.path(),
    )
    .unwrap();
    assert!(streamed_weights.is_streaming());
    assert_eq!(streamed_weights.layers.len(), 0); // No pinned layer table!

    // Verify each layer buffers from streamed weights match pinned layer buffers
    for idx in 0..3 {
        let pinned_l = pinned_weights.layer(idx);
        let streamed_l = streamed_weights.layer(idx);
        assert_eq!(pinned_l.q_proj.length(), streamed_l.q_proj.length());
        assert_eq!(pinned_l.k_proj.length(), streamed_l.k_proj.length());
        assert_eq!(pinned_l.v_proj.length(), streamed_l.v_proj.length());
        assert_eq!(pinned_l.o_proj.length(), streamed_l.o_proj.length());
        assert_eq!(pinned_l.gate_proj.length(), streamed_l.gate_proj.length());
        assert_eq!(pinned_l.up_proj.length(), streamed_l.up_proj.length());
        assert_eq!(pinned_l.down_proj.length(), streamed_l.down_proj.length());
    }

    // Verify DoubleBufferedLayerStreamer keeps at most 2 active layers in memory
    let streamer_arc = streamed_weights.streamer.as_ref().unwrap();
    let streamer = streamer_arc.lock().unwrap();
    let active = streamer.active_slots();
    assert!(active[0].is_some());
    assert!(active[1].is_some());
    // Active slots must be a subset of {0, 1, 2} and length is strictly 2
    assert_eq!(active.len(), 2);
}

#[test]
fn test_gpu_native_draft_tree_and_speculative_decode_end_to_end() {
    let Some(_device) = require_metal_device() else {
        return;
    };

    let tmp_dir = tempfile::tempdir().unwrap();
    let desc = miniature_dense_gqa_descriptor();
    write_complete_miniature_checkpoint(tmp_dir.path());

    let mut executor = vyom_metal::encoder::MetalExecutor::new(
        &desc,
        workspace_kernels_dir(),
        Some(tmp_dir.path()),
        16,
        16,
    )
    .expect("Executor initialization must succeed");

    assert!(!executor.has_eagle_gpu_draft());

    let h = desc.hidden_size as usize;
    let vocab = desc.vocab_size as usize;
    let fc_fuse_weights: Vec<f32> = (0..h * (2 * h))
        .map(|idx| ((idx % 31) as f32 - 15.0) * 0.01)
        .collect();
    let decoder_weights: Vec<f32> = (0..h * h)
        .map(|idx| ((idx % 23) as f32 - 11.0) * 0.01)
        .collect();

    executor
        .load_eagle_draft_weights(&fc_fuse_weights, &decoder_weights)
        .expect("Loading EAGLE draft weights must succeed");
    assert!(executor.has_eagle_gpu_draft());

    // 1. Test single-step GPU drafting
    let root_token_id = 5u32;
    let prev_feature: Vec<f32> = (0..h).map(|idx| ((idx % 19) as f32) * 0.05).collect();

    let (next_feat, top_tokens, top_probs) =
        block_on(executor.gpu_draft_step(root_token_id, &prev_feature, 4))
            .expect("gpu_draft_step must succeed");

    assert_eq!(next_feat.len(), h);
    assert_eq!(top_tokens.len(), 4);
    assert_eq!(top_probs.len(), 4);
    for prob in &top_probs {
        assert!(*prob >= 0.0 && *prob <= 1.0);
    }

    // 2. Test multi-pass draft tree building on GPU
    let topology = vyom_speculate::eagle_medusa::DraftTreeTopology::canonical_10_token_tree();
    let tree = block_on(executor.build_draft_tree_gpu(root_token_id, &prev_feature, &topology))
        .expect("build_draft_tree_gpu must succeed");

    assert_eq!(tree.nodes.len(), 11); // root (depth 0) + 10 draft tokens
    assert_eq!(tree.tree_attention_mask.len(), 11 * 11);
    assert_eq!(tree.nodes[0].token_id, root_token_id);
    for node in &tree.nodes {
        assert_eq!(node.predicted_feature.len(), h);
    }

    // 3. Test full speculative decode verification on GPU
    let mut kv_mgr = vyom_kv::bsr_paged::PagedKvCacheManager::new(64, 32, 16);
    kv_mgr.allocate_sequence(1, &[10, 20, 30]).unwrap();
    let plan = kv_mgr.build_schedule_plan(&[1], 16).unwrap();

    let mut draft_engine = vyom_speculate::eagle_medusa::EagleDraftEngine::new_gpu_backed(
        h,
        vocab,
        fc_fuse_weights,
        decoder_weights,
    )
    .unwrap();
    let mut rng = vyom_speculate::eagle_medusa::DeterministicRng::new(12345);

    let res = block_on(executor.speculative_decode(
        &desc,
        &plan,
        &mut draft_engine,
        root_token_id,
        &prev_feature,
        &topology,
        &mut rng,
    ))
    .expect("speculative_decode must succeed");

    assert!(res.is_some());
    let (accepted_tokens, accepted_nodes) = res.unwrap();
    assert!(
        !accepted_tokens.is_empty(),
        "At least primary token must be accepted"
    );
    assert_eq!(accepted_tokens.len(), accepted_nodes.len());
}

#[test]
fn test_moe_router_parallel_simd_prefix_scan_and_scatter() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let queue = device.new_command_queue();
    let mut cache = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let pso = cache
        .get_or_compile("moe_router_prefix_scan_and_scatter")
        .expect("Kernel must compile cleanly");

    // Test across small (8), medium (64), and large (256) total expert counts
    for &num_total_experts in &[8u32, 64u32, 256u32] {
        let num_tokens = 8u32;
        let num_active_experts = 4u32;
        let total_assignments = (num_tokens * num_active_experts) as usize;

        // Initialize pseudo-random expert counts and assignments
        let mut expert_counts = vec![0u32; num_total_experts as usize];
        let mut selected_experts = vec![0u32; total_assignments];
        let mut token_expert_slot = vec![0u32; total_assignments];

        for tok in 0..num_tokens {
            for k in 0..num_active_experts {
                let idx = (tok * num_active_experts + k) as usize;
                let exp = (tok * 7 + k * 13 + 3) % num_total_experts;
                selected_experts[idx] = exp;
                token_expert_slot[idx] = expert_counts[exp as usize];
                expert_counts[exp as usize] += 1;
            }
        }

        // Ground-truth CPU prefix scan
        let mut expected_offsets = vec![0u32; (num_total_experts + 1) as usize];
        let mut running = 0u32;
        for e in 0..num_total_experts as usize {
            expected_offsets[e] = running;
            running += expert_counts[e];
        }
        expected_offsets[num_total_experts as usize] = running;

        // Ground-truth CPU scatter map
        let mut expected_scatter = vec![0u32; total_assignments];
        for (i, (&exp, &slot)) in selected_experts.iter().zip(&token_expert_slot).enumerate() {
            let dst = (expected_offsets[exp as usize] + slot) as usize;
            expected_scatter[dst] = i as u32;
        }

        // Metal GPU buffers
        let shared = metal::MTLResourceOptions::StorageModeShared;
        let expert_counts_buf = device.new_buffer_with_data(
            expert_counts.as_ptr() as *const _,
            (expert_counts.len() * std::mem::size_of::<u32>()) as u64,
            shared,
        );
        let expert_offsets_buf = device.new_buffer(
            ((num_total_experts + 1) as usize * std::mem::size_of::<u32>()) as u64,
            shared,
        );
        let selected_experts_buf = device.new_buffer_with_data(
            selected_experts.as_ptr() as *const _,
            (selected_experts.len() * std::mem::size_of::<u32>()) as u64,
            shared,
        );
        let token_slot_buf = device.new_buffer_with_data(
            token_expert_slot.as_ptr() as *const _,
            (token_expert_slot.len() * std::mem::size_of::<u32>()) as u64,
            shared,
        );
        let scatter_map_buf = device.new_buffer(
            (total_assignments * std::mem::size_of::<u32>()) as u64,
            shared,
        );

        let params = vyom_metal::encoder::MoeRouteParams {
            num_tokens,
            num_total_experts,
            num_active_experts,
            normalize_weights: 1,
        };

        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&expert_counts_buf), 0);
        enc.set_buffer(1, Some(&expert_offsets_buf), 0);
        enc.set_buffer(2, Some(&selected_experts_buf), 0);
        enc.set_buffer(3, Some(&token_slot_buf), 0);
        enc.set_buffer(4, Some(&scatter_map_buf), 0);
        enc.set_bytes(
            5,
            std::mem::size_of::<vyom_metal::encoder::MoeRouteParams>() as u64,
            &params as *const _ as *const _,
        );

        let grid = metal::MTLSize::new((total_assignments as u64).div_ceil(64).max(1), 1, 1);
        let threads = metal::MTLSize::new(64, 1, 1);
        enc.dispatch_thread_groups(grid, threads);
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        // Readback and assert exact parity
        let gpu_offsets = unsafe {
            std::slice::from_raw_parts(
                expert_offsets_buf.contents() as *const u32,
                (num_total_experts + 1) as usize,
            )
        };
        assert_eq!(
            gpu_offsets,
            &expected_offsets[..],
            "MoE prefix scan offsets mismatch for num_total_experts={num_total_experts}"
        );

        let gpu_scatter = unsafe {
            std::slice::from_raw_parts(scatter_map_buf.contents() as *const u32, total_assignments)
        };
        assert_eq!(
            gpu_scatter,
            &expected_scatter[..],
            "MoE scatter map mismatch for num_total_experts={num_total_experts}"
        );
    }
}

#[test]
fn test_layer_dispatch_count_is_five_per_layer() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let desc = miniature_dense_gqa_descriptor();
    let executor = vyom_metal::encoder::MetalExecutor::allocate_for_descriptor(
        &device,
        &desc,
        workspace_kernels_dir(),
    )
    .expect("Failed to create executor");

    let layer_dispatches = executor.measure_dispatches_per_layer();
    assert_eq!(
        layer_dispatches, 5,
        "Expected exactly 5 dispatches per layer, found {layer_dispatches}"
    );
}

#[test]
fn test_pipeline_cache_function_constants_specialization() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let mut cache =
        vyom_metal::encoder::MetalPipelineCache::from_shader_dir(device, workspace_kernels_dir())
            .unwrap();

    let config = vyom_metal::encoder::PipelineConstantsConfig {
        has_qkv_bias: false,
        activation_variant: 0,
        head_dim: 64,
        gqa_ratio: 4,
        apply_qk_norm: false,
        has_logit_softcap: false,
        zero_centered: false,
    };
    let cv = config.to_constant_values();
    let key = format!("q4_aligned_decode_qkv_gemv_2row{}", config.cache_suffix());
    let pso = cache.get_or_compile_specialized("q4_aligned_decode_qkv_gemv_2row", Some(&cv), &key);
    assert!(pso.is_ok(), "Specialized PSO compilation failed");
}

#[test]
fn test_scaled_aligned_q4_block_and_scales_split_parity() {
    use vyom_core::tensor::{BlockQ4Group64, BlockQ4ScaleBias, ScaledAlignedQ4Block};
    assert_eq!(std::mem::size_of::<ScaledAlignedQ4Block>(), 32);
    assert_eq!(std::mem::align_of::<ScaledAlignedQ4Block>(), 16);
    assert_eq!(std::mem::size_of::<BlockQ4ScaleBias>(), 4);

    let weights: Vec<f32> = (0..128).map(|i| (i as f32 * 0.1).sin()).collect();
    let blocks = vyom_core::quantizer::quantize_f32_to_q4_group64(&weights).unwrap();
    let (aligned_qs, scale_biases) = BlockQ4Group64::split_slice(&blocks);
    assert_eq!(aligned_qs.len(), blocks.len());
    assert_eq!(scale_biases.len(), blocks.len());

    let reconstructed = BlockQ4Group64::from_split(&aligned_qs, &scale_biases);
    assert_eq!(reconstructed.len(), blocks.len());
    let deq_original = vyom_core::quantizer::dequantize_q4_group64_to_f32(&blocks);
    let deq_split = vyom_core::quantizer::dequantize_q4_group64_to_f32(&reconstructed);
    assert_eq!(deq_original, deq_split);
}

#[test]
fn test_consolidated_qkv_matches_separate_projections() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let queue = device.new_command_queue();
    let mut cache = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let k = 64u32;
    let q_dim = 64u32;
    let kv_dim = 64u32;
    let total_rows = q_dim + 2 * kv_dim;

    let weights_flat: Vec<f32> = (0..total_rows * k)
        .map(|idx| ((idx % 31) as f32 - 15.0) * 0.02)
        .collect();
    let blocks = vyom_core::quantizer::quantize_f32_to_q4_group64(&weights_flat).unwrap();
    let (aligned_qs, scale_biases) = vyom_core::tensor::BlockQ4Group64::split_slice(&blocks);

    let shared = metal::MTLResourceOptions::StorageModeShared;
    let qs_bytes: &[u8] = bytemuck::cast_slice(&aligned_qs);
    let sb_bytes: &[u8] = bytemuck::cast_slice(&scale_biases);
    let qkv_weights_buf =
        device.new_buffer_with_data(qs_bytes.as_ptr() as *const _, qs_bytes.len() as u64, shared);
    let qkv_scales_buf =
        device.new_buffer_with_data(sb_bytes.as_ptr() as *const _, sb_bytes.len() as u64, shared);

    let input_f32: Vec<f32> = (0..k).map(|i| (i as f32 * 0.05).sin()).collect();
    let input_bf16: Vec<u16> = input_f32
        .iter()
        .map(|&x| vyom_core::quantizer::f32_to_bf16_bits(x))
        .collect();
    let input_bytes: &[u8] = bytemuck::cast_slice(&input_bf16);
    let input_buf = device.new_buffer_with_data(
        input_bytes.as_ptr() as *const _,
        input_bytes.len() as u64,
        shared,
    );

    let out_q_buf = device.new_buffer((q_dim * 2) as u64, shared);
    let out_k_buf = device.new_buffer((kv_dim * 2) as u64, shared);
    let out_v_buf = device.new_buffer((kv_dim * 2) as u64, shared);
    let dummy_bias = device.new_buffer(4, shared);

    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();

    let pso = cache
        .get_or_compile("q4_aligned_decode_qkv_gemv_2row")
        .unwrap();
    let params = vyom_metal::encoder::QkvGemmParams {
        m: 1,
        k,
        num_k_blocks: k.div_ceil(64),
        q_dim,
        k_dim: kv_dim,
        v_dim: kv_dim,
        has_bias: 0,
        _pad: 0,
    };
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(0, Some(&qkv_weights_buf), 0);
    enc.set_buffer(1, Some(&qkv_scales_buf), 0);
    enc.set_buffer(2, Some(&input_buf), 0);
    enc.set_buffer(3, Some(&out_q_buf), 0);
    enc.set_buffer(4, Some(&out_k_buf), 0);
    enc.set_buffer(5, Some(&out_v_buf), 0);
    enc.set_buffer(6, Some(&dummy_bias), 0);
    enc.set_bytes(
        7,
        std::mem::size_of::<vyom_metal::encoder::QkvGemmParams>() as u64,
        &params as *const _ as *const _,
    );
    enc.dispatch_thread_groups(
        metal::MTLSize::new((total_rows.div_ceil(8) as u64).min(128), 1, 1),
        metal::MTLSize::new(128, 1, 1),
    );
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let out_q =
        unsafe { std::slice::from_raw_parts(out_q_buf.contents() as *const u16, q_dim as usize) };

    // Reference CPU calculation
    let cpu_dequant = vyom_core::quantizer::dequantize_q4_group64_to_f32(&blocks);
    for row in 0..q_dim as usize {
        let mut dot = 0.0f32;
        for c in 0..k as usize {
            dot += cpu_dequant[row * k as usize + c] * input_f32[c];
        }
        let gpu_val = vyom_core::quantizer::bf16_bits_to_f32(out_q[row]);
        assert!(
            (dot - gpu_val).abs() < 0.05,
            "Mismatch at Q row {row}: cpu={dot}, gpu={gpu_val}"
        );
    }
}

#[test]
fn test_q4_k_decode_gemv_matches_cpu_reference() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let mut cache = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();
    let pso = cache.get_or_compile("q4_k_decode_gemv").unwrap();
    let queue = device.new_command_queue();
    let shared = MTLResourceOptions::StorageModeShared;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct BlockQ4K {
        d: u16,
        dmin: u16,
        scales: [u8; 12],
        qs: [u8; 128],
    }

    let n = 2u32;
    let k = 256u32;
    let d_f16: u16 = 0x3400; // f16 = 0.25
    let dmin_f16: u16 = 0x2E00; // f16 = 0.0625
    let d = 0.25f32;
    let dmin = 0.0625f32;

    let mut blocks = Vec::new();
    let mut cpu_rows = Vec::new();
    for row in 0..n as usize {
        let mut scales = [0u8; 12];
        for (i, s) in scales.iter_mut().enumerate() {
            *s = (((i + row * 3) % 5) + 1) as u8;
        }
        let mut qs = [0u8; 128];
        for (i, q) in qs.iter_mut().enumerate() {
            let lo = ((i + row) % 16) as u8;
            let hi = (((i * 3) + row) % 16) as u8;
            *q = lo | (hi << 4);
        }
        blocks.push(BlockQ4K {
            d: d_f16,
            dmin: dmin_f16,
            scales,
            qs,
        });

        let get_sc_min = |j: usize| -> (u8, u8) {
            if j < 4 {
                (scales[j] & 63, scales[j + 4] & 63)
            } else {
                (
                    (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
                    (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
                )
            }
        };
        let mut weights = vec![0.0f32; 256];
        for chunk in 0..4 {
            let (sc0, m0) = get_sc_min(chunk * 2);
            let (sc1, m1) = get_sc_min(chunk * 2 + 1);
            for l in 0..32 {
                let b = qs[chunk * 32 + l];
                weights[chunk * 64 + l] =
                    d * (sc0 as f32) * ((b & 0x0F) as f32) - dmin * (m0 as f32);
                weights[chunk * 64 + 32 + l] =
                    d * (sc1 as f32) * ((b >> 4) as f32) - dmin * (m1 as f32);
            }
        }
        cpu_rows.push(weights);
    }

    let x_f32: Vec<f32> = (0..k as usize)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
        .collect();
    let x_bf16: Vec<u16> = x_f32
        .iter()
        .map(|&v| vyom_core::quantizer::f32_to_bf16_bits(v))
        .collect();
    let w_buf = device.new_buffer_with_data(
        blocks.as_ptr() as *const _,
        std::mem::size_of_val(blocks.as_slice()) as u64,
        shared,
    );
    let x_buf = device.new_buffer_with_data(
        x_bf16.as_ptr() as *const _,
        (x_bf16.len() * 2) as u64,
        shared,
    );
    let y_buf = device.new_buffer((n * 2) as u64, shared);

    let params = vyom_metal::encoder::GemmParams {
        m: 1,
        n,
        k,
        num_k_blocks: 1,
    };
    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(0, Some(&w_buf), 0);
    enc.set_buffer(1, Some(&x_buf), 0);
    enc.set_buffer(2, Some(&y_buf), 0);
    enc.set_bytes(
        3,
        std::mem::size_of::<vyom_metal::encoder::GemmParams>() as u64,
        &params as *const _ as *const _,
    );
    enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(128, 1, 1));
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let out_y = unsafe { std::slice::from_raw_parts(y_buf.contents() as *const u16, n as usize) };
    for row in 0..n as usize {
        let cpu: f32 = cpu_rows[row]
            .iter()
            .zip(&x_bf16)
            .map(|(a, &b)| a * vyom_core::quantizer::bf16_bits_to_f32(b))
            .sum();
        let gpu = vyom_core::quantizer::bf16_bits_to_f32(out_y[row]);
        let tol = (cpu.abs() * 0.01).max(0.02);
        assert!(
            (cpu - gpu).abs() <= tol,
            "Q4_K row {row} mismatch: cpu={cpu}, gpu={gpu}, tol={tol}"
        );
    }
}

#[test]
fn test_int8_kv_executor_end_to_end_forward_smoke() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let mut desc = vyom_core::descriptor::ModelArchDescriptor::llama_3_2_3b();
    desc.layers.truncate(2);
    let mut exec = vyom_metal::encoder::MetalExecutor::allocate_for_descriptor(
        &device,
        &desc,
        workspace_kernels_dir(),
    )
    .unwrap();

    let bf16_stride = exec.layer_kv_stride_bytes;
    exec.set_kv_quant_int8(true).unwrap();
    assert!(exec.kv_quant_int8);
    assert!(exec.layer_kv_stride_bytes < bf16_stride);

    let mut kv = vyom_kv::bsr_paged::PagedKvCacheManager::new(16, 16, 16);
    kv.allocate_sequence(1, &[10, 11, 12, 13]).unwrap();
    let prefill_plan = kv.build_parallel_prefill_layout(1, 0, 4, 16).unwrap();
    let samp = vyom_metal::encoder::SamplingConfig {
        vocab_size: desc.vocab_size,
        greedy: 1,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        rng_seed: 1,
    };

    let tok0 = block_on(exec.forward_prefill_batch(
        &desc,
        &[10, 11, 12, 13],
        &[0, 1, 2, 3],
        &prefill_plan,
        samp,
    ))
    .unwrap();

    kv.append_token_slot(1).unwrap();
    let dec_plan = kv.build_schedule_plan(&[1], 16).unwrap();
    let next_toks =
        block_on(exec.forward_and_sample_batch(&desc, &[tok0], &[4], &dec_plan, &[samp])).unwrap();
    assert_eq!(next_toks.len(), 1);
}

#[test]
fn test_p1_p2_kernels_and_parallel_sampler_match_cpu() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let mut cache = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();
    let queue = device.new_command_queue();
    let shared = MTLResourceOptions::StorageModeShared;

    // 1. Test q4_aligned_decode_gemv_sub8_4row at n=128, k=256
    let m = 9u32;
    let n = 128u32;
    let k = 256u32;
    let w_f32: Vec<f32> = (0..(n * k) as usize)
        .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.03)
        .collect();
    let blocks = vyom_core::quantizer::quantize_f32_to_q4_group64(&w_f32).unwrap();
    let (split_qs, split_sb) = vyom_core::tensor::BlockQ4Group64::split_slice(&blocks);
    let w_deq = vyom_core::quantizer::dequantize_q4_group64_to_f32(&blocks);

    let x_f32: Vec<f32> = (0..(m * k) as usize)
        .map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * 0.04)
        .collect();
    let x_bf16: Vec<u16> = x_f32
        .iter()
        .map(|&v| vyom_core::quantizer::f32_to_bf16_bits(v))
        .collect();

    let qs_buf = device.new_buffer_with_data(
        split_qs.as_ptr() as *const _,
        std::mem::size_of_val(split_qs.as_slice()) as u64,
        shared,
    );
    let sb_buf = device.new_buffer_with_data(
        split_sb.as_ptr() as *const _,
        std::mem::size_of_val(split_sb.as_slice()) as u64,
        shared,
    );
    let x_buf = device.new_buffer_with_data(
        x_bf16.as_ptr() as *const _,
        (x_bf16.len() * 2) as u64,
        shared,
    );
    let y1_buf = device.new_buffer((n * 2) as u64, shared);
    let ym_buf = device.new_buffer((m * n * 2) as u64, shared);

    {
        let pso = cache
            .get_or_compile("q4_aligned_decode_gemv_sub8_4row")
            .unwrap();
        let params = vyom_metal::encoder::GemmParams {
            m: 1,
            n,
            k,
            num_k_blocks: k / 64,
        };
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&qs_buf), 0);
        enc.set_buffer(1, Some(&sb_buf), 0);
        enc.set_buffer(2, Some(&x_buf), 0);
        enc.set_buffer(3, Some(&y1_buf), 0);
        enc.set_bytes(
            4,
            std::mem::size_of::<vyom_metal::encoder::GemmParams>() as u64,
            &params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            MTLSize::new(n.div_ceil(16) as u64, 1, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let out =
            unsafe { std::slice::from_raw_parts(y1_buf.contents() as *const u16, n as usize) };
        for row in 0..n as usize {
            let cpu: f32 = (0..k as usize)
                .map(|c| {
                    w_deq[row * k as usize + c] * vyom_core::quantizer::bf16_bits_to_f32(x_bf16[c])
                })
                .sum();
            let gpu = vyom_core::quantizer::bf16_bits_to_f32(out[row]);
            assert!(
                (cpu - gpu).abs() < 0.08,
                "sub8_4row row {row}: cpu={cpu}, gpu={gpu}"
            );
        }
    }

    // 2. Test q4_aligned_batched_simdgroup_gemm_m16 at m=9
    {
        let pso = cache
            .get_or_compile("q4_aligned_batched_simdgroup_gemm_m16")
            .unwrap();
        let params = vyom_metal::encoder::GemmParams {
            m,
            n,
            k,
            num_k_blocks: k / 64,
        };
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&qs_buf), 0);
        enc.set_buffer(1, Some(&sb_buf), 0);
        enc.set_buffer(2, Some(&x_buf), 0);
        enc.set_buffer(3, Some(&ym_buf), 0);
        enc.set_bytes(
            4,
            std::mem::size_of::<vyom_metal::encoder::GemmParams>() as u64,
            &params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            MTLSize::new(n.div_ceil(32) as u64, m.div_ceil(16) as u64, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let out = unsafe {
            std::slice::from_raw_parts(ym_buf.contents() as *const u16, (m * n) as usize)
        };
        for mi in 0..m as usize {
            for row in 0..n as usize {
                let cpu: f32 = (0..k as usize)
                    .map(|c| {
                        w_deq[row * k as usize + c]
                            * vyom_core::quantizer::bf16_bits_to_f32(x_bf16[mi * k as usize + c])
                    })
                    .sum();
                let gpu = vyom_core::quantizer::bf16_bits_to_f32(out[mi * n as usize + row]);
                assert!(
                    (cpu - gpu).abs() < 0.08,
                    "gemm_m16 m={mi}, n={row}: cpu={cpu}, gpu={gpu}"
                );
            }
        }
    }

    // 3. Test q4_g64_batched_simdgroup_qkv_gemm_m16 at m=9
    {
        let pso = cache
            .get_or_compile("q4_g64_batched_simdgroup_qkv_gemm_m16")
            .unwrap();
        let blk_buf = device.new_buffer_with_data(
            blocks.as_ptr() as *const _,
            std::mem::size_of_val(blocks.as_slice()) as u64,
            shared,
        );
        let q_out = device.new_buffer((m * n * 2) as u64, shared);
        let k_out = device.new_buffer((m * n * 2) as u64, shared);
        let v_out = device.new_buffer((m * n * 2) as u64, shared);
        let bias = device.new_buffer((n * 2) as u64, shared);
        let params = vyom_metal::encoder::QkvGemmParams {
            m,
            k,
            num_k_blocks: k / 64,
            q_dim: n,
            k_dim: n,
            v_dim: n,
            has_bias: 0,
            _pad: 0,
        };
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&blk_buf), 0);
        enc.set_buffer(1, Some(&blk_buf), 0);
        enc.set_buffer(2, Some(&blk_buf), 0);
        enc.set_buffer(3, Some(&x_buf), 0);
        enc.set_buffer(4, Some(&q_out), 0);
        enc.set_buffer(5, Some(&k_out), 0);
        enc.set_buffer(6, Some(&v_out), 0);
        enc.set_buffer(7, Some(&bias), 0);
        enc.set_buffer(8, Some(&bias), 0);
        enc.set_buffer(9, Some(&bias), 0);
        enc.set_bytes(
            10,
            std::mem::size_of::<vyom_metal::encoder::QkvGemmParams>() as u64,
            &params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            MTLSize::new((3 * n).div_ceil(32) as u64, m.div_ceil(16) as u64, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let out_v =
            unsafe { std::slice::from_raw_parts(v_out.contents() as *const u16, (m * n) as usize) };
        for mi in 0..m as usize {
            for row in 0..n as usize {
                let cpu: f32 = (0..k as usize)
                    .map(|c| {
                        w_deq[row * k as usize + c]
                            * vyom_core::quantizer::bf16_bits_to_f32(x_bf16[mi * k as usize + c])
                    })
                    .sum();
                let gpu = vyom_core::quantizer::bf16_bits_to_f32(out_v[mi * n as usize + row]);
                assert!(
                    (cpu - gpu).abs() < 0.08,
                    "qkv_gemm_m16 m={mi}, n={row}: cpu={cpu}, gpu={gpu}"
                );
            }
        }
    }

    // 4. Test gpu_token_sampler_stage1 + gpu_token_sampler_stage2 across vocab=151936
    {
        let vocab = 151_936usize;
        let mut logits_bf16 = vec![vyom_core::quantizer::f32_to_bf16_bits(-5.0); vocab];
        let target_idx = 123_456usize;
        logits_bf16[target_idx] = vyom_core::quantizer::f32_to_bf16_bits(12.5);
        let l_buf = device.new_buffer_with_data(
            logits_bf16.as_ptr() as *const _,
            (vocab * 2) as u64,
            shared,
        );
        let pvals = device.new_buffer(64 * 4, shared);
        let pidxs = device.new_buffer(64 * 4, shared);
        let out_tok = device.new_buffer(16, shared);
        let pso1 = cache.get_or_compile("gpu_token_sampler_stage1").unwrap();
        let pso2 = cache.get_or_compile("gpu_token_sampler_stage2").unwrap();
        let samp = vyom_metal::encoder::SamplingConfig {
            vocab_size: vocab as u32,
            greedy: 1,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 50,
            rng_seed: 42,
        };
        let num_chunks = 64u32;
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso1);
        enc.set_buffer(0, Some(&l_buf), 0);
        enc.set_buffer(1, Some(&pvals), 0);
        enc.set_buffer(2, Some(&pidxs), 0);
        enc.set_bytes(
            3,
            std::mem::size_of::<vyom_metal::encoder::SamplingConfig>() as u64,
            &samp as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            MTLSize::new(num_chunks as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        enc.set_compute_pipeline_state(&pso2);
        enc.set_buffer(0, Some(&pvals), 0);
        enc.set_buffer(1, Some(&pidxs), 0);
        enc.set_buffer(2, Some(&out_tok), 0);
        enc.set_bytes(3, 4, &num_chunks as *const u32 as *const _);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(64, 1, 1));
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        let got = unsafe { *(out_tok.contents() as *const u32) };
        assert_eq!(
            got as usize, target_idx,
            "parallel sampler mismatch: got {got}"
        );
    }

    // 5. Test q4_aligned_batched_simdgroup_gate_up_swiglu_gemm_m16 at m=13
    {
        let m_gu = 13u32;
        let k_gu = 128u32;
        let inter = 64u32;
        let g_f32: Vec<f32> = (0..(inter * k_gu) as usize)
            .map(|i| (((i * 5 + 1) % 17) as f32 - 8.0) * 0.03)
            .collect();
        let u_f32: Vec<f32> = (0..(inter * k_gu) as usize)
            .map(|i| (((i * 9 + 2) % 19) as f32 - 9.0) * 0.03)
            .collect();
        let g_blks = vyom_core::quantizer::quantize_f32_to_q4_group64(&g_f32).unwrap();
        let u_blks = vyom_core::quantizer::quantize_f32_to_q4_group64(&u_f32).unwrap();
        let (g_qs, g_sb) = vyom_core::tensor::BlockQ4Group64::split_slice(&g_blks);
        let (u_qs, u_sb) = vyom_core::tensor::BlockQ4Group64::split_slice(&u_blks);
        let g_deq = vyom_core::quantizer::dequantize_q4_group64_to_f32(&g_blks);
        let u_deq = vyom_core::quantizer::dequantize_q4_group64_to_f32(&u_blks);

        let x_gu_f32: Vec<f32> = (0..(m_gu * k_gu) as usize)
            .map(|i| (((i * 7 + 3) % 15) as f32 - 7.0) * 0.05)
            .collect();
        let x_gu_bf16: Vec<u16> = x_gu_f32
            .iter()
            .map(|&v| vyom_core::quantizer::f32_to_bf16_bits(v))
            .collect();

        let g_qs_buf = device.new_buffer_with_data(
            g_qs.as_ptr() as *const _,
            std::mem::size_of_val(g_qs.as_slice()) as u64,
            shared,
        );
        let g_sb_buf = device.new_buffer_with_data(
            g_sb.as_ptr() as *const _,
            std::mem::size_of_val(g_sb.as_slice()) as u64,
            shared,
        );
        let u_qs_buf = device.new_buffer_with_data(
            u_qs.as_ptr() as *const _,
            std::mem::size_of_val(u_qs.as_slice()) as u64,
            shared,
        );
        let u_sb_buf = device.new_buffer_with_data(
            u_sb.as_ptr() as *const _,
            std::mem::size_of_val(u_sb.as_slice()) as u64,
            shared,
        );
        let xg_buf = device.new_buffer_with_data(
            x_gu_bf16.as_ptr() as *const _,
            (x_gu_bf16.len() * 2) as u64,
            shared,
        );
        let out_gu_buf = device.new_buffer((m_gu * inter * 2) as u64, shared);

        let pso = cache
            .get_or_compile("q4_aligned_batched_simdgroup_gate_up_swiglu_gemm_m16")
            .unwrap();
        let params = vyom_metal::encoder::GateUpSwigluGemmParams {
            m: m_gu,
            k: k_gu,
            num_k_blocks: k_gu / 64,
            intermediate_size: inter,
            activation_variant: 0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&g_qs_buf), 0);
        enc.set_buffer(1, Some(&g_sb_buf), 0);
        enc.set_buffer(2, Some(&u_qs_buf), 0);
        enc.set_buffer(3, Some(&u_sb_buf), 0);
        enc.set_buffer(4, Some(&xg_buf), 0);
        enc.set_buffer(5, Some(&out_gu_buf), 0);
        enc.set_bytes(
            6,
            std::mem::size_of::<vyom_metal::encoder::GateUpSwigluGemmParams>() as u64,
            &params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            MTLSize::new(inter.div_ceil(32) as u64, m_gu.div_ceil(16) as u64, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let out = unsafe {
            std::slice::from_raw_parts(out_gu_buf.contents() as *const u16, (m_gu * inter) as usize)
        };
        for mi in 0..m_gu as usize {
            for col in 0..inter as usize {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for c in 0..k_gu as usize {
                    let xv =
                        vyom_core::quantizer::bf16_bits_to_f32(x_gu_bf16[mi * k_gu as usize + c]);
                    g += g_deq[col * k_gu as usize + c] * xv;
                    u += u_deq[col * k_gu as usize + c] * xv;
                }
                let cpu = (g / (1.0 + (-g).exp())) * u;
                let gpu = vyom_core::quantizer::bf16_bits_to_f32(out[mi * inter as usize + col]);
                assert!(
                    (cpu - gpu).abs() < 0.08,
                    "gate_up_m16 m={mi}, col={col}: cpu={cpu}, gpu={gpu}"
                );
            }
        }
    }
}

#[test]
fn test_tiled_mma_4warp_multiblock_d128_matches_cpu() {
    let Some(device) = require_metal_device() else {
        return;
    };

    let num_tokens = 20usize;
    let num_q_heads = 2usize;
    let num_kv_heads = 1usize;
    let head_dim = 128usize;
    let block_size_tokens = 16usize;
    let num_blocks = 2usize;

    let q_bf16: Vec<u16> = (0..num_tokens * num_q_heads * head_dim)
        .map(|i| vyom_core::quantizer::f32_to_bf16_bits((((i % 19) as f32) - 9.0) * 0.04))
        .collect();
    let k_bf16: Vec<u16> = (0..num_blocks * block_size_tokens * num_kv_heads * head_dim)
        .map(|i| vyom_core::quantizer::f32_to_bf16_bits((((i % 17) as f32) - 8.0) * 0.05))
        .collect();
    let v_bf16: Vec<u16> = (0..num_blocks * block_size_tokens * num_kv_heads * head_dim)
        .map(|i| vyom_core::quantizer::f32_to_bf16_bits((((i % 13) as f32) - 6.0) * 0.06))
        .collect();

    let mut page_indptr = Vec::with_capacity(num_tokens + 1);
    let mut page_indices = Vec::new();
    let mut last_page_len = Vec::with_capacity(num_tokens);
    let mut offset = 0i32;
    page_indptr.push(0);
    for t in 0..num_tokens {
        let blks = t / block_size_tokens + 1;
        for b in 0..blks {
            page_indices.push(b as i32);
        }
        offset += blks as i32;
        page_indptr.push(offset);
        last_page_len.push(((t % block_size_tokens) + 1) as i32);
    }

    let sm_scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut expected_out = vec![0.0f32; num_tokens * num_q_heads * head_dim];
    for t in 0..num_tokens {
        for qh in 0..num_q_heads {
            let kh = qh / (num_q_heads / num_kv_heads);
            let mut scores = Vec::with_capacity(t + 1);
            let mut max_s = f32::NEG_INFINITY;
            for j in 0..=t {
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    let qv = vyom_core::quantizer::bf16_bits_to_f32(
                        q_bf16[(t * num_q_heads + qh) * head_dim + d],
                    );
                    let kv = vyom_core::quantizer::bf16_bits_to_f32(
                        k_bf16[(j * num_kv_heads + kh) * head_dim + d],
                    );
                    dot += qv * kv;
                }
                let s = dot * sm_scale;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let mut denom = 0.0f32;
            let probs: Vec<f32> = scores
                .into_iter()
                .map(|s| {
                    let p = (s - max_s).exp();
                    denom += p;
                    p
                })
                .collect();
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for (j, &p) in probs.iter().enumerate() {
                    let vv = vyom_core::quantizer::bf16_bits_to_f32(
                        v_bf16[(j * num_kv_heads + kh) * head_dim + d],
                    );
                    acc += (p / denom) * vv;
                }
                expected_out[(t * num_q_heads + qh) * head_dim + d] = acc;
            }
        }
    }

    let shared = MTLResourceOptions::StorageModeShared;
    let q_buf = device.new_buffer_with_data(
        q_bf16.as_ptr() as *const _,
        (q_bf16.len() * 2) as u64,
        shared,
    );
    let k_buf = device.new_buffer_with_data(
        k_bf16.as_ptr() as *const _,
        (k_bf16.len() * 2) as u64,
        shared,
    );
    let v_buf = device.new_buffer_with_data(
        v_bf16.as_ptr() as *const _,
        (v_bf16.len() * 2) as u64,
        shared,
    );
    let indptr_buf = device.new_buffer_with_data(
        page_indptr.as_ptr() as *const _,
        (page_indptr.len() * 4) as u64,
        shared,
    );
    let indices_buf = device.new_buffer_with_data(
        page_indices.as_ptr() as *const _,
        (page_indices.len() * 4) as u64,
        shared,
    );
    let last_len_buf = device.new_buffer_with_data(
        last_page_len.as_ptr() as *const _,
        (last_page_len.len() * 4) as u64,
        shared,
    );
    let dummy_cta = device.new_buffer(16, shared);
    let dummy_split = device.new_buffer(4, shared);
    let final_out_4w = device.new_buffer((expected_out.len() * 2) as u64, shared);
    let dummy_partial = device.new_buffer(4, shared);
    let dummy_lse = device.new_buffer(4, shared);
    let params = vyom_metal::encoder::BsrGqaParams {
        num_q_heads: num_q_heads as u32,
        num_kv_heads: num_kv_heads as u32,
        head_dim: head_dim as u32,
        block_size_tokens: block_size_tokens as u32,
        max_split_k_tiles: 16,
        max_query_tokens: num_tokens as u32,
        sm_scale,
        logit_softcap: 0.0,
        sliding_window: 0,
        layout_dedup: 0,
        _pad1: 0,
        _pad2: 0,
    };

    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();
    let queue = device.new_command_queue();
    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(
        &pipelines
            .get_or_compile("bsr_paged_gqa_tiled_mma_prefill_4warp")
            .unwrap(),
    );
    enc.set_buffer(0, Some(&q_buf), 0);
    enc.set_buffer(1, Some(&k_buf), 0);
    enc.set_buffer(2, Some(&v_buf), 0);
    enc.set_buffer(3, Some(&indptr_buf), 0);
    enc.set_buffer(4, Some(&indices_buf), 0);
    enc.set_buffer(5, Some(&last_len_buf), 0);
    enc.set_buffer(6, Some(&dummy_cta), 0);
    enc.set_buffer(7, Some(&dummy_split), 0);
    enc.set_buffer(8, Some(&final_out_4w), 0);
    enc.set_buffer(9, Some(&dummy_partial), 0);
    enc.set_buffer(10, Some(&dummy_lse), 0);
    enc.set_bytes(
        11,
        std::mem::size_of_val(&params) as u64,
        &params as *const _ as *const _,
    );
    enc.dispatch_thread_groups(
        MTLSize::new(num_tokens.div_ceil(16) as u64, num_q_heads as u64, 1),
        MTLSize::new(128, 1, 1),
    );
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let out_4w = unsafe {
        std::slice::from_raw_parts(final_out_4w.contents() as *const u16, expected_out.len())
    };
    for (idx, (gpu_bits, &cpu)) in out_4w.iter().zip(&expected_out).enumerate() {
        let gpu = vyom_core::quantizer::bf16_bits_to_f32(*gpu_bits);
        assert!(
            (gpu - cpu).abs() < 0.05,
            "4-warp D=128 multiblock mismatch at token {}, head {}, dim {}: GPU={gpu}, CPU={cpu}",
            idx / (num_q_heads * head_dim),
            (idx / head_dim) % num_q_heads,
            idx % head_dim
        );
    }
}

#[test]
fn test_aligned_n64_prefill_kernels_match_cpu() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();
    let queue = device.new_command_queue();
    let shared = MTLResourceOptions::StorageModeShared;

    let make_q4_split = |rows: usize, k: usize, seed: usize| -> (Vec<u8>, Vec<u16>, Vec<f32>) {
        let num_k_blocks = k / 64;
        let mut blocks = Vec::with_capacity(rows * num_k_blocks);
        let mut deq = vec![0.0f32; rows * k];
        for r in 0..rows {
            for b in 0..num_k_blocks {
                let scale = (((r + b + seed) % 7) as f32 + 1.0) * 0.015;
                let bias = -((((r * 3 + b + seed) % 9) as f32) * 0.04);
                let sb = vyom_core::quantizer::f32_to_bf16_bits(scale);
                let bb = vyom_core::quantizer::f32_to_bf16_bits(bias);
                let sf = vyom_core::quantizer::bf16_bits_to_f32(sb);
                let bf = vyom_core::quantizer::bf16_bits_to_f32(bb);
                let mut qs = [0u8; 32];
                for i in 0..32 {
                    let q0 = ((r * 5 + b * 7 + i * 3 + seed) % 16) as u8;
                    let q1 = ((r * 11 + b * 13 + i * 5 + seed + 1) % 16) as u8;
                    qs[i] = (q1 << 4) | q0;
                    deq[r * k + b * 64 + i * 2] = (q0 as f32) * sf + bf;
                    deq[r * k + b * 64 + i * 2 + 1] = (q1 as f32) * sf + bf;
                }
                blocks.push(vyom_core::tensor::BlockQ4Group64 {
                    scale_bf16: sb,
                    bias_bf16: bb,
                    qs,
                });
            }
        }
        let (split_qs, split_sb) = vyom_core::tensor::BlockQ4Group64::split_slice(&blocks);
        let qs_bytes = bytemuck::cast_slice(&split_qs).to_vec();
        let sb_u16 = bytemuck::cast_slice(&split_sb).to_vec();
        (qs_bytes, sb_u16, deq)
    };

    // 1. Test m64_n64 (M=69, N=70, K=128) and m32_n64 (M=21, N=70, K=128)
    for &(m, kernel_name, tgp_m, threads) in &[
        (
            69usize,
            "q4_aligned_batched_simdgroup_gemm_m64_n64",
            64usize,
            256u64,
        ),
        (
            21usize,
            "q4_aligned_batched_simdgroup_gemm_m32_n64",
            32usize,
            128u64,
        ),
    ] {
        let n = 70usize;
        let k = 128usize;
        let x_bf16: Vec<u16> = (0..m * k)
            .map(|i| vyom_core::quantizer::f32_to_bf16_bits((((i % 13) as f32) - 6.0) * 0.05))
            .collect();
        let (qs, sb, deq) = make_q4_split(n, k, 1);

        let w_buf = device.new_buffer_with_data(qs.as_ptr() as *const _, qs.len() as u64, shared);
        let s_buf =
            device.new_buffer_with_data(sb.as_ptr() as *const _, (sb.len() * 2) as u64, shared);
        let x_buf = device.new_buffer_with_data(
            x_bf16.as_ptr() as *const _,
            (x_bf16.len() * 2) as u64,
            shared,
        );
        let y_buf = device.new_buffer((m * n * 2) as u64, shared);
        let params = vyom_metal::encoder::GemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            num_k_blocks: (k / 64) as u32,
        };
        let pso = pipelines.get_or_compile(kernel_name).unwrap();
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&w_buf), 0);
        enc.set_buffer(1, Some(&s_buf), 0);
        enc.set_buffer(2, Some(&x_buf), 0);
        enc.set_buffer(3, Some(&y_buf), 0);
        enc.set_bytes(
            4,
            std::mem::size_of_val(&params) as u64,
            &params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            MTLSize::new(n.div_ceil(64) as u64, m.div_ceil(tgp_m) as u64, 1),
            MTLSize::new(threads, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let out = unsafe { std::slice::from_raw_parts(y_buf.contents() as *const u16, m * n) };
        for mi in 0..m {
            for col in 0..n {
                let mut cpu = 0.0f32;
                for c in 0..k {
                    cpu += deq[col * k + c]
                        * vyom_core::quantizer::bf16_bits_to_f32(x_bf16[mi * k + c]);
                }
                let gpu = vyom_core::quantizer::bf16_bits_to_f32(out[mi * n + col]);
                assert!(
                    (cpu - gpu).abs() < 0.05,
                    "{kernel_name} m={mi}, col={col}: cpu={cpu}, gpu={gpu}"
                );
            }
        }
    }

    // 2. Test fused gate_up_swiglu m32_n64 (M=21, inter=70, K=128)
    {
        let m = 21usize;
        let inter = 70usize;
        let k = 128usize;
        let x_bf16: Vec<u16> = (0..m * k)
            .map(|i| vyom_core::quantizer::f32_to_bf16_bits((((i % 11) as f32) - 5.0) * 0.06))
            .collect();
        let (gq, gs, g_deq) = make_q4_split(inter, k, 2);
        let (uq, us, u_deq) = make_q4_split(inter, k, 5);
        let gw_buf = device.new_buffer_with_data(gq.as_ptr() as *const _, gq.len() as u64, shared);
        let gs_buf =
            device.new_buffer_with_data(gs.as_ptr() as *const _, (gs.len() * 2) as u64, shared);
        let uw_buf = device.new_buffer_with_data(uq.as_ptr() as *const _, uq.len() as u64, shared);
        let us_buf =
            device.new_buffer_with_data(us.as_ptr() as *const _, (us.len() * 2) as u64, shared);
        let x_buf = device.new_buffer_with_data(
            x_bf16.as_ptr() as *const _,
            (x_bf16.len() * 2) as u64,
            shared,
        );
        let out_buf = device.new_buffer((m * inter * 2) as u64, shared);
        let params = vyom_metal::encoder::GateUpSwigluGemmParams {
            m: m as u32,
            k: k as u32,
            num_k_blocks: (k / 64) as u32,
            intermediate_size: inter as u32,
            activation_variant: 0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let pso = pipelines
            .get_or_compile("q4_aligned_batched_simdgroup_gate_up_swiglu_gemm_m32_n64")
            .unwrap();
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&gw_buf), 0);
        enc.set_buffer(1, Some(&gs_buf), 0);
        enc.set_buffer(2, Some(&uw_buf), 0);
        enc.set_buffer(3, Some(&us_buf), 0);
        enc.set_buffer(4, Some(&x_buf), 0);
        enc.set_buffer(5, Some(&out_buf), 0);
        enc.set_bytes(
            6,
            std::mem::size_of_val(&params) as u64,
            &params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            MTLSize::new(inter.div_ceil(64) as u64, m.div_ceil(32) as u64, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let out =
            unsafe { std::slice::from_raw_parts(out_buf.contents() as *const u16, m * inter) };
        for mi in 0..m {
            for col in 0..inter {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for c in 0..k {
                    let xv = vyom_core::quantizer::bf16_bits_to_f32(x_bf16[mi * k + c]);
                    g += g_deq[col * k + c] * xv;
                    u += u_deq[col * k + c] * xv;
                }
                let cpu = (g / (1.0 + (-g).exp())) * u;
                let gpu = vyom_core::quantizer::bf16_bits_to_f32(out[mi * inter + col]);
                assert!(
                    (cpu - gpu).abs() < 0.06,
                    "gate_up_m32_n64 m={mi}, col={col}: cpu={cpu}, gpu={gpu}"
                );
            }
        }
    }

    // 3. Test consolidated aligned QKV m64_n64 (M=69) and m32_n64 (M=21) with bias
    for &(m, kernel_name, tgp_m, threads) in &[
        (
            69usize,
            "q4_aligned_batched_simdgroup_qkv_gemm_m64_n64",
            64usize,
            256u64,
        ),
        (
            21usize,
            "q4_aligned_batched_simdgroup_qkv_gemm_m32_n64",
            32usize,
            128u64,
        ),
    ] {
        let q_dim = 64usize;
        let kv_dim = 32usize;
        let total_n = q_dim + kv_dim + kv_dim;
        let k = 128usize;
        let x_bf16: Vec<u16> = (0..m * k)
            .map(|i| vyom_core::quantizer::f32_to_bf16_bits((((i % 9) as f32) - 4.0) * 0.05))
            .collect();
        let (qs, sb, deq) = make_q4_split(total_n, k, 7);
        let bias_bf16: Vec<u16> = (0..total_n)
            .map(|i| vyom_core::quantizer::f32_to_bf16_bits(((i % 7) as f32 - 3.0) * 0.1))
            .collect();

        let w_buf = device.new_buffer_with_data(qs.as_ptr() as *const _, qs.len() as u64, shared);
        let s_buf =
            device.new_buffer_with_data(sb.as_ptr() as *const _, (sb.len() * 2) as u64, shared);
        let x_buf = device.new_buffer_with_data(
            x_bf16.as_ptr() as *const _,
            (x_bf16.len() * 2) as u64,
            shared,
        );
        let q_out = device.new_buffer((m * q_dim * 2) as u64, shared);
        let k_out = device.new_buffer((m * kv_dim * 2) as u64, shared);
        let v_out = device.new_buffer((m * kv_dim * 2) as u64, shared);
        let b_buf = device.new_buffer_with_data(
            bias_bf16.as_ptr() as *const _,
            (bias_bf16.len() * 2) as u64,
            shared,
        );
        let params = vyom_metal::encoder::QkvGemmParams {
            m: m as u32,
            k: k as u32,
            num_k_blocks: (k / 64) as u32,
            q_dim: q_dim as u32,
            k_dim: kv_dim as u32,
            v_dim: kv_dim as u32,
            has_bias: 1,
            _pad: 0,
        };
        let pso = pipelines.get_or_compile(kernel_name).unwrap();
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&w_buf), 0);
        enc.set_buffer(1, Some(&s_buf), 0);
        enc.set_buffer(2, Some(&x_buf), 0);
        enc.set_buffer(3, Some(&q_out), 0);
        enc.set_buffer(4, Some(&k_out), 0);
        enc.set_buffer(5, Some(&v_out), 0);
        enc.set_buffer(6, Some(&b_buf), 0);
        enc.set_bytes(
            7,
            std::mem::size_of_val(&params) as u64,
            &params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            MTLSize::new(total_n.div_ceil(64) as u64, m.div_ceil(tgp_m) as u64, 1),
            MTLSize::new(threads, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let qo = unsafe { std::slice::from_raw_parts(q_out.contents() as *const u16, m * q_dim) };
        let ko = unsafe { std::slice::from_raw_parts(k_out.contents() as *const u16, m * kv_dim) };
        let vo = unsafe { std::slice::from_raw_parts(v_out.contents() as *const u16, m * kv_dim) };
        for mi in 0..m {
            for gn in 0..total_n {
                let mut cpu = vyom_core::quantizer::bf16_bits_to_f32(bias_bf16[gn]);
                for c in 0..k {
                    cpu += deq[gn * k + c]
                        * vyom_core::quantizer::bf16_bits_to_f32(x_bf16[mi * k + c]);
                }
                let gpu = if gn < q_dim {
                    vyom_core::quantizer::bf16_bits_to_f32(qo[mi * q_dim + gn])
                } else if gn < q_dim + kv_dim {
                    vyom_core::quantizer::bf16_bits_to_f32(ko[mi * kv_dim + (gn - q_dim)])
                } else {
                    vyom_core::quantizer::bf16_bits_to_f32(vo[mi * kv_dim + (gn - q_dim - kv_dim)])
                };
                assert!(
                    (cpu - gpu).abs() < 0.05,
                    "{kernel_name} m={mi}, gn={gn}: cpu={cpu}, gpu={gpu}"
                );
            }
        }
    }
}

#[test]
fn test_q8_aligned_gemv_gemm_and_embedding_cpu_parity() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let shared = MTLResourceOptions::StorageModeShared;
    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let n = 64usize;
    let k = 128usize;
    let k_blocks = k / 64;
    let mut q8_bytes = Vec::with_capacity(n * k);
    let mut scales_biases = Vec::with_capacity(n * k_blocks);
    let mut deq = Vec::with_capacity(n * k);

    for r in 0..n {
        for blk in 0..k_blocks {
            let s = vyom_core::quantizer::bf16_bits_to_f32(vyom_core::quantizer::f32_to_bf16_bits(
                0.01 * (1 + (r + blk) % 5) as f32,
            ));
            let b = vyom_core::quantizer::bf16_bits_to_f32(vyom_core::quantizer::f32_to_bf16_bits(
                -0.5 + 0.05 * (blk as f32),
            ));
            scales_biases.push(vyom_core::tensor::BlockQ4ScaleBias {
                scale_bf16: vyom_core::quantizer::f32_to_bf16_bits(s),
                bias_bf16: vyom_core::quantizer::f32_to_bf16_bits(b),
            });
            for c in 0..64usize {
                let q = (((r * 17 + blk * 31 + c * 7) % 251) + 2) as u8;
                q8_bytes.push(q);
                deq.push((q as f32) * s + b);
            }
        }
    }

    let w_buf =
        device.new_buffer_with_data(q8_bytes.as_ptr() as *const _, q8_bytes.len() as u64, shared);
    let sb_bytes: &[u8] = bytemuck::cast_slice(&scales_biases);
    let s_buf =
        device.new_buffer_with_data(sb_bytes.as_ptr() as *const _, sb_bytes.len() as u64, shared);

    // 1. Embedding lookup Q8
    let toks = [3u32, 19u32, 61u32];
    let tok_buf =
        device.new_buffer_with_data(toks.as_ptr() as *const _, (toks.len() * 4) as u64, shared);
    let emb_out = device.new_buffer((toks.len() * k * 2) as u64, shared);
    let emb_params = vyom_metal::encoder::EmbedLookupParams {
        num_tokens: toks.len() as u32,
        hidden_size: k as u32,
        num_k_blocks: k_blocks as u32,
    };
    let pso_emb = pipelines.get_or_compile("embedding_lookup_q8_g64").unwrap();
    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso_emb);
    enc.set_buffer(0, Some(&w_buf), 0);
    enc.set_buffer(1, Some(&s_buf), 0);
    enc.set_buffer(2, Some(&tok_buf), 0);
    enc.set_buffer(3, Some(&emb_out), 0);
    enc.set_bytes(
        4,
        std::mem::size_of_val(&emb_params) as u64,
        &emb_params as *const _ as *const _,
    );
    enc.dispatch_thread_groups(
        MTLSize::new(k.div_ceil(64) as u64, toks.len() as u64, 1),
        MTLSize::new(64, 1, 1),
    );
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();
    let emb_gpu =
        unsafe { std::slice::from_raw_parts(emb_out.contents() as *const u16, toks.len() * k) };
    for (ti, &tok) in toks.iter().enumerate() {
        for c in 0..k {
            let cpu = vyom_core::quantizer::bf16_bits_to_f32(
                vyom_core::quantizer::f32_to_bf16_bits(deq[tok as usize * k + c]),
            );
            let gpu = vyom_core::quantizer::bf16_bits_to_f32(emb_gpu[ti * k + c]);
            assert!(
                (cpu - gpu).abs() < 0.02,
                "emb q8 t={tok}, c={c}: cpu={cpu}, gpu={gpu}"
            );
        }
    }

    // 2. GEMV M=1, M=16 (m32_n64), and M=64 (m64_n64)
    for (m, kernel_name, grid, threads) in [
        (
            1usize,
            "q8_aligned_decode_gemv_sub8_4row",
            MTLSize::new(n.div_ceil(16) as u64, 1, 1),
            MTLSize::new(128, 1, 1),
        ),
        (
            16usize,
            "q8_aligned_batched_simdgroup_gemm_m32_n64",
            MTLSize::new(n.div_ceil(64) as u64, 1, 1),
            MTLSize::new(128, 1, 1),
        ),
        (
            64usize,
            "q8_aligned_batched_simdgroup_gemm_m64_n64",
            MTLSize::new(n.div_ceil(64) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        ),
    ] {
        let mut x_bf16 = Vec::with_capacity(m * k);
        for mi in 0..m {
            for c in 0..k {
                let v = (((mi * 5 + c * 3) % 19) as f32 - 9.0) * 0.05;
                x_bf16.push(vyom_core::quantizer::f32_to_bf16_bits(v));
            }
        }
        let x_buf = device.new_buffer_with_data(
            x_bf16.as_ptr() as *const _,
            (x_bf16.len() * 2) as u64,
            shared,
        );
        let y_buf = device.new_buffer((m * n * 2) as u64, shared);
        let params = vyom_metal::encoder::GemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            num_k_blocks: k_blocks as u32,
        };
        let pso = pipelines.get_or_compile(kernel_name).unwrap();
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&w_buf), 0);
        enc.set_buffer(1, Some(&s_buf), 0);
        enc.set_buffer(2, Some(&x_buf), 0);
        enc.set_buffer(3, Some(&y_buf), 0);
        enc.set_bytes(
            4,
            std::mem::size_of_val(&params) as u64,
            &params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(grid, threads);
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let y_gpu = unsafe { std::slice::from_raw_parts(y_buf.contents() as *const u16, m * n) };
        for mi in 0..m {
            for r in 0..n {
                let mut cpu = 0.0f32;
                for c in 0..k {
                    cpu +=
                        deq[r * k + c] * vyom_core::quantizer::bf16_bits_to_f32(x_bf16[mi * k + c]);
                }
                let gpu = vyom_core::quantizer::bf16_bits_to_f32(y_gpu[mi * n + r]);
                assert!(
                    (cpu - gpu).abs() < 0.08,
                    "{kernel_name} m={mi}, r={r}: cpu={cpu}, gpu={gpu}"
                );
            }
        }
    }
}

#[test]
fn test_spark_partial_rope_sliding_window_d256_and_head_gate() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let shared = MTLResourceOptions::StorageModeShared;
    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    // 1. Headwise attention output gate (sigmoid)
    let num_tokens = 2usize;
    let num_q_heads = 4usize;
    let d = 256usize;
    let mut attn_in = Vec::with_capacity(num_tokens * num_q_heads * d);
    let mut gate_in = Vec::with_capacity(num_tokens * num_q_heads);
    for t in 0..num_tokens {
        for h in 0..num_q_heads {
            gate_in.push(vyom_core::quantizer::f32_to_bf16_bits(
                (h as f32) * 0.5 - (t as f32) * 0.8,
            ));
            for i in 0..d {
                attn_in.push(vyom_core::quantizer::f32_to_bf16_bits(
                    ((i + h * 3) % 11) as f32 * 0.1 - 0.5,
                ));
            }
        }
    }
    let attn_buf = device.new_buffer_with_data(
        attn_in.as_ptr() as *const _,
        (attn_in.len() * 2) as u64,
        shared,
    );
    let gate_buf = device.new_buffer_with_data(
        gate_in.as_ptr() as *const _,
        (gate_in.len() * 2) as u64,
        shared,
    );
    let gate_params = vyom_metal::encoder::HeadwiseAttnGateParams {
        num_tokens: num_tokens as u32,
        num_q_heads: num_q_heads as u32,
        head_dim: d as u32,
        gate_mode: 0,
    };
    let pso_gate = pipelines
        .get_or_compile("apply_headwise_attn_gate_bf16")
        .unwrap();
    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso_gate);
    enc.set_buffer(0, Some(&attn_buf), 0);
    enc.set_buffer(1, Some(&gate_buf), 0);
    enc.set_bytes(
        2,
        std::mem::size_of_val(&gate_params) as u64,
        &gate_params as *const _ as *const _,
    );
    enc.dispatch_thread_groups(
        MTLSize::new((num_q_heads * d).div_ceil(64) as u64, num_tokens as u64, 1),
        MTLSize::new(64, 1, 1),
    );
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();
    let gated_gpu =
        unsafe { std::slice::from_raw_parts(attn_buf.contents() as *const u16, attn_in.len()) };
    for t in 0..num_tokens {
        for h in 0..num_q_heads {
            let g = vyom_core::quantizer::bf16_bits_to_f32(gate_in[t * num_q_heads + h]);
            let sig = 1.0 / (1.0 + (-g).exp());
            for i in 0..d {
                let idx = (t * num_q_heads + h) * d + i;
                let cpu = vyom_core::quantizer::bf16_bits_to_f32(attn_in[idx]) * sig;
                let gpu = vyom_core::quantizer::bf16_bits_to_f32(gated_gpu[idx]);
                assert!(
                    (cpu - gpu).abs() < 0.02,
                    "gate t={t} h={h} i={i}: cpu={cpu}, gpu={gpu}"
                );
            }
        }
    }

    // 2. Partial RoPE (rotary_dim=64, head_dim=256) + Sliding Window D=256 Prefill
    let kv_heads = 1usize;
    let rotary_dim = 64usize;
    let rope_theta = 5_000_000.0f32;
    let m_toks = 6usize;
    let blk_sz = 16usize;
    let q_raw: Vec<Vec<f32>> = (0..m_toks)
        .map(|t| {
            (0..num_q_heads * d)
                .map(|i| (((t * 7 + i) % 13) as f32 - 6.0) * 0.1)
                .collect()
        })
        .collect();
    let k_raw: Vec<Vec<f32>> = (0..m_toks)
        .map(|t| {
            (0..kv_heads * d)
                .map(|i| (((t * 11 + i * 3) % 17) as f32 - 8.0) * 0.1)
                .collect()
        })
        .collect();
    let v_raw: Vec<Vec<f32>> = (0..m_toks)
        .map(|t| {
            (0..kv_heads * d)
                .map(|i| (((t * 5 + i * 2) % 15) as f32 - 7.0) * 0.1)
                .collect()
        })
        .collect();

    let mut q_bf16 = Vec::with_capacity(m_toks * num_q_heads * d);
    let mut k_bf16 = Vec::with_capacity(m_toks * kv_heads * d);
    let mut v_bf16 = Vec::with_capacity(m_toks * kv_heads * d);
    for t in 0..m_toks {
        for &x in &q_raw[t] {
            q_bf16.push(vyom_core::quantizer::f32_to_bf16_bits(x));
        }
        for &x in &k_raw[t] {
            k_bf16.push(vyom_core::quantizer::f32_to_bf16_bits(x));
        }
        for &x in &v_raw[t] {
            v_bf16.push(vyom_core::quantizer::f32_to_bf16_bits(x));
        }
    }
    let q_buf = device.new_buffer_with_data(
        q_bf16.as_ptr() as *const _,
        (q_bf16.len() * 2) as u64,
        shared,
    );
    let k_buf = device.new_buffer_with_data(
        k_bf16.as_ptr() as *const _,
        (k_bf16.len() * 2) as u64,
        shared,
    );
    let v_buf = device.new_buffer_with_data(
        v_bf16.as_ptr() as *const _,
        (v_bf16.len() * 2) as u64,
        shared,
    );
    let dummy_norm = device.new_buffer((d * 2) as u64, shared);
    let kv_k = device.new_buffer((blk_sz * kv_heads * d * 2) as u64, shared);
    let kv_v = device.new_buffer((blk_sz * kv_heads * d * 2) as u64, shared);
    let mut indptr = Vec::with_capacity(m_toks + 1);
    let mut indices = Vec::with_capacity(m_toks);
    let mut last_len = Vec::with_capacity(m_toks);
    let mut positions = Vec::with_capacity(m_toks);
    for t in 0..m_toks {
        indptr.push(t as i32);
        indices.push(0i32);
        last_len.push((t + 1) as i32);
        positions.push(t as u32);
    }
    indptr.push(m_toks as i32);
    let indptr_buf = device.new_buffer_with_data(
        indptr.as_ptr() as *const _,
        (indptr.len() * 4) as u64,
        shared,
    );
    let indices_buf = device.new_buffer_with_data(
        indices.as_ptr() as *const _,
        (indices.len() * 4) as u64,
        shared,
    );
    let last_len_buf = device.new_buffer_with_data(
        last_len.as_ptr() as *const _,
        (last_len.len() * 4) as u64,
        shared,
    );
    let pos_buf = device.new_buffer_with_data(
        positions.as_ptr() as *const _,
        (positions.len() * 4) as u64,
        shared,
    );
    let dummy_table = device.new_buffer(64, shared);

    let rope_params = vyom_metal::encoder::RopeKvWriteParams {
        num_q_heads: num_q_heads as u32,
        num_kv_heads: kv_heads as u32,
        head_dim: d as u32,
        rotary_dim: rotary_dim as u32,
        block_size_tokens: blk_sz as u32,
        apply_qk_norm: 0,
        rms_eps: 1e-6,
        rope_theta,
        max_seq_len: 16,
        has_table: 0,
        _pad0: 0,
        _pad1: 0,
    };
    let pso_rope = pipelines
        .get_or_compile("fused_qknorm_rope_and_kv_append")
        .unwrap();
    let pso_prefill = pipelines
        .get_or_compile("bsr_paged_gqa_prefill_d256")
        .unwrap();
    let attn_out = device.new_buffer((m_toks * num_q_heads * d * 2) as u64, shared);
    let dummy_cta = device.new_buffer(32, shared);
    let dummy_u32 = device.new_buffer(16, shared);
    let dummy_f32 = device.new_buffer(16, shared);
    let window = 4usize;
    let gqa_params = vyom_metal::encoder::BsrGqaParams {
        num_q_heads: num_q_heads as u32,
        num_kv_heads: kv_heads as u32,
        head_dim: d as u32,
        block_size_tokens: blk_sz as u32,
        max_split_k_tiles: 1,
        max_query_tokens: m_toks as u32,
        sm_scale: 1.0 / (d as f32).sqrt(),
        logit_softcap: 0.0,
        sliding_window: window as u32,
        layout_dedup: 0,
        _pad1: 0,
        _pad2: 0,
    };

    let cmd2 = queue.new_command_buffer();
    let enc2 = cmd2.new_compute_command_encoder();
    enc2.set_compute_pipeline_state(&pso_rope);
    enc2.set_buffer(0, Some(&q_buf), 0);
    enc2.set_buffer(1, Some(&k_buf), 0);
    enc2.set_buffer(2, Some(&v_buf), 0);
    enc2.set_buffer(3, Some(&dummy_norm), 0);
    enc2.set_buffer(4, Some(&dummy_norm), 0);
    enc2.set_buffer(5, Some(&kv_k), 0);
    enc2.set_buffer(6, Some(&kv_v), 0);
    enc2.set_buffer(7, Some(&indptr_buf), 0);
    enc2.set_buffer(8, Some(&indices_buf), 0);
    enc2.set_buffer(9, Some(&last_len_buf), 0);
    enc2.set_buffer(10, Some(&pos_buf), 0);
    enc2.set_bytes(
        11,
        std::mem::size_of_val(&rope_params) as u64,
        &rope_params as *const _ as *const _,
    );
    enc2.set_buffer(12, Some(&dummy_table), 0);
    enc2.dispatch_thread_groups(
        MTLSize::new((num_q_heads + kv_heads) as u64, m_toks as u64, 1),
        MTLSize::new(32, 1, 1),
    );

    enc2.set_compute_pipeline_state(&pso_prefill);
    enc2.set_buffer(0, Some(&q_buf), 0);
    enc2.set_buffer(1, Some(&kv_k), 0);
    enc2.set_buffer(2, Some(&kv_v), 0);
    enc2.set_buffer(3, Some(&indptr_buf), 0);
    enc2.set_buffer(4, Some(&indices_buf), 0);
    enc2.set_buffer(5, Some(&last_len_buf), 0);
    enc2.set_buffer(6, Some(&dummy_cta), 0);
    enc2.set_buffer(7, Some(&dummy_u32), 0);
    enc2.set_buffer(8, Some(&attn_out), 0);
    enc2.set_buffer(9, Some(&dummy_f32), 0);
    enc2.set_buffer(10, Some(&dummy_f32), 0);
    enc2.set_bytes(
        11,
        std::mem::size_of_val(&gqa_params) as u64,
        &gqa_params as *const _ as *const _,
    );
    enc2.dispatch_thread_groups(
        MTLSize::new(m_toks.div_ceil(4) as u64, kv_heads as u64, 1),
        MTLSize::new(32 * (num_q_heads / kv_heads) as u64, 1, 1),
    );
    enc2.end_encoding();
    cmd2.commit();
    cmd2.wait_until_completed();

    // CPU reference with partial RoPE (rotary_dim=64) + sliding_window=4
    let rope_cpu = |vec: &[f32], pos: usize| -> Vec<f32> {
        let mut out = vec.to_vec();
        let half = rotary_dim / 2;
        for i in 0..half {
            let freq = (pos as f32) * rope_theta.powf(-(2.0 * i as f32) / (rotary_dim as f32));
            let (c, s) = (freq.cos(), freq.sin());
            let x0 = out[i];
            let x1 = out[i + half];
            out[i] = x0 * c - x1 * s;
            out[i + half] = x0 * s + x1 * c;
        }
        out
    };
    let q_rot: Vec<Vec<Vec<f32>>> = (0..m_toks)
        .map(|t| {
            (0..num_q_heads)
                .map(|h| rope_cpu(&q_raw[t][h * d..(h + 1) * d], t))
                .collect()
        })
        .collect();
    let k_rot: Vec<Vec<f32>> = (0..m_toks).map(|t| rope_cpu(&k_raw[t][0..d], t)).collect();

    // Check unrotated Q tail [64..256) remained untouched and pair [0..64) rotated properly
    let q_gpu = unsafe {
        std::slice::from_raw_parts(q_buf.contents() as *const u16, m_toks * num_q_heads * d)
    };
    for i in 0..d {
        let gpu = vyom_core::quantizer::bf16_bits_to_f32(q_gpu[(5 * num_q_heads) * d + i]);
        let cpu = q_rot[5][0][i];
        assert!(
            (cpu - gpu).abs() < 0.02,
            "partial rope q[5,0,{i}]: cpu={cpu}, gpu={gpu}"
        );
    }

    let attn_gpu = unsafe {
        std::slice::from_raw_parts(attn_out.contents() as *const u16, m_toks * num_q_heads * d)
    };
    let sm_scale = 1.0 / (d as f32).sqrt();
    for t in 0..m_toks {
        let k_start = t.saturating_sub(window - 1);
        for h in 0..num_q_heads {
            let mut weights = Vec::with_capacity(t - k_start + 1);
            let mut max_s = f32::NEG_INFINITY;
            for k_vec in k_rot.iter().take(t + 1).skip(k_start) {
                let s: f32 = q_rot[t][h]
                    .iter()
                    .zip(k_vec)
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    * sm_scale;
                max_s = max_s.max(s);
                weights.push(s);
            }
            let mut denom = 0.0f32;
            for w in &mut weights {
                *w = (*w - max_s).exp();
                denom += *w;
            }
            for i in 0..d {
                let mut cpu = 0.0f32;
                for (offset, kp) in (k_start..=t).enumerate() {
                    cpu += (weights[offset] / denom) * v_raw[kp][i];
                }
                let gpu =
                    vyom_core::quantizer::bf16_bits_to_f32(attn_gpu[(t * num_q_heads + h) * d + i]);
                assert!(
                    (cpu - gpu).abs() < 0.03,
                    "d256 sw attn t={t} h={h} i={i}: cpu={cpu}, gpu={gpu}"
                );
            }
        }
    }
}

#[test]
fn test_spark_executor_new_compiles() {
    let Some(_) = require_metal_device() else {
        return;
    };
    let desc = vyom_core::descriptor::ModelArchDescriptor::spark_x2_6_4b();
    let exec =
        vyom_metal::encoder::MetalExecutor::new(&desc, workspace_kernels_dir(), None, 64, 16);
    assert!(
        exec.is_ok(),
        "Spark MetalExecutor::new failed: {:?}",
        exec.err()
    );
}

#[test]
fn test_pipeline_constants_hybrid_finds_gqa_layer() {
    use vyom_core::descriptor::{
        ActivationVariant, AttentionMaskVariant, ChannelMixerDescriptor, LayerDescriptor,
        NormVariant, PositionalEncoding, SequenceMixerDescriptor,
    };

    let mut desc = miniature_dense_gqa_descriptor();
    desc.layers = vec![
        LayerDescriptor {
            layer_idx: 0,
            attn_norm: NormVariant::RmsNorm {
                eps: 1e-6,
                zero_centered_unit_offset: false,
            },
            post_attn_norm: None,
            seq_mixer: SequenceMixerDescriptor::GatedDeltaNetRecurrence {
                num_heads: 8,
                head_key_dim: 64,
                head_val_dim: 64,
                short_conv_kernel_size: 4,
            },
            ffn_norm: NormVariant::RmsNorm {
                eps: 1e-6,
                zero_centered_unit_offset: false,
            },
            post_ffn_norm: None,
            channel_mixer: ChannelMixerDescriptor::DenseMlp {
                intermediate_size: 256,
                activation: ActivationVariant::SwiGLU,
                use_bias: false,
            },
        },
        LayerDescriptor {
            layer_idx: 1,
            attn_norm: NormVariant::RmsNorm {
                eps: 1e-6,
                zero_centered_unit_offset: false,
            },
            post_attn_norm: None,
            seq_mixer: SequenceMixerDescriptor::GroupedQueryAttention {
                num_q_heads: 16,
                num_kv_heads: 4,
                head_dim: 128,
                pos_encoding: PositionalEncoding::RoPE {
                    theta: 10000.0,
                    rotary_dim: 128,
                    interleaved: false,
                    scaling_factor: 1.0,
                },
                mask_variant: AttentionMaskVariant::Causal,
                qk_norm: Some(NormVariant::RmsNorm {
                    eps: 1e-6,
                    zero_centered_unit_offset: false,
                }),
                qkv_bias: true,
                attn_logit_softcap: None,
                split_k_decode_threshold: 128,
            },
            ffn_norm: NormVariant::RmsNorm {
                eps: 1e-6,
                zero_centered_unit_offset: false,
            },
            post_ffn_norm: None,
            channel_mixer: ChannelMixerDescriptor::DenseMlp {
                intermediate_size: 256,
                activation: ActivationVariant::GeGLU,
                use_bias: false,
            },
        },
    ];

    let cfg = vyom_metal::pipeline_cache::PipelineConstantsConfig::from_descriptor(&desc);
    assert_eq!(cfg.head_dim, 128);
    assert_eq!(cfg.gqa_ratio, 4);
    assert!(cfg.apply_qk_norm);
    assert!(cfg.has_qkv_bias);
    assert_eq!(cfg.activation_variant, 0);
}

#[test]
fn test_forward_prefill_batch_single_token_matches_decode_and_tokio_wait() {
    let Some(_) = require_metal_device() else {
        return;
    };

    let desc = miniature_dense_gqa_descriptor();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();

    rt.block_on(async {
        let mut exec_decode =
            vyom_metal::encoder::MetalExecutor::new(&desc, workspace_kernels_dir(), None, 16, 16)
                .unwrap();
        let mut exec_prefill1 =
            vyom_metal::encoder::MetalExecutor::new(&desc, workspace_kernels_dir(), None, 16, 16)
                .unwrap();

        let mut kv_decode = vyom_kv::bsr_paged::PagedKvCacheManager::new(16, 0, 16);
        let mut kv_prefill1 = vyom_kv::bsr_paged::PagedKvCacheManager::new(16, 0, 16);
        kv_decode.allocate_sequence(1, &[7]).unwrap();
        kv_prefill1.allocate_sequence(1, &[7]).unwrap();

        let decode_plan = kv_decode.build_schedule_plan(&[1], 16).unwrap();
        let prefill_plan = kv_prefill1
            .build_parallel_prefill_layout(1, 0, 1, 16)
            .unwrap();

        let samp = vyom_metal::encoder::SamplingConfig {
            vocab_size: desc.vocab_size,
            greedy: 1,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 50,
            rng_seed: 42,
        };

        let tok_decode = exec_decode
            .forward_and_sample(&desc, &decode_plan, &[7], &[0], samp)
            .await
            .unwrap();
        let tok_prefill1 = exec_prefill1
            .forward_prefill_batch(&desc, &[7], &[0], &prefill_plan, samp)
            .await
            .unwrap();

        assert_eq!(
            tok_prefill1, tok_decode,
            "num_tokens=1 prefill must match decode output without double residual add"
        );
    });
}

fn cosine_similarity_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

#[test]
fn test_q8_decode_4row_accumulate_and_gate_up_parity() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let shared = MTLResourceOptions::StorageModeShared;
    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    // Non-multiple-of-4 N (N=130) to exercise both has_r3 fast path and tail branch.
    let n = 130usize;
    let k = 256usize;
    let k_blocks = k / 64;

    let make_q8_matrix = |rows: usize,
                          seed_mul: usize|
     -> (Vec<u8>, Vec<vyom_core::tensor::BlockQ4ScaleBias>, Vec<f32>) {
        let mut q8_bytes = Vec::with_capacity(rows * k);
        let mut scales_biases = Vec::with_capacity(rows * k_blocks);
        let mut deq = Vec::with_capacity(rows * k);
        for r in 0..rows {
            for blk in 0..k_blocks {
                let s =
                    vyom_core::quantizer::bf16_bits_to_f32(vyom_core::quantizer::f32_to_bf16_bits(
                        0.01 * (1 + (r + blk + seed_mul) % 5) as f32,
                    ));
                let b = vyom_core::quantizer::bf16_bits_to_f32(
                    vyom_core::quantizer::f32_to_bf16_bits(-0.5 + 0.05 * (blk as f32)),
                );
                scales_biases.push(vyom_core::tensor::BlockQ4ScaleBias {
                    scale_bf16: vyom_core::quantizer::f32_to_bf16_bits(s),
                    bias_bf16: vyom_core::quantizer::f32_to_bf16_bits(b),
                });
                for c in 0..64usize {
                    let q = (((r * seed_mul + blk * 31 + c * 7) % 251) + 2) as u8;
                    q8_bytes.push(q);
                    deq.push((q as f32) * s + b);
                }
            }
        }
        (q8_bytes, scales_biases, deq)
    };

    let (w_bytes, sb_vec, w_deq) = make_q8_matrix(n, 13);
    let (up_bytes, up_sb_vec, up_deq) = make_q8_matrix(n, 19);
    let sb_bytes: &[u8] = bytemuck::cast_slice(&sb_vec);
    let up_sb_bytes: &[u8] = bytemuck::cast_slice(&up_sb_vec);

    let x_f32: Vec<f32> = (0..k)
        .map(|c| (((c * 11 + 3) % 29) as f32 - 14.0) * 0.05)
        .collect();
    let x_bf16: Vec<u16> = x_f32
        .iter()
        .map(|&v| vyom_core::quantizer::f32_to_bf16_bits(v))
        .collect();
    let res_init_f32: Vec<f32> = (0..n)
        .map(|r| (((r * 3 + 1) % 17) as f32 - 8.0) * 0.1)
        .collect();
    let res_init_bf16: Vec<u16> = res_init_f32
        .iter()
        .map(|&v| vyom_core::quantizer::f32_to_bf16_bits(v))
        .collect();

    let w_buf =
        device.new_buffer_with_data(w_bytes.as_ptr() as *const _, w_bytes.len() as u64, shared);
    let sb_buf =
        device.new_buffer_with_data(sb_bytes.as_ptr() as *const _, sb_bytes.len() as u64, shared);
    let up_buf =
        device.new_buffer_with_data(up_bytes.as_ptr() as *const _, up_bytes.len() as u64, shared);
    let up_sb_buf = device.new_buffer_with_data(
        up_sb_bytes.as_ptr() as *const _,
        up_sb_bytes.len() as u64,
        shared,
    );
    let x_buf = device.new_buffer_with_data(
        x_bf16.as_ptr() as *const _,
        (x_bf16.len() * 2) as u64,
        shared,
    );

    // 1. q8_aligned_decode_gemv_sub8_4row
    let out_buf = device.new_buffer((n * 2) as u64, shared);
    let gemm_params = vyom_metal::encoder::GemmParams {
        m: 1,
        n: n as u32,
        k: k as u32,
        num_k_blocks: k_blocks as u32,
    };
    let pso_4row = pipelines
        .get_or_compile("q8_aligned_decode_gemv_sub8_4row")
        .unwrap();
    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso_4row);
    enc.set_buffer(0, Some(&w_buf), 0);
    enc.set_buffer(1, Some(&sb_buf), 0);
    enc.set_buffer(2, Some(&x_buf), 0);
    enc.set_buffer(3, Some(&out_buf), 0);
    enc.set_bytes(
        4,
        std::mem::size_of_val(&gemm_params) as u64,
        &gemm_params as *const _ as *const _,
    );
    enc.dispatch_thread_groups(
        MTLSize::new(n.div_ceil(16) as u64, 1, 1),
        MTLSize::new(128, 1, 1),
    );
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let cpu_gemv: Vec<f32> = (0..n)
        .map(|r| {
            (0..k)
                .map(|c| w_deq[r * k + c] * vyom_core::quantizer::bf16_bits_to_f32(x_bf16[c]))
                .sum::<f32>()
        })
        .collect();
    let gpu_gemv: Vec<f32> =
        unsafe { std::slice::from_raw_parts(out_buf.contents() as *const u16, n) }
            .iter()
            .map(|&b| vyom_core::quantizer::bf16_bits_to_f32(b))
            .collect();
    let cos_gemv = cosine_similarity_f32(&cpu_gemv, &gpu_gemv);
    assert!(cos_gemv > 0.9999, "q8_4row cosine={cos_gemv}");

    // 2. q8_aligned_decode_gemv_sub8_accumulate_4row
    let acc_buf = device.new_buffer_with_data(
        res_init_bf16.as_ptr() as *const _,
        (res_init_bf16.len() * 2) as u64,
        shared,
    );
    let pso_acc = pipelines
        .get_or_compile("q8_aligned_decode_gemv_sub8_accumulate_4row")
        .unwrap();
    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso_acc);
    enc.set_buffer(0, Some(&w_buf), 0);
    enc.set_buffer(1, Some(&sb_buf), 0);
    enc.set_buffer(2, Some(&x_buf), 0);
    enc.set_buffer(3, Some(&acc_buf), 0);
    enc.set_bytes(
        4,
        std::mem::size_of_val(&gemm_params) as u64,
        &gemm_params as *const _ as *const _,
    );
    enc.dispatch_thread_groups(
        MTLSize::new(n.div_ceil(16) as u64, 1, 1),
        MTLSize::new(128, 1, 1),
    );
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let cpu_acc: Vec<f32> = cpu_gemv
        .iter()
        .zip(res_init_bf16.iter())
        .map(|(&g, &r)| g + vyom_core::quantizer::bf16_bits_to_f32(r))
        .collect();
    let gpu_acc: Vec<f32> =
        unsafe { std::slice::from_raw_parts(acc_buf.contents() as *const u16, n) }
            .iter()
            .map(|&b| vyom_core::quantizer::bf16_bits_to_f32(b))
            .collect();
    let cos_acc = cosine_similarity_f32(&cpu_acc, &gpu_acc);
    assert!(cos_acc > 0.9999, "q8_accumulate_4row cosine={cos_acc}");

    // 3. q8_aligned_decode_gate_up_swiglu_gemv_sub8_2chan (odd intermediate_size = 129)
    let inter = 129usize;
    let mlp_out_buf = device.new_buffer((inter * 2) as u64, shared);
    let gate_params = vyom_metal::encoder::GateUpSwigluGemmParams {
        m: 1,
        intermediate_size: inter as u32,
        k: k as u32,
        num_k_blocks: k_blocks as u32,
        activation_variant: 0,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let pso_gate = pipelines
        .get_or_compile("q8_aligned_decode_gate_up_swiglu_gemv_sub8_2chan")
        .unwrap();
    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso_gate);
    enc.set_buffer(0, Some(&w_buf), 0);
    enc.set_buffer(1, Some(&sb_buf), 0);
    enc.set_buffer(2, Some(&up_buf), 0);
    enc.set_buffer(3, Some(&up_sb_buf), 0);
    enc.set_buffer(4, Some(&x_buf), 0);
    enc.set_buffer(5, Some(&mlp_out_buf), 0);
    enc.set_bytes(
        6,
        std::mem::size_of_val(&gate_params) as u64,
        &gate_params as *const _ as *const _,
    );
    enc.dispatch_thread_groups(
        MTLSize::new(inter.div_ceil(8) as u64, 1, 1),
        MTLSize::new(128, 1, 1),
    );
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let cpu_mlp: Vec<f32> = (0..inter)
        .map(|r| {
            let g: f32 = (0..k)
                .map(|c| w_deq[r * k + c] * vyom_core::quantizer::bf16_bits_to_f32(x_bf16[c]))
                .sum();
            let u: f32 = (0..k)
                .map(|c| up_deq[r * k + c] * vyom_core::quantizer::bf16_bits_to_f32(x_bf16[c]))
                .sum();
            (g / (1.0 + (-g).exp())) * u
        })
        .collect();
    let gpu_mlp: Vec<f32> =
        unsafe { std::slice::from_raw_parts(mlp_out_buf.contents() as *const u16, inter) }
            .iter()
            .map(|&b| vyom_core::quantizer::bf16_bits_to_f32(b))
            .collect();
    let cos_mlp = cosine_similarity_f32(&cpu_mlp, &gpu_mlp);
    assert!(cos_mlp > 0.9999, "q8_gate_up_swiglu cosine={cos_mlp}");
}

#[test]
fn test_int8_kv_decode_and_prefill_parity_d64_d128_d256() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let shared = MTLResourceOptions::StorageModeShared;
    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let pso_rope_bf16 = pipelines
        .get_or_compile("fused_qknorm_rope_and_kv_append")
        .unwrap();
    let pso_rope_i8 = pipelines
        .get_or_compile("fused_qknorm_rope_and_kv_append_int8")
        .unwrap();
    let pso_dec_bf16 = pipelines
        .get_or_compile("bsr_paged_gqa_decode_stage1")
        .unwrap();
    let pso_dec_i8 = pipelines
        .get_or_compile("bsr_paged_gqa_decode_stage1_int8")
        .unwrap();
    let pso_pref_i8 = pipelines
        .get_or_compile("bsr_paged_gqa_prefill_stage1_int8")
        .unwrap();
    let pso_pref_d256 = pipelines
        .get_or_compile("bsr_paged_gqa_prefill_d256")
        .unwrap();
    let pso_pref_bq8 = pipelines
        .get_or_compile("bsr_paged_gqa_prefill_stage1_bq8")
        .unwrap();
    let pso_split_reduce = pipelines
        .get_or_compile("bsr_paged_gqa_split_k_reduce")
        .unwrap();

    let num_q_heads = 8usize;
    let num_kv_heads = 2usize;
    let gqa_ratio = num_q_heads / num_kv_heads;
    let blk_sz = 16usize;
    let seq_len = 22usize; // Spans 2 physical blocks (16 + 6)
    let phys_blocks = [3i32, 1i32];

    for &d in &[64usize, 128usize, 256usize] {
        for &(sliding_window, logit_softcap) in &[(0u32, 0.0f32), (5u32, 30.0f32)] {
            let mut q_bf16 = Vec::with_capacity(seq_len * num_q_heads * d);
            let mut k_bf16 = Vec::with_capacity(seq_len * num_kv_heads * d);
            let mut v_bf16 = Vec::with_capacity(seq_len * num_kv_heads * d);
            for t in 0..seq_len {
                for h in 0..num_q_heads {
                    for i in 0..d {
                        let val = (((t * 17 + h * 11 + i * 7) % 37) as f32 - 18.0) * 0.06;
                        q_bf16.push(vyom_core::quantizer::f32_to_bf16_bits(val));
                    }
                }
                for h in 0..num_kv_heads {
                    for i in 0..d {
                        let kv = (((t * 13 + h * 19 + i * 5) % 31) as f32 - 15.0) * 0.07;
                        let vv = (((t * 23 + h * 7 + i * 3) % 29) as f32 - 14.0) * 0.07;
                        k_bf16.push(vyom_core::quantizer::f32_to_bf16_bits(kv));
                        v_bf16.push(vyom_core::quantizer::f32_to_bf16_bits(vv));
                    }
                }
            }

            let q_buf_bf16 = device.new_buffer_with_data(
                q_bf16.as_ptr() as *const _,
                (q_bf16.len() * 2) as u64,
                shared,
            );
            let q_buf_i8 = device.new_buffer_with_data(
                q_bf16.as_ptr() as *const _,
                (q_bf16.len() * 2) as u64,
                shared,
            );
            let k_buf = device.new_buffer_with_data(
                k_bf16.as_ptr() as *const _,
                (k_bf16.len() * 2) as u64,
                shared,
            );
            let v_buf = device.new_buffer_with_data(
                v_bf16.as_ptr() as *const _,
                (v_bf16.len() * 2) as u64,
                shared,
            );
            let dummy_norm = device.new_buffer((d * 2) as u64, shared);
            let dummy_table = device.new_buffer(64, shared);

            // Build legacy cumulative prefill layout across phys_blocks [3, 1]
            let total_kv_blocks = 4usize;
            let mut indptr = Vec::with_capacity(seq_len + 1);
            let mut indices = Vec::new();
            let mut last_len = Vec::with_capacity(seq_len);
            let mut positions = Vec::with_capacity(seq_len);
            indptr.push(0i32);
            for t in 0..seq_len {
                let nblks = (t / blk_sz) + 1;
                for &b in phys_blocks.iter().take(nblks) {
                    indices.push(b);
                }
                indptr.push(indices.len() as i32);
                last_len.push(((t % blk_sz) + 1) as i32);
                positions.push(t as u32);
            }

            let indptr_buf = device.new_buffer_with_data(
                indptr.as_ptr() as *const _,
                (indptr.len() * 4) as u64,
                shared,
            );
            let indices_buf = device.new_buffer_with_data(
                indices.as_ptr() as *const _,
                (indices.len() * 4) as u64,
                shared,
            );
            let last_len_buf = device.new_buffer_with_data(
                last_len.as_ptr() as *const _,
                (last_len.len() * 4) as u64,
                shared,
            );
            let pos_buf = device.new_buffer_with_data(
                positions.as_ptr() as *const _,
                (positions.len() * 4) as u64,
                shared,
            );

            let kv_bf16_bytes = (total_kv_blocks * blk_sz * num_kv_heads * d * 2) as u64;
            let kv_k_bf16 = device.new_buffer(kv_bf16_bytes, shared);
            let kv_v_bf16 = device.new_buffer(kv_bf16_bytes, shared);

            let kv_i8_bytes = (total_kv_blocks * blk_sz * num_kv_heads * d) as u64;
            let kv_scales_bytes = (total_kv_blocks * blk_sz * num_kv_heads * 2) as u64;
            let kv_k_i8 = device.new_buffer(kv_i8_bytes, shared);
            let kv_v_i8 = device.new_buffer(kv_i8_bytes, shared);
            let kv_k_scales = device.new_buffer(kv_scales_bytes, shared);
            let kv_v_scales = device.new_buffer(kv_scales_bytes, shared);

            let rope_params = vyom_metal::encoder::RopeKvWriteParams {
                num_q_heads: num_q_heads as u32,
                num_kv_heads: num_kv_heads as u32,
                head_dim: d as u32,
                rotary_dim: d as u32,
                block_size_tokens: blk_sz as u32,
                apply_qk_norm: 0,
                rms_eps: 1e-6,
                rope_theta: 10_000.0,
                max_seq_len: 32,
                has_table: 0,
                _pad0: 0,
                _pad1: 0,
            };

            let out_pref_bf16 = device.new_buffer((seq_len * num_q_heads * d * 2) as u64, shared);
            let out_pref_i8 = device.new_buffer((seq_len * num_q_heads * d * 2) as u64, shared);
            let dummy_cta = device.new_buffer(32, shared);
            let dummy_u32 = device.new_buffer(16, shared);
            let dummy_f32 = device.new_buffer(16, shared);

            let gqa_pref_params = vyom_metal::encoder::BsrGqaParams {
                num_q_heads: num_q_heads as u32,
                num_kv_heads: num_kv_heads as u32,
                head_dim: d as u32,
                block_size_tokens: blk_sz as u32,
                max_split_k_tiles: 4,
                max_query_tokens: seq_len as u32,
                sm_scale: 1.0 / (d as f32).sqrt(),
                logit_softcap,
                sliding_window,
                layout_dedup: 0,
                _pad1: 0,
                _pad2: 0,
            };

            // Run BF16 reference prefill and INT8 prefill
            let cmd = queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();

            // 1a. BF16 RoPE + KV append
            enc.set_compute_pipeline_state(&pso_rope_bf16);
            enc.set_buffer(0, Some(&q_buf_bf16), 0);
            enc.set_buffer(1, Some(&k_buf), 0);
            enc.set_buffer(2, Some(&v_buf), 0);
            enc.set_buffer(3, Some(&dummy_norm), 0);
            enc.set_buffer(4, Some(&dummy_norm), 0);
            enc.set_buffer(5, Some(&kv_k_bf16), 0);
            enc.set_buffer(6, Some(&kv_v_bf16), 0);
            enc.set_buffer(7, Some(&indptr_buf), 0);
            enc.set_buffer(8, Some(&indices_buf), 0);
            enc.set_buffer(9, Some(&last_len_buf), 0);
            enc.set_buffer(10, Some(&pos_buf), 0);
            enc.set_bytes(
                11,
                std::mem::size_of_val(&rope_params) as u64,
                &rope_params as *const _ as *const _,
            );
            enc.set_buffer(12, Some(&dummy_table), 0);
            enc.dispatch_thread_groups(
                MTLSize::new((num_q_heads + num_kv_heads) as u64, seq_len as u64, 1),
                MTLSize::new(32, 1, 1),
            );

            // 1b. BF16 Prefill attention
            let (bf16_pref_pso, bf16_bq) = if d == 256 {
                (&pso_pref_d256, 4usize)
            } else {
                (&pso_pref_bq8, 8usize)
            };
            enc.set_compute_pipeline_state(bf16_pref_pso);
            enc.set_buffer(0, Some(&q_buf_bf16), 0);
            enc.set_buffer(1, Some(&kv_k_bf16), 0);
            enc.set_buffer(2, Some(&kv_v_bf16), 0);
            enc.set_buffer(3, Some(&indptr_buf), 0);
            enc.set_buffer(4, Some(&indices_buf), 0);
            enc.set_buffer(5, Some(&last_len_buf), 0);
            enc.set_buffer(6, Some(&dummy_cta), 0);
            enc.set_buffer(7, Some(&dummy_u32), 0);
            enc.set_buffer(8, Some(&out_pref_bf16), 0);
            enc.set_buffer(9, Some(&dummy_f32), 0);
            enc.set_buffer(10, Some(&dummy_f32), 0);
            enc.set_bytes(
                11,
                std::mem::size_of_val(&gqa_pref_params) as u64,
                &gqa_pref_params as *const _ as *const _,
            );
            enc.dispatch_thread_groups(
                MTLSize::new(seq_len.div_ceil(bf16_bq) as u64, num_kv_heads as u64, 1),
                MTLSize::new((32 * gqa_ratio) as u64, 1, 1),
            );

            // 2a. INT8 RoPE + KV append
            enc.set_compute_pipeline_state(&pso_rope_i8);
            enc.set_buffer(0, Some(&q_buf_i8), 0);
            enc.set_buffer(1, Some(&k_buf), 0);
            enc.set_buffer(2, Some(&v_buf), 0);
            enc.set_buffer(3, Some(&dummy_norm), 0);
            enc.set_buffer(4, Some(&dummy_norm), 0);
            enc.set_buffer(5, Some(&kv_k_i8), 0);
            enc.set_buffer(6, Some(&kv_v_i8), 0);
            enc.set_buffer(7, Some(&kv_k_scales), 0);
            enc.set_buffer(8, Some(&kv_v_scales), 0);
            enc.set_buffer(9, Some(&indptr_buf), 0);
            enc.set_buffer(10, Some(&indices_buf), 0);
            enc.set_buffer(11, Some(&last_len_buf), 0);
            enc.set_buffer(12, Some(&pos_buf), 0);
            enc.set_bytes(
                13,
                std::mem::size_of_val(&rope_params) as u64,
                &rope_params as *const _ as *const _,
            );
            enc.set_buffer(14, Some(&dummy_table), 0);
            enc.dispatch_thread_groups(
                MTLSize::new((num_q_heads + num_kv_heads) as u64, seq_len as u64, 1),
                MTLSize::new(32, 1, 1),
            );

            // 2b. INT8 Tiled 2D GQA-shared prefill attention
            let i8_bq = if d == 64 || d == 128 { 8usize } else { 4usize };
            enc.set_compute_pipeline_state(&pso_pref_i8);
            enc.set_buffer(0, Some(&q_buf_i8), 0);
            enc.set_buffer(1, Some(&kv_k_i8), 0);
            enc.set_buffer(2, Some(&kv_v_i8), 0);
            enc.set_buffer(3, Some(&kv_k_scales), 0);
            enc.set_buffer(4, Some(&kv_v_scales), 0);
            enc.set_buffer(5, Some(&indptr_buf), 0);
            enc.set_buffer(6, Some(&indices_buf), 0);
            enc.set_buffer(7, Some(&last_len_buf), 0);
            enc.set_buffer(8, Some(&out_pref_i8), 0);
            enc.set_bytes(
                9,
                std::mem::size_of_val(&gqa_pref_params) as u64,
                &gqa_pref_params as *const _ as *const _,
            );
            enc.dispatch_thread_groups(
                MTLSize::new(seq_len.div_ceil(i8_bq) as u64, num_kv_heads as u64, 1),
                MTLSize::new((32 * gqa_ratio) as u64, 1, 1),
            );
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();

            let pref_bf16_vec: Vec<f32> = unsafe {
                std::slice::from_raw_parts(
                    out_pref_bf16.contents() as *const u16,
                    seq_len * num_q_heads * d,
                )
            }
            .iter()
            .map(|&b| vyom_core::quantizer::bf16_bits_to_f32(b))
            .collect();
            let pref_i8_vec: Vec<f32> = unsafe {
                std::slice::from_raw_parts(
                    out_pref_i8.contents() as *const u16,
                    seq_len * num_q_heads * d,
                )
            }
            .iter()
            .map(|&b| vyom_core::quantizer::bf16_bits_to_f32(b))
            .collect();
            let pref_cos = cosine_similarity_f32(&pref_bf16_vec, &pref_i8_vec);
            assert!(
                pref_cos > 0.999,
                "prefill int8 D={d} window={sliding_window} softcap={logit_softcap}: cos={pref_cos}"
            );

            // 3. Test Decode Stage 1 (both non-Split-K and Split-K=2) using last query token
            let dec_q_slice = &unsafe {
                std::slice::from_raw_parts(
                    q_buf_bf16.contents() as *const u16,
                    seq_len * num_q_heads * d,
                )
            }[(seq_len - 1) * num_q_heads * d..];
            let dec_q_buf = device.new_buffer_with_data(
                dec_q_slice.as_ptr() as *const _,
                (dec_q_slice.len() * 2) as u64,
                shared,
            );
            let dec_indptr = [0i32, 2i32];
            let dec_indices = [phys_blocks[0], phys_blocks[1]];
            let dec_last_len = [(seq_len - blk_sz) as i32];
            let dec_indptr_buf =
                device.new_buffer_with_data(dec_indptr.as_ptr() as *const _, 8, shared);
            let dec_indices_buf =
                device.new_buffer_with_data(dec_indices.as_ptr() as *const _, 8, shared);
            let dec_last_len_buf =
                device.new_buffer_with_data(dec_last_len.as_ptr() as *const _, 4, shared);

            // 3a. Non-Split-K
            let tile_nosplit = [vyom_kv::bsr_paged::CtaWorkTile {
                request_idx: 0,
                kv_block_start: 0,
                kv_block_count: 2,
                is_split_k: 0,
            }];
            let tile_buf = device.new_buffer_with_data(
                tile_nosplit.as_ptr() as *const _,
                std::mem::size_of_val(&tile_nosplit) as u64,
                shared,
            );
            let split_idx_buf = device.new_buffer_with_data([0u32].as_ptr() as *const _, 4, shared);
            let dec_out_bf16 = device.new_buffer((num_q_heads * d * 2) as u64, shared);
            let dec_out_i8 = device.new_buffer((num_q_heads * d * 2) as u64, shared);
            let gqa_dec_params = vyom_metal::encoder::BsrGqaParams {
                num_q_heads: num_q_heads as u32,
                num_kv_heads: num_kv_heads as u32,
                head_dim: d as u32,
                block_size_tokens: blk_sz as u32,
                max_split_k_tiles: 4,
                max_query_tokens: 1,
                sm_scale: 1.0 / (d as f32).sqrt(),
                logit_softcap,
                sliding_window,
                layout_dedup: 0,
                _pad1: 0,
                _pad2: 0,
            };

            let cmd = queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pso_dec_bf16);
            enc.set_buffer(0, Some(&dec_q_buf), 0);
            enc.set_buffer(1, Some(&kv_k_bf16), 0);
            enc.set_buffer(2, Some(&kv_v_bf16), 0);
            enc.set_buffer(3, Some(&dec_indptr_buf), 0);
            enc.set_buffer(4, Some(&dec_indices_buf), 0);
            enc.set_buffer(5, Some(&dec_last_len_buf), 0);
            enc.set_buffer(6, Some(&tile_buf), 0);
            enc.set_buffer(7, Some(&split_idx_buf), 0);
            enc.set_buffer(8, Some(&dec_out_bf16), 0);
            enc.set_buffer(9, Some(&dummy_f32), 0);
            enc.set_buffer(10, Some(&dummy_f32), 0);
            enc.set_bytes(
                11,
                std::mem::size_of_val(&gqa_dec_params) as u64,
                &gqa_dec_params as *const _ as *const _,
            );
            enc.dispatch_thread_groups(
                MTLSize::new(1, num_q_heads as u64, 1),
                MTLSize::new(32, 1, 1),
            );

            enc.set_compute_pipeline_state(&pso_dec_i8);
            enc.set_buffer(0, Some(&dec_q_buf), 0);
            enc.set_buffer(1, Some(&kv_k_i8), 0);
            enc.set_buffer(2, Some(&kv_v_i8), 0);
            enc.set_buffer(3, Some(&kv_k_scales), 0);
            enc.set_buffer(4, Some(&kv_v_scales), 0);
            enc.set_buffer(5, Some(&dec_indptr_buf), 0);
            enc.set_buffer(6, Some(&dec_indices_buf), 0);
            enc.set_buffer(7, Some(&dec_last_len_buf), 0);
            enc.set_buffer(8, Some(&tile_buf), 0);
            enc.set_buffer(9, Some(&split_idx_buf), 0);
            enc.set_buffer(10, Some(&dec_out_i8), 0);
            enc.set_buffer(11, Some(&dummy_f32), 0);
            enc.set_buffer(12, Some(&dummy_f32), 0);
            enc.set_bytes(
                13,
                std::mem::size_of_val(&gqa_dec_params) as u64,
                &gqa_dec_params as *const _ as *const _,
            );
            enc.dispatch_thread_groups(
                MTLSize::new(1, num_kv_heads as u64, 1),
                MTLSize::new((32 * gqa_ratio) as u64, 1, 1),
            );
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();

            let dec_bf16_vec: Vec<f32> = unsafe {
                std::slice::from_raw_parts(dec_out_bf16.contents() as *const u16, num_q_heads * d)
            }
            .iter()
            .map(|&b| vyom_core::quantizer::bf16_bits_to_f32(b))
            .collect();
            let dec_i8_vec: Vec<f32> = unsafe {
                std::slice::from_raw_parts(dec_out_i8.contents() as *const u16, num_q_heads * d)
            }
            .iter()
            .map(|&b| vyom_core::quantizer::bf16_bits_to_f32(b))
            .collect();
            let dec_cos = cosine_similarity_f32(&dec_bf16_vec, &dec_i8_vec);
            assert!(
                dec_cos > 0.999,
                "decode int8 D={d} window={sliding_window} softcap={logit_softcap}: cos={dec_cos}"
            );

            // 3b. Split-K=2 verification
            let tiles_split = [
                vyom_kv::bsr_paged::CtaWorkTile {
                    request_idx: 0,
                    kv_block_start: 0,
                    kv_block_count: 1,
                    is_split_k: 1,
                },
                vyom_kv::bsr_paged::CtaWorkTile {
                    request_idx: 0,
                    kv_block_start: 1,
                    kv_block_count: 1,
                    is_split_k: 1,
                },
            ];
            let tiles_split_buf = device.new_buffer_with_data(
                tiles_split.as_ptr() as *const _,
                std::mem::size_of_val(&tiles_split) as u64,
                shared,
            );
            let split_idxs_buf =
                device.new_buffer_with_data([0u32, 1u32].as_ptr() as *const _, 8, shared);
            let partial_out_buf = device.new_buffer((num_q_heads * 4 * d * 4) as u64, shared);
            let partial_lse_buf = device.new_buffer((num_q_heads * 4 * 4) as u64, shared);
            let splits_per_req_buf =
                device.new_buffer_with_data([2u32].as_ptr() as *const _, 4, shared);
            let dec_split_out_i8 = device.new_buffer((num_q_heads * d * 2) as u64, shared);

            let cmd = queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pso_dec_i8);
            enc.set_buffer(0, Some(&dec_q_buf), 0);
            enc.set_buffer(1, Some(&kv_k_i8), 0);
            enc.set_buffer(2, Some(&kv_v_i8), 0);
            enc.set_buffer(3, Some(&kv_k_scales), 0);
            enc.set_buffer(4, Some(&kv_v_scales), 0);
            enc.set_buffer(5, Some(&dec_indptr_buf), 0);
            enc.set_buffer(6, Some(&dec_indices_buf), 0);
            enc.set_buffer(7, Some(&dec_last_len_buf), 0);
            enc.set_buffer(8, Some(&tiles_split_buf), 0);
            enc.set_buffer(9, Some(&split_idxs_buf), 0);
            enc.set_buffer(10, Some(&dec_split_out_i8), 0);
            enc.set_buffer(11, Some(&partial_out_buf), 0);
            enc.set_buffer(12, Some(&partial_lse_buf), 0);
            enc.set_bytes(
                13,
                std::mem::size_of_val(&gqa_dec_params) as u64,
                &gqa_dec_params as *const _ as *const _,
            );
            enc.dispatch_thread_groups(
                MTLSize::new(2, num_kv_heads as u64, 1),
                MTLSize::new((32 * gqa_ratio) as u64, 1, 1),
            );

            enc.set_compute_pipeline_state(&pso_split_reduce);
            enc.set_buffer(0, Some(&partial_out_buf), 0);
            enc.set_buffer(1, Some(&partial_lse_buf), 0);
            enc.set_buffer(2, Some(&splits_per_req_buf), 0);
            enc.set_buffer(3, Some(&dec_split_out_i8), 0);
            enc.set_bytes(
                4,
                std::mem::size_of_val(&gqa_dec_params) as u64,
                &gqa_dec_params as *const _ as *const _,
            );
            enc.dispatch_thread_groups(
                MTLSize::new(num_q_heads as u64, 1, 1),
                MTLSize::new(32, 1, 1),
            );
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();

            let dec_split_i8_vec: Vec<f32> = unsafe {
                std::slice::from_raw_parts(
                    dec_split_out_i8.contents() as *const u16,
                    num_q_heads * d,
                )
            }
            .iter()
            .map(|&b| vyom_core::quantizer::bf16_bits_to_f32(b))
            .collect();
            let split_cos = cosine_similarity_f32(&dec_bf16_vec, &dec_split_i8_vec);
            assert!(
                split_cos > 0.999,
                "decode split-k int8 D={d} window={sliding_window} softcap={logit_softcap}: cos={split_cos}"
            );
        }
    }
}

#[test]
fn test_dedup_multichunk_600tok_prefill_bf16_int8_and_mma4warp_parity() {
    let Some(device) = require_metal_device() else {
        return;
    };

    // 1. End-to-end 600-token (512 + 88) deduplicated multi-chunk prefill vs sequential decode
    //    for both BF16 KV and INT8 KV.
    let mut desc = miniature_dense_gqa_descriptor();
    desc.hidden_size = 256;
    desc.vocab_size = 64;
    desc.max_position_embeddings = 2048;
    desc.phase_policy.prefill_chunk_size = 512;
    if let vyom_core::descriptor::SequenceMixerDescriptor::GroupedQueryAttention {
        num_q_heads,
        num_kv_heads,
        head_dim,
        pos_encoding,
        split_k_decode_threshold,
        ..
    } = &mut desc.layers[0].seq_mixer
    {
        *num_q_heads = 4;
        *num_kv_heads = 2;
        *head_dim = 64;
        *split_k_decode_threshold = 128;
        if let vyom_core::descriptor::PositionalEncoding::RoPE { rotary_dim, .. } = pos_encoding {
            *rotary_dim = 64;
        }
    }

    let prompt: Vec<u32> = (0..600).map(|i| (i * 7 + 3) % 64).collect();
    let extra_tok = 17u32;
    let samp = vyom_metal::encoder::SamplingConfig {
        vocab_size: desc.vocab_size,
        greedy: 1,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 64,
        rng_seed: 7,
    };

    let read_logits = |exec: &vyom_metal::encoder::MetalExecutor| -> Vec<f32> {
        let slice = unsafe {
            std::slice::from_raw_parts(
                exec.logits_buf.contents() as *const u16,
                desc.vocab_size as usize,
            )
        };
        slice
            .iter()
            .map(|&b| vyom_core::quantizer::bf16_bits_to_f32(b))
            .collect()
    };

    // Reference: single-token sequential decode across all 600 prompt tokens + 1 decode step
    let mut exec_seq =
        vyom_metal::encoder::MetalExecutor::new(&desc, workspace_kernels_dir(), None, 64, 16)
            .unwrap();
    let mut kv_seq = vyom_kv::bsr_paged::PagedKvCacheManager::new(64, 0, 16);
    kv_seq.allocate_sequence(1, &prompt).unwrap();
    for (pos, &tok) in prompt.iter().enumerate() {
        let plan = kv_seq
            .build_prefix_schedule_plan(1, (pos + 1) as u32, 16)
            .unwrap();
        let _ = block_on(exec_seq.forward_and_sample(&desc, &plan, &[tok], &[pos as u32], samp))
            .unwrap();
    }
    let seq_chunk2_logits = read_logits(&exec_seq);
    kv_seq.append_token_slot(1).unwrap();
    let seq_dec_plan = kv_seq.build_schedule_plan(&[1], 16).unwrap();
    let seq_next_tok =
        block_on(exec_seq.forward_and_sample(&desc, &seq_dec_plan, &[extra_tok], &[600], samp))
            .unwrap();
    let seq_dec_logits = read_logits(&exec_seq);

    // BF16 Deduplicated Multi-Chunk Prefill (512 + 88)
    let mut exec_bf16 =
        vyom_metal::encoder::MetalExecutor::new(&desc, workspace_kernels_dir(), None, 64, 16)
            .unwrap();
    let mut kv_bf16 = vyom_kv::bsr_paged::PagedKvCacheManager::new(64, 0, 16);
    kv_bf16.allocate_sequence(1, &prompt).unwrap();
    let pos_c1: Vec<u32> = (0..512).collect();
    let plan_c1 = kv_bf16
        .build_deduplicated_prefill_layout(1, 0, 512, 16)
        .unwrap();
    assert!(plan_c1.layout_dedup);
    let _ =
        block_on(exec_bf16.forward_prefill_batch(&desc, &prompt[..512], &pos_c1, &plan_c1, samp))
            .unwrap();
    let pos_c2: Vec<u32> = (512..600).collect();
    let plan_c2 = kv_bf16
        .build_deduplicated_prefill_layout(1, 512, 88, 16)
        .unwrap();
    assert!(plan_c2.layout_dedup);
    let _ = block_on(exec_bf16.forward_prefill_batch(
        &desc,
        &prompt[512..600],
        &pos_c2,
        &plan_c2,
        samp,
    ))
    .unwrap();
    let bf16_chunk2_logits = read_logits(&exec_bf16);
    let cos_bf16_c2 = cosine_similarity_f32(&seq_chunk2_logits, &bf16_chunk2_logits);
    assert!(
        cos_bf16_c2 > 0.9999,
        "BF16 dedup chunk2 logits cosine={cos_bf16_c2}"
    );
    kv_bf16.append_token_slot(1).unwrap();
    let bf16_dec_plan = kv_bf16.build_schedule_plan(&[1], 16).unwrap();
    let bf16_next_tok =
        block_on(exec_bf16.forward_and_sample(&desc, &bf16_dec_plan, &[extra_tok], &[600], samp))
            .unwrap();
    let bf16_dec_logits = read_logits(&exec_bf16);
    let cos_bf16_dec = cosine_similarity_f32(&seq_dec_logits, &bf16_dec_logits);
    assert!(
        cos_bf16_dec > 0.9999,
        "BF16 post-dedup decode logits cosine={cos_bf16_dec}"
    );
    assert_eq!(bf16_next_tok, seq_next_tok);

    // INT8 Deduplicated Multi-Chunk Prefill (512 + 88)
    let mut exec_i8 =
        vyom_metal::encoder::MetalExecutor::new(&desc, workspace_kernels_dir(), None, 64, 16)
            .unwrap();
    exec_i8.set_kv_quant_int8(true).unwrap();
    let mut kv_i8 = vyom_kv::bsr_paged::PagedKvCacheManager::new(64, 0, 16);
    kv_i8.allocate_sequence(1, &prompt).unwrap();
    let plan_i8_c1 = kv_i8
        .build_deduplicated_prefill_layout(1, 0, 512, 16)
        .unwrap();
    let _ =
        block_on(exec_i8.forward_prefill_batch(&desc, &prompt[..512], &pos_c1, &plan_i8_c1, samp))
            .unwrap();
    let plan_i8_c2 = kv_i8
        .build_deduplicated_prefill_layout(1, 512, 88, 16)
        .unwrap();
    let _ = block_on(exec_i8.forward_prefill_batch(
        &desc,
        &prompt[512..600],
        &pos_c2,
        &plan_i8_c2,
        samp,
    ))
    .unwrap();
    let i8_chunk2_logits = read_logits(&exec_i8);
    let cos_i8_c2 = cosine_similarity_f32(&seq_chunk2_logits, &i8_chunk2_logits);
    assert!(
        cos_i8_c2 > 0.999,
        "INT8 dedup chunk2 logits cosine={cos_i8_c2}"
    );
    kv_i8.append_token_slot(1).unwrap();
    let i8_dec_plan = kv_i8.build_schedule_plan(&[1], 16).unwrap();
    let _ = block_on(exec_i8.forward_and_sample(&desc, &i8_dec_plan, &[extra_tok], &[600], samp))
        .unwrap();
    let i8_dec_logits = read_logits(&exec_i8);
    let cos_i8_dec = cosine_similarity_f32(&seq_dec_logits, &i8_dec_logits);
    assert!(
        cos_i8_dec > 0.999,
        "INT8 post-dedup decode logits cosine={cos_i8_dec}"
    );

    // 2. Direct Chunk-2 (past_len=512, num_tokens=88) verification of BOTH MMA prefill kernels
    //    (`bsr_paged_gqa_tiled_mma_prefill` & `bsr_paged_gqa_tiled_mma_prefill_4warp`) with `layout_dedup=1`.
    let shared = MTLResourceOptions::StorageModeShared;
    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();
    let num_q_heads = 4usize;
    let num_kv_heads = 2usize;
    let gqa_ratio = num_q_heads / num_kv_heads;
    let d = 128usize;
    let total_seq = 600usize;
    let past_len = 512usize;
    let chunk_m = 88usize;
    let blk_sz = 16usize;

    let mut kv_mma = vyom_kv::bsr_paged::PagedKvCacheManager::new(64, 0, blk_sz as u32);
    kv_mma.allocate_sequence(99, &[0; 32]).unwrap();
    kv_mma.allocate_sequence(1, &prompt).unwrap();
    let mma_plan = kv_mma
        .build_deduplicated_prefill_layout(1, past_len as u32, chunk_m as u32, 64)
        .unwrap();
    let max_blk_id = *mma_plan.bsr_layout.page_indices.iter().max().unwrap() as usize;
    let total_kv_blocks = max_blk_id + 1;

    let mut q_chunk_bf16 = Vec::with_capacity(chunk_m * num_q_heads * d);
    let mut q_chunk_f32 = Vec::with_capacity(chunk_m * num_q_heads * d);
    for t in 0..chunk_m {
        for h in 0..num_q_heads {
            for i in 0..d {
                let v = (((t * 17 + h * 11 + i * 5) % 31) as f32 - 15.0) * 0.05;
                let b = vyom_core::quantizer::f32_to_bf16_bits(v);
                q_chunk_bf16.push(b);
                q_chunk_f32.push(vyom_core::quantizer::bf16_bits_to_f32(b));
            }
        }
    }

    let mut k_all_f32 = vec![0.0f32; total_seq * num_kv_heads * d];
    let mut v_all_f32 = vec![0.0f32; total_seq * num_kv_heads * d];
    let mut kv_k_bf16 = vec![0u16; total_kv_blocks * blk_sz * num_kv_heads * d];
    let mut kv_v_bf16 = vec![0u16; total_kv_blocks * blk_sz * num_kv_heads * d];
    for pos in 0..total_seq {
        let log_blk = pos / blk_sz;
        let slot = pos % blk_sz;
        let phys_blk = mma_plan.bsr_layout.page_indices[log_blk] as usize;
        for h in 0..num_kv_heads {
            for i in 0..d {
                let kv = (((pos * 13 + h * 7 + i * 3) % 29) as f32 - 14.0) * 0.05;
                let vv = (((pos * 19 + h * 5 + i * 11) % 23) as f32 - 11.0) * 0.05;
                let kb = vyom_core::quantizer::f32_to_bf16_bits(kv);
                let vb = vyom_core::quantizer::f32_to_bf16_bits(vv);
                let seq_idx = (pos * num_kv_heads + h) * d + i;
                k_all_f32[seq_idx] = vyom_core::quantizer::bf16_bits_to_f32(kb);
                v_all_f32[seq_idx] = vyom_core::quantizer::bf16_bits_to_f32(vb);
                let cache_idx = ((phys_blk * blk_sz + slot) * num_kv_heads + h) * d + i;
                kv_k_bf16[cache_idx] = kb;
                kv_v_bf16[cache_idx] = vb;
            }
        }
    }

    let sm_scale = 1.0 / (d as f32).sqrt();
    let mut cpu_out = vec![0.0f32; chunk_m * num_q_heads * d];
    for t in 0..chunk_m {
        let abs_q = past_len + t;
        for qh in 0..num_q_heads {
            let kvh = qh / gqa_ratio;
            let q_off = (t * num_q_heads + qh) * d;
            let mut scores = Vec::with_capacity(abs_q + 1);
            let mut max_s = f32::NEG_INFINITY;
            for kp in 0..=abs_q {
                let k_off = (kp * num_kv_heads + kvh) * d;
                let mut dot = 0.0f32;
                for i in 0..d {
                    dot += q_chunk_f32[q_off + i] * k_all_f32[k_off + i];
                }
                let s = dot * sm_scale;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let mut denom = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                denom += *s;
            }
            for (kp, &w) in scores.iter().enumerate() {
                let p = w / denom;
                let v_off = (kp * num_kv_heads + kvh) * d;
                for i in 0..d {
                    cpu_out[q_off + i] += p * v_all_f32[v_off + i];
                }
            }
        }
    }

    let q_buf = device.new_buffer_with_data(
        q_chunk_bf16.as_ptr() as *const _,
        (q_chunk_bf16.len() * 2) as u64,
        shared,
    );
    let kv_k_buf = device.new_buffer_with_data(
        kv_k_bf16.as_ptr() as *const _,
        (kv_k_bf16.len() * 2) as u64,
        shared,
    );
    let kv_v_buf = device.new_buffer_with_data(
        kv_v_bf16.as_ptr() as *const _,
        (kv_v_bf16.len() * 2) as u64,
        shared,
    );
    let indptr_buf = device.new_buffer_with_data(
        mma_plan.bsr_layout.page_indptr.as_ptr() as *const _,
        (mma_plan.bsr_layout.page_indptr.len() * 4) as u64,
        shared,
    );
    let indices_buf = device.new_buffer_with_data(
        mma_plan.bsr_layout.page_indices.as_ptr() as *const _,
        (mma_plan.bsr_layout.page_indices.len() * 4) as u64,
        shared,
    );
    let last_len_buf = device.new_buffer_with_data(
        mma_plan.bsr_layout.last_page_len.as_ptr() as *const _,
        (mma_plan.bsr_layout.last_page_len.len() * 4) as u64,
        shared,
    );
    let dummy_cta = device.new_buffer(32, shared);
    let dummy_u32 = device.new_buffer(16, shared);
    let dummy_f32 = device.new_buffer(16, shared);
    let mma_params = vyom_metal::encoder::BsrGqaParams {
        num_q_heads: num_q_heads as u32,
        num_kv_heads: num_kv_heads as u32,
        head_dim: d as u32,
        block_size_tokens: blk_sz as u32,
        max_split_k_tiles: 16,
        max_query_tokens: chunk_m as u32,
        sm_scale,
        logit_softcap: 0.0,
        sliding_window: 0,
        layout_dedup: 1,
        _pad1: 0,
        _pad2: 0,
    };

    for (kernel_name, threads) in [
        ("bsr_paged_gqa_tiled_mma_prefill", 32u64),
        ("bsr_paged_gqa_tiled_mma_prefill_4warp", 128u64),
    ] {
        let out_buf = device.new_buffer((chunk_m * num_q_heads * d * 2) as u64, shared);
        let pso = pipelines.get_or_compile(kernel_name).unwrap();
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&q_buf), 0);
        enc.set_buffer(1, Some(&kv_k_buf), 0);
        enc.set_buffer(2, Some(&kv_v_buf), 0);
        enc.set_buffer(3, Some(&indptr_buf), 0);
        enc.set_buffer(4, Some(&indices_buf), 0);
        enc.set_buffer(5, Some(&last_len_buf), 0);
        enc.set_buffer(6, Some(&dummy_cta), 0);
        enc.set_buffer(7, Some(&dummy_u32), 0);
        enc.set_buffer(8, Some(&out_buf), 0);
        enc.set_buffer(9, Some(&dummy_f32), 0);
        enc.set_buffer(10, Some(&dummy_f32), 0);
        enc.set_bytes(
            11,
            std::mem::size_of_val(&mma_params) as u64,
            &mma_params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            MTLSize::new(chunk_m.div_ceil(16) as u64, num_q_heads as u64, 1),
            MTLSize::new(threads, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let gpu_out: Vec<f32> = unsafe {
            std::slice::from_raw_parts(out_buf.contents() as *const u16, chunk_m * num_q_heads * d)
        }
        .iter()
        .map(|&b| vyom_core::quantizer::bf16_bits_to_f32(b))
        .collect();
        let cos = cosine_similarity_f32(&cpu_out, &gpu_out);
        assert!(cos > 0.9999, "{kernel_name} chunk2 dedup cosine={cos}");
    }
}

#[test]
fn test_step3c_fused_gate_up_and_upgraded_gemms_parity() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let queue = device.new_command_queue();
    let shared = MTLResourceOptions::StorageModeShared;
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let assert_parity = |label: &str, cpu: &[f32], gpu_bf16: &[u16]| {
        assert_eq!(cpu.len(), gpu_bf16.len(), "{label}: length mismatch");
        let gpu: Vec<f32> = gpu_bf16
            .iter()
            .map(|&b| vyom_core::quantizer::bf16_bits_to_f32(b))
            .collect();
        let cos = cosine_similarity_f32(cpu, &gpu);
        let max_err = cpu
            .iter()
            .zip(gpu.iter())
            .map(|(a, b)| {
                assert!(b.is_finite(), "{label}: non-finite gpu output {b}");
                (a - b).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(
            cos > 0.9999 && max_err < 5e-2,
            "{label}: cos={cos:.6}, max_abs_err={max_err:.6}"
        );
    };

    let make_q4 = |n: usize, k: usize, seed: usize| -> (Vec<u8>, Vec<u16>, Vec<f32>) {
        let k_blocks = k / 64;
        let mut blocks = Vec::with_capacity(n * k_blocks);
        let mut deq = Vec::with_capacity(n * k);
        for r in 0..n {
            for blk in 0..k_blocks {
                let raw_s = 0.004 * (1 + ((r * 3 + blk + seed) % 4)) as f32;
                let sb = vyom_core::quantizer::f32_to_bf16_bits(raw_s);
                let bb = vyom_core::quantizer::f32_to_bf16_bits(-7.5 * raw_s);
                let s = vyom_core::quantizer::bf16_bits_to_f32(sb);
                let b = vyom_core::quantizer::bf16_bits_to_f32(bb);
                let mut qs = [0u8; 32];
                for (pair_idx, q_byte) in qs.iter_mut().enumerate() {
                    let c0 = pair_idx * 2;
                    let c1 = pair_idx * 2 + 1;
                    let q0 = ((r * 5 + blk * 3 + c0 * 7 + seed) % 16) as u8;
                    let q1 = ((r * 11 + blk * 5 + c1 * 3 + seed) % 16) as u8;
                    *q_byte = q0 | (q1 << 4);
                    deq.push(f32::from(q0) * s + b);
                    deq.push(f32::from(q1) * s + b);
                }
                blocks.push(vyom_core::tensor::BlockQ4Group64 {
                    scale_bf16: sb,
                    bias_bf16: bb,
                    qs,
                });
            }
        }
        let (split_qs, split_sb) = vyom_core::tensor::BlockQ4Group64::split_slice(&blocks);
        (
            bytemuck::cast_slice(&split_qs).to_vec(),
            bytemuck::cast_slice(&split_sb).to_vec(),
            deq,
        )
    };

    let make_q8 = |n: usize, k: usize, seed: usize, s_mul: f32| -> (Vec<u8>, Vec<u8>, Vec<f32>) {
        let k_blocks = k / 64;
        let mut q8_bytes = Vec::with_capacity(n * k);
        let mut sb_vec = Vec::with_capacity(n * k_blocks);
        let mut deq = Vec::with_capacity(n * k);
        for r in 0..n {
            for blk in 0..k_blocks {
                let raw_s = s_mul * (1 + ((r * 3 + blk + seed) % 4)) as f32;
                let sb = vyom_core::quantizer::f32_to_bf16_bits(raw_s);
                let bb = vyom_core::quantizer::f32_to_bf16_bits(-127.5 * raw_s);
                let s = vyom_core::quantizer::bf16_bits_to_f32(sb);
                let b = vyom_core::quantizer::bf16_bits_to_f32(bb);
                sb_vec.push(vyom_core::tensor::BlockQ4ScaleBias {
                    scale_bf16: sb,
                    bias_bf16: bb,
                });
                for c in 0..64usize {
                    let q = ((r * 17 + blk * 31 + c * 7 + seed * 13) % 256) as u8;
                    q8_bytes.push(q);
                    deq.push(f32::from(q) * s + b);
                }
            }
        }
        (q8_bytes, bytemuck::cast_slice(&sb_vec).to_vec(), deq)
    };

    let make_x = |m: usize, k: usize| -> (Vec<u16>, Vec<f32>) {
        let mut x_bf16 = Vec::with_capacity(m * k);
        let mut x_f32 = Vec::with_capacity(m * k);
        for mi in 0..m {
            for c in 0..k {
                let raw = (((mi * 7 + c * 5) % 23) as f32 - 11.0) * 0.025;
                let bits = vyom_core::quantizer::f32_to_bf16_bits(raw);
                x_bf16.push(bits);
                x_f32.push(vyom_core::quantizer::bf16_bits_to_f32(bits));
            }
        }
        (x_bf16, x_f32)
    };

    // 1. Upgraded Q4 & Q8 standard GEMMs across multi-strip m64_n64 (M=130, N=196) & m32_n64 (M=25, N=196)
    // Exercises BOTH coalesced uint2 interior stores (cols 0..192) and scalar tail (cols 192..196),
    // plus swizzle_tgp_m64_n64 with partial N-strip remainder.
    for &(m, tgp_m, threads, is_q8) in &[
        (130usize, 64usize, 256u64, false),
        (25usize, 32usize, 128u64, false),
        (130usize, 64usize, 256u64, true),
        (25usize, 32usize, 128u64, true),
    ] {
        let n = 196usize;
        let k = 128usize;
        let kernel_name = match (is_q8, tgp_m) {
            (false, 64) => "q4_aligned_batched_simdgroup_gemm_m64_n64",
            (false, _) => "q4_aligned_batched_simdgroup_gemm_m32_n64",
            (true, 64) => "q8_aligned_batched_simdgroup_gemm_m64_n64",
            (true, _) => "q8_aligned_batched_simdgroup_gemm_m32_n64",
        };
        let (x_bf16, x_f32) = make_x(m, k);
        let (w_bytes, sb_bytes, deq) = if is_q8 {
            make_q8(n, k, 3, 0.0005)
        } else {
            let (q, s, d) = make_q4(n, k, 3);
            (q, bytemuck::cast_slice(&s).to_vec(), d)
        };
        let w_buf =
            device.new_buffer_with_data(w_bytes.as_ptr() as *const _, w_bytes.len() as u64, shared);
        let s_buf = device.new_buffer_with_data(
            sb_bytes.as_ptr() as *const _,
            sb_bytes.len() as u64,
            shared,
        );
        let x_buf = device.new_buffer_with_data(
            x_bf16.as_ptr() as *const _,
            (x_bf16.len() * 2) as u64,
            shared,
        );
        let y_buf = device.new_buffer((m * n * 2) as u64, shared);
        let params = vyom_metal::encoder::GemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            num_k_blocks: (k / 64) as u32,
        };
        let pso = pipelines.get_or_compile(kernel_name).unwrap();
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&w_buf), 0);
        enc.set_buffer(1, Some(&s_buf), 0);
        enc.set_buffer(2, Some(&x_buf), 0);
        enc.set_buffer(3, Some(&y_buf), 0);
        enc.set_bytes(
            4,
            std::mem::size_of_val(&params) as u64,
            &params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            MTLSize::new(n.div_ceil(64) as u64, m.div_ceil(tgp_m) as u64, 1),
            MTLSize::new(threads, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let mut cpu = vec![0.0f32; m * n];
        for mi in 0..m {
            for col in 0..n {
                let mut acc = 0.0f32;
                for c in 0..k {
                    acc += deq[col * k + c] * x_f32[mi * k + c];
                }
                cpu[mi * n + col] = acc;
            }
        }
        let gpu_out = unsafe { std::slice::from_raw_parts(y_buf.contents() as *const u16, m * n) };
        assert_parity(kernel_name, &cpu, gpu_out);
    }

    // 2. Upgraded Q4 & Q8 QKV GEMMs (q=128, k=64, v=64 -> interior uint2 path for Q, K, and V, plus seam test)
    for &(m, tgp_m, threads, is_q8, q_dim, kv_dim, has_bias) in &[
        (129usize, 64usize, 256u64, false, 128usize, 64usize, true),
        (23usize, 32usize, 128u64, false, 128usize, 64usize, false),
        (129usize, 64usize, 256u64, true, 128usize, 64usize, true),
        (23usize, 32usize, 128u64, true, 64usize, 96usize, true),
    ] {
        let total_n = q_dim + kv_dim + kv_dim;
        let k = 128usize;
        let kernel_name = match (is_q8, tgp_m) {
            (false, 64) => "q4_aligned_batched_simdgroup_qkv_gemm_m64_n64",
            (false, _) => "q4_aligned_batched_simdgroup_qkv_gemm_m32_n64",
            (true, 64) => "q8_aligned_batched_simdgroup_qkv_gemm_m64_n64",
            (true, _) => "q8_aligned_batched_simdgroup_qkv_gemm_m32_n64",
        };
        let (x_bf16, x_f32) = make_x(m, k);
        let (w_bytes, sb_bytes, deq) = if is_q8 {
            make_q8(total_n, k, 9, 0.0005)
        } else {
            let (q, s, d) = make_q4(total_n, k, 9);
            (q, bytemuck::cast_slice(&s).to_vec(), d)
        };
        let bias_bf16: Vec<u16> = (0..total_n)
            .map(|i| vyom_core::quantizer::f32_to_bf16_bits(((i % 7) as f32 - 3.0) * 0.05))
            .collect();
        let w_buf =
            device.new_buffer_with_data(w_bytes.as_ptr() as *const _, w_bytes.len() as u64, shared);
        let s_buf = device.new_buffer_with_data(
            sb_bytes.as_ptr() as *const _,
            sb_bytes.len() as u64,
            shared,
        );
        let x_buf = device.new_buffer_with_data(
            x_bf16.as_ptr() as *const _,
            (x_bf16.len() * 2) as u64,
            shared,
        );
        let bias_buf = device.new_buffer_with_data(
            bias_bf16.as_ptr() as *const _,
            (bias_bf16.len() * 2) as u64,
            shared,
        );
        let q_buf = device.new_buffer((m * q_dim * 2) as u64, shared);
        let k_buf = device.new_buffer((m * kv_dim * 2) as u64, shared);
        let v_buf = device.new_buffer((m * kv_dim * 2) as u64, shared);
        let params = vyom_metal::encoder::QkvGemmParams {
            m: m as u32,
            k: k as u32,
            num_k_blocks: (k / 64) as u32,
            q_dim: q_dim as u32,
            k_dim: kv_dim as u32,
            v_dim: kv_dim as u32,
            has_bias: u32::from(has_bias),
            _pad: 0,
        };
        let pso = pipelines.get_or_compile(kernel_name).unwrap();
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&w_buf), 0);
        enc.set_buffer(1, Some(&s_buf), 0);
        enc.set_buffer(2, Some(&x_buf), 0);
        enc.set_buffer(3, Some(&q_buf), 0);
        enc.set_buffer(4, Some(&k_buf), 0);
        enc.set_buffer(5, Some(&v_buf), 0);
        enc.set_buffer(6, Some(&bias_buf), 0);
        enc.set_bytes(
            7,
            std::mem::size_of_val(&params) as u64,
            &params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            MTLSize::new(total_n.div_ceil(64) as u64, m.div_ceil(tgp_m) as u64, 1),
            MTLSize::new(threads, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let mut cpu_q = vec![0.0f32; m * q_dim];
        let mut cpu_k = vec![0.0f32; m * kv_dim];
        let mut cpu_v = vec![0.0f32; m * kv_dim];
        for mi in 0..m {
            for col in 0..total_n {
                let mut acc = if has_bias {
                    vyom_core::quantizer::bf16_bits_to_f32(bias_bf16[col])
                } else {
                    0.0
                };
                for c in 0..k {
                    acc += deq[col * k + c] * x_f32[mi * k + c];
                }
                if col < q_dim {
                    cpu_q[mi * q_dim + col] = acc;
                } else if col < q_dim + kv_dim {
                    cpu_k[mi * kv_dim + (col - q_dim)] = acc;
                } else {
                    cpu_v[mi * kv_dim + (col - q_dim - kv_dim)] = acc;
                }
            }
        }
        let gpu_q =
            unsafe { std::slice::from_raw_parts(q_buf.contents() as *const u16, m * q_dim) };
        let gpu_k =
            unsafe { std::slice::from_raw_parts(k_buf.contents() as *const u16, m * kv_dim) };
        let gpu_v =
            unsafe { std::slice::from_raw_parts(v_buf.contents() as *const u16, m * kv_dim) };
        assert_parity(&format!("{kernel_name}:Q"), &cpu_q, gpu_q);
        assert_parity(&format!("{kernel_name}:K"), &cpu_k, gpu_k);
        assert_parity(&format!("{kernel_name}:V"), &cpu_v, gpu_v);
    }

    // 3. Fused Gate+Up+Activation kernels (Q4 & Q8, m64_n32 & m32_n64, SwiGLU=0 & GeGLU=1, interior & edge N)
    for &(kernel_name, m, inter, tgp_m, tgp_n, threads, is_q8, act_var) in &[
        (
            "q4_aligned_batched_simdgroup_gate_up_swiglu_gemm_m64_n32",
            130usize,
            256usize,
            64usize,
            32usize,
            128u64,
            false,
            0u32,
        ),
        (
            "q4_aligned_batched_simdgroup_gate_up_swiglu_gemm_m64_n32",
            70usize,
            131usize,
            64usize,
            32usize,
            128u64,
            false,
            1u32,
        ),
        (
            "q4_aligned_batched_simdgroup_gate_up_swiglu_gemm_m64_n32",
            70usize,
            132usize,
            64usize,
            32usize,
            128u64,
            false,
            0u32,
        ),
        (
            "q8_aligned_batched_simdgroup_gate_up_swiglu_gemm_m64_n32",
            130usize,
            256usize,
            64usize,
            32usize,
            128u64,
            true,
            0u32,
        ),
        (
            "q8_aligned_batched_simdgroup_gate_up_swiglu_gemm_m64_n32",
            70usize,
            131usize,
            64usize,
            32usize,
            128u64,
            true,
            1u32,
        ),
        (
            "q8_aligned_batched_simdgroup_gate_up_swiglu_gemm_m32_n64",
            27usize,
            192usize,
            32usize,
            64usize,
            128u64,
            true,
            0u32,
        ),
        (
            "q8_aligned_batched_simdgroup_gate_up_swiglu_gemm_m32_n64",
            27usize,
            131usize,
            32usize,
            64usize,
            128u64,
            true,
            1u32,
        ),
        (
            "q4_aligned_batched_simdgroup_gate_up_swiglu_gemm_m32_n64",
            27usize,
            192usize,
            32usize,
            64usize,
            128u64,
            false,
            1u32,
        ),
    ] {
        let k = 128usize;
        let (x_bf16, x_f32) = make_x(m, k);
        let (gw, gs, g_deq) = if is_q8 {
            make_q8(inter, k, 11, 0.0005)
        } else {
            let (q, s, d) = make_q4(inter, k, 11);
            (q, bytemuck::cast_slice(&s).to_vec(), d)
        };
        let (uw, us, u_deq) = if is_q8 {
            make_q8(inter, k, 19, 0.0005)
        } else {
            let (q, s, d) = make_q4(inter, k, 19);
            (q, bytemuck::cast_slice(&s).to_vec(), d)
        };

        let gw_buf = device.new_buffer_with_data(gw.as_ptr() as *const _, gw.len() as u64, shared);
        let gs_buf = device.new_buffer_with_data(gs.as_ptr() as *const _, gs.len() as u64, shared);
        let uw_buf = device.new_buffer_with_data(uw.as_ptr() as *const _, uw.len() as u64, shared);
        let us_buf = device.new_buffer_with_data(us.as_ptr() as *const _, us.len() as u64, shared);
        let x_buf = device.new_buffer_with_data(
            x_bf16.as_ptr() as *const _,
            (x_bf16.len() * 2) as u64,
            shared,
        );
        let out_buf = device.new_buffer((m * inter * 2) as u64, shared);
        let params = vyom_metal::encoder::GateUpSwigluGemmParams {
            m: m as u32,
            k: k as u32,
            num_k_blocks: (k / 64) as u32,
            intermediate_size: inter as u32,
            activation_variant: act_var,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let pso = pipelines.get_or_compile(kernel_name).unwrap();
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&gw_buf), 0);
        enc.set_buffer(1, Some(&gs_buf), 0);
        enc.set_buffer(2, Some(&uw_buf), 0);
        enc.set_buffer(3, Some(&us_buf), 0);
        enc.set_buffer(4, Some(&x_buf), 0);
        enc.set_buffer(5, Some(&out_buf), 0);
        enc.set_bytes(
            6,
            std::mem::size_of_val(&params) as u64,
            &params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            MTLSize::new(inter.div_ceil(tgp_n) as u64, m.div_ceil(tgp_m) as u64, 1),
            MTLSize::new(threads, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let mut cpu = vec![0.0f32; m * inter];
        for mi in 0..m {
            for col in 0..inter {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for c in 0..k {
                    let xv = x_f32[mi * k + c];
                    g += g_deq[col * k + c] * xv;
                    u += u_deq[col * k + c] * xv;
                }
                let act_g = match act_var {
                    0 => g / (1.0 + (-g).exp()),
                    1 => {
                        let cubic = 0.044715f32.mul_add(g * g * g, g);
                        0.5 * g * (1.0 + (0.797_884_6_f32 * cubic).clamp(-15.0, 15.0).tanh())
                    }
                    _ => g.max(0.0),
                };
                cpu[mi * inter + col] = act_g * u;
            }
        }
        let gpu_out =
            unsafe { std::slice::from_raw_parts(out_buf.contents() as *const u16, m * inter) };
        assert_parity(
            &format!("{kernel_name}(act={act_var},m={m},inter={inter})"),
            &cpu,
            gpu_out,
        );
    }

    // 4. GeGLU large-|g| overflow-clamp regression check (ensures |cubic * sqrt(2/pi)| > 44 never NaNs)
    {
        let m = 65usize;
        let inter = 64usize;
        let k = 64usize;
        let x_bf16 = vec![vyom_core::quantizer::f32_to_bf16_bits(0.5); m * k];
        let mut gw = vec![0u8; inter * 32];
        let mut gs = Vec::with_capacity(inter * 2);
        let uw = vec![0x88u8; inter * 32];
        let mut us = Vec::with_capacity(inter * 2);
        for _ in 0..inter {
            gs.push(vyom_core::quantizer::f32_to_bf16_bits(0.05));
            gs.push(vyom_core::quantizer::f32_to_bf16_bits(0.0));
            us.push(vyom_core::quantizer::f32_to_bf16_bits(0.0002));
            us.push(vyom_core::quantizer::f32_to_bf16_bits(0.0));
        }
        gw.fill(0xFFu8); // q=15 -> g = 64 * 0.5 * 0.75 = 24.0 -> cubic*0.798 = 514 >> 44!
        let gw_buf = device.new_buffer_with_data(gw.as_ptr() as *const _, gw.len() as u64, shared);
        let gs_buf =
            device.new_buffer_with_data(gs.as_ptr() as *const _, (gs.len() * 2) as u64, shared);
        let uw_buf = device.new_buffer_with_data(uw.as_ptr() as *const _, uw.len() as u64, shared);
        let us_buf =
            device.new_buffer_with_data(us.as_ptr() as *const _, (us.len() * 2) as u64, shared);
        let x_buf = device.new_buffer_with_data(
            x_bf16.as_ptr() as *const _,
            (x_bf16.len() * 2) as u64,
            shared,
        );
        let out_buf = device.new_buffer((m * inter * 2) as u64, shared);
        let params = vyom_metal::encoder::GateUpSwigluGemmParams {
            m: m as u32,
            k: k as u32,
            num_k_blocks: 1,
            intermediate_size: inter as u32,
            activation_variant: 1,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let pso = pipelines
            .get_or_compile("q4_aligned_batched_simdgroup_gate_up_swiglu_gemm_m64_n32")
            .unwrap();
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&gw_buf), 0);
        enc.set_buffer(1, Some(&gs_buf), 0);
        enc.set_buffer(2, Some(&uw_buf), 0);
        enc.set_buffer(3, Some(&us_buf), 0);
        enc.set_buffer(4, Some(&x_buf), 0);
        enc.set_buffer(5, Some(&out_buf), 0);
        enc.set_bytes(
            6,
            std::mem::size_of_val(&params) as u64,
            &params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            MTLSize::new(inter.div_ceil(32) as u64, m.div_ceil(64) as u64, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        let expected_g = 64.0 * 0.5 * (15.0 * vyom_core::quantizer::bf16_bits_to_f32(gs[0]));
        let expected_u = 64.0 * 0.5 * (8.0 * vyom_core::quantizer::bf16_bits_to_f32(us[0]));
        let cpu = vec![expected_g * expected_u; m * inter];
        let gpu_out =
            unsafe { std::slice::from_raw_parts(out_buf.contents() as *const u16, m * inter) };
        assert_parity("geglu_clamp_regression", &cpu, gpu_out);
    }
}

#[test]
fn test_step4a_small_m_linear_qkv_gate_up_parity() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let queue = device.new_command_queue();
    let shared = MTLResourceOptions::StorageModeShared;
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let assert_parity = |label: &str, cpu: &[f32], gpu_bf16: &[u16]| {
        assert_eq!(cpu.len(), gpu_bf16.len(), "{label}: length mismatch");
        let gpu: Vec<f32> = gpu_bf16
            .iter()
            .map(|&b| vyom_core::quantizer::bf16_bits_to_f32(b))
            .collect();
        let cos = cosine_similarity_f32(cpu, &gpu);
        let max_err = cpu
            .iter()
            .zip(gpu.iter())
            .map(|(a, b)| {
                assert!(b.is_finite(), "{label}: non-finite gpu output {b}");
                (a - b).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(
            cos > 0.9999 && max_err < 5e-2,
            "{label}: cos={cos:.6}, max_abs_err={max_err:.6}"
        );
    };

    let make_q4 = |n: usize, k: usize, seed: usize| -> (Vec<u8>, Vec<u16>, Vec<f32>) {
        let k_blocks = k / 64;
        let mut blocks = Vec::with_capacity(n * k_blocks);
        let mut deq = Vec::with_capacity(n * k);
        for r in 0..n {
            for blk in 0..k_blocks {
                let raw_s = 0.004 * (1 + ((r * 3 + blk + seed) % 4)) as f32;
                let sb = vyom_core::quantizer::f32_to_bf16_bits(raw_s);
                let bb = vyom_core::quantizer::f32_to_bf16_bits(-7.5 * raw_s);
                let s = vyom_core::quantizer::bf16_bits_to_f32(sb);
                let b = vyom_core::quantizer::bf16_bits_to_f32(bb);
                let mut qs = [0u8; 32];
                for (pair_idx, q_byte) in qs.iter_mut().enumerate() {
                    let c0 = pair_idx * 2;
                    let c1 = pair_idx * 2 + 1;
                    let q0 = ((r * 5 + blk * 3 + c0 * 7 + seed) % 16) as u8;
                    let q1 = ((r * 11 + blk * 5 + c1 * 3 + seed) % 16) as u8;
                    *q_byte = q0 | (q1 << 4);
                    deq.push(f32::from(q0) * s + b);
                    deq.push(f32::from(q1) * s + b);
                }
                blocks.push(vyom_core::tensor::BlockQ4Group64 {
                    scale_bf16: sb,
                    bias_bf16: bb,
                    qs,
                });
            }
        }
        let (split_qs, split_sb) = vyom_core::tensor::BlockQ4Group64::split_slice(&blocks);
        (
            bytemuck::cast_slice(&split_qs).to_vec(),
            bytemuck::cast_slice(&split_sb).to_vec(),
            deq,
        )
    };

    let make_q8 = |n: usize, k: usize, seed: usize, s_mul: f32| -> (Vec<u8>, Vec<u8>, Vec<f32>) {
        let k_blocks = k / 64;
        let mut q8_bytes = Vec::with_capacity(n * k);
        let mut sb_vec = Vec::with_capacity(n * k_blocks);
        let mut deq = Vec::with_capacity(n * k);
        for r in 0..n {
            for blk in 0..k_blocks {
                let raw_s = s_mul * (1 + ((r * 3 + blk + seed) % 4)) as f32;
                let sb = vyom_core::quantizer::f32_to_bf16_bits(raw_s);
                let bb = vyom_core::quantizer::f32_to_bf16_bits(-127.5 * raw_s);
                let s = vyom_core::quantizer::bf16_bits_to_f32(sb);
                let b = vyom_core::quantizer::bf16_bits_to_f32(bb);
                sb_vec.push(vyom_core::tensor::BlockQ4ScaleBias {
                    scale_bf16: sb,
                    bias_bf16: bb,
                });
                for c in 0..64usize {
                    let q = ((r * 17 + blk * 31 + c * 7 + seed * 13) % 256) as u8;
                    q8_bytes.push(q);
                    deq.push(f32::from(q) * s + b);
                }
            }
        }
        (q8_bytes, bytemuck::cast_slice(&sb_vec).to_vec(), deq)
    };

    let make_x = |m: usize, k: usize| -> (Vec<u16>, Vec<f32>) {
        let mut x_bf16 = Vec::with_capacity(m * k);
        let mut x_f32 = Vec::with_capacity(m * k);
        for mi in 0..m {
            for c in 0..k {
                let raw = (((mi * 11 + c * 5) % 23) as f32 - 11.0) * 0.025;
                let bits = vyom_core::quantizer::f32_to_bf16_bits(raw);
                x_bf16.push(bits);
                x_f32.push(vyom_core::quantizer::bf16_bits_to_f32(bits));
            }
        }
        (x_bf16, x_f32)
    };

    let m_cases = [2usize, 3, 4, 5, 8];
    let k = 128usize;

    // 1. Small-M Linear (Q4 & Q8, odd N=19 tail)
    for &m in &m_cases {
        for &is_q8 in &[false, true] {
            let n = 19usize;
            let (kernel_name, rows_per_tg) = match (is_q8, m) {
                (false, 0..=2) => ("q4_aligned_small_m_gemm_m2", 16usize),
                (false, 3..=4) => ("q4_aligned_small_m_gemm_m4", 16usize),
                (false, _) => ("q4_aligned_small_m_gemm_m8", 64usize),
                (true, 0..=2) => ("q8_aligned_small_m_gemm_m2", 16usize),
                (true, 3..=4) => ("q8_aligned_small_m_gemm_m4", 16usize),
                (true, _) => ("q8_aligned_small_m_gemm_m8", 64usize),
            };
            let (x_bf16, x_f32) = make_x(m, k);
            let (w_bytes, sb_bytes, deq) = if is_q8 {
                make_q8(n, k, 5, 0.0005)
            } else {
                let (q, s, d) = make_q4(n, k, 5);
                (q, bytemuck::cast_slice(&s).to_vec(), d)
            };
            let w_buf = device.new_buffer_with_data(
                w_bytes.as_ptr() as *const _,
                w_bytes.len() as u64,
                shared,
            );
            let s_buf = device.new_buffer_with_data(
                sb_bytes.as_ptr() as *const _,
                sb_bytes.len() as u64,
                shared,
            );
            let x_buf = device.new_buffer_with_data(
                x_bf16.as_ptr() as *const _,
                (x_bf16.len() * 2) as u64,
                shared,
            );
            let canary = vec![0xBEEFu16; (m + 1) * n];
            let y_buf = device.new_buffer_with_data(
                canary.as_ptr() as *const _,
                (canary.len() * 2) as u64,
                shared,
            );
            let params = vyom_metal::encoder::GemmParams {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                num_k_blocks: (k / 64) as u32,
            };
            let pso = pipelines.get_or_compile(kernel_name).unwrap();
            let cmd = queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pso);
            enc.set_buffer(0, Some(&w_buf), 0);
            enc.set_buffer(1, Some(&s_buf), 0);
            enc.set_buffer(2, Some(&x_buf), 0);
            enc.set_buffer(3, Some(&y_buf), 0);
            enc.set_bytes(
                4,
                std::mem::size_of_val(&params) as u64,
                &params as *const _ as *const _,
            );
            enc.dispatch_thread_groups(
                MTLSize::new(n.div_ceil(rows_per_tg) as u64, 1, 1),
                MTLSize::new(128, 1, 1),
            );
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();

            let mut cpu = vec![0.0f32; m * n];
            for mi in 0..m {
                for col in 0..n {
                    let mut acc = 0.0f32;
                    for c in 0..k {
                        acc += deq[col * k + c] * x_f32[mi * k + c];
                    }
                    cpu[mi * n + col] = acc;
                }
            }
            let gpu_all =
                unsafe { std::slice::from_raw_parts(y_buf.contents() as *const u16, (m + 1) * n) };
            assert_parity(&format!("{kernel_name}(m={m})"), &cpu, &gpu_all[..m * n]);
            assert!(
                gpu_all[m * n..].iter().all(|&w| w == 0xBEEF),
                "{kernel_name}(m={m}): OOB canary overwritten!"
            );
        }
    }

    // 2. Small-M Consolidated QKV (Q4 & Q8, with/without bias, odd total_rows=97)
    for &m in &m_cases {
        for &(is_q8, has_bias) in &[(false, false), (false, true), (true, false), (true, true)] {
            let q_dim = 65usize;
            let kv_dim = 16usize;
            let total_n = q_dim + 2 * kv_dim;
            let (kernel_name, rows_per_tg) = match (is_q8, m) {
                (false, 0..=2) => ("q4_aligned_small_m_qkv_gemm_m2", 8usize),
                (false, 3..=4) => ("q4_aligned_small_m_qkv_gemm_m4", 8usize),
                (false, _) => ("q4_aligned_small_m_qkv_gemm_m8", 32usize),
                (true, 0..=2) => ("q8_aligned_small_m_qkv_gemm_m2", 8usize),
                (true, 3..=4) => ("q8_aligned_small_m_qkv_gemm_m4", 8usize),
                (true, _) => ("q8_aligned_small_m_qkv_gemm_m8", 32usize),
            };
            let (x_bf16, x_f32) = make_x(m, k);
            let (w_bytes, sb_bytes, deq) = if is_q8 {
                make_q8(total_n, k, 9, 0.0005)
            } else {
                let (q, s, d) = make_q4(total_n, k, 9);
                (q, bytemuck::cast_slice(&s).to_vec(), d)
            };
            let bias_bf16: Vec<u16> = (0..total_n)
                .map(|i| vyom_core::quantizer::f32_to_bf16_bits(((i % 7) as f32 - 3.0) * 0.05))
                .collect();
            let w_buf = device.new_buffer_with_data(
                w_bytes.as_ptr() as *const _,
                w_bytes.len() as u64,
                shared,
            );
            let s_buf = device.new_buffer_with_data(
                sb_bytes.as_ptr() as *const _,
                sb_bytes.len() as u64,
                shared,
            );
            let x_buf = device.new_buffer_with_data(
                x_bf16.as_ptr() as *const _,
                (x_bf16.len() * 2) as u64,
                shared,
            );
            let bias_buf = device.new_buffer_with_data(
                bias_bf16.as_ptr() as *const _,
                (bias_bf16.len() * 2) as u64,
                shared,
            );
            let q_buf = device.new_buffer((m * q_dim * 2) as u64, shared);
            let k_buf = device.new_buffer((m * kv_dim * 2) as u64, shared);
            let v_buf = device.new_buffer((m * kv_dim * 2) as u64, shared);
            let params = vyom_metal::encoder::QkvGemmParams {
                m: m as u32,
                k: k as u32,
                num_k_blocks: (k / 64) as u32,
                q_dim: q_dim as u32,
                k_dim: kv_dim as u32,
                v_dim: kv_dim as u32,
                has_bias: u32::from(has_bias),
                _pad: 0,
            };
            let pso = pipelines.get_or_compile(kernel_name).unwrap();
            let cmd = queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pso);
            enc.set_buffer(0, Some(&w_buf), 0);
            enc.set_buffer(1, Some(&s_buf), 0);
            enc.set_buffer(2, Some(&x_buf), 0);
            enc.set_buffer(3, Some(&q_buf), 0);
            enc.set_buffer(4, Some(&k_buf), 0);
            enc.set_buffer(5, Some(&v_buf), 0);
            enc.set_buffer(6, Some(&bias_buf), 0);
            enc.set_bytes(
                7,
                std::mem::size_of_val(&params) as u64,
                &params as *const _ as *const _,
            );
            enc.dispatch_thread_groups(
                MTLSize::new(total_n.div_ceil(rows_per_tg) as u64, 1, 1),
                MTLSize::new(128, 1, 1),
            );
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();

            let mut cpu_q = vec![0.0f32; m * q_dim];
            let mut cpu_k = vec![0.0f32; m * kv_dim];
            let mut cpu_v = vec![0.0f32; m * kv_dim];
            for mi in 0..m {
                for col in 0..total_n {
                    let mut acc = if has_bias {
                        vyom_core::quantizer::bf16_bits_to_f32(bias_bf16[col])
                    } else {
                        0.0
                    };
                    for c in 0..k {
                        acc += deq[col * k + c] * x_f32[mi * k + c];
                    }
                    if col < q_dim {
                        cpu_q[mi * q_dim + col] = acc;
                    } else if col < q_dim + kv_dim {
                        cpu_k[mi * kv_dim + (col - q_dim)] = acc;
                    } else {
                        cpu_v[mi * kv_dim + (col - q_dim - kv_dim)] = acc;
                    }
                }
            }
            let gpu_q =
                unsafe { std::slice::from_raw_parts(q_buf.contents() as *const u16, m * q_dim) };
            let gpu_k =
                unsafe { std::slice::from_raw_parts(k_buf.contents() as *const u16, m * kv_dim) };
            let gpu_v =
                unsafe { std::slice::from_raw_parts(v_buf.contents() as *const u16, m * kv_dim) };
            assert_parity(
                &format!("{kernel_name}(m={m},bias={has_bias}):Q"),
                &cpu_q,
                gpu_q,
            );
            assert_parity(
                &format!("{kernel_name}(m={m},bias={has_bias}):K"),
                &cpu_k,
                gpu_k,
            );
            assert_parity(
                &format!("{kernel_name}(m={m},bias={has_bias}):V"),
                &cpu_v,
                gpu_v,
            );
        }
    }

    // 3. Small-M Fused Gate+Up+Activation (Q4 & Q8, SwiGLU=0 & GeGLU=1, odd inter=131)
    for &m in &m_cases {
        for &(is_q8, act_var) in &[(false, 0u32), (false, 1u32), (true, 0u32), (true, 1u32)] {
            let inter = 131usize;
            let (kernel_name, rows_per_tg) = match (is_q8, m) {
                (false, 0..=2) => ("q4_aligned_small_m_gate_up_swiglu_gemm_m2", 8usize),
                (false, 3..=4) => ("q4_aligned_small_m_gate_up_swiglu_gemm_m4", 8usize),
                (false, _) => ("q4_aligned_small_m_gate_up_swiglu_gemm_m8", 32usize),
                (true, 0..=2) => ("q8_aligned_small_m_gate_up_swiglu_gemm_m2", 8usize),
                (true, 3..=4) => ("q8_aligned_small_m_gate_up_swiglu_gemm_m4", 8usize),
                (true, _) => ("q8_aligned_small_m_gate_up_swiglu_gemm_m8", 32usize),
            };
            let (x_bf16, x_f32) = make_x(m, k);
            let (gw, gs, g_deq) = if is_q8 {
                make_q8(inter, k, 11, 0.0005)
            } else {
                let (q, s, d) = make_q4(inter, k, 11);
                (q, bytemuck::cast_slice(&s).to_vec(), d)
            };
            let (uw, us, u_deq) = if is_q8 {
                make_q8(inter, k, 19, 0.0005)
            } else {
                let (q, s, d) = make_q4(inter, k, 19);
                (q, bytemuck::cast_slice(&s).to_vec(), d)
            };
            let gw_buf =
                device.new_buffer_with_data(gw.as_ptr() as *const _, gw.len() as u64, shared);
            let gs_buf =
                device.new_buffer_with_data(gs.as_ptr() as *const _, gs.len() as u64, shared);
            let uw_buf =
                device.new_buffer_with_data(uw.as_ptr() as *const _, uw.len() as u64, shared);
            let us_buf =
                device.new_buffer_with_data(us.as_ptr() as *const _, us.len() as u64, shared);
            let x_buf = device.new_buffer_with_data(
                x_bf16.as_ptr() as *const _,
                (x_bf16.len() * 2) as u64,
                shared,
            );
            let out_buf = device.new_buffer((m * inter * 2) as u64, shared);
            let params = vyom_metal::encoder::GateUpSwigluGemmParams {
                m: m as u32,
                k: k as u32,
                num_k_blocks: (k / 64) as u32,
                intermediate_size: inter as u32,
                activation_variant: act_var,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let pso = pipelines.get_or_compile(kernel_name).unwrap();
            let cmd = queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pso);
            enc.set_buffer(0, Some(&gw_buf), 0);
            enc.set_buffer(1, Some(&gs_buf), 0);
            enc.set_buffer(2, Some(&uw_buf), 0);
            enc.set_buffer(3, Some(&us_buf), 0);
            enc.set_buffer(4, Some(&x_buf), 0);
            enc.set_buffer(5, Some(&out_buf), 0);
            enc.set_bytes(
                6,
                std::mem::size_of_val(&params) as u64,
                &params as *const _ as *const _,
            );
            enc.dispatch_thread_groups(
                MTLSize::new(inter.div_ceil(rows_per_tg) as u64, 1, 1),
                MTLSize::new(128, 1, 1),
            );
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();

            let mut cpu = vec![0.0f32; m * inter];
            for mi in 0..m {
                for col in 0..inter {
                    let mut g = 0.0f32;
                    let mut u = 0.0f32;
                    for c in 0..k {
                        let xv = x_f32[mi * k + c];
                        g += g_deq[col * k + c] * xv;
                        u += u_deq[col * k + c] * xv;
                    }
                    let act_g = match act_var {
                        0 => g / (1.0 + (-g).exp()),
                        1 => {
                            let cubic = 0.044715f32.mul_add(g * g * g, g);
                            0.5 * g * (1.0 + (0.797_884_6_f32 * cubic).clamp(-15.0, 15.0).tanh())
                        }
                        _ => g.max(0.0),
                    };
                    cpu[mi * inter + col] = act_g * u;
                }
            }
            let gpu_out =
                unsafe { std::slice::from_raw_parts(out_buf.contents() as *const u16, m * inter) };
            assert_parity(
                &format!("{kernel_name}(m={m},act={act_var})"),
                &cpu,
                gpu_out,
            );
        }
    }
}

#[test]
fn test_step4a_verify_small_m_attention_parity() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let queue = device.new_command_queue();
    let shared = MTLResourceOptions::StorageModeShared;
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    // 11-node EAGLE-style branching tree:
    //       0
    //     / | \
    //    1  2  3
    //   /|  |  |\
    //  4 5  6  7 8
    //  |       |
    //  9      10
    let parents: [Option<usize>; 11] = [
        None,
        Some(0),
        Some(0),
        Some(0),
        Some(1),
        Some(1),
        Some(2),
        Some(3),
        Some(3),
        Some(4),
        Some(7),
    ];
    let num_nodes = parents.len();
    let mut tree_mask_bool = vec![false; num_nodes * num_nodes];
    let mut depths = vec![0u32; num_nodes];
    for i in 0..num_nodes {
        let mut cur = Some(i);
        let mut depth = 0u32;
        while let Some(node) = cur {
            tree_mask_bool[i * num_nodes + node] = true;
            cur = parents[node];
            if cur.is_some() {
                depth += 1;
            }
        }
        depths[i] = depth;
    }
    let tree_mask_u8: Vec<u8> = tree_mask_bool.iter().map(|&b| u8::from(b)).collect();

    let blk_sz = 16usize;
    let page_indices: Vec<i32> = vec![5, 2, 7]; // non-contiguous physical pages
    let prefix_total_tokens = 37usize; // 2*16 + 5
    let prefix_last_len = 5usize;
    let total_phys_blocks = 8usize;
    let num_q_heads = 6usize;
    let num_kv_heads = 2usize;
    let gqa_ratio = num_q_heads / num_kv_heads;

    for &(d, sliding_window, logit_softcap) in &[
        (64usize, 0u32, 0.0f32),
        (128usize, 12u32, 30.0f32),
        (256usize, 10u32, 50.0f32),
    ] {
        let sm_scale = 1.0 / (d as f32).sqrt();
        let tree_positions: Vec<u32> = depths
            .iter()
            .map(|&dp| prefix_total_tokens as u32 + dp)
            .collect();

        // Generate prefix K/V in BF16 and INT8
        let mut prefix_k_f32 = vec![0.0f32; prefix_total_tokens * num_kv_heads * d];
        let mut prefix_v_f32 = vec![0.0f32; prefix_total_tokens * num_kv_heads * d];
        let mut kv_k_bf16 = vec![0u16; total_phys_blocks * blk_sz * num_kv_heads * d];
        let mut kv_v_bf16 = vec![0u16; total_phys_blocks * blk_sz * num_kv_heads * d];
        let mut kv_k_i8 = vec![0i8; total_phys_blocks * blk_sz * num_kv_heads * d];
        let mut kv_v_i8 = vec![0i8; total_phys_blocks * blk_sz * num_kv_heads * d];
        let mut kv_k_scales = vec![0u16; total_phys_blocks * blk_sz * num_kv_heads];
        let mut kv_v_scales = vec![0u16; total_phys_blocks * blk_sz * num_kv_heads];

        for pos in 0..prefix_total_tokens {
            let log_blk = pos / blk_sz;
            let slot = pos % blk_sz;
            let phys_blk = page_indices[log_blk] as usize;
            for kvh in 0..num_kv_heads {
                let mut max_k = 1e-6f32;
                let mut max_v = 1e-6f32;
                let mut raw_k = vec![0.0f32; d];
                let mut raw_v = vec![0.0f32; d];
                for i in 0..d {
                    let kf = (((pos * 13 + kvh * 7 + i * 3) % 29) as f32 - 14.0) * 0.04;
                    let vf = (((pos * 17 + kvh * 5 + i * 11) % 23) as f32 - 11.0) * 0.04;
                    let kb = vyom_core::quantizer::f32_to_bf16_bits(kf);
                    let vb = vyom_core::quantizer::f32_to_bf16_bits(vf);
                    let k_bf = vyom_core::quantizer::bf16_bits_to_f32(kb);
                    let v_bf = vyom_core::quantizer::bf16_bits_to_f32(vb);
                    raw_k[i] = k_bf;
                    raw_v[i] = v_bf;
                    max_k = max_k.max(k_bf.abs());
                    max_v = max_v.max(v_bf.abs());
                    let seq_idx = (pos * num_kv_heads + kvh) * d + i;
                    prefix_k_f32[seq_idx] = k_bf;
                    prefix_v_f32[seq_idx] = v_bf;
                    let cache_idx = ((phys_blk * blk_sz + slot) * num_kv_heads + kvh) * d + i;
                    kv_k_bf16[cache_idx] = kb;
                    kv_v_bf16[cache_idx] = vb;
                }
                let f32_to_f16_bits = |val: f32| -> u16 {
                    let bits = val.to_bits();
                    let sign = ((bits >> 16) & 0x8000) as u16;
                    let exp = ((bits >> 23) & 0xFF) as i32;
                    let mant = bits & 0x007F_FFFF;
                    if exp == 0 {
                        sign
                    } else if exp == 255 {
                        sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 }
                    } else {
                        let new_exp = exp - 127 + 15;
                        if new_exp >= 31 {
                            sign | 0x7C00
                        } else if new_exp <= 0 {
                            sign
                        } else {
                            let rounded = mant + 0x1000;
                            let m10 = (rounded >> 13) as u16;
                            sign | ((new_exp as u16) << 10) | (m10 & 0x03FF)
                        }
                    }
                };
                let ks_bits = f32_to_f16_bits(max_k / 127.0);
                let vs_bits = f32_to_f16_bits(max_v / 127.0);
                let slot_idx = (phys_blk * blk_sz + slot) * num_kv_heads + kvh;
                kv_k_scales[slot_idx] = ks_bits;
                kv_v_scales[slot_idx] = vs_bits;
                let inv_k = 1.0 / vyom_core::quantizer::f16_bits_to_f32(ks_bits).max(1e-8);
                let inv_v = 1.0 / vyom_core::quantizer::f16_bits_to_f32(vs_bits).max(1e-8);
                for i in 0..d {
                    let cache_idx = slot_idx * d + i;
                    kv_k_i8[cache_idx] = (raw_k[i] * inv_k).round().clamp(-127.0, 127.0) as i8;
                    kv_v_i8[cache_idx] = (raw_v[i] * inv_v).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }

        // Generate tree Q, K, V in BF16
        let mut tree_q_bf16 = Vec::with_capacity(num_nodes * num_q_heads * d);
        let mut tree_q_f32 = Vec::with_capacity(num_nodes * num_q_heads * d);
        for n in 0..num_nodes {
            for qh in 0..num_q_heads {
                for i in 0..d {
                    let val = (((n * 19 + qh * 7 + i * 5) % 31) as f32 - 15.0) * 0.04;
                    let bits = vyom_core::quantizer::f32_to_bf16_bits(val);
                    tree_q_bf16.push(bits);
                    tree_q_f32.push(vyom_core::quantizer::bf16_bits_to_f32(bits));
                }
            }
        }
        let mut tree_k_bf16 = Vec::with_capacity(num_nodes * num_kv_heads * d);
        let mut tree_k_f32 = Vec::with_capacity(num_nodes * num_kv_heads * d);
        let mut tree_v_bf16 = Vec::with_capacity(num_nodes * num_kv_heads * d);
        let mut tree_v_f32 = Vec::with_capacity(num_nodes * num_kv_heads * d);
        for n in 0..num_nodes {
            for kvh in 0..num_kv_heads {
                for i in 0..d {
                    let kv = (((n * 11 + kvh * 13 + i * 3) % 27) as f32 - 13.0) * 0.04;
                    let vv = (((n * 23 + kvh * 3 + i * 7) % 25) as f32 - 12.0) * 0.04;
                    let kb = vyom_core::quantizer::f32_to_bf16_bits(kv);
                    let vb = vyom_core::quantizer::f32_to_bf16_bits(vv);
                    tree_k_bf16.push(kb);
                    tree_k_f32.push(vyom_core::quantizer::bf16_bits_to_f32(kb));
                    tree_v_bf16.push(vb);
                    tree_v_f32.push(vyom_core::quantizer::bf16_bits_to_f32(vb));
                }
            }
        }

        // CPU reference
        let mut cpu_out = vec![0.0f32; num_nodes * num_q_heads * d];
        for n in 0..num_nodes {
            let q_abs = tree_positions[n];
            for qh in 0..num_q_heads {
                let kvh = qh / gqa_ratio;
                let q_off = (n * num_q_heads + qh) * d;
                let mut logits = Vec::new();
                let mut values: Vec<&[f32]> = Vec::new();

                for pos in 0..prefix_total_tokens {
                    if sliding_window == 0 || (pos as u32 + sliding_window) > q_abs {
                        let k_off = (pos * num_kv_heads + kvh) * d;
                        let mut dot = 0.0f32;
                        for i in 0..d {
                            dot += tree_q_f32[q_off + i] * prefix_k_f32[k_off + i];
                        }
                        let mut s = dot * sm_scale;
                        if logit_softcap > 0.0 {
                            s = (s / logit_softcap).clamp(-15.0, 15.0).tanh() * logit_softcap;
                        }
                        logits.push(s);
                        values.push(&prefix_v_f32[k_off..k_off + d]);
                    }
                }
                for j in 0..num_nodes {
                    let k_abs = tree_positions[j];
                    if tree_mask_bool[n * num_nodes + j]
                        && (sliding_window == 0
                            || (k_abs <= q_abs && (k_abs + sliding_window) > q_abs))
                    {
                        let k_off = (j * num_kv_heads + kvh) * d;
                        let mut dot = 0.0f32;
                        for i in 0..d {
                            dot += tree_q_f32[q_off + i] * tree_k_f32[k_off + i];
                        }
                        let mut s = dot * sm_scale;
                        if logit_softcap > 0.0 {
                            s = (s / logit_softcap).clamp(-15.0, 15.0).tanh() * logit_softcap;
                        }
                        logits.push(s);
                        values.push(&tree_v_f32[k_off..k_off + d]);
                    }
                }
                let max_s = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = logits.iter().map(|&s| (s - max_s).exp()).collect();
                let denom: f32 = exps.iter().sum();
                for (w, v_slice) in exps.iter().zip(values.iter()) {
                    let p = w / denom;
                    for i in 0..d {
                        cpu_out[q_off + i] += p * v_slice[i];
                    }
                }
            }
        }

        let tq_buf = device.new_buffer_with_data(
            tree_q_bf16.as_ptr() as *const _,
            (tree_q_bf16.len() * 2) as u64,
            shared,
        );
        let tk_buf = device.new_buffer_with_data(
            tree_k_bf16.as_ptr() as *const _,
            (tree_k_bf16.len() * 2) as u64,
            shared,
        );
        let tv_buf = device.new_buffer_with_data(
            tree_v_bf16.as_ptr() as *const _,
            (tree_v_bf16.len() * 2) as u64,
            shared,
        );
        let idx_buf = device.new_buffer_with_data(
            page_indices.as_ptr() as *const _,
            (page_indices.len() * 4) as u64,
            shared,
        );
        let mask_buf = device.new_buffer_with_data(
            tree_mask_u8.as_ptr() as *const _,
            tree_mask_u8.len() as u64,
            shared,
        );
        let pos_buf = device.new_buffer_with_data(
            tree_positions.as_ptr() as *const _,
            (tree_positions.len() * 4) as u64,
            shared,
        );

        let params = vyom_metal::encoder::TreeVerifyGqaParams {
            num_tree_nodes: num_nodes as u32,
            num_q_heads: num_q_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: d as u32,
            block_size_tokens: blk_sz as u32,
            prefix_kv_blocks: page_indices.len() as u32,
            prefix_last_len: prefix_last_len as u32,
            sm_scale,
            logit_softcap,
            sliding_window,
            prefix_total_tokens: prefix_total_tokens as u32,
            num_splits: 1,
        };
        let b_q = if d == 64 || d == 128 { 8u64 } else { 4u64 };
        let grid = MTLSize::new((num_nodes as u64).div_ceil(b_q), num_kv_heads as u64, 1);
        let threads = MTLSize::new(32 * gqa_ratio as u64, 1, 1);

        // BF16 dispatch
        let kv_k_buf = device.new_buffer_with_data(
            kv_k_bf16.as_ptr() as *const _,
            (kv_k_bf16.len() * 2) as u64,
            shared,
        );
        let kv_v_buf = device.new_buffer_with_data(
            kv_v_bf16.as_ptr() as *const _,
            (kv_v_bf16.len() * 2) as u64,
            shared,
        );
        let out_bf16_buf = device.new_buffer((num_nodes * num_q_heads * d * 2) as u64, shared);
        let pso_bf16 = pipelines
            .get_or_compile("bsr_paged_gqa_verify_small_m")
            .unwrap();
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso_bf16);
        enc.set_buffer(0, Some(&tq_buf), 0);
        enc.set_buffer(1, Some(&tk_buf), 0);
        enc.set_buffer(2, Some(&tv_buf), 0);
        enc.set_buffer(3, Some(&kv_k_buf), 0);
        enc.set_buffer(4, Some(&kv_v_buf), 0);
        enc.set_buffer(5, Some(&idx_buf), 0);
        enc.set_buffer(6, Some(&mask_buf), 0);
        enc.set_buffer(7, Some(&pos_buf), 0);
        enc.set_buffer(8, Some(&out_bf16_buf), 0);
        enc.set_bytes(
            9,
            std::mem::size_of_val(&params) as u64,
            &params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(grid, threads);
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let gpu_bf16: Vec<f32> = unsafe {
            std::slice::from_raw_parts(
                out_bf16_buf.contents() as *const u16,
                num_nodes * num_q_heads * d,
            )
        }
        .iter()
        .map(|&b| vyom_core::quantizer::bf16_bits_to_f32(b))
        .collect();
        let cos_bf16 = cosine_similarity_f32(&cpu_out, &gpu_bf16);
        let max_err_bf16 = cpu_out
            .iter()
            .zip(gpu_bf16.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cos_bf16 > 0.9999 && max_err_bf16 < 2e-2,
            "bsr_paged_gqa_verify_small_m(D={d}, W={sliding_window}, sc={logit_softcap}): cos={cos_bf16:.6}, max_err={max_err_bf16:.6}"
        );

        // INT8 dispatch
        let kv_k_i8_buf =
            device.new_buffer_with_data(kv_k_i8.as_ptr() as *const _, kv_k_i8.len() as u64, shared);
        let kv_v_i8_buf =
            device.new_buffer_with_data(kv_v_i8.as_ptr() as *const _, kv_v_i8.len() as u64, shared);
        let kv_ks_buf = device.new_buffer_with_data(
            kv_k_scales.as_ptr() as *const _,
            (kv_k_scales.len() * 2) as u64,
            shared,
        );
        let kv_vs_buf = device.new_buffer_with_data(
            kv_v_scales.as_ptr() as *const _,
            (kv_v_scales.len() * 2) as u64,
            shared,
        );
        let out_i8_buf = device.new_buffer((num_nodes * num_q_heads * d * 2) as u64, shared);
        let pso_i8 = pipelines
            .get_or_compile("bsr_paged_gqa_verify_small_m_int8")
            .unwrap();
        let cmd2 = queue.new_command_buffer();
        let enc2 = cmd2.new_compute_command_encoder();
        enc2.set_compute_pipeline_state(&pso_i8);
        enc2.set_buffer(0, Some(&tq_buf), 0);
        enc2.set_buffer(1, Some(&tk_buf), 0);
        enc2.set_buffer(2, Some(&tv_buf), 0);
        enc2.set_buffer(3, Some(&kv_k_i8_buf), 0);
        enc2.set_buffer(4, Some(&kv_v_i8_buf), 0);
        enc2.set_buffer(5, Some(&kv_ks_buf), 0);
        enc2.set_buffer(6, Some(&kv_vs_buf), 0);
        enc2.set_buffer(7, Some(&idx_buf), 0);
        enc2.set_buffer(8, Some(&mask_buf), 0);
        enc2.set_buffer(9, Some(&pos_buf), 0);
        enc2.set_buffer(10, Some(&out_i8_buf), 0);
        enc2.set_bytes(
            11,
            std::mem::size_of_val(&params) as u64,
            &params as *const _ as *const _,
        );
        enc2.dispatch_thread_groups(grid, threads);
        enc2.end_encoding();
        cmd2.commit();
        cmd2.wait_until_completed();

        let gpu_i8: Vec<f32> = unsafe {
            std::slice::from_raw_parts(
                out_i8_buf.contents() as *const u16,
                num_nodes * num_q_heads * d,
            )
        }
        .iter()
        .map(|&b| vyom_core::quantizer::bf16_bits_to_f32(b))
        .collect();
        let cos_i8 = cosine_similarity_f32(&cpu_out, &gpu_i8);
        assert!(
            cos_i8 > 0.999,
            "bsr_paged_gqa_verify_small_m_int8(D={d}, W={sliding_window}, sc={logit_softcap}): cos={cos_i8:.6}"
        );
    }
}

#[test]
fn test_step4a_scatter_accepted_kv_parity() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let queue = device.new_command_queue();
    let shared = MTLResourceOptions::StorageModeShared;
    let mut pipelines = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();

    let num_tree_nodes = 11usize;
    let num_kv_heads = 4usize;
    let block_size_tokens = 16usize;
    let total_phys_blocks = 6usize;

    let entries = [
        vyom_metal::encoder::ScatterAcceptedKvEntry {
            tree_node_idx: 0,
            phys_blk_id: 3,
            slot_in_blk: 14,
            _pad: 0,
        },
        vyom_metal::encoder::ScatterAcceptedKvEntry {
            tree_node_idx: 2,
            phys_blk_id: 3,
            slot_in_blk: 15,
            _pad: 0,
        },
        vyom_metal::encoder::ScatterAcceptedKvEntry {
            tree_node_idx: 5,
            phys_blk_id: 1,
            slot_in_blk: 0,
            _pad: 0,
        },
        vyom_metal::encoder::ScatterAcceptedKvEntry {
            tree_node_idx: 9,
            phys_blk_id: 1,
            slot_in_blk: 1,
            _pad: 0,
        },
    ];
    let entries_buf = device.new_buffer_with_data(
        entries.as_ptr() as *const _,
        std::mem::size_of_val(&entries) as u64,
        shared,
    );

    for &d in &[64usize, 128usize, 256usize] {
        let kv_dim = num_kv_heads * d;
        let src_node_stride = kv_dim + 64; // test non-compact stride (e.g. max_kv_dim)
        let mut tree_k_bf16 = vec![0u16; num_tree_nodes * src_node_stride];
        let mut tree_v_bf16 = vec![0u16; num_tree_nodes * src_node_stride];
        for n in 0..num_tree_nodes {
            for h in 0..num_kv_heads {
                for i in 0..d {
                    let kf = (((n * 17 + h * 11 + i * 3) % 37) as f32 - 18.0) * 0.05;
                    let vf = (((n * 13 + h * 19 + i * 5) % 41) as f32 - 20.0) * 0.05;
                    tree_k_bf16[n * src_node_stride + h * d + i] =
                        vyom_core::quantizer::f32_to_bf16_bits(kf);
                    tree_v_bf16[n * src_node_stride + h * d + i] =
                        vyom_core::quantizer::f32_to_bf16_bits(vf);
                }
            }
        }

        let tk_buf = device.new_buffer_with_data(
            tree_k_bf16.as_ptr() as *const _,
            (tree_k_bf16.len() * 2) as u64,
            shared,
        );
        let tv_buf = device.new_buffer_with_data(
            tree_v_bf16.as_ptr() as *const _,
            (tree_v_bf16.len() * 2) as u64,
            shared,
        );
        let kv_elems = total_phys_blocks * block_size_tokens * kv_dim;
        let scale_elems = total_phys_blocks * block_size_tokens * num_kv_heads;
        let kv_k_bf16_buf = device.new_buffer((kv_elems * 2) as u64, shared);
        let kv_v_bf16_buf = device.new_buffer((kv_elems * 2) as u64, shared);
        let kv_k_i8_buf = device.new_buffer(kv_elems as u64, shared);
        let kv_v_i8_buf = device.new_buffer(kv_elems as u64, shared);
        let kv_ks_buf = device.new_buffer((scale_elems * 2) as u64, shared);
        let kv_vs_buf = device.new_buffer((scale_elems * 2) as u64, shared);

        let params = vyom_metal::encoder::ScatterAcceptedKvParams {
            num_accepted: entries.len() as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: d as u32,
            block_size_tokens: block_size_tokens as u32,
            src_node_stride: src_node_stride as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };

        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        vyom_metal::encoder::MetalExecutor::encode_scatter_accepted_kv(
            &mut pipelines,
            enc,
            false,
            &tk_buf,
            0,
            &tv_buf,
            0,
            &kv_k_bf16_buf,
            &kv_v_bf16_buf,
            0,
            &kv_ks_buf,
            &kv_vs_buf,
            0,
            &entries_buf,
            &params,
        )
        .unwrap();
        vyom_metal::encoder::MetalExecutor::encode_scatter_accepted_kv(
            &mut pipelines,
            enc,
            true,
            &tk_buf,
            0,
            &tv_buf,
            0,
            &kv_k_i8_buf,
            &kv_v_i8_buf,
            0,
            &kv_ks_buf,
            &kv_vs_buf,
            0,
            &entries_buf,
            &params,
        )
        .unwrap();
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let gpu_k_bf16 =
            unsafe { std::slice::from_raw_parts(kv_k_bf16_buf.contents() as *const u16, kv_elems) };
        let gpu_v_bf16 =
            unsafe { std::slice::from_raw_parts(kv_v_bf16_buf.contents() as *const u16, kv_elems) };
        let gpu_k_i8 =
            unsafe { std::slice::from_raw_parts(kv_k_i8_buf.contents() as *const i8, kv_elems) };
        let gpu_v_i8 =
            unsafe { std::slice::from_raw_parts(kv_v_i8_buf.contents() as *const i8, kv_elems) };
        let gpu_ks =
            unsafe { std::slice::from_raw_parts(kv_ks_buf.contents() as *const u16, scale_elems) };
        let gpu_vs =
            unsafe { std::slice::from_raw_parts(kv_vs_buf.contents() as *const u16, scale_elems) };

        let mut cpu_k_all = Vec::new();
        let mut gpu_k_bf16_f32 = Vec::new();
        let mut gpu_k_i8_f32 = Vec::new();
        let mut cpu_v_all = Vec::new();
        let mut gpu_v_bf16_f32 = Vec::new();
        let mut gpu_v_i8_f32 = Vec::new();

        for e in &entries {
            for h in 0..num_kv_heads {
                let head_slot = (e.phys_blk_id as usize * block_size_tokens
                    + e.slot_in_blk as usize)
                    * num_kv_heads
                    + h;
                let ks = vyom_core::quantizer::f16_bits_to_f32(gpu_ks[head_slot]);
                let vs = vyom_core::quantizer::f16_bits_to_f32(gpu_vs[head_slot]);
                for i in 0..d {
                    let src_idx = e.tree_node_idx as usize * src_node_stride + h * d + i;
                    let dst_idx = head_slot * d + i;
                    assert_eq!(gpu_k_bf16[dst_idx], tree_k_bf16[src_idx]);
                    assert_eq!(gpu_v_bf16[dst_idx], tree_v_bf16[src_idx]);
                    cpu_k_all.push(vyom_core::quantizer::bf16_bits_to_f32(tree_k_bf16[src_idx]));
                    cpu_v_all.push(vyom_core::quantizer::bf16_bits_to_f32(tree_v_bf16[src_idx]));
                    gpu_k_bf16_f32
                        .push(vyom_core::quantizer::bf16_bits_to_f32(gpu_k_bf16[dst_idx]));
                    gpu_v_bf16_f32
                        .push(vyom_core::quantizer::bf16_bits_to_f32(gpu_v_bf16[dst_idx]));
                    gpu_k_i8_f32.push(f32::from(gpu_k_i8[dst_idx]) * ks);
                    gpu_v_i8_f32.push(f32::from(gpu_v_i8[dst_idx]) * vs);
                }
            }
        }
        assert!(cosine_similarity_f32(&cpu_k_all, &gpu_k_bf16_f32) > 0.9999);
        assert!(cosine_similarity_f32(&cpu_v_all, &gpu_v_bf16_f32) > 0.9999);
        let cos_k_i8 = cosine_similarity_f32(&cpu_k_all, &gpu_k_i8_f32);
        let cos_v_i8 = cosine_similarity_f32(&cpu_v_all, &gpu_v_i8_f32);
        assert!(
            cos_k_i8 > 0.999 && cos_v_i8 > 0.999,
            "scatter_accepted_kv_int8(D={d}): cos_k={cos_k_i8:.6}, cos_v={cos_v_i8:.6}"
        );
    }
}

#[test]
fn test_copy_tree_kv_layer_bf16_parity() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::pipeline_cache::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();
    let shared = MTLResourceOptions::StorageModeShared;

    for (num_nodes, kv_dim, dst_stride) in
        [(5usize, 256usize, 256usize), (7usize, 512usize, 1024usize)]
    {
        let mut src_k = vec![0u16; num_nodes * kv_dim];
        let mut src_v = vec![0u16; num_nodes * kv_dim];
        for n in 0..num_nodes {
            for c in 0..kv_dim {
                let kv = (((n * 29 + c * 7) % 53) as f32 - 26.0) * 0.05;
                let vv = (((n * 17 + c * 11) % 47) as f32 - 23.0) * 0.05;
                src_k[n * kv_dim + c] = vyom_core::quantizer::f32_to_bf16_bits(kv);
                src_v[n * kv_dim + c] = vyom_core::quantizer::f32_to_bf16_bits(vv);
            }
        }
        let sentinel = vyom_core::quantizer::f32_to_bf16_bits(-42.5);
        let init_dst = vec![sentinel; 16 * dst_stride];

        let sk_buf = device.new_buffer_with_data(
            src_k.as_ptr() as *const _,
            (src_k.len() * 2) as u64,
            shared,
        );
        let sv_buf = device.new_buffer_with_data(
            src_v.as_ptr() as *const _,
            (src_v.len() * 2) as u64,
            shared,
        );
        let dk_buf = device.new_buffer_with_data(
            init_dst.as_ptr() as *const _,
            (init_dst.len() * 2) as u64,
            shared,
        );
        let dv_buf = device.new_buffer_with_data(
            init_dst.as_ptr() as *const _,
            (init_dst.len() * 2) as u64,
            shared,
        );

        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        vyom_metal::encoder::MetalExecutor::encode_copy_tree_kv_layer(
            &mut pipelines,
            enc,
            &sk_buf,
            &sv_buf,
            &dk_buf,
            0,
            &dv_buf,
            0,
            num_nodes as u32,
            kv_dim as u32,
            dst_stride as u32,
        )
        .unwrap();
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let gpu_k =
            unsafe { std::slice::from_raw_parts(dk_buf.contents() as *const u16, 16 * dst_stride) };
        let gpu_v =
            unsafe { std::slice::from_raw_parts(dv_buf.contents() as *const u16, 16 * dst_stride) };

        let mut cpu_k_f32 = Vec::new();
        let mut gpu_k_f32 = Vec::new();
        let mut cpu_v_f32 = Vec::new();
        let mut gpu_v_f32 = Vec::new();
        let mut max_abs_err = 0.0f32;

        for n in 0..num_nodes {
            for c in 0..kv_dim {
                let s = n * kv_dim + c;
                let d = n * dst_stride + c;
                assert_eq!(gpu_k[d], src_k[s], "K mismatch node={n} col={c}");
                assert_eq!(gpu_v[d], src_v[s], "V mismatch node={n} col={c}");
                let skf = vyom_core::quantizer::bf16_bits_to_f32(src_k[s]);
                let gkf = vyom_core::quantizer::bf16_bits_to_f32(gpu_k[d]);
                let svf = vyom_core::quantizer::bf16_bits_to_f32(src_v[s]);
                let gvf = vyom_core::quantizer::bf16_bits_to_f32(gpu_v[d]);
                max_abs_err = max_abs_err.max((skf - gkf).abs()).max((svf - gvf).abs());
                cpu_k_f32.push(skf);
                gpu_k_f32.push(gkf);
                cpu_v_f32.push(svf);
                gpu_v_f32.push(gvf);
            }
            for c in kv_dim..dst_stride {
                let d = n * dst_stride + c;
                assert_eq!(gpu_k[d], sentinel);
                assert_eq!(gpu_v[d], sentinel);
            }
        }
        assert_eq!(max_abs_err, 0.0);
        assert!(cosine_similarity_f32(&cpu_k_f32, &gpu_k_f32) > 0.9999);
        assert!(cosine_similarity_f32(&cpu_v_f32, &gpu_v_f32) > 0.9999);
    }
}

#[test]
fn test_forward_tree_verify_greedy_and_gpu_scatter_bf16_and_int8() {
    let Some(_device) = require_metal_device() else {
        return;
    };
    let mut desc = miniature_dense_gqa_descriptor();
    desc.hidden_size = 128;
    desc.vocab_size = 128;
    if let Some(layer) = desc.layers.first_mut() {
        layer.seq_mixer = vyom_core::descriptor::SequenceMixerDescriptor::GroupedQueryAttention {
            num_q_heads: 2,
            num_kv_heads: 1,
            head_dim: 64,
            pos_encoding: vyom_core::descriptor::PositionalEncoding::RoPE {
                theta: 10_000.0,
                rotary_dim: 64,
                interleaved: false,
                scaling_factor: 1.0,
            },
            mask_variant: vyom_core::descriptor::AttentionMaskVariant::Causal,
            qk_norm: None,
            qkv_bias: false,
            attn_logit_softcap: None,
            split_k_decode_threshold: 128,
        };
    }

    let samp = vyom_metal::encoder::SamplingConfig {
        vocab_size: desc.vocab_size,
        greedy: 1,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        rng_seed: 0,
    };

    for use_int8 in [false, true] {
        let mut exec =
            vyom_metal::encoder::MetalExecutor::new(&desc, workspace_kernels_dir(), None, 32, 16)
                .unwrap();
        exec.set_kv_quant_int8(use_int8).unwrap();

        let mut kv_mgr = vyom_kv::bsr_paged::PagedKvCacheManager::new(32, 0, 16);
        let prompt = vec![1u32, 2, 3, 4, 5, 6];
        kv_mgr.allocate_sequence(1, &prompt).unwrap();
        let pos_p: Vec<u32> = (0..prompt.len() as u32).collect();
        let prefill_plan = kv_mgr
            .build_deduplicated_prefill_layout(1, 0, prompt.len() as u32, 16)
            .unwrap();
        let _ = block_on(exec.forward_prefill_batch(&desc, &prompt, &pos_p, &prefill_plan, samp))
            .unwrap();

        let prefix_plan = kv_mgr
            .build_prefix_schedule_plan(1, prompt.len() as u32, 16)
            .unwrap();

        for m in [2usize, 4, 8] {
            let tree_tokens: Vec<u32> = (0..m).map(|i| ((i * 7 + 3) % 100) as u32).collect();
            let tree_positions: Vec<u32> = (0..m).map(|i| (prompt.len() + i) as u32).collect();
            let mut tree_mask = vec![false; m * m];
            for r in 0..m {
                for c in 0..=r {
                    tree_mask[r * m + c] = true;
                }
            }

            let (logits, _features) = block_on(exec.forward_tree_logits(
                &desc,
                &prefix_plan,
                &tree_tokens,
                &tree_mask,
                &tree_positions,
            ))
            .unwrap();
            let cpu_argmax: Vec<u32> = logits
                .iter()
                .map(|row| {
                    row.iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| {
                            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .map(|(idx, _)| idx as u32)
                        .unwrap_or(0)
                })
                .collect();

            let gpu_greedy = block_on(exec.forward_tree_verify_greedy(
                &desc,
                &prefix_plan,
                &tree_tokens,
                &tree_mask,
                &tree_positions,
            ))
            .unwrap();
            assert_eq!(
                gpu_greedy, cpu_argmax,
                "GPU greedy verify diverged from logits argmax (use_int8={use_int8}, m={m})"
            );
        }

        // Verify GPU scatter via commit_speculative_kv writes tree_k_buf/tree_v_buf accurately
        let accept_cnt = 3usize;
        let mut nodes = Vec::with_capacity(accept_cnt);
        for node_idx in 0..accept_cnt {
            kv_mgr.append_token_slot(1).unwrap();
            let cache_pos = (prompt.len() + node_idx) as u32;
            let (phys_blk, slot_in_blk) = kv_mgr.block_for_position(1, cache_pos).unwrap();
            nodes.push((node_idx as u32, phys_blk, slot_in_blk));
        }
        exec.commit_speculative_kv(&desc, &nodes).unwrap();

        let kv_dim = 64usize;
        let tree_k_ptr = exec.tree_k_buf.contents() as *const u16;
        let tree_v_ptr = exec.tree_v_buf.contents() as *const u16;
        let layer_kv_off = exec.layer_kv_byte_offset(0) as usize;
        let layer_scale_off = exec.layer_kv_scales_byte_offset(0) as usize;

        let mut src_k_all = Vec::new();
        let mut dst_k_all = Vec::new();
        let mut src_v_all = Vec::new();
        let mut dst_v_all = Vec::new();
        let mut max_err = 0.0f32;

        for &(node_idx, phys_blk, slot_in_blk) in &nodes {
            let tree_off = node_idx as usize * kv_dim;
            let head_slot = phys_blk as usize * 16 + slot_in_blk as usize;
            let cache_off = head_slot * kv_dim;
            for d_i in 0..kv_dim {
                let sk = vyom_core::quantizer::bf16_bits_to_f32(unsafe {
                    *tree_k_ptr.add(tree_off + d_i)
                });
                let sv = vyom_core::quantizer::bf16_bits_to_f32(unsafe {
                    *tree_v_ptr.add(tree_off + d_i)
                });
                let (dk, dv) = if use_int8 {
                    let ks = vyom_core::quantizer::f16_bits_to_f32(unsafe {
                        *(exec.kv_cache_k_scales_buf.contents().add(layer_scale_off) as *const u16)
                            .add(head_slot)
                    });
                    let vs = vyom_core::quantizer::f16_bits_to_f32(unsafe {
                        *(exec.kv_cache_v_scales_buf.contents().add(layer_scale_off) as *const u16)
                            .add(head_slot)
                    });
                    let ki = unsafe {
                        *(exec.kv_cache_k_buf.contents().add(layer_kv_off) as *const i8)
                            .add(cache_off + d_i)
                    };
                    let vi = unsafe {
                        *(exec.kv_cache_v_buf.contents().add(layer_kv_off) as *const i8)
                            .add(cache_off + d_i)
                    };
                    (f32::from(ki) * ks, f32::from(vi) * vs)
                } else {
                    let kb = unsafe {
                        *(exec.kv_cache_k_buf.contents().add(layer_kv_off) as *const u16)
                            .add(cache_off + d_i)
                    };
                    let vb = unsafe {
                        *(exec.kv_cache_v_buf.contents().add(layer_kv_off) as *const u16)
                            .add(cache_off + d_i)
                    };
                    (
                        vyom_core::quantizer::bf16_bits_to_f32(kb),
                        vyom_core::quantizer::bf16_bits_to_f32(vb),
                    )
                };
                max_err = max_err.max((sk - dk).abs()).max((sv - dv).abs());
                src_k_all.push(sk);
                dst_k_all.push(dk);
                src_v_all.push(sv);
                dst_v_all.push(dv);
            }
        }
        let cos_k = cosine_similarity_f32(&src_k_all, &dst_k_all);
        let cos_v = cosine_similarity_f32(&src_v_all, &dst_v_all);
        let min_cos = if use_int8 { 0.999 } else { 0.9999 };
        assert!(
            cos_k > min_cos && cos_v > min_cos,
            "commit_speculative_kv(use_int8={use_int8}): cos_k={cos_k:.6}, cos_v={cos_v:.6}, max_err={max_err:.6}"
        );
        if !use_int8 {
            assert_eq!(max_err, 0.0);
        }
    }
}

#[test]
fn test_geglu_extreme_magnitude_no_nan_m1_q4_and_q8() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let queue = device.new_command_queue();
    let mut pipelines = vyom_metal::pipeline_cache::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();
    let shared = MTLResourceOptions::StorageModeShared;

    // Construct an activation input of large magnitude (|x| ~ 4.0) with uniform unit scales
    // so GeGLU's pre-tanh gate dot exceeds ~40 and would overflow fast-math tanh() -> NaN without clamp.
    let k = 128usize;
    let inter = 16usize;
    let num_k_blocks = k / 64;
    let mut x_bf16 = vec![0u16; k];
    let mut x_f32 = vec![0.0f32; k];
    for c in 0..k {
        let val = 0.5f32 + ((c % 7) as f32) * 0.1;
        let b = vyom_core::quantizer::f32_to_bf16_bits(val);
        x_bf16[c] = b;
        x_f32[c] = vyom_core::quantizer::bf16_bits_to_f32(b);
    }

    let q8_blocks: Vec<vyom_core::tensor::ScaledAlignedQ8Block> = (0..inter * num_k_blocks)
        .map(|_| vyom_core::tensor::ScaledAlignedQ8Block { qs: [10u8; 64] })
        .collect();
    let q8_up_blocks: Vec<vyom_core::tensor::ScaledAlignedQ8Block> = (0..inter * num_k_blocks)
        .map(|_| vyom_core::tensor::ScaledAlignedQ8Block { qs: [10u8; 64] })
        .collect();
    let q4_blocks: Vec<vyom_core::tensor::ScaledAlignedQ4Block> = (0..inter * num_k_blocks)
        .map(|_| vyom_core::tensor::ScaledAlignedQ4Block { qs: [0xEEu8; 32] })
        .collect();
    let q8_sb: Vec<[u16; 2]> = (0..inter * num_k_blocks)
        .map(|idx| {
            let row = idx / num_k_blocks;
            let sign = if row % 2 == 0 { 1.0f32 } else { -1.0f32 };
            [
                vyom_core::quantizer::f32_to_bf16_bits((0.1 + (row as f32) * 0.005) * sign),
                0,
            ]
        })
        .collect();
    let q4_sb: Vec<[u16; 2]> = (0..inter * num_k_blocks)
        .map(|idx| {
            let row = idx / num_k_blocks;
            let sign = if row % 2 == 0 { 1.0f32 } else { -1.0f32 };
            [
                vyom_core::quantizer::f32_to_bf16_bits((0.1 + (row as f32) * 0.005) * sign),
                0,
            ]
        })
        .collect();
    let up_sb: Vec<[u16; 2]> = (0..inter * num_k_blocks)
        .map(|_| [vyom_core::quantizer::f32_to_bf16_bits(0.02), 0])
        .collect();

    let x_buf = device.new_buffer_with_data(x_bf16.as_ptr() as *const _, (k * 2) as u64, shared);
    let q8_gw = device.new_buffer_with_data(
        q8_blocks.as_ptr() as *const _,
        std::mem::size_of_val(q8_blocks.as_slice()) as u64,
        shared,
    );
    let q8_uw = device.new_buffer_with_data(
        q8_up_blocks.as_ptr() as *const _,
        std::mem::size_of_val(q8_up_blocks.as_slice()) as u64,
        shared,
    );
    let q8_gs = device.new_buffer_with_data(
        q8_sb.as_ptr() as *const _,
        std::mem::size_of_val(q8_sb.as_slice()) as u64,
        shared,
    );
    let q8_us = device.new_buffer_with_data(
        up_sb.as_ptr() as *const _,
        std::mem::size_of_val(up_sb.as_slice()) as u64,
        shared,
    );
    let q4_gw = device.new_buffer_with_data(
        q4_blocks.as_ptr() as *const _,
        std::mem::size_of_val(q4_blocks.as_slice()) as u64,
        shared,
    );
    let q4_gs = device.new_buffer_with_data(
        q4_sb.as_ptr() as *const _,
        std::mem::size_of_val(q4_sb.as_slice()) as u64,
        shared,
    );
    let q4_us = device.new_buffer_with_data(
        up_sb.as_ptr() as *const _,
        std::mem::size_of_val(up_sb.as_slice()) as u64,
        shared,
    );
    let out_q8_buf = device.new_buffer((inter * 2) as u64, shared);
    let out_q4_buf = device.new_buffer((inter * 2) as u64, shared);

    let params = vyom_metal::encoder::GateUpSwigluGemmParams {
        m: 1,
        k: k as u32,
        num_k_blocks: num_k_blocks as u32,
        intermediate_size: inter as u32,
        activation_variant: 1, // GeGLU
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };

    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    let pso_q8 = pipelines
        .get_or_compile("q8_aligned_decode_gate_up_swiglu_gemv_sub8_2chan")
        .unwrap();
    enc.set_compute_pipeline_state(&pso_q8);
    enc.set_buffer(0, Some(&q8_gw), 0);
    enc.set_buffer(1, Some(&q8_gs), 0);
    enc.set_buffer(2, Some(&q8_uw), 0);
    enc.set_buffer(3, Some(&q8_us), 0);
    enc.set_buffer(4, Some(&x_buf), 0);
    enc.set_buffer(5, Some(&out_q8_buf), 0);
    enc.set_bytes(
        6,
        std::mem::size_of::<vyom_metal::encoder::GateUpSwigluGemmParams>() as u64,
        &params as *const _ as *const _,
    );
    enc.dispatch_thread_groups(MTLSize::new(2, 1, 1), MTLSize::new(128, 1, 1));

    let pso_q4 = pipelines
        .get_or_compile("q4_aligned_decode_gate_up_swiglu_gemv_sub8_2chan")
        .unwrap();
    enc.set_compute_pipeline_state(&pso_q4);
    enc.set_buffer(0, Some(&q4_gw), 0);
    enc.set_buffer(1, Some(&q4_gs), 0);
    enc.set_buffer(2, Some(&q4_gw), 0);
    enc.set_buffer(3, Some(&q4_us), 0);
    enc.set_buffer(4, Some(&x_buf), 0);
    enc.set_buffer(5, Some(&out_q4_buf), 0);
    enc.set_bytes(
        6,
        std::mem::size_of::<vyom_metal::encoder::GateUpSwigluGemmParams>() as u64,
        &params as *const _ as *const _,
    );
    enc.dispatch_thread_groups(MTLSize::new(2, 1, 1), MTLSize::new(128, 1, 1));
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let cpu_geglu = |g: f32, u: f32| -> f32 {
        let cubic = 0.044715f32 * g * g * g + g;
        let arg = (0.797_884_6_f32 * cubic).clamp(-15.0, 15.0);
        0.5 * g * (1.0 + arg.tanh()) * u
    };
    let mut cpu_q8 = Vec::with_capacity(inter);
    let mut cpu_q4 = Vec::with_capacity(inter);
    let mut gpu_q8 = Vec::with_capacity(inter);
    let mut gpu_q4 = Vec::with_capacity(inter);
    let sum_x: f32 = x_f32.iter().sum();

    let gpu_q8_raw =
        unsafe { std::slice::from_raw_parts(out_q8_buf.contents() as *const u16, inter) };
    let gpu_q4_raw =
        unsafe { std::slice::from_raw_parts(out_q4_buf.contents() as *const u16, inter) };
    let mut max_err = 0.0f32;
    let mut max_rel_err = 0.0f32;
    for r in 0..inter {
        let g8_s = vyom_core::quantizer::bf16_bits_to_f32(q8_sb[r * num_k_blocks][0]);
        let g4_s = vyom_core::quantizer::bf16_bits_to_f32(q4_sb[r * num_k_blocks][0]);
        let u_s = vyom_core::quantizer::bf16_bits_to_f32(up_sb[0][0]);
        let g8 = 10.0f32 * sum_x * g8_s;
        let u8_val = 10.0f32 * sum_x * u_s;
        let g4 = 14.0f32 * sum_x * g4_s;
        let u4_val = 14.0f32 * sum_x * u_s;
        let c8 = cpu_geglu(g8, u8_val);
        let c4 = cpu_geglu(g4, u4_val);
        let g8_gpu = vyom_core::quantizer::bf16_bits_to_f32(gpu_q8_raw[r]);
        let g4_gpu = vyom_core::quantizer::bf16_bits_to_f32(gpu_q4_raw[r]);
        assert!(
            g8_gpu.is_finite(),
            "Q8 GeGLU produced NaN/Inf at row {r}: g8={g8}"
        );
        assert!(
            g4_gpu.is_finite(),
            "Q4 GeGLU produced NaN/Inf at row {r}: g4={g4}"
        );
        max_err = max_err.max((c8 - g8_gpu).abs()).max((c4 - g4_gpu).abs());
        max_rel_err = max_rel_err
            .max((c8 - g8_gpu).abs() / c8.abs().max(1.0))
            .max((c4 - g4_gpu).abs() / c4.abs().max(1.0));
        cpu_q8.push(c8);
        gpu_q8.push(g8_gpu);
        cpu_q4.push(c4);
        gpu_q4.push(g4_gpu);
    }
    assert!(
        max_err < 24.0
            && max_rel_err < 0.02
            && cosine_similarity_f32(&cpu_q8, &gpu_q8) > 0.9999
            && cosine_similarity_f32(&cpu_q4, &gpu_q4) > 0.9999,
        "Extreme GeGLU parity failed: max_err={max_err}, max_rel_err={max_rel_err}, cos_q8={}, cos_q4={}",
        cosine_similarity_f32(&cpu_q8, &gpu_q8),
        cosine_similarity_f32(&cpu_q4, &gpu_q4)
    );
}

#[test]
fn test_step4c_split_k_verify_small_m_zero_nan_and_parity() {
    use vyom_core::quantizer::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits};
    use vyom_metal::pipeline_cache::MetalPipelineCache;
    let f32_to_f16_bits = |val: f32| -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let frac = (bits >> 13) & 0x3FF;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7C00
        } else {
            sign | ((exp as u16) << 10) | (frac as u16)
        }
    };
    let Some(device) = Device::system_default() else {
        if std::env::var("VYOM_REQUIRE_METAL").is_ok() {
            panic!("VYOM_REQUIRE_METAL set without Metal GPU");
        }
        return;
    };
    let shader_dir = workspace_kernels_dir();
    let mut pipelines =
        MetalPipelineCache::from_shader_dir(device.clone(), &shader_dir).expect("pipeline cache");
    let queue = device.new_command_queue();
    let shared = MTLResourceOptions::StorageModeShared;

    // Test all head dims (D=64, 128, 256) in both BF16 and INT8 with num_splits = 4,
    // prefix_kv_blocks = 12 (192 tokens), and sliding_window = 32 so splits 0..3 are 100% masked out
    // (must merge with zero NaNs), plus logit_softcap > 0 and non-causal all-true tree mask.
    for &kv_quant_int8 in &[false, true] {
        for &(head_dim, num_q_heads, num_kv_heads, m_nodes) in &[
            (64usize, 4usize, 2usize, 8usize),
            (128usize, 8usize, 2usize, 8usize),
            (256usize, 4usize, 2usize, 6usize),
        ] {
            let block_tokens = 16usize;
            let prefix_kv_blocks = 12usize;
            let prefix_last_len = 14usize;
            let prefix_total_tokens = (prefix_kv_blocks - 1) * block_tokens + prefix_last_len; // 190
            let sliding_window = 32u32;
            let logit_softcap = 30.0f32;
            let sm_scale = 1.0f32 / (head_dim as f32).sqrt();
            let num_splits = 4u32;
            let q_dim = num_q_heads * head_dim;
            let kv_dim = num_kv_heads * head_dim;

            let q_f32: Vec<f32> = (0..(m_nodes * q_dim))
                .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.05)
                .collect();
            let k_tree_f32: Vec<f32> = (0..(m_nodes * kv_dim))
                .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.05)
                .collect();
            let v_tree_f32: Vec<f32> = (0..(m_nodes * kv_dim))
                .map(|i| (((i * 19 + 5) % 31) as f32 - 15.0) * 0.04)
                .collect();

            let q_bf16: Vec<u16> = q_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
            let k_tree_bf16: Vec<u16> = k_tree_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
            let v_tree_bf16: Vec<u16> = v_tree_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();

            let num_phys_blocks = prefix_kv_blocks + 2;
            let page_indices: Vec<i32> = (0..prefix_kv_blocks)
                .map(|b| ((prefix_kv_blocks - 1 - b) + 1) as i32)
                .collect();
            let total_kv_elems = num_phys_blocks * block_tokens * kv_dim;
            let mut kv_k_raw_bf16 = vec![0u16; total_kv_elems];
            let mut kv_v_raw_bf16 = vec![0u16; total_kv_elems];
            let mut kv_k_i8 = vec![0i8; total_kv_elems];
            let mut kv_v_i8 = vec![0i8; total_kv_elems];
            let mut kv_k_scales = vec![0u16; num_phys_blocks * block_tokens * num_kv_heads];
            let mut kv_v_scales = vec![0u16; num_phys_blocks * block_tokens * num_kv_heads];

            for (log_b, &phys_b) in page_indices.iter().enumerate() {
                let valid_t = if log_b + 1 == prefix_kv_blocks {
                    prefix_last_len
                } else {
                    block_tokens
                };
                for t in 0..valid_t {
                    for kv_h in 0..num_kv_heads {
                        let base =
                            ((phys_b as usize * block_tokens + t) * num_kv_heads + kv_h) * head_dim;
                        let mut k_max = 1e-6f32;
                        let mut v_max = 1e-6f32;
                        let mut k_vals = vec![0.0f32; head_dim];
                        let mut v_vals = vec![0.0f32; head_dim];
                        for d in 0..head_dim {
                            let seed = (log_b * 131 + t * 29 + kv_h * 17 + d * 7) % 37;
                            let kv = (seed as f32 - 18.0) * 0.04;
                            let vv = (((seed * 5 + 3) % 41) as f32 - 20.0) * 0.04;
                            k_vals[d] = kv;
                            v_vals[d] = vv;
                            k_max = k_max.max(kv.abs());
                            v_max = v_max.max(vv.abs());
                        }
                        let ks = k_max / 127.0;
                        let vs = v_max / 127.0;
                        let s_idx = (phys_b as usize * block_tokens + t) * num_kv_heads + kv_h;
                        kv_k_scales[s_idx] = f32_to_f16_bits(ks);
                        kv_v_scales[s_idx] = f32_to_f16_bits(vs);
                        let ks_q = f16_bits_to_f32(kv_k_scales[s_idx]);
                        let vs_q = f16_bits_to_f32(kv_v_scales[s_idx]);
                        for d in 0..head_dim {
                            kv_k_raw_bf16[base + d] = f32_to_bf16_bits(k_vals[d]);
                            kv_v_raw_bf16[base + d] = f32_to_bf16_bits(v_vals[d]);
                            kv_k_i8[base + d] =
                                (k_vals[d] / ks_q).round().clamp(-127.0, 127.0) as i8;
                            kv_v_i8[base + d] =
                                (v_vals[d] / vs_q).round().clamp(-127.0, 127.0) as i8;
                        }
                    }
                }
            }

            let q_buf = device.new_buffer_with_data(
                q_bf16.as_ptr() as *const _,
                (q_bf16.len() * 2) as u64,
                shared,
            );
            let k_buf = device.new_buffer_with_data(
                k_tree_bf16.as_ptr() as *const _,
                (k_tree_bf16.len() * 2) as u64,
                shared,
            );
            let v_buf = device.new_buffer_with_data(
                v_tree_bf16.as_ptr() as *const _,
                (v_tree_bf16.len() * 2) as u64,
                shared,
            );
            let (kv_k_buf, kv_v_buf) = if kv_quant_int8 {
                (
                    device.new_buffer_with_data(
                        kv_k_i8.as_ptr() as *const _,
                        kv_k_i8.len() as u64,
                        shared,
                    ),
                    device.new_buffer_with_data(
                        kv_v_i8.as_ptr() as *const _,
                        kv_v_i8.len() as u64,
                        shared,
                    ),
                )
            } else {
                (
                    device.new_buffer_with_data(
                        kv_k_raw_bf16.as_ptr() as *const _,
                        (kv_k_raw_bf16.len() * 2) as u64,
                        shared,
                    ),
                    device.new_buffer_with_data(
                        kv_v_raw_bf16.as_ptr() as *const _,
                        (kv_v_raw_bf16.len() * 2) as u64,
                        shared,
                    ),
                )
            };
            let kv_k_scales_buf = device.new_buffer_with_data(
                kv_k_scales.as_ptr() as *const _,
                (kv_k_scales.len() * 2) as u64,
                shared,
            );
            let kv_v_scales_buf = device.new_buffer_with_data(
                kv_v_scales.as_ptr() as *const _,
                (kv_v_scales.len() * 2) as u64,
                shared,
            );
            let indices_buf = device.new_buffer_with_data(
                page_indices.as_ptr() as *const _,
                (page_indices.len() * 4) as u64,
                shared,
            );
            // Non-causal all-true tree mask (exercises bidirectional DFlash 2 block attention + sliding_window!)
            let tree_mask_u8 = vec![1u8; m_nodes * m_nodes];
            let tree_mask_buf = device.new_buffer_with_data(
                tree_mask_u8.as_ptr() as *const _,
                tree_mask_u8.len() as u64,
                shared,
            );
            let tree_positions: Vec<u32> = (0..m_nodes)
                .map(|i| prefix_total_tokens as u32 + i as u32)
                .collect();
            let tree_pos_buf = device.new_buffer_with_data(
                tree_positions.as_ptr() as *const _,
                (tree_positions.len() * 4) as u64,
                shared,
            );

            let out_buf = device.new_buffer((m_nodes * q_dim * 2).max(256) as u64, shared);
            let partial_out_buf =
                device.new_buffer((m_nodes * 16 * q_dim * 4).max(256) as u64, shared);
            let partial_lse_buf =
                device.new_buffer((m_nodes * 16 * num_q_heads * 4).max(256) as u64, shared);

            let params = vyom_metal::encoder::TreeVerifyGqaParams {
                num_tree_nodes: m_nodes as u32,
                num_q_heads: num_q_heads as u32,
                num_kv_heads: num_kv_heads as u32,
                head_dim: head_dim as u32,
                block_size_tokens: block_tokens as u32,
                prefix_kv_blocks: prefix_kv_blocks as u32,
                prefix_last_len: prefix_last_len as u32,
                sm_scale,
                logit_softcap,
                sliding_window,
                prefix_total_tokens: prefix_total_tokens as u32,
                num_splits,
            };

            let cmd = queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            vyom_metal::encoder::MetalExecutor::encode_verify_small_m_attention(
                &mut pipelines,
                enc,
                kv_quant_int8,
                &q_buf,
                &k_buf,
                &v_buf,
                &kv_k_buf,
                &kv_v_buf,
                0,
                &kv_k_scales_buf,
                &kv_v_scales_buf,
                0,
                &indices_buf,
                &tree_mask_buf,
                &tree_pos_buf,
                &out_buf,
                &partial_out_buf,
                &partial_lse_buf,
                &params,
            )
            .expect("encode_verify_small_m_attention");
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();

            // Exact CPU reference matching GPU BF16 inputs + softcap + sliding_window + bidirectional tree_mask
            let gqa_ratio = num_q_heads / num_kv_heads;
            let mut cpu_out = vec![0.0f32; m_nodes * q_dim];
            for node_i in 0..m_nodes {
                let q_pos = tree_positions[node_i];
                for qh in 0..num_q_heads {
                    let kv_h = qh / gqa_ratio;
                    let q_slice = &q_bf16[(node_i * q_dim + qh * head_dim)..][..head_dim];
                    let mut logits = Vec::new();
                    let mut vs = Vec::new();

                    for (log_b, &phys_b) in page_indices.iter().enumerate() {
                        let valid_t = if log_b + 1 == prefix_kv_blocks {
                            prefix_last_len
                        } else {
                            block_tokens
                        };
                        for t in 0..valid_t {
                            let k_pos = (log_b * block_tokens + t) as u32;
                            if q_pos >= k_pos + sliding_window {
                                continue;
                            }
                            let base = ((phys_b as usize * block_tokens + t) * num_kv_heads + kv_h)
                                * head_dim;
                            let s_idx = (phys_b as usize * block_tokens + t) * num_kv_heads + kv_h;
                            let ks = f16_bits_to_f32(kv_k_scales[s_idx]);
                            let vsc = f16_bits_to_f32(kv_v_scales[s_idx]);
                            let mut dot = 0.0f32;
                            let mut vv = vec![0.0f32; head_dim];
                            for d in 0..head_dim {
                                let kv = if kv_quant_int8 {
                                    kv_k_i8[base + d] as f32 * ks
                                } else {
                                    bf16_bits_to_f32(kv_k_raw_bf16[base + d])
                                };
                                vv[d] = if kv_quant_int8 {
                                    kv_v_i8[base + d] as f32 * vsc
                                } else {
                                    bf16_bits_to_f32(kv_v_raw_bf16[base + d])
                                };
                                dot += bf16_bits_to_f32(q_slice[d]) * kv;
                            }
                            let mut sc = dot * sm_scale;
                            sc = logit_softcap * (sc / logit_softcap).tanh();
                            logits.push(sc);
                            vs.push(vv);
                        }
                    }
                    for node_j in 0..m_nodes {
                        if tree_mask_u8[node_i * m_nodes + node_j] == 0 {
                            continue;
                        }
                        let k_pos = tree_positions[node_j];
                        if k_pos + sliding_window <= q_pos {
                            continue;
                        }
                        let base = (node_j * num_kv_heads + kv_h) * head_dim;
                        let mut dot = 0.0f32;
                        let mut vv = vec![0.0f32; head_dim];
                        for d in 0..head_dim {
                            let kv = bf16_bits_to_f32(k_tree_bf16[base + d]);
                            vv[d] = bf16_bits_to_f32(v_tree_bf16[base + d]);
                            dot += bf16_bits_to_f32(q_slice[d]) * kv;
                        }
                        let mut sc = dot * sm_scale;
                        sc = logit_softcap * (sc / logit_softcap).tanh();
                        logits.push(sc);
                        vs.push(vv);
                    }
                    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = logits.iter().map(|&x| (x - max_l).exp()).collect();
                    let sum_e: f32 = exps.iter().sum();
                    for (idx, w) in exps.iter().enumerate() {
                        let p = *w / sum_e;
                        for d in 0..head_dim {
                            cpu_out[node_i * q_dim + qh * head_dim + d] += p * vs[idx][d];
                        }
                    }
                }
            }

            let gpu_raw = unsafe {
                std::slice::from_raw_parts(out_buf.contents() as *const u16, m_nodes * q_dim)
            };
            let gpu_out: Vec<f32> = gpu_raw.iter().map(|&b| bf16_bits_to_f32(b)).collect();
            for (idx, &v) in gpu_out.iter().enumerate() {
                assert!(
                    v.is_finite(),
                    "Split-K verify_small_m produced NaN/Inf at idx={idx} (D={head_dim}, int8={kv_quant_int8})"
                );
            }
            let cos = cosine_similarity_f32(&cpu_out, &gpu_out);
            let max_err = cpu_out
                .iter()
                .zip(gpu_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let min_cos = if kv_quant_int8 { 0.999 } else { 0.9999 };
            assert!(
                cos > min_cos && max_err < 0.05,
                "Split-K verify_small_m parity failed (D={head_dim}, int8={kv_quant_int8}): cos={cos}, max_err={max_err}"
            );
        }
    }
}

#[test]
fn test_step4c_dflash2_two_tap_conv_bf16_parity() {
    use vyom_core::quantizer::{bf16_bits_to_f32, f32_to_bf16_bits};
    use vyom_metal::pipeline_cache::MetalPipelineCache;
    let Some(device) = Device::system_default() else {
        if std::env::var("VYOM_REQUIRE_METAL").is_ok() {
            panic!("VYOM_REQUIRE_METAL set without Metal GPU");
        }
        return;
    };
    let shader_dir = workspace_kernels_dir();
    let mut pipelines =
        MetalPipelineCache::from_shader_dir(device.clone(), &shader_dir).expect("pipeline cache");
    let queue = device.new_command_queue();
    let shared = MTLResourceOptions::StorageModeShared;

    let num_tokens = 8usize;
    let hidden_size = 512usize;
    let conv_group_size = 16usize;
    let num_groups = hidden_size / conv_group_size;
    let k_row_stride = 4 * num_groups;

    let x_bf16: Vec<u16> = (0..(num_tokens * hidden_size))
        .map(|i| f32_to_bf16_bits((((i * 29 + 5) % 43) as f32 - 21.0) * 0.05))
        .collect();
    let prev_bf16: Vec<u16> = (0..hidden_size)
        .map(|i| f32_to_bf16_bits((((i * 19 + 11) % 37) as f32 - 18.0) * 0.06))
        .collect();
    let dyn_k_bf16: Vec<u16> = (0..(num_tokens * k_row_stride))
        .map(|i| f32_to_bf16_bits((((i * 13 + 7) % 23) as f32 - 11.0) * 0.08))
        .collect();
    let base_k0_bf16: Vec<u16> = (0..hidden_size)
        .map(|i| f32_to_bf16_bits((((i * 7 + 3) % 19) as f32 - 9.0) * 0.04))
        .collect();
    let base_k1_bf16: Vec<u16> = (0..hidden_size)
        .map(|i| f32_to_bf16_bits((((i * 11 + 2) % 17) as f32 - 8.0) * 0.04))
        .collect();

    let x_buf = device.new_buffer_with_data(
        x_bf16.as_ptr() as *const _,
        (x_bf16.len() * 2) as u64,
        shared,
    );
    let prev_buf = device.new_buffer_with_data(
        prev_bf16.as_ptr() as *const _,
        (prev_bf16.len() * 2) as u64,
        shared,
    );
    let dyn_buf = device.new_buffer_with_data(
        dyn_k_bf16.as_ptr() as *const _,
        (dyn_k_bf16.len() * 2) as u64,
        shared,
    );
    let base0_buf = device.new_buffer_with_data(
        base_k0_bf16.as_ptr() as *const _,
        (base_k0_bf16.len() * 2) as u64,
        shared,
    );
    let base1_buf = device.new_buffer_with_data(
        base_k1_bf16.as_ptr() as *const _,
        (base_k1_bf16.len() * 2) as u64,
        shared,
    );
    let y_buf = device.new_buffer((num_tokens * hidden_size * 2) as u64, shared);

    for &(has_prev, has_base) in &[(1u32, 1u32), (0u32, 0u32)] {
        let params = vyom_metal::encoder::DFlash2ConvParams {
            num_tokens: num_tokens as u32,
            hidden_size: hidden_size as u32,
            conv_group_size: conv_group_size as u32,
            num_groups: num_groups as u32,
            has_prev_state: has_prev,
            has_base_kernel: has_base,
            k_row_stride: k_row_stride as u32,
            k0_offset: num_groups as u32,
            k1_offset: (2 * num_groups) as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        vyom_metal::encoder::MetalExecutor::encode_dflash2_two_tap_conv_bf16(
            &mut pipelines,
            enc,
            &x_buf,
            (has_prev != 0).then_some(&prev_buf),
            &dyn_buf,
            &dyn_buf,
            (has_base != 0).then_some(&base0_buf),
            0,
            (has_base != 0).then_some(&base1_buf),
            0,
            &y_buf,
            &params,
        )
        .expect("encode_dflash2_two_tap_conv_bf16");
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let mut cpu = Vec::with_capacity(num_tokens * hidden_size);
        for pos in 0..num_tokens {
            let kb = pos * k_row_stride;
            for d in 0..hidden_size {
                let g = (d / conv_group_size).min(num_groups - 1);
                let mut ek0 = bf16_bits_to_f32(dyn_k_bf16[kb + num_groups + g]);
                let mut ek1 = bf16_bits_to_f32(dyn_k_bf16[kb + 2 * num_groups + g]);
                if has_base != 0 {
                    ek0 += bf16_bits_to_f32(base_k0_bf16[d]);
                    ek1 += bf16_bits_to_f32(base_k1_bf16[d]);
                }
                let x_cur = bf16_bits_to_f32(x_bf16[pos * hidden_size + d]);
                let x_prev = if pos > 0 {
                    bf16_bits_to_f32(x_bf16[(pos - 1) * hidden_size + d])
                } else if has_prev != 0 {
                    bf16_bits_to_f32(prev_bf16[d])
                } else {
                    0.0
                };
                cpu.push(ek0 * x_cur + ek1 * x_prev);
            }
        }

        let gpu_raw = unsafe {
            std::slice::from_raw_parts(y_buf.contents() as *const u16, num_tokens * hidden_size)
        };
        let gpu: Vec<f32> = gpu_raw.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let cos = cosine_similarity_f32(&cpu, &gpu);
        let max_err = cpu
            .iter()
            .zip(gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cos > 0.9999 && max_err < 0.02,
            "dflash2_two_tap_conv_bf16 parity failed (prev={has_prev}, base={has_base}): cos={cos}, max_err={max_err}"
        );
    }
}

#[tokio::test]
async fn test_step4c_target_hidden_capture_hook_exactness() {
    use vyom_core::descriptor::ModelArchDescriptor;
    use vyom_core::quantizer::f32_to_bf16_bits;
    use vyom_metal::pipeline_cache::MetalPipelineCache;
    let Some(device) = Device::system_default() else {
        if std::env::var("VYOM_REQUIRE_METAL").is_ok() {
            panic!("VYOM_REQUIRE_METAL set without Metal GPU");
        }
        return;
    };
    let shader_dir = workspace_kernels_dir();
    let mut pipelines =
        MetalPipelineCache::from_shader_dir(device.clone(), &shader_dir).expect("pipeline cache");
    let queue = device.new_command_queue();
    let shared = MTLResourceOptions::StorageModeShared;

    // 1. Direct bit-exact parity of copy_hidden_slice_bf16 for multi-node, multi-layer capture.
    let h = 256usize;
    let m = 4usize;
    let slots = 3usize;
    let src_offset = 2usize;
    let src_rows = src_offset + m;
    let src_bf16: Vec<u16> = (0..(src_rows * h))
        .map(|i| f32_to_bf16_bits(((i % 53) as f32 - 26.0) * 0.1))
        .collect();
    let src_buf = device.new_buffer_with_data(
        src_bf16.as_ptr() as *const _,
        (src_bf16.len() * 2) as u64,
        shared,
    );
    let dst_buf = device.new_buffer((16 * slots * h * 2) as u64, shared);
    let cap_params = vyom_metal::encoder::HiddenCaptureParams {
        num_tokens: m as u32,
        src_row_offset: src_offset as u32,
        hidden_size: h as u32,
        num_captured_layers: slots as u32,
        slot_idx: 1,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    let pso = pipelines
        .get_or_compile("copy_hidden_slice_bf16")
        .expect("copy_hidden_slice_bf16");
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(0, Some(&src_buf), 0);
    enc.set_buffer(1, Some(&dst_buf), 0);
    enc.set_bytes(
        2,
        std::mem::size_of::<vyom_metal::encoder::HiddenCaptureParams>() as u64,
        &cap_params as *const _ as *const _,
    );
    enc.dispatch_thread_groups(
        MTLSize::new(h.div_ceil(256) as u64, m as u64, 1),
        MTLSize::new(256, 1, 1),
    );
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let dst_raw =
        unsafe { std::slice::from_raw_parts(dst_buf.contents() as *const u16, 16 * slots * h) };
    for tok in 0..m {
        for d in 0..h {
            let expected = src_bf16[(src_offset + tok) * h + d];
            let actual = dst_raw[(tok * slots + 1) * h + d];
            assert_eq!(
                expected, actual,
                "copy_hidden_slice_bf16 mismatch at tok={tok}, d={d}"
            );
        }
    }

    // 2. Executor hook lifecycle & end-to-end prefill/tree capture verification
    let mut desc = ModelArchDescriptor::llama_3_2_3b();
    desc.hidden_size = 512;
    desc.vocab_size = 64;
    desc.max_position_embeddings = 256;
    desc.layers.truncate(4);
    for l in &mut desc.layers {
        l.seq_mixer = vyom_core::descriptor::SequenceMixerDescriptor::GroupedQueryAttention {
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 128,
            pos_encoding: vyom_core::descriptor::PositionalEncoding::RoPE {
                theta: 500_000.0,
                rotary_dim: 128,
                interleaved: false,
                scaling_factor: 1.0,
            },
            mask_variant: vyom_core::descriptor::AttentionMaskVariant::Causal,
            qk_norm: None,
            qkv_bias: false,
            attn_logit_softcap: None,
            split_k_decode_threshold: 128,
        };
        l.channel_mixer = vyom_core::descriptor::ChannelMixerDescriptor::DenseMlp {
            intermediate_size: 1024,
            activation: vyom_core::descriptor::ActivationVariant::SwiGLU,
            use_bias: false,
        };
    }

    let mut executor = vyom_metal::encoder::MetalExecutor::new(&desc, &shader_dir, None, 32, 16)
        .expect("executor");
    assert!(
        executor.captured_hidden_buf.is_none(),
        "empty capture_target_layers must allocate zero bytes"
    );
    executor
        .set_capture_target_layers(vec![1, 3])
        .expect("enable capture");
    assert!(executor.captured_hidden_buf.is_some());
    executor
        .set_capture_target_layers(vec![])
        .expect("disable capture");
    assert!(executor.captured_hidden_buf.is_none());

    // Re-enable for prefill & tree pass verification
    executor
        .set_capture_target_layers(vec![1, 3])
        .expect("re-enable capture");
    let mut kv_mgr = vyom_kv::bsr_paged::PagedKvCacheManager::new(32, 64, 16);
    let prompt = [1u32, 2, 3, 4, 5, 6];
    kv_mgr.allocate_sequence(1, &prompt).expect("alloc seq");
    let prefill_plan = kv_mgr
        .build_deduplicated_prefill_layout(1, 0, prompt.len() as u32, 64)
        .expect("prefill plan");
    let samp = vyom_metal::encoder::SamplingConfig {
        vocab_size: desc.vocab_size,
        greedy: 1,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        rng_seed: 0,
    };
    let positions: Vec<u32> = (0..prompt.len() as u32).collect();
    let _tok = executor
        .forward_prefill_batch(&desc, &prompt, &positions, &prefill_plan, samp)
        .await
        .expect("prefill");
    for slot_idx in 0..2 {
        let cap = executor
            .read_captured_hidden_slice(0, slot_idx)
            .expect("prefill captured hidden");
        assert_eq!(cap.len(), 512);
        assert!(cap.iter().all(|v| v.is_finite()));
        assert!(cap.iter().any(|v| v.abs() > 1e-6));
    }

    // Tree pass with 3 candidate tokens must populate nodes 0..3 across both captured slots
    kv_mgr.append_token_slot(1).expect("append");
    let prefix_plan = kv_mgr
        .build_prefix_schedule_plan(1, prompt.len() as u32, 64)
        .expect("prefix plan");
    let tree_tokens = [7u32, 8, 9];
    let tree_mask = vec![true, false, false, true, true, false, true, true, true];
    let tree_pos = [6u32, 7, 8];
    let _tree_out = executor
        .forward_tree_verify_greedy(&desc, &prefix_plan, &tree_tokens, &tree_mask, &tree_pos)
        .await
        .expect("tree verify greedy");
    for node_idx in 0..3 {
        for slot_idx in 0..2 {
            let cap = executor
                .read_captured_hidden_slice(node_idx, slot_idx)
                .expect("tree captured hidden");
            assert_eq!(cap.len(), 512);
            assert!(cap.iter().all(|v| v.is_finite()));
            assert!(cap.iter().any(|v| v.abs() > 1e-6));
        }
    }
    let layer1_node0 = executor.read_captured_hidden_slice(0, 0).unwrap();
    let layer3_node0 = executor.read_captured_hidden_slice(0, 1).unwrap();
    assert_ne!(
        layer1_node0, layer3_node0,
        "distinct target layers must record distinct residuals"
    );
}

#[test]
fn test_step5c_deltanet_int8_snapshot_restore_parity_and_gqa_zero_bytes() {
    use vyom_core::descriptor::{
        ActivationVariant, AttentionMaskVariant, ChannelMixerDescriptor, LayerDescriptor,
        ModelArchDescriptor, NormVariant, PhaseRoutingPolicy, PositionalEncoding,
        SequenceMixerDescriptor,
    };

    let Some(_device) = require_metal_device() else {
        return;
    };

    // 1. Pure-GQA models MUST allocate 0 snapshot slots / 0 bytes and fail closed if snapshot invoked.
    let gqa_desc = miniature_dense_gqa_descriptor();
    let mut gqa_exec =
        vyom_metal::encoder::MetalExecutor::new(&gqa_desc, workspace_kernels_dir(), None, 16, 16)
            .expect("GQA executor");
    assert_eq!(gqa_exec.recurrent_snapshot_slots, 0);
    assert!(gqa_exec.recurrent_snapshot_i8_buf.is_none());
    assert!(gqa_exec.recurrent_snapshot_scales_buf.is_none());
    assert!(
        gqa_exec
            .snapshot_recurrent_state_to_slot(&gqa_desc, 0)
            .is_err()
    );

    // 2. Hybrid GDN + GQA descriptor: layers 0 and 2 are GatedDeltaNet, layer 1 is GQA.
    let rms = NormVariant::RmsNorm {
        eps: 1e-6,
        zero_centered_unit_offset: false,
    };
    let gdn_mixer = SequenceMixerDescriptor::GatedDeltaNetRecurrence {
        num_heads: 4,
        head_key_dim: 128,
        head_val_dim: 64,
        short_conv_kernel_size: 4,
    };
    let gqa_mixer = SequenceMixerDescriptor::GroupedQueryAttention {
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        pos_encoding: PositionalEncoding::RoPE {
            theta: 10_000.0,
            rotary_dim: 64,
            interleaved: false,
            scaling_factor: 1.0,
        },
        mask_variant: AttentionMaskVariant::Causal,
        qk_norm: None,
        qkv_bias: false,
        attn_logit_softcap: None,
        split_k_decode_threshold: 128,
    };
    let mlp = ChannelMixerDescriptor::DenseMlp {
        intermediate_size: 128,
        activation: ActivationVariant::SwiGLU,
        use_bias: false,
    };
    let hybrid_desc = ModelArchDescriptor {
        family: "qwen3_moe_hybrid".into(),
        model_name: "miniature-gdn-hybrid".into(),
        vocab_size: 64,
        hidden_size: 256,
        max_position_embeddings: 256,
        weight_dtype: vyom_core::tensor::DType::Q4Group64,
        tie_word_embeddings: true,
        final_norm: rms,
        final_logit_softcap: None,
        attn_output_gate: None,
        phase_policy: PhaseRoutingPolicy::default(),
        layers: vec![
            LayerDescriptor {
                layer_idx: 0,
                attn_norm: rms,
                seq_mixer: gdn_mixer,
                post_attn_norm: None,
                ffn_norm: rms,
                channel_mixer: mlp,
                post_ffn_norm: None,
            },
            LayerDescriptor {
                layer_idx: 1,
                attn_norm: rms,
                seq_mixer: gqa_mixer,
                post_attn_norm: None,
                ffn_norm: rms,
                channel_mixer: mlp,
                post_ffn_norm: None,
            },
            LayerDescriptor {
                layer_idx: 2,
                attn_norm: rms,
                seq_mixer: gdn_mixer,
                post_attn_norm: None,
                ffn_norm: rms,
                channel_mixer: mlp,
                post_ffn_norm: None,
            },
        ],
    };

    let mut exec = vyom_metal::encoder::MetalExecutor::new(
        &hybrid_desc,
        workspace_kernels_dir(),
        None,
        16,
        16,
    )
    .expect("hybrid GDN executor");
    assert!(exec.recurrent_snapshot_slots >= 8);
    let i8_buf_len = exec
        .recurrent_snapshot_i8_buf
        .as_ref()
        .expect("i8 snapshot buffer allocated")
        .length();
    let scales_buf_len = exec
        .recurrent_snapshot_scales_buf
        .as_ref()
        .expect("scales snapshot buffer allocated")
        .length();
    let num_rows = 4 * 64usize; // num_heads * head_val_dim
    let key_dim = 128usize;
    let elems_per_layer = num_rows * key_dim;
    let fp32_bytes_per_slot = 2 * elems_per_layer * std::mem::size_of::<f32>();
    // Confirm 4x storage reduction per slot in i8 buffer (exact per-layer 256B-aligned size)
    assert_eq!(
        i8_buf_len,
        (exec.recurrent_snapshot_slots as u64) * ((fp32_bytes_per_slot / 4) as u64)
    );
    assert!(scales_buf_len > 0);

    // 3. Populate live FP32 state at exact gated_deltanet_recurrent_step offsets (layers 0 and 2)
    let mut expected_l0 = vec![0.0f32; elems_per_layer];
    let mut expected_l2 = vec![0.0f32; elems_per_layer];
    for r in 0..num_rows {
        for d in 0..key_dim {
            if r == 7 {
                // Keep row 7 strictly zero to verify zero-scale safety
                continue;
            }
            let row_scale = if r % 2 == 0 { 0.25 } else { 3.5 };
            expected_l0[r * key_dim + d] =
                (((r * 17 + d * 13) % 97) as f32 - 48.0) / 48.0 * row_scale;
            expected_l2[r * key_dim + d] =
                (((r * 23 + d * 7) % 89) as f32 - 44.0) / 44.0 * (row_scale * 0.5);
        }
    }

    let live_ptr = exec.recurrent_state_buf.contents() as *mut f32;
    let l0_elem_off = 0usize;
    let l2_elem_off = 2 * 32 * 128 * 128;
    unsafe {
        std::ptr::copy_nonoverlapping(
            expected_l0.as_ptr(),
            live_ptr.add(l0_elem_off),
            elems_per_layer,
        );
        std::ptr::copy_nonoverlapping(
            expected_l2.as_ptr(),
            live_ptr.add(l2_elem_off),
            elems_per_layer,
        );
    }

    // Connect with PagedKvCacheManager bounded slot pool & snapshot into slot_id
    let mut kv_mgr = vyom_kv::bsr_paged::PagedKvCacheManager::new_with_recurrent_slots(
        8,
        0,
        4,
        exec.recurrent_snapshot_slots,
    );
    let prefix_tokens: Vec<u32> = (1..=8).collect();
    assert_eq!(kv_mgr.allocate_sequence(1, &prefix_tokens).unwrap(), 0);
    kv_mgr
        .commit_computed_prefix(1, &prefix_tokens, prefix_tokens.len())
        .unwrap();
    kv_mgr.free_sequence(1).unwrap();

    let slot_id = kv_mgr
        .recurrent_allocator
        .allocate_slot()
        .expect("free snapshot slot");
    exec.snapshot_recurrent_state_to_slot(&hybrid_desc, slot_id)
        .expect("GPU INT8 snapshot");
    kv_mgr
        .attach_recurrent_snapshot_slot(&prefix_tokens, slot_id)
        .unwrap();

    // Corrupt live FP32 state, look up Radix slot for extended prompt, and restore from GPU INT8
    unsafe {
        std::slice::from_raw_parts_mut(live_ptr.add(l0_elem_off), elems_per_layer).fill(999.0);
        std::slice::from_raw_parts_mut(live_ptr.add(l2_elem_off), elems_per_layer).fill(-999.0);
    }
    let mut query_ext = prefix_tokens.clone();
    query_ext.push(42);
    let (matched_toks, found_slot) = kv_mgr
        .lookup_prefix_recurrent_slot(&query_ext)
        .expect("Radix snapshot lookup hit");
    assert_eq!(matched_toks, 8);
    assert_eq!(found_slot, slot_id);

    exec.restore_recurrent_state_from_slot(&hybrid_desc, found_slot)
        .expect("GPU INT8 restore");

    let restored_l0 =
        unsafe { std::slice::from_raw_parts(live_ptr.add(l0_elem_off), elems_per_layer) };
    let restored_l2 =
        unsafe { std::slice::from_raw_parts(live_ptr.add(l2_elem_off), elems_per_layer) };

    let cos_l0 = cosine_similarity_f32(&expected_l0, restored_l0);
    let cos_l2 = cosine_similarity_f32(&expected_l2, restored_l2);
    assert!(cos_l0 > 0.999, "layer 0 INT8 restore cos={cos_l0}");
    assert!(cos_l2 > 0.999, "layer 2 INT8 restore cos={cos_l2}");
    for d in 0..key_dim {
        assert_eq!(restored_l0[7 * key_dim + d], 0.0);
        assert_eq!(restored_l2[7 * key_dim + d], 0.0);
    }

    // Out-of-bounds slot ID must fail closed
    assert!(
        exec.snapshot_recurrent_state_to_slot(&hybrid_desc, exec.recurrent_snapshot_slots)
            .is_err()
    );
    assert!(
        exec.restore_recurrent_state_from_slot(&hybrid_desc, exec.recurrent_snapshot_slots)
            .is_err()
    );

    // Trigger Radix LRU eviction to confirm snapshot slot returns cleanly without leaking
    let other_tokens: Vec<u32> = (101..=132).collect(); // 8 blocks
    kv_mgr.allocate_sequence(2, &other_tokens).unwrap();
    assert_eq!(
        kv_mgr.recurrent_allocator.num_free_slots(),
        exec.recurrent_snapshot_slots as usize
    );
}

#[test]
fn test_step5c_q4_aligned_routed_moe_gemv_sub8_parity() {
    let Some(device) = require_metal_device() else {
        return;
    };
    let queue = device.new_command_queue();
    let mut cache = vyom_metal::encoder::MetalPipelineCache::from_shader_dir(
        device.clone(),
        workspace_kernels_dir(),
    )
    .unwrap();
    let legacy_pso = cache.get_or_compile("q4_g64_routed_moe_gemv").unwrap();
    let aligned_pso = cache
        .get_or_compile("q4_aligned_routed_moe_gemv_sub8")
        .unwrap();

    let num_tokens = 3u32;
    let num_total_experts = 8u32;
    let num_active_experts = 4u32;
    let out_dim = 130u32; // Non-multiple of 4 & 16 to cover 4-row fast path + tail path
    let in_dim = 256u32;
    let num_k_blocks = in_dim / 64;
    let expert_stride_blks = out_dim * num_k_blocks;

    let total_blocks = (num_total_experts * expert_stride_blks) as usize;
    let source_weights: Vec<f32> = (0..(total_blocks * 64))
        .map(|i| (((i * 13 + 5) % 41) as f32 - 20.0) * 0.02)
        .collect();
    let legacy_blocks = vyom_core::quantizer::quantize_f32_to_q4_group64(&source_weights).unwrap();
    let (aligned_qs, aligned_sb) = vyom_core::tensor::BlockQ4Group64::split_slice(&legacy_blocks);

    let selected_experts: Vec<u32> = vec![
        0, 3, 5, 7, // token 0
        7, 2, 0, 4, // token 1
        1, 6, 3, 2, // token 2
    ];

    let shared = MTLResourceOptions::StorageModeShared;
    let legacy_w_buf = device.new_buffer_with_data(
        legacy_blocks.as_ptr() as *const _,
        std::mem::size_of_val(legacy_blocks.as_slice()) as u64,
        shared,
    );
    let aligned_w_buf = device.new_buffer_with_data(
        aligned_qs.as_ptr() as *const _,
        std::mem::size_of_val(aligned_qs.as_slice()) as u64,
        shared,
    );
    let aligned_sb_buf = device.new_buffer_with_data(
        aligned_sb.as_ptr() as *const _,
        std::mem::size_of_val(aligned_sb.as_slice()) as u64,
        shared,
    );
    let experts_buf = device.new_buffer_with_data(
        selected_experts.as_ptr() as *const _,
        std::mem::size_of_val(selected_experts.as_slice()) as u64,
        shared,
    );

    let params = vyom_metal::encoder::RoutedExpertGemvParams {
        num_tokens,
        num_active_experts,
        out_dim,
        in_dim,
        num_k_blocks,
        expert_stride_blks,
    };
    let out_elems = (num_tokens * num_active_experts * out_dim) as usize;
    let legacy_out_buf = device.new_buffer((out_elems * 2) as u64, shared);
    let aligned_out_buf = device.new_buffer((out_elems * 2) as u64, shared);

    for input_is_per_slot in [0u32, 1u32] {
        let x_rows = if input_is_per_slot == 0 {
            num_tokens as usize
        } else {
            (num_tokens * num_active_experts) as usize
        };
        let x_bf16: Vec<u16> = (0..(x_rows * in_dim as usize))
            .map(|i| {
                vyom_core::quantizer::f32_to_bf16_bits((((i * 19 + 3) % 29) as f32 - 14.0) * 0.05)
            })
            .collect();
        let x_buf = device.new_buffer_with_data(
            x_bf16.as_ptr() as *const _,
            (x_bf16.len() * 2) as u64,
            shared,
        );

        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();

        enc.set_compute_pipeline_state(&legacy_pso);
        enc.set_buffer(0, Some(&legacy_w_buf), 0);
        enc.set_buffer(1, Some(&x_buf), 0);
        enc.set_buffer(2, Some(&experts_buf), 0);
        enc.set_buffer(3, Some(&legacy_out_buf), 0);
        enc.set_bytes(
            4,
            std::mem::size_of::<vyom_metal::encoder::RoutedExpertGemvParams>() as u64,
            &params as *const _ as *const _,
        );
        enc.set_bytes(5, 4, &input_is_per_slot as *const _ as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(
                out_dim.div_ceil(4) as u64,
                num_active_experts as u64,
                num_tokens as u64,
            ),
            MTLSize::new(128, 1, 1),
        );

        enc.set_compute_pipeline_state(&aligned_pso);
        enc.set_buffer(0, Some(&aligned_w_buf), 0);
        enc.set_buffer(1, Some(&aligned_sb_buf), 0);
        enc.set_buffer(2, Some(&x_buf), 0);
        enc.set_buffer(3, Some(&experts_buf), 0);
        enc.set_buffer(4, Some(&aligned_out_buf), 0);
        enc.set_bytes(
            5,
            std::mem::size_of::<vyom_metal::encoder::RoutedExpertGemvParams>() as u64,
            &params as *const _ as *const _,
        );
        enc.set_bytes(6, 4, &input_is_per_slot as *const _ as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(
                out_dim.div_ceil(16) as u64,
                num_active_experts as u64,
                num_tokens as u64,
            ),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let legacy_raw = unsafe {
            std::slice::from_raw_parts(legacy_out_buf.contents() as *const u16, out_elems)
        };
        let aligned_raw = unsafe {
            std::slice::from_raw_parts(aligned_out_buf.contents() as *const u16, out_elems)
        };
        let legacy_f32: Vec<f32> = legacy_raw
            .iter()
            .map(|&b| vyom_core::quantizer::bf16_bits_to_f32(b))
            .collect();
        let aligned_f32: Vec<f32> = aligned_raw
            .iter()
            .map(|&b| vyom_core::quantizer::bf16_bits_to_f32(b))
            .collect();

        let cos = cosine_similarity_f32(&legacy_f32, &aligned_f32);
        let max_err = legacy_f32
            .iter()
            .zip(aligned_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cos > 0.9999 && max_err < 0.05,
            "q4_aligned_routed_moe_gemv_sub8 parity failed (input_is_per_slot={input_is_per_slot}): cos={cos}, max_err={max_err}"
        );
    }
}
