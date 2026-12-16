//! Native Zero-Copy GGUF (v2 / v3) Memory-Mapped Model Loader.
//!
//! Parses GGUF headers, metadata KV pairs, and tensor descriptors directly from
//! `memmap2` without Python or `llama.cpp` dependencies.

use crate::descriptor::{
    ActivationVariant, AttentionMaskVariant, ChannelMixerDescriptor, LayerDescriptor,
    ModelArchDescriptor, NormVariant, PhaseRoutingPolicy, PositionalEncoding,
    SequenceMixerDescriptor,
};
use crate::tensor::DType;
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use thiserror::Error;

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian

#[derive(Error, Debug)]
pub enum GgufError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid GGUF magic bytes (expected 'GGUF')")]
    InvalidMagic,
    #[error("Unsupported GGUF version {0} (expected 2 or 3)")]
    UnsupportedVersion(u32),
    #[error("Unexpected EOF while parsing GGUF at offset {0}")]
    UnexpectedEof(usize),
    #[error("Invalid UTF-8 string in GGUF at offset {0}")]
    InvalidUtf8(usize),
    #[error("Unsupported GGUF metadata value type {0}")]
    UnsupportedValueType(u32),
    #[error("Tensor '{0}' not found in GGUF archive")]
    TensorNotFound(String),
    #[error("Missing or invalid GGUF metadata key '{0}'")]
    MissingMetadata(String),
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    BF16 = 30,
    Unknown(u32),
}

impl From<u32> for GgmlType {
    fn from(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            30 => Self::BF16,
            other => Self::Unknown(other),
        }
    }
}

impl GgmlType {
    /// Returns `(block_elements, block_bytes)` for known GGML quantization layouts.
    pub fn block_layout(self) -> Option<(usize, usize)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 | Self::BF16 => Some((1, 2)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q2K => Some((256, 84)),
            Self::Q3K => Some((256, 110)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub offset: u64,
    pub byte_len: usize,
}

pub struct GgufArchive {
    mmap: Mmap,
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub data_offset: usize,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        if self.pos + n > self.buf.len() {
            return Err(GgufError::UnexpectedEof(self.pos));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, GgufError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16, GgufError> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, GgufError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, GgufError> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, GgufError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64, GgufError> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32, GgufError> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f64(&mut self) -> Result<f64, GgufError> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_string(&mut self) -> Result<String, GgufError> {
        let len = self.read_u64()? as usize;
        let start = self.pos;
        let bytes = self.read_bytes(len)?;
        std::str::from_utf8(bytes)
            .map(ToString::to_string)
            .map_err(|_| GgufError::InvalidUtf8(start))
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufValue, GgufError> {
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_u8()? as i8)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()? as usize;
                let mut arr = Vec::with_capacity(count.min(4096));
                for _ in 0..count {
                    arr.push(self.read_value(elem_type)?);
                }
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => Err(GgufError::UnsupportedValueType(other)),
        }
    }
}

impl GgufArchive {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, GgufError> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let mut cur = Cursor { buf: &mmap, pos: 0 };

        let magic = cur.read_u32()?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::InvalidMagic);
        }
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }

        let tensor_count = cur.read_u64()? as usize;
        let kv_count = cur.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(kv_count.min(1024));
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            let val = cur.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let alignment = match metadata.get("general.alignment") {
            Some(GgufValue::U32(a)) => (*a as usize).max(1),
            Some(GgufValue::U64(a)) => (*a as usize).max(1),
            _ => 32,
        };

        let mut tensors = HashMap::with_capacity(tensor_count.min(4096));
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            let mut num_elems = 1usize;
            for _ in 0..n_dims {
                let d = cur.read_u64()?;
                num_elems = num_elems.saturating_mul(d as usize);
                dims.push(d);
            }
            let ggml_type = GgmlType::from(cur.read_u32()?);
            let offset = cur.read_u64()?;
            let byte_len = ggml_type
                .block_layout()
                .map(|(blk_elems, blk_bytes)| num_elems.div_ceil(blk_elems) * blk_bytes)
                .unwrap_or(0);

            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                    byte_len,
                },
            );
        }

        let data_offset = cur.pos.next_multiple_of(alignment);
        Ok(Self {
            mmap,
            version,
            metadata,
            tensors,
            data_offset,
        })
    }

    /// Returns a zero-copy byte slice for the given tensor in the mmap'd GGUF file.
    pub fn get_tensor_bytes(&self, name: &str) -> Result<&[u8], GgufError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let start = self.data_offset + info.offset as usize;
        let end = start + info.byte_len;
        if end > self.mmap.len() {
            return Err(GgufError::UnexpectedEof(end));
        }
        Ok(&self.mmap[start..end])
    }

    fn meta_str(&self, key: &str) -> Option<&str> {
        match self.metadata.get(key) {
            Some(GgufValue::String(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    fn meta_u32(&self, key: &str) -> Option<u32> {
        match self.metadata.get(key) {
            Some(GgufValue::U32(v)) => Some(*v),
            Some(GgufValue::I32(v)) if *v >= 0 => Some(*v as u32),
            Some(GgufValue::U64(v)) => u32::try_from(*v).ok(),
            Some(GgufValue::I64(v)) if *v >= 0 => u32::try_from(*v as u64).ok(),
            _ => None,
        }
    }

    fn meta_f32(&self, key: &str) -> Option<f32> {
        match self.metadata.get(key) {
            Some(GgufValue::F32(v)) => Some(*v),
            Some(GgufValue::F64(v)) => Some(*v as f32),
            _ => None,
        }
    }

    /// Synthesizes a `ModelArchDescriptor` from GGUF v2/v3 metadata and tensor layouts.
    pub fn to_model_arch_descriptor(&self) -> Result<ModelArchDescriptor, GgufError> {
        let arch = self
            .meta_str("general.architecture")
            .unwrap_or("llama")
            .to_string();
        let model_name = self
            .meta_str("general.name")
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("GGUF-{arch}"));

        let num_layers = self
            .meta_u32(&format!("{arch}.block_count"))
            .ok_or_else(|| GgufError::MissingMetadata(format!("{arch}.block_count")))?;
        let hidden_size = self
            .meta_u32(&format!("{arch}.embedding_length"))
            .ok_or_else(|| GgufError::MissingMetadata(format!("{arch}.embedding_length")))?;
        let num_q_heads = self
            .meta_u32(&format!("{arch}.attention.head_count"))
            .ok_or_else(|| GgufError::MissingMetadata(format!("{arch}.attention.head_count")))?;
        let num_kv_heads = self
            .meta_u32(&format!("{arch}.attention.head_count_kv"))
            .unwrap_or(num_q_heads);
        let head_dim = self
            .meta_u32(&format!("{arch}.attention.key_length"))
            .unwrap_or_else(|| hidden_size / num_q_heads.max(1));
        let intermediate_size = self
            .meta_u32(&format!("{arch}.feed_forward_length"))
            .ok_or_else(|| GgufError::MissingMetadata(format!("{arch}.feed_forward_length")))?;
        let max_position_embeddings = self
            .meta_u32(&format!("{arch}.context_length"))
            .unwrap_or(131_072);
        let rope_theta = self
            .meta_f32(&format!("{arch}.rope.freq_base"))
            .unwrap_or(500_000.0);
        let rotary_dim = self
            .meta_u32(&format!("{arch}.rope.dimension_count"))
            .unwrap_or(head_dim);
        let rms_eps = self
            .meta_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);

        let vocab_size = self
            .meta_u32(&format!("{arch}.vocab_size"))
            .or_else(|| match self.metadata.get("tokenizer.ggml.tokens") {
                Some(GgufValue::Array(arr)) => u32::try_from(arr.len()).ok(),
                _ => None,
            })
            .or_else(|| {
                self.tensors
                    .get("token_embd.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .and_then(|d| u32::try_from(d).ok())
            })
            .ok_or_else(|| {
                GgufError::MissingMetadata("vocab_size / tokenizer.ggml.tokens".into())
            })?;

        let is_gemma = arch.contains("gemma");
        let rms = NormVariant::RmsNorm {
            eps: rms_eps,
            zero_centered_unit_offset: is_gemma,
        };
        let activation = if is_gemma {
            ActivationVariant::GeGLU
        } else {
            ActivationVariant::SwiGLU
        };
        let uses_qk_norm =
            self.tensors.contains_key("blk.0.attn_q_norm.weight") || arch.contains("qwen3");
        let uses_qkv_bias = self.tensors.contains_key("blk.0.attn_q.bias") || arch == "qwen2";
        let tie_word_embeddings = !self.tensors.contains_key("output.weight");

        let channel_mixer = match (
            self.meta_u32(&format!("{arch}.expert_count")),
            self.meta_u32(&format!("{arch}.expert_used_count")),
        ) {
            (Some(total), Some(active)) => ChannelMixerDescriptor::SparseMoE {
                num_total_experts: total,
                num_active_experts: active,
                expert_intermediate_size: self
                    .meta_u32(&format!("{arch}.expert_feed_forward_length"))
                    .unwrap_or(intermediate_size),
                activation,
                normalize_topk_weights: true,
                shared_expert_intermediate_size: None,
            },
            _ => ChannelMixerDescriptor::DenseMlp {
                intermediate_size,
                activation,
                use_bias: false,
            },
        };

        let weight_dtype = match self.tensors.get("blk.0.attn_q.weight").map(|t| t.ggml_type) {
            Some(GgmlType::BF16) => DType::BF16,
            Some(GgmlType::F16) => DType::F16,
            Some(GgmlType::F32) => DType::F32,
            _ => DType::Q4Group64,
        };

        let layers = (0..num_layers)
            .map(|idx| LayerDescriptor {
                layer_idx: idx,
                attn_norm: rms,
                seq_mixer: SequenceMixerDescriptor::GroupedQueryAttention {
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    pos_encoding: PositionalEncoding::RoPE {
                        theta: rope_theta,
                        rotary_dim,
                        interleaved: false,
                        scaling_factor: 1.0,
                    },
                    mask_variant: AttentionMaskVariant::Causal,
                    qk_norm: if uses_qk_norm { Some(rms) } else { None },
                    qkv_bias: uses_qkv_bias,
                    attn_logit_softcap: None,
                    split_k_decode_threshold: 32_768,
                },
                post_attn_norm: if is_gemma { Some(rms) } else { None },
                ffn_norm: rms,
                channel_mixer,
                post_ffn_norm: if is_gemma { Some(rms) } else { None },
            })
            .collect();

        Ok(ModelArchDescriptor {
            family: arch,
            model_name,
            vocab_size,
            hidden_size,
            max_position_embeddings,
            weight_dtype,
            tie_word_embeddings,
            final_norm: rms,
            final_logit_softcap: None,
            attn_output_gate: None,
            phase_policy: PhaseRoutingPolicy::default(),
            layers,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_gguf_v3_parse_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.gguf");
        let mut f = File::create(&path).unwrap();

        // Header: magic, version=3, tensor_count=1, kv_count=1
        f.write_all(&GGUF_MAGIC.to_le_bytes()).unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap();
        f.write_all(&1u64.to_le_bytes()).unwrap();
        f.write_all(&1u64.to_le_bytes()).unwrap();

        // KV: "general.architecture" -> "qwen2" (type 8)
        let k = b"general.architecture";
        f.write_all(&(k.len() as u64).to_le_bytes()).unwrap();
        f.write_all(k).unwrap();
        f.write_all(&8u32.to_le_bytes()).unwrap();
        let v = b"qwen2";
        f.write_all(&(v.len() as u64).to_le_bytes()).unwrap();
        f.write_all(v).unwrap();

        // Tensor: "blk.0.attn_q.weight", ndims=2, [32, 1], Q8_0 (8), offset=0
        let tname = b"blk.0.attn_q.weight";
        f.write_all(&(tname.len() as u64).to_le_bytes()).unwrap();
        f.write_all(tname).unwrap();
        f.write_all(&2u32.to_le_bytes()).unwrap();
        f.write_all(&32u64.to_le_bytes()).unwrap();
        f.write_all(&1u64.to_le_bytes()).unwrap();
        f.write_all(&8u32.to_le_bytes()).unwrap(); // Q8_0
        f.write_all(&0u64.to_le_bytes()).unwrap();

        // Pad to 32B alignment + 34B Q8_0 block payload
        let cur_len = f.metadata().unwrap().len() as usize;
        let aligned = cur_len.next_multiple_of(32);
        f.write_all(&vec![0u8; aligned - cur_len]).unwrap();
        f.write_all(&[7u8; 34]).unwrap();
        f.flush().unwrap();

        let archive = GgufArchive::open(&path).unwrap();
        assert_eq!(archive.version, 3);
        assert!(matches!(
            archive.metadata.get("general.architecture"),
            Some(GgufValue::String(s)) if s == "qwen2"
        ));
        let bytes = archive.get_tensor_bytes("blk.0.attn_q.weight").unwrap();
        assert_eq!(bytes.len(), 34);
        assert!(bytes.iter().all(|&b| b == 7));
    }

    fn write_kv_str(f: &mut File, key: &str, val: &str) {
        f.write_all(&(key.len() as u64).to_le_bytes()).unwrap();
        f.write_all(key.as_bytes()).unwrap();
        f.write_all(&8u32.to_le_bytes()).unwrap();
        f.write_all(&(val.len() as u64).to_le_bytes()).unwrap();
        f.write_all(val.as_bytes()).unwrap();
    }

    fn write_kv_u32(f: &mut File, key: &str, val: u32) {
        f.write_all(&(key.len() as u64).to_le_bytes()).unwrap();
        f.write_all(key.as_bytes()).unwrap();
        f.write_all(&4u32.to_le_bytes()).unwrap();
        f.write_all(&val.to_le_bytes()).unwrap();
    }

    fn write_kv_f32(f: &mut File, key: &str, val: f32) {
        f.write_all(&(key.len() as u64).to_le_bytes()).unwrap();
        f.write_all(key.as_bytes()).unwrap();
        f.write_all(&6u32.to_le_bytes()).unwrap();
        f.write_all(&val.to_le_bytes()).unwrap();
    }

    #[test]
    fn test_gguf_to_model_arch_descriptor() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("qwen2_test.gguf");
        let mut f = File::create(&path).unwrap();

        f.write_all(&GGUF_MAGIC.to_le_bytes()).unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap();
        f.write_all(&2u64.to_le_bytes()).unwrap(); // 2 tensors
        f.write_all(&9u64.to_le_bytes()).unwrap(); // 9 metadata keys

        write_kv_str(&mut f, "general.architecture", "qwen2");
        write_kv_str(&mut f, "general.name", "Qwen2.5-0.5B");
        write_kv_u32(&mut f, "qwen2.block_count", 2);
        write_kv_u32(&mut f, "qwen2.embedding_length", 896);
        write_kv_u32(&mut f, "qwen2.attention.head_count", 14);
        write_kv_u32(&mut f, "qwen2.attention.head_count_kv", 2);
        write_kv_u32(&mut f, "qwen2.feed_forward_length", 4864);
        write_kv_u32(&mut f, "qwen2.vocab_size", 151936);
        write_kv_f32(&mut f, "qwen2.rope.freq_base", 1_000_000.0);

        // Tensor 1: token_embd.weight [896, 151936] Q4K
        let t1 = b"token_embd.weight";
        f.write_all(&(t1.len() as u64).to_le_bytes()).unwrap();
        f.write_all(t1).unwrap();
        f.write_all(&2u32.to_le_bytes()).unwrap();
        f.write_all(&896u64.to_le_bytes()).unwrap();
        f.write_all(&151936u64.to_le_bytes()).unwrap();
        f.write_all(&12u32.to_le_bytes()).unwrap(); // Q4K
        f.write_all(&0u64.to_le_bytes()).unwrap();

        // Tensor 2: blk.0.attn_q.weight [896, 896] Q4K
        let t2 = b"blk.0.attn_q.weight";
        f.write_all(&(t2.len() as u64).to_le_bytes()).unwrap();
        f.write_all(t2).unwrap();
        f.write_all(&2u32.to_le_bytes()).unwrap();
        f.write_all(&896u64.to_le_bytes()).unwrap();
        f.write_all(&896u64.to_le_bytes()).unwrap();
        f.write_all(&12u32.to_le_bytes()).unwrap();
        f.write_all(&0u64.to_le_bytes()).unwrap();

        let cur_len = f.metadata().unwrap().len() as usize;
        let aligned = cur_len.next_multiple_of(32);
        f.write_all(&vec![0u8; aligned - cur_len]).unwrap();
        f.flush().unwrap();

        let archive = GgufArchive::open(&path).unwrap();
        let desc = archive.to_model_arch_descriptor().unwrap();
        assert_eq!(desc.family, "qwen2");
        assert_eq!(desc.model_name, "Qwen2.5-0.5B");
        assert_eq!(desc.vocab_size, 151936);
        assert_eq!(desc.hidden_size, 896);
        assert_eq!(desc.layers.len(), 2);
        assert!(desc.tie_word_embeddings);
        assert!(desc.validate().is_ok());
    }
}
