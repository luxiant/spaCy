//! Pure safe Rust implementation of the five transformer encoder backbones (`Bert`, `Roberta`,
//! `Albert`, `XlmRoberta`, `Camembert`) directly over `candle-core` and `candle-nn 0.11`
//! (`DQ-295`, `DQ-296`).
//!
//! Separates lock-free `&self` `Send + Sync` inference ([`EncoderBackbone::forward_eval`])
//! from autograd-attached training ([`EncoderBackbone::forward_train`]) returning an opaque
//! [`EncoderTrainHandle`] for 3D single-layer and multi-layer VJP backpropagation.

use std::collections::BTreeMap;

use spacy_infra::error::{Result, SpacyError};
use spacy_ml::thinc::random::Rng;
use spacy_tensor::{Floats2d, Floats3d, Ints2d};

use crate::backend::{
    TrfDevice, TrfEvalParams, TrfGradMap, TrfTensor, TrfVarStore, tensor_to_floats2d,
    tensor_to_floats3d, vjp_backward_3d, vjp_backward_multi_3d,
};
use crate::encoders::config::{EncoderActivation, EncoderConfig};
use crate::error::map_candle_err;

// DD:DQ-295 — Implement five encoder backbones directly on candle-core/candle-nn 0.11 with separated lock-free forward_eval and VJP-attached forward_train.
// DD:DQ-296 — Implement BERT 0-based positions, RoBERTa pad_token_id+1 cumsum positions, ALBERT factorized projection and group weight sharing, and NaN-free -1e9 attention masking.

/// Additive attention padding mask penalty preventing NaN even on all-pad rows.
const ATTN_MASK_BIAS: f32 = -1.0e9;

/// Output tensors produced by an [`EncoderBackbone`] forward pass (`DQ-295`).
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderForwardOutput {
    /// Final encoder hidden layer output of shape `[batch, seq_len, hidden_size]`.
    pub last_hidden_state: Floats3d,
    /// All hidden layer outputs including the embedding layer at index `0` (`num_hidden_layers + 1` entries).
    pub all_hidden_states: Vec<Floats3d>,
    /// Optional `[CLS]` pooler output of shape `[batch, hidden_size]` when pooler weights are present.
    pub pooled_output: Option<Floats2d>,
}

/// Active autograd handle returned by [`EncoderBackbone::forward_train`] for VJP backpropagation (`DQ-295`).
#[derive(Debug)]
pub struct EncoderTrainHandle {
    all_hidden_tensors: Vec<TrfTensor>,
}

impl EncoderTrainHandle {
    /// Return the number of tracked layer outputs (`num_hidden_layers + 1`).
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.all_hidden_tensors.len()
    }

    /// Backpropagate a 3D gradient `d_last_hidden` (`[batch, seq_len, hidden_size]`) through the
    /// final encoder hidden state into `store` via VJP.
    pub fn backward_last_hidden(
        &self,
        d_last_hidden: &Floats3d,
        store: &TrfVarStore,
    ) -> Result<TrfGradMap> {
        let last = self.all_hidden_tensors.last().ok_or_else(|| {
            SpacyError::Internal(String::from("EncoderTrainHandle has no output tensors"))
        })?;
        vjp_backward_3d(last, d_last_hidden, store)
    }

    /// Backpropagate per-layer 3D gradients (`num_hidden_layers + 1` tensors, embedding + encoder layers)
    /// through all active layer outputs in a single `candle` autograd pass (`DQ-295`).
    pub fn backward_all_layers(
        &self,
        d_all_hidden: &[Floats3d],
        store: &TrfVarStore,
    ) -> Result<TrfGradMap> {
        vjp_backward_multi_3d(&self.all_hidden_tensors, d_all_hidden, store)
    }
}

/// Canonical required and optional parameter specifications (`name -> shape`) for `config`.
pub(crate) fn expected_param_specs(
    config: &EncoderConfig,
) -> (BTreeMap<String, Vec<usize>>, BTreeMap<String, Vec<usize>>) {
    let mut required = BTreeMap::new();
    let mut optional = BTreeMap::new();

    let v = config.vocab_size;
    let e = config.embedding_size;
    let h = config.hidden_size;
    let i = config.intermediate_size;
    let p = config.max_position_embeddings;
    let t = config.type_vocab_size;

    required.insert(
        String::from("embeddings.word_embeddings.weight"),
        vec![v, e],
    );
    required.insert(
        String::from("embeddings.position_embeddings.weight"),
        vec![p, e],
    );
    required.insert(
        String::from("embeddings.token_type_embeddings.weight"),
        vec![t, e],
    );
    required.insert(String::from("embeddings.LayerNorm.weight"), vec![e]);
    required.insert(String::from("embeddings.LayerNorm.bias"), vec![e]);

    if config.architecture.is_albert() {
        required.insert(
            String::from("encoder.embedding_hidden_mapping_in.weight"),
            vec![h, e],
        );
        required.insert(
            String::from("encoder.embedding_hidden_mapping_in.bias"),
            vec![h],
        );
        for g in 0..config.num_hidden_groups {
            for k in 0..config.inner_group_num {
                let base = format!("encoder.albert_layer_groups.{g}.albert_layers.{k}");
                required.insert(format!("{base}.attention.query.weight"), vec![h, h]);
                required.insert(format!("{base}.attention.query.bias"), vec![h]);
                required.insert(format!("{base}.attention.key.weight"), vec![h, h]);
                required.insert(format!("{base}.attention.key.bias"), vec![h]);
                required.insert(format!("{base}.attention.value.weight"), vec![h, h]);
                required.insert(format!("{base}.attention.value.bias"), vec![h]);
                required.insert(format!("{base}.attention.dense.weight"), vec![h, h]);
                required.insert(format!("{base}.attention.dense.bias"), vec![h]);
                required.insert(format!("{base}.attention.LayerNorm.weight"), vec![h]);
                required.insert(format!("{base}.attention.LayerNorm.bias"), vec![h]);
                required.insert(format!("{base}.ffn.weight"), vec![i, h]);
                required.insert(format!("{base}.ffn.bias"), vec![i]);
                required.insert(format!("{base}.ffn_output.weight"), vec![h, i]);
                required.insert(format!("{base}.ffn_output.bias"), vec![h]);
                required.insert(format!("{base}.full_layer_layer_norm.weight"), vec![h]);
                required.insert(format!("{base}.full_layer_layer_norm.bias"), vec![h]);
            }
        }
        optional.insert(String::from("pooler.weight"), vec![h, h]);
        optional.insert(String::from("pooler.bias"), vec![h]);
    } else {
        for layer in 0..config.num_hidden_layers {
            let base = format!("encoder.layer.{layer}");
            required.insert(format!("{base}.attention.self.query.weight"), vec![h, h]);
            required.insert(format!("{base}.attention.self.query.bias"), vec![h]);
            required.insert(format!("{base}.attention.self.key.weight"), vec![h, h]);
            required.insert(format!("{base}.attention.self.key.bias"), vec![h]);
            required.insert(format!("{base}.attention.self.value.weight"), vec![h, h]);
            required.insert(format!("{base}.attention.self.value.bias"), vec![h]);
            required.insert(format!("{base}.attention.output.dense.weight"), vec![h, h]);
            required.insert(format!("{base}.attention.output.dense.bias"), vec![h]);
            required.insert(format!("{base}.attention.output.LayerNorm.weight"), vec![h]);
            required.insert(format!("{base}.attention.output.LayerNorm.bias"), vec![h]);
            required.insert(format!("{base}.intermediate.dense.weight"), vec![i, h]);
            required.insert(format!("{base}.intermediate.dense.bias"), vec![i]);
            required.insert(format!("{base}.output.dense.weight"), vec![h, i]);
            required.insert(format!("{base}.output.dense.bias"), vec![h]);
            required.insert(format!("{base}.output.LayerNorm.weight"), vec![h]);
            required.insert(format!("{base}.output.LayerNorm.bias"), vec![h]);
        }
        optional.insert(String::from("pooler.dense.weight"), vec![h, h]);
        optional.insert(String::from("pooler.dense.bias"), vec![h]);
    }

    (required, optional)
}

/// Opaque, `Send + Sync` transformer encoder backbone separating lock-free inference snapshots
/// ([`TrfEvalParams`]) from mutable training storage ([`TrfVarStore`]) (`DQ-295`).
#[derive(Debug, Clone)]
pub struct EncoderBackbone {
    config: EncoderConfig,
    var_store: TrfVarStore,
    eval_params: TrfEvalParams,
}

impl EncoderBackbone {
    /// Construct an [`EncoderBackbone`] from a validated [`EncoderConfig`] and pre-populated [`TrfVarStore`].
    pub(crate) fn from_parts(mut config: EncoderConfig, var_store: TrfVarStore) -> Result<Self> {
        config.validate()?;
        let (required, optional) = expected_param_specs(&config);
        for (name, shape) in &required {
            let tensor = var_store.get_detached_tensor(name)?;
            if tensor.shape() != *shape {
                return Err(SpacyError::Tensor(format!(
                    "encoder parameter '{name}' shape mismatch: expected {shape:?}, got {:?}",
                    tensor.shape()
                )));
            }
        }
        let mut pooler_present = 0usize;
        for (name, shape) in &optional {
            if var_store.contains(name)? {
                let tensor = var_store.get_detached_tensor(name)?;
                if tensor.shape() != *shape {
                    return Err(SpacyError::Tensor(format!(
                        "encoder pooler parameter '{name}' shape mismatch: expected {shape:?}, got {:?}",
                        tensor.shape()
                    )));
                }
                pooler_present += 1;
            }
        }
        if pooler_present != 0 && pooler_present != optional.len() {
            return Err(SpacyError::Serialization {
                format: "safetensors",
                message: String::from(
                    "incomplete pooler parameters: both pooler weight and bias must be present together",
                ),
            });
        }
        config.has_pooler = pooler_present == optional.len();
        let eval_params = var_store.eval_view()?;
        Ok(Self {
            config,
            var_store,
            eval_params,
        })
    }

    /// Borrow the validated [`EncoderConfig`].
    #[must_use]
    pub const fn config(&self) -> &EncoderConfig {
        &self.config
    }

    /// Return the hidden dimension width (`config.hidden_size`).
    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.config.hidden_size
    }

    /// Return the compute device hosting this encoder.
    #[must_use]
    pub const fn device(&self) -> TrfDevice {
        self.var_store.device()
    }

    /// Borrow the mutable training [`TrfVarStore`].
    #[must_use]
    pub const fn var_store(&self) -> &TrfVarStore {
        &self.var_store
    }

    /// Mutably borrow the training [`TrfVarStore`].
    pub fn var_store_mut(&mut self) -> &mut TrfVarStore {
        &mut self.var_store
    }

    /// Borrow the lock-free immutable [`TrfEvalParams`] snapshot.
    #[must_use]
    pub const fn eval_params(&self) -> &TrfEvalParams {
        &self.eval_params
    }

    /// Refresh the immutable [`TrfEvalParams`] snapshot from [`TrfVarStore`] after weight updates.
    pub fn sync_eval_params(&mut self) -> Result<()> {
        self.eval_params = self.var_store.eval_view()?;
        Ok(())
    }

    /// Serialize encoder weights deterministically into `safetensors` bytes.
    pub fn to_safetensors_bytes(&self) -> Result<Vec<u8>> {
        self.var_store.to_safetensors_bytes()
    }

    /// Run lock-free `&self` `Send + Sync` inference over batched `input_ids`, `attention_mask`,
    /// and optional `token_type_ids` (`DQ-295`).
    pub fn forward_eval(
        &self,
        input_ids: &Ints2d,
        attention_mask: &Ints2d,
        token_type_ids: Option<&Ints2d>,
    ) -> Result<EncoderForwardOutput> {
        let lookup = ParamLookup::Eval(&self.eval_params);
        let (all_tensors, pooled_opt) = run_encoder_forward(
            &self.config,
            &lookup,
            self.eval_params.device(),
            input_ids,
            attention_mask,
            token_type_ids,
            false,
            None,
        )?;
        tensors_to_forward_output(&all_tensors, pooled_opt.as_ref())
    }

    /// Run autograd-attached forward execution over [`TrfVarStore`] with optional deterministic
    /// seed-controlled dropout (`is_train == true`), returning outputs and an [`EncoderTrainHandle`]
    /// for 3D or multi-layer VJP backpropagation (`DQ-295`).
    pub fn forward_train(
        &self,
        input_ids: &Ints2d,
        attention_mask: &Ints2d,
        token_type_ids: Option<&Ints2d>,
        is_train: bool,
        seed: u64,
    ) -> Result<(EncoderForwardOutput, EncoderTrainHandle)> {
        let lookup = ParamLookup::Train(&self.var_store);
        let mut rng = Rng::seed_from_u64(seed);
        let (all_tensors, pooled_opt) = run_encoder_forward(
            &self.config,
            &lookup,
            self.var_store.device(),
            input_ids,
            attention_mask,
            token_type_ids,
            is_train,
            if is_train { Some(&mut rng) } else { None },
        )?;
        let output = tensors_to_forward_output(&all_tensors, pooled_opt.as_ref())?;
        Ok((
            output,
            EncoderTrainHandle {
                all_hidden_tensors: all_tensors,
            },
        ))
    }

    /// Override `hidden_dropout_prob` and `attention_probs_dropout_prob` for training schedules.
    pub fn set_dropout_rate(&mut self, drop: f64) -> Result<()> {
        if !drop.is_finite() || !(0.0..1.0).contains(&drop) {
            return Err(SpacyError::InvalidInput(format!(
                "encoder dropout rate must be finite and in [0.0, 1.0), got {drop}"
            )));
        }
        self.config.hidden_dropout_prob = drop;
        self.config.attention_probs_dropout_prob = drop;
        Ok(())
    }
}

enum ParamLookup<'a> {
    Eval(&'a TrfEvalParams),
    Train(&'a TrfVarStore),
}

impl ParamLookup<'_> {
    fn get(&self, name: &str) -> Result<candle_core::Tensor> {
        match self {
            Self::Eval(eval) => eval.get(name).map(|t| t.inner().clone()).ok_or_else(|| {
                SpacyError::Tensor(format!("missing encoder parameter '{name}' in eval view"))
            }),
            Self::Train(store) => Ok(store.get_train_tensor(name)?.inner().clone()),
        }
    }

    fn contains(&self, name: &str) -> Result<bool> {
        match self {
            Self::Eval(eval) => Ok(eval.get(name).is_some()),
            Self::Train(store) => store.contains(name),
        }
    }
}

fn tensors_to_forward_output(
    all_tensors: &[TrfTensor],
    pooled_opt: Option<&TrfTensor>,
) -> Result<EncoderForwardOutput> {
    let mut all_hidden_states = Vec::with_capacity(all_tensors.len());
    for t in all_tensors {
        all_hidden_states.push(tensor_to_floats3d(t)?);
    }
    let last_hidden_state = all_hidden_states
        .last()
        .cloned()
        .ok_or_else(|| SpacyError::Internal(String::from("encoder produced zero hidden states")))?;
    let pooled_output = match pooled_opt {
        Some(p) => Some(tensor_to_floats2d(p)?),
        None => None,
    };
    Ok(EncoderForwardOutput {
        last_hidden_state,
        all_hidden_states,
        pooled_output,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_encoder_forward(
    config: &EncoderConfig,
    params: &ParamLookup<'_>,
    device: TrfDevice,
    input_ids: &Ints2d,
    attention_mask: &Ints2d,
    token_type_ids: Option<&Ints2d>,
    is_train: bool,
    mut rng: Option<&mut Rng>,
) -> Result<(Vec<TrfTensor>, Option<TrfTensor>)> {
    let batch = input_ids.nrows();
    let seq_len = input_ids.ncols();
    if attention_mask.shape() != [batch, seq_len] {
        return Err(SpacyError::Tensor(format!(
            "attention_mask shape {:?} does not match input_ids shape [{batch}, {seq_len}]",
            attention_mask.shape()
        )));
    }
    if let Some(tt) = token_type_ids
        && tt.shape() != [batch, seq_len]
    {
        return Err(SpacyError::Tensor(format!(
            "token_type_ids shape {:?} does not match input_ids shape [{batch}, {seq_len}]",
            tt.shape()
        )));
    }
    if batch == 0 || seq_len == 0 {
        return Err(SpacyError::Tensor(format!(
            "encoder forward requires non-empty batch and sequence length, got [{batch}, {seq_len}]"
        )));
    }

    let cdev = device.to_candle()?;
    let ids_slice = input_ids.as_slice()?;
    let mask_slice = attention_mask.as_slice()?;

    // Validate token IDs and build u32 indices for embedding lookup.
    let mut flat_ids = Vec::with_capacity(ids_slice.len());
    for (idx, &raw_id) in ids_slice.iter().enumerate() {
        let u = usize::try_from(raw_id).map_err(|_| {
            SpacyError::Tensor(format!("negative input_id {raw_id} at flat index {idx}"))
        })?;
        if u >= config.vocab_size {
            return Err(SpacyError::Tensor(format!(
                "input_id {u} at flat index {idx} out of bounds for vocab_size {}",
                config.vocab_size
            )));
        }
        flat_ids.push(u as u32);
    }

    // Compute position IDs: RoBERTa family uses `(mask.cumsum(dim=1) * mask) + pad_token_id`
    // where `mask = (input_id != pad_token_id)`; BERT/ALBERT use `0..seq_len`.
    let mut flat_pos = Vec::with_capacity(ids_slice.len());
    if config.architecture.is_roberta_family() {
        let pad_id = config.pad_token_id;
        for b in 0..batch {
            let mut cumsum = 0usize;
            for t in 0..seq_len {
                let id = flat_ids[b * seq_len + t] as usize;
                let pos = if id != pad_id {
                    cumsum += 1;
                    cumsum + pad_id
                } else {
                    pad_id
                };
                if pos >= config.max_position_embeddings {
                    return Err(SpacyError::Tensor(format!(
                        "RoBERTa position ID {pos} at ({b}, {t}) exceeds max_position_embeddings {}",
                        config.max_position_embeddings
                    )));
                }
                flat_pos.push(pos as u32);
            }
        }
    } else {
        if seq_len > config.max_position_embeddings {
            return Err(SpacyError::Tensor(format!(
                "sequence length {seq_len} exceeds max_position_embeddings {}",
                config.max_position_embeddings
            )));
        }
        for _ in 0..batch {
            for t in 0..seq_len {
                flat_pos.push(t as u32);
            }
        }
    }

    // Build validated token_type_ids (default zeros; RoBERTa family with type_vocab_size == 1 defaults to 0).
    let mut flat_types = Vec::with_capacity(ids_slice.len());
    if let Some(tt) = token_type_ids {
        let tt_slice = tt.as_slice()?;
        for (idx, &raw_t) in tt_slice.iter().enumerate() {
            let u = usize::try_from(raw_t).map_err(|_| {
                SpacyError::Tensor(format!(
                    "negative token_type_id {raw_t} at flat index {idx}"
                ))
            })?;
            if u >= config.type_vocab_size {
                return Err(SpacyError::Tensor(format!(
                    "token_type_id {u} at flat index {idx} out of bounds for type_vocab_size {}",
                    config.type_vocab_size
                )));
            }
            flat_types.push(u as u32);
        }
    } else {
        flat_types.resize(ids_slice.len(), 0u32);
    }

    // Build additive attention mask bias `[batch, 1, 1, seq_len]`: 0.0 for active, -1e9 for pad.
    let mut mask_bias_vals = Vec::with_capacity(mask_slice.len());
    for &m in mask_slice {
        mask_bias_vals.push(if m != 0 { 0.0_f32 } else { ATTN_MASK_BIAS });
    }
    let attn_bias = candle_core::Tensor::from_vec(mask_bias_vals, (batch, 1, 1, seq_len), &cdev)
        .map_err(|err| map_candle_err("create attention mask bias tensor", err))?;

    let id_t = candle_core::Tensor::from_vec(flat_ids, (batch * seq_len,), &cdev)
        .map_err(|err| map_candle_err("create flat input_ids tensor", err))?;
    let pos_t = candle_core::Tensor::from_vec(flat_pos, (batch * seq_len,), &cdev)
        .map_err(|err| map_candle_err("create flat position_ids tensor", err))?;
    let type_t = candle_core::Tensor::from_vec(flat_types, (batch * seq_len,), &cdev)
        .map_err(|err| map_candle_err("create flat token_type_ids tensor", err))?;

    // Embeddings layer.
    let w_word = params.get("embeddings.word_embeddings.weight")?;
    let w_pos = params.get("embeddings.position_embeddings.weight")?;
    let w_type = params.get("embeddings.token_type_embeddings.weight")?;
    let emb_ln_w = params.get("embeddings.LayerNorm.weight")?;
    let emb_ln_b = params.get("embeddings.LayerNorm.bias")?;

    let word_emb = embedding_lookup(&w_word, &id_t, batch, seq_len, config.embedding_size)?;
    let pos_emb = embedding_lookup(&w_pos, &pos_t, batch, seq_len, config.embedding_size)?;
    let type_emb = embedding_lookup(&w_type, &type_t, batch, seq_len, config.embedding_size)?;

    let emb_sum = word_emb
        .add(&pos_emb)
        .and_then(|t| t.add(&type_emb))
        .map_err(|err| map_candle_err("sum word+pos+type embeddings", err))?;
    let mut hidden = layer_norm(&emb_sum, &emb_ln_w, &emb_ln_b, config.layer_norm_eps)?;
    hidden = apply_dropout(
        &hidden,
        config.hidden_dropout_prob,
        is_train,
        rng.as_deref_mut(),
    )?;

    if config.architecture.is_albert() {
        let proj_w = params.get("encoder.embedding_hidden_mapping_in.weight")?;
        let proj_b = params.get("encoder.embedding_hidden_mapping_in.bias")?;
        hidden = linear_3d(&hidden, &proj_w, &proj_b)?;
    }

    let mut all_hidden = Vec::with_capacity(config.num_hidden_layers + 1);
    all_hidden.push(TrfTensor::from_candle(hidden.clone()));

    if config.architecture.is_albert() {
        let layers_per_group = config.num_hidden_layers / config.num_hidden_groups;
        for g in 0..config.num_hidden_groups {
            for _ in 0..layers_per_group {
                for k in 0..config.inner_group_num {
                    let prefix = format!("encoder.albert_layer_groups.{g}.albert_layers.{k}");
                    hidden = run_albert_layer(
                        &hidden,
                        &attn_bias,
                        params,
                        &prefix,
                        config,
                        is_train,
                        rng.as_deref_mut(),
                    )?;
                }
                all_hidden.push(TrfTensor::from_candle(hidden.clone()));
            }
        }
    } else {
        for layer_idx in 0..config.num_hidden_layers {
            let prefix = format!("encoder.layer.{layer_idx}");
            hidden = run_bert_layer(
                &hidden,
                &attn_bias,
                params,
                &prefix,
                config,
                is_train,
                rng.as_deref_mut(),
            )?;
            all_hidden.push(TrfTensor::from_candle(hidden.clone()));
        }
    }

    // Optional [CLS] pooler output.
    let (pool_w_name, pool_b_name) = if config.architecture.is_albert() {
        ("pooler.weight", "pooler.bias")
    } else {
        ("pooler.dense.weight", "pooler.dense.bias")
    };
    let pooled = if config.has_pooler && params.contains(pool_w_name)? {
        let pw = params.get(pool_w_name)?;
        let pb = params.get(pool_b_name)?;
        let cls = hidden
            .narrow(1, 0, 1)
            .and_then(|t| t.squeeze(1))
            .map_err(|err| map_candle_err("extract CLS token for pooler", err))?;
        let p = linear_3d(&cls, &pw, &pb)?
            .tanh()
            .map_err(|err| map_candle_err("pooler tanh", err))?;
        Some(TrfTensor::from_candle(p))
    } else {
        None
    };

    Ok((all_hidden, pooled))
}

#[allow(clippy::too_many_arguments)]
fn run_bert_layer(
    x: &candle_core::Tensor,
    attn_bias: &candle_core::Tensor,
    params: &ParamLookup<'_>,
    prefix: &str,
    config: &EncoderConfig,
    is_train: bool,
    mut rng: Option<&mut Rng>,
) -> Result<candle_core::Tensor> {
    let q_w = params.get(&format!("{prefix}.attention.self.query.weight"))?;
    let q_b = params.get(&format!("{prefix}.attention.self.query.bias"))?;
    let k_w = params.get(&format!("{prefix}.attention.self.key.weight"))?;
    let k_b = params.get(&format!("{prefix}.attention.self.key.bias"))?;
    let v_w = params.get(&format!("{prefix}.attention.self.value.weight"))?;
    let v_b = params.get(&format!("{prefix}.attention.self.value.bias"))?;
    let ao_w = params.get(&format!("{prefix}.attention.output.dense.weight"))?;
    let ao_b = params.get(&format!("{prefix}.attention.output.dense.bias"))?;
    let ao_ln_w = params.get(&format!("{prefix}.attention.output.LayerNorm.weight"))?;
    let ao_ln_b = params.get(&format!("{prefix}.attention.output.LayerNorm.bias"))?;

    let attn_out = multi_head_self_attention(
        x,
        attn_bias,
        (&q_w, &q_b),
        (&k_w, &k_b),
        (&v_w, &v_b),
        (&ao_w, &ao_b),
        config,
        is_train,
        rng.as_deref_mut(),
    )?;
    let attn_drop = apply_dropout(
        &attn_out,
        config.hidden_dropout_prob,
        is_train,
        rng.as_deref_mut(),
    )?;
    let h1 = layer_norm(
        &x.add(&attn_drop)
            .map_err(|err| map_candle_err("attention residual add", err))?,
        &ao_ln_w,
        &ao_ln_b,
        config.layer_norm_eps,
    )?;

    let int_w = params.get(&format!("{prefix}.intermediate.dense.weight"))?;
    let int_b = params.get(&format!("{prefix}.intermediate.dense.bias"))?;
    let out_w = params.get(&format!("{prefix}.output.dense.weight"))?;
    let out_b = params.get(&format!("{prefix}.output.dense.bias"))?;
    let out_ln_w = params.get(&format!("{prefix}.output.LayerNorm.weight"))?;
    let out_ln_b = params.get(&format!("{prefix}.output.LayerNorm.bias"))?;

    let inter = apply_activation(&linear_3d(&h1, &int_w, &int_b)?, config.hidden_act)?;
    let ffn_out = linear_3d(&inter, &out_w, &out_b)?;
    let ffn_drop = apply_dropout(&ffn_out, config.hidden_dropout_prob, is_train, rng)?;
    layer_norm(
        &h1.add(&ffn_drop)
            .map_err(|err| map_candle_err("ffn residual add", err))?,
        &out_ln_w,
        &out_ln_b,
        config.layer_norm_eps,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_albert_layer(
    x: &candle_core::Tensor,
    attn_bias: &candle_core::Tensor,
    params: &ParamLookup<'_>,
    prefix: &str,
    config: &EncoderConfig,
    is_train: bool,
    mut rng: Option<&mut Rng>,
) -> Result<candle_core::Tensor> {
    let q_w = params.get(&format!("{prefix}.attention.query.weight"))?;
    let q_b = params.get(&format!("{prefix}.attention.query.bias"))?;
    let k_w = params.get(&format!("{prefix}.attention.key.weight"))?;
    let k_b = params.get(&format!("{prefix}.attention.key.bias"))?;
    let v_w = params.get(&format!("{prefix}.attention.value.weight"))?;
    let v_b = params.get(&format!("{prefix}.attention.value.bias"))?;
    let ao_w = params.get(&format!("{prefix}.attention.dense.weight"))?;
    let ao_b = params.get(&format!("{prefix}.attention.dense.bias"))?;
    let ao_ln_w = params.get(&format!("{prefix}.attention.LayerNorm.weight"))?;
    let ao_ln_b = params.get(&format!("{prefix}.attention.LayerNorm.bias"))?;

    let attn_out = multi_head_self_attention(
        x,
        attn_bias,
        (&q_w, &q_b),
        (&k_w, &k_b),
        (&v_w, &v_b),
        (&ao_w, &ao_b),
        config,
        is_train,
        rng.as_deref_mut(),
    )?;
    let attn_drop = apply_dropout(
        &attn_out,
        config.hidden_dropout_prob,
        is_train,
        rng.as_deref_mut(),
    )?;
    let h1 = layer_norm(
        &x.add(&attn_drop)
            .map_err(|err| map_candle_err("ALBERT attention residual add", err))?,
        &ao_ln_w,
        &ao_ln_b,
        config.layer_norm_eps,
    )?;

    let int_w = params.get(&format!("{prefix}.ffn.weight"))?;
    let int_b = params.get(&format!("{prefix}.ffn.bias"))?;
    let out_w = params.get(&format!("{prefix}.ffn_output.weight"))?;
    let out_b = params.get(&format!("{prefix}.ffn_output.bias"))?;
    let out_ln_w = params.get(&format!("{prefix}.full_layer_layer_norm.weight"))?;
    let out_ln_b = params.get(&format!("{prefix}.full_layer_layer_norm.bias"))?;

    let inter = apply_activation(&linear_3d(&h1, &int_w, &int_b)?, config.hidden_act)?;
    let ffn_out = linear_3d(&inter, &out_w, &out_b)?;
    let ffn_drop = apply_dropout(&ffn_out, config.hidden_dropout_prob, is_train, rng)?;
    layer_norm(
        &h1.add(&ffn_drop)
            .map_err(|err| map_candle_err("ALBERT ffn residual add", err))?,
        &out_ln_w,
        &out_ln_b,
        config.layer_norm_eps,
    )
}

#[allow(clippy::too_many_arguments)]
fn multi_head_self_attention(
    x: &candle_core::Tensor,
    attn_bias: &candle_core::Tensor,
    q_proj: (&candle_core::Tensor, &candle_core::Tensor),
    k_proj: (&candle_core::Tensor, &candle_core::Tensor),
    v_proj: (&candle_core::Tensor, &candle_core::Tensor),
    out_proj: (&candle_core::Tensor, &candle_core::Tensor),
    config: &EncoderConfig,
    is_train: bool,
    rng: Option<&mut Rng>,
) -> Result<candle_core::Tensor> {
    let dims = x.dims();
    if dims.len() != 3 {
        return Err(SpacyError::Tensor(format!(
            "multi-head self-attention expects 3D input, got {dims:?}"
        )));
    }
    let (batch, seq_len, hidden) = (dims[0], dims[1], dims[2]);
    let n_heads = config.num_attention_heads;
    let head_dim = config.head_dim();
    let scale = 1.0 / (head_dim as f64).sqrt();

    let q = linear_3d(x, q_proj.0, q_proj.1)?
        .reshape((batch, seq_len, n_heads, head_dim))
        .and_then(|t| t.transpose(1, 2))
        .and_then(|t| t.contiguous())
        .map_err(|err| map_candle_err("reshape Q", err))?;
    let k = linear_3d(x, k_proj.0, k_proj.1)?
        .reshape((batch, seq_len, n_heads, head_dim))
        .and_then(|t| t.transpose(1, 2))
        .and_then(|t| t.contiguous())
        .map_err(|err| map_candle_err("reshape K", err))?;
    let v = linear_3d(x, v_proj.0, v_proj.1)?
        .reshape((batch, seq_len, n_heads, head_dim))
        .and_then(|t| t.transpose(1, 2))
        .and_then(|t| t.contiguous())
        .map_err(|err| map_candle_err("reshape V", err))?;

    let k_t = k
        .transpose(2, 3)
        .and_then(|t| t.contiguous())
        .map_err(|err| map_candle_err("transpose K", err))?;
    let scores = q
        .matmul(&k_t)
        .and_then(|t| t.affine(scale, 0.0))
        .and_then(|t| t.broadcast_add(attn_bias))
        .map_err(|err| map_candle_err("compute scaled attention scores", err))?;

    let probs = candle_nn::ops::softmax(&scores, candle_core::D::Minus1)
        .map_err(|err| map_candle_err("attention softmax", err))?;
    let probs = apply_dropout(&probs, config.attention_probs_dropout_prob, is_train, rng)?;

    let context = probs
        .matmul(&v)
        .and_then(|t| t.transpose(1, 2))
        .and_then(|t| t.contiguous())
        .and_then(|t| t.reshape((batch, seq_len, hidden)))
        .map_err(|err| map_candle_err("attention context matmul", err))?;

    linear_3d(&context, out_proj.0, out_proj.1)
}

fn embedding_lookup(
    weight: &candle_core::Tensor,
    flat_ids: &candle_core::Tensor,
    batch: usize,
    seq_len: usize,
    dim: usize,
) -> Result<candle_core::Tensor> {
    weight
        .index_select(flat_ids, 0)
        .and_then(|t| t.reshape((batch, seq_len, dim)))
        .map_err(|err| map_candle_err("embedding index_select", err))
}

fn linear_3d(
    x: &candle_core::Tensor,
    weight: &candle_core::Tensor,
    bias: &candle_core::Tensor,
) -> Result<candle_core::Tensor> {
    let w_t = weight
        .t()
        .map_err(|err| map_candle_err("linear weight transpose", err))?;
    x.broadcast_matmul(&w_t)
        .and_then(|t| t.broadcast_add(bias))
        .map_err(|err| map_candle_err("linear projection", err))
}

fn layer_norm(
    x: &candle_core::Tensor,
    weight: &candle_core::Tensor,
    bias: &candle_core::Tensor,
    eps: f64,
) -> Result<candle_core::Tensor> {
    let rank = x.dims().len();
    if rank == 0 {
        return Err(SpacyError::Tensor(String::from(
            "layer_norm requires tensor rank >= 1",
        )));
    }
    let last_dim = rank - 1;
    let mean = x
        .mean_keepdim(last_dim)
        .map_err(|err| map_candle_err("layer_norm mean", err))?;
    let diff = x
        .broadcast_sub(&mean)
        .map_err(|err| map_candle_err("layer_norm center", err))?;
    let var = diff
        .sqr()
        .and_then(|t| t.mean_keepdim(last_dim))
        .map_err(|err| map_candle_err("layer_norm variance", err))?;
    let denom = var
        .affine(1.0, eps)
        .and_then(|t| t.sqrt())
        .map_err(|err| map_candle_err("layer_norm std", err))?;
    diff.broadcast_div(&denom)
        .and_then(|t| t.broadcast_mul(weight))
        .and_then(|t| t.broadcast_add(bias))
        .map_err(|err| map_candle_err("layer_norm affine", err))
}

fn apply_activation(
    x: &candle_core::Tensor,
    act: EncoderActivation,
) -> Result<candle_core::Tensor> {
    match act {
        EncoderActivation::Gelu => x
            .gelu_erf()
            .map_err(|err| map_candle_err("gelu_erf activation", err)),
        EncoderActivation::GeluNew | EncoderActivation::GeluFast => {
            // Exact curated-transformers formula: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
            let alpha = (2.0_f64 / std::f64::consts::PI).sqrt();
            let x3 = x
                .sqr()
                .and_then(|s| s.mul(x))
                .map_err(|err| map_candle_err("gelu_new x^3", err))?;
            let inner = x3
                .affine(0.044715, 0.0)
                .and_then(|t| x.add(&t))
                .and_then(|t| t.affine(alpha, 0.0))
                .and_then(|t| t.tanh())
                .and_then(|t| t.affine(0.5, 0.5))
                .map_err(|err| map_candle_err("gelu_new tanh", err))?;
            x.mul(&inner)
                .map_err(|err| map_candle_err("gelu_new multiply", err))
        }
        EncoderActivation::Relu => x
            .relu()
            .map_err(|err| map_candle_err("relu activation", err)),
        EncoderActivation::Silu => {
            candle_nn::ops::silu(x).map_err(|err| map_candle_err("silu activation", err))
        }
    }
}

fn apply_dropout(
    x: &candle_core::Tensor,
    p: f64,
    is_train: bool,
    rng: Option<&mut Rng>,
) -> Result<candle_core::Tensor> {
    if !is_train || p == 0.0 {
        return Ok(x.clone());
    }
    let Some(rng) = rng else {
        return Ok(x.clone());
    };
    let elem_count = x.elem_count();
    let scale = (1.0 / (1.0 - p)) as f32;
    let mut mask_vals = Vec::with_capacity(elem_count);
    for _ in 0..elem_count {
        let u = rng.next_f64_unit();
        mask_vals.push(if u >= p { scale } else { 0.0_f32 });
    }
    let mask = candle_core::Tensor::from_vec(mask_vals, x.dims(), x.device())
        .map_err(|err| map_candle_err("create deterministic dropout mask", err))?;
    x.mul(&mask)
        .map_err(|err| map_candle_err("apply deterministic dropout mask", err))
}
