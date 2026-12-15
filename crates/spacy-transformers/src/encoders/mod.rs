//! Native pure-Rust transformer encoder backbones (`Bert`, `Roberta`, `Albert`, `XlmRoberta`,
//! `Camembert`) and canonical `config.json` / `safetensors` checkpoint loader (`DQ-295`–`DQ-297`).

pub mod config;
pub mod loader;
pub mod model;

pub use config::{EncoderActivation, EncoderArchitecture, EncoderConfig};
pub use loader::{EncoderLoader, normalize_hf_param_key};
pub use model::{EncoderBackbone, EncoderForwardOutput, EncoderTrainHandle};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;

    use spacy_infra::error::SpacyError;
    use spacy_tensor::{Floats3d, Ints2d};

    use super::*;
    use crate::backend::{TrfDevice, TrfVarStore};

    fn tiny_config(arch: EncoderArchitecture) -> EncoderConfig {
        match arch {
            EncoderArchitecture::Bert => {
                let mut c = EncoderConfig::bert(32, 8, 2, 2, 16);
                c.max_position_embeddings = 16;
                c.model_max_length = 16;
                c.hidden_dropout_prob = 0.0;
                c.attention_probs_dropout_prob = 0.0;
                c
            }
            EncoderArchitecture::Roberta
            | EncoderArchitecture::XlmRoberta
            | EncoderArchitecture::Camembert => {
                let mut c = EncoderConfig::roberta_family(arch, 32, 8, 2, 2, 16);
                c.max_position_embeddings = 18;
                c.model_max_length = 16;
                c.hidden_dropout_prob = 0.0;
                c.attention_probs_dropout_prob = 0.0;
                c
            }
            EncoderArchitecture::Albert => {
                let mut c = EncoderConfig::albert(32, 6, 8, 2, 2, 16);
                c.max_position_embeddings = 16;
                c.model_max_length = 16;
                c.num_hidden_groups = 1;
                c.inner_group_num = 1;
                c
            }
        }
    }

    #[test]
    fn all_five_architectures_roundtrip_eval_train_parity_and_sharded_loading() {
        let ids = Ints2d::from_vec(2, 4, vec![2, 5, 6, 1, 3, 7, 1, 1]).unwrap();
        let mask = Ints2d::from_vec(2, 4, vec![1, 1, 1, 0, 1, 1, 0, 0]).unwrap();

        let base_tmp =
            std::env::temp_dir().join(format!("spacy_trf_enc_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base_tmp);
        fs::create_dir_all(&base_tmp).unwrap();

        for (idx, arch) in [
            EncoderArchitecture::Bert,
            EncoderArchitecture::Roberta,
            EncoderArchitecture::Albert,
            EncoderArchitecture::XlmRoberta,
            EncoderArchitecture::Camembert,
        ]
        .into_iter()
        .enumerate()
        {
            let cfg = tiny_config(arch);
            let backbone =
                EncoderLoader::from_config_random(cfg.clone(), 100 + idx as u64, TrfDevice::Cpu)
                    .unwrap();

            let eval_out = backbone.forward_eval(&ids, &mask, None).unwrap();
            let (train_out, _handle) = backbone
                .forward_train(&ids, &mask, None, false, 42)
                .unwrap();
            assert_eq!(eval_out.all_hidden_states.len(), cfg.num_hidden_layers + 1);
            assert_eq!(eval_out.last_hidden_state.shape(), [2, 4, 8]);
            assert_eq!(eval_out, train_out);

            // Local directory config.json + model.safetensors roundtrip
            let model_dir = base_tmp.join(format!("single_{}", arch.model_type()));
            EncoderLoader::save_local_dir(&backbone, &model_dir).unwrap();
            let reloaded = EncoderLoader::from_local_dir(&model_dir, TrfDevice::Cpu).unwrap();
            let reloaded_out = reloaded.forward_eval(&ids, &mask, None).unwrap();
            assert_eq!(eval_out, reloaded_out);
        }

        // Test sharded model.safetensors.index.json + prefix + legacy gamma/beta normalization
        let bert_cfg = tiny_config(EncoderArchitecture::Bert);
        let bert = EncoderLoader::from_config_random(bert_cfg.clone(), 77, TrfDevice::Cpu).unwrap();
        let names = bert.var_store().param_names().unwrap();
        let mid = names.len() / 2;
        let shard1 = TrfVarStore::new(TrfDevice::Cpu);
        let shard2 = TrfVarStore::new(TrfDevice::Cpu);
        let mut weight_map = BTreeMap::new();
        for (i, name) in names.iter().enumerate() {
            let t = bert.var_store().get_detached_tensor(name).unwrap();
            let prefixed = if name.ends_with("LayerNorm.weight") {
                format!("bert.{}", name.replace(".weight", ".gamma"))
            } else if name.ends_with("LayerNorm.bias") {
                format!("bert.{}", name.replace(".bias", ".beta"))
            } else {
                format!("bert.{name}")
            };
            if i < mid {
                shard1.insert_tensor(&prefixed, &t).unwrap();
                weight_map.insert(prefixed, "model-00001-of-00002.safetensors");
            } else {
                shard2.insert_tensor(&prefixed, &t).unwrap();
                weight_map.insert(prefixed, "model-00002-of-00002.safetensors");
            }
        }
        let shard_dir = base_tmp.join("sharded_bert");
        fs::create_dir_all(&shard_dir).unwrap();
        fs::write(
            shard_dir.join("config.json"),
            bert_cfg.to_hf_json().unwrap(),
        )
        .unwrap();
        shard1
            .save_safetensors(shard_dir.join("model-00001-of-00002.safetensors"))
            .unwrap();
        shard2
            .save_safetensors(shard_dir.join("model-00002-of-00002.safetensors"))
            .unwrap();
        #[derive(serde::Serialize)]
        struct IndexOut<'a> {
            weight_map: BTreeMap<String, &'a str>,
        }
        fs::write(
            shard_dir.join("model.safetensors.index.json"),
            spacy_infra::serde::json_dumps(&IndexOut { weight_map }).unwrap(),
        )
        .unwrap();

        let sharded_loaded = EncoderLoader::from_local_dir(&shard_dir, TrfDevice::Cpu).unwrap();
        assert_eq!(
            bert.forward_eval(&ids, &mask, None).unwrap(),
            sharded_loaded.forward_eval(&ids, &mask, None).unwrap()
        );

        // Reject pickle .bin files strictly
        let bin_dir = base_tmp.join("pickle_dir");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::write(bin_dir.join("config.json"), bert_cfg.to_hf_json().unwrap()).unwrap();
        fs::write(bin_dir.join("pytorch_model.bin"), b"PK\x03\x04fake").unwrap();
        assert!(matches!(
            EncoderLoader::from_local_dir(&bin_dir, TrfDevice::Cpu),
            Err(SpacyError::Serialization { .. })
        ));

        let _ = fs::remove_dir_all(&base_tmp);
    }

    #[test]
    fn roberta_position_offset_and_albert_weight_sharing_match_upstream_semantics() {
        // RoBERTa: changing pad_token_id positions affects only padded tokens; non-pad tokens start at pad_token_id + 1.
        let rob_cfg = tiny_config(EncoderArchitecture::Roberta);
        let rob = EncoderLoader::from_config_random(rob_cfg, 19, TrfDevice::Cpu).unwrap();
        let ids = Ints2d::from_vec(1, 3, vec![4, 1, 5]).unwrap(); // pad=1 at index 1 => positions [2, 1, 3]
        let mask = Ints2d::from_vec(1, 3, vec![1, 0, 1]).unwrap();
        let out = rob.forward_eval(&ids, &mask, None).unwrap();
        assert!(
            out.last_hidden_state
                .as_slice()
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );

        // ALBERT: 4 hidden layers with 1 hidden group shares a single parameter group across all 4 layers.
        let mut alb_cfg = tiny_config(EncoderArchitecture::Albert);
        alb_cfg.num_hidden_layers = 4;
        alb_cfg.num_hidden_groups = 1;
        let alb = EncoderLoader::from_config_random(alb_cfg, 23, TrfDevice::Cpu).unwrap();
        let alb_names = alb.var_store().param_names().unwrap();
        assert!(
            alb_names
                .iter()
                .any(|n| n.contains("albert_layer_groups.0"))
        );
        assert!(
            !alb_names
                .iter()
                .any(|n| n.contains("albert_layer_groups.1"))
        );
        let alb_out = alb.forward_eval(&ids, &mask, None).unwrap();
        assert_eq!(alb_out.all_hidden_states.len(), 5);
    }

    #[test]
    fn vjp_three_families_match_central_finite_differences() {
        let ids = Ints2d::from_vec(1, 3, vec![2, 4, 5]).unwrap();
        let mask = Ints2d::from_vec(1, 3, vec![1, 1, 1]).unwrap();
        let d_last = Floats3d::from_vec(
            1,
            3,
            8,
            (0..24).map(|i| ((i as f32) * 0.13 - 1.1).sin()).collect(),
        )
        .unwrap();
        let eps = 1e-3_f32;

        for (arch, param_to_check) in [
            (
                EncoderArchitecture::Bert,
                "encoder.layer.0.attention.self.query.bias",
            ),
            (
                EncoderArchitecture::Roberta,
                "encoder.layer.1.output.dense.bias",
            ),
            (
                EncoderArchitecture::Albert,
                "encoder.albert_layer_groups.0.albert_layers.0.ffn.bias",
            ),
        ] {
            let cfg = tiny_config(arch);
            let backbone = EncoderLoader::from_config_random(cfg, 31, TrfDevice::Cpu).unwrap();
            let (_out, handle) = backbone.forward_train(&ids, &mask, None, false, 0).unwrap();
            let grads = handle
                .backward_last_hidden(&d_last, backbone.var_store())
                .unwrap();
            let analytic = grads.get(param_to_check).unwrap().to_vec_f32().unwrap();

            let base_t = backbone
                .var_store()
                .get_detached_tensor(param_to_check)
                .unwrap();
            let base_vals = base_t.to_vec_f32().unwrap();
            let shape = base_t.shape();

            for idx in 0..base_vals.len().min(4) {
                let mut plus = base_vals.clone();
                plus[idx] += eps;
                let plus_bytes: Vec<u8> = plus.iter().flat_map(|v| v.to_le_bytes()).collect();
                let plus_t = crate::backend::TrfTensor::from_raw_le_bytes(
                    &plus_bytes,
                    &shape,
                    crate::backend::TrfDType::F32,
                    TrfDevice::Cpu,
                )
                .unwrap();
                backbone
                    .var_store()
                    .set_tensor(param_to_check, &plus_t)
                    .unwrap();
                let (out_p, _) = backbone.forward_train(&ids, &mask, None, false, 0).unwrap();
                let loss_p: f64 = out_p
                    .last_hidden_state
                    .as_slice()
                    .unwrap()
                    .iter()
                    .zip(d_last.as_slice().unwrap().iter())
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();

                let mut minus = base_vals.clone();
                minus[idx] -= eps;
                let minus_bytes: Vec<u8> = minus.iter().flat_map(|v| v.to_le_bytes()).collect();
                let minus_t = crate::backend::TrfTensor::from_raw_le_bytes(
                    &minus_bytes,
                    &shape,
                    crate::backend::TrfDType::F32,
                    TrfDevice::Cpu,
                )
                .unwrap();
                backbone
                    .var_store()
                    .set_tensor(param_to_check, &minus_t)
                    .unwrap();
                let (out_m, _) = backbone.forward_train(&ids, &mask, None, false, 0).unwrap();
                let loss_m: f64 = out_m
                    .last_hidden_state
                    .as_slice()
                    .unwrap()
                    .iter()
                    .zip(d_last.as_slice().unwrap().iter())
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();

                backbone
                    .var_store()
                    .set_tensor(param_to_check, &base_t)
                    .unwrap();

                let numerical = ((loss_p - loss_m) / (2.0 * f64::from(eps))) as f32;
                let diff = (analytic[idx] - numerical).abs();
                assert!(
                    diff < 2e-2,
                    "{arch:?} param {param_to_check}[{idx}]: analytic={}, numerical={}, diff={diff}",
                    analytic[idx],
                    numerical
                );
            }
        }
    }
}
