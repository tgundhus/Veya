use super::*;
use serde_json::json;
use std::io::Write;

// A real sequential graph with a tiny vocabulary. Residual paths are identity,
// so the nonzero type embedding has an analytic score independent of padding.
fn fixture(root: &Path) -> Result<Options> {
    let checkpoint = root.join("input");
    fs::create_dir_all(checkpoint.join("encoder"))?;
    fs::create_dir(checkpoint.join("tokenizer"))?;
    let config = json!({
        "model_type":"modernbert","hidden_size":4,"num_hidden_layers":2,
        "num_attention_heads":1,"intermediate_size":4,"vocab_size":8,
        "layer_types":["full_attention","sliding_attention"]
    });
    fs::write(checkpoint.join("encoder/config.json"), config.to_string())?;
    fs::write(
        checkpoint.join("rl_agent_config.json"),
        r#"{ "head_layers":1,"max_len":32, "temperature":[1.6369030475616455,1.25,2],
            "temperature_by_options":{"choice:11+":0.10058280825614929} }"#,
    )?;
    fs::write(
        checkpoint.join("tokenizer/tokenizer.json"),
        r#"{"model":{"type":"BPE","vocab":{"test":0,"other":6},"merges":[]},"added_tokens":[{"id":7}]}"#,
    )?;
    let mut header = json!({});
    let mut data = Vec::new();
    let mut append = |name: &str, dims: &[usize]| {
        let begin = data.len();
        for i in 0..dims.iter().product::<usize>() {
            let value: f32 = match name {
                "type_emb.weight" if i % 4 == 0 => 1.,
                "type_emb.weight" if i % 4 == 1 => -1.,
                "head.layers.0.self_attn.in_proj_weight" => i as f32 / 64.,
                "scorer.1.weight" if i % 5 == 0 => 1.,
                "scorer.3.weight" if i == 0 => 1.,
                "scorer.3.bias" => 0.25,
                "act_head.2.bias" => [0.5, -0.5][i],
                _ if name.ends_with(".weight") && dims.len() == 1 => 1.,
                _ => 0.,
            };
            data.extend_from_slice(&half::f16::from_f32(value).to_le_bytes());
        }
        header[name] = json!({"data_offsets":[begin,data.len()],"shape":dims,"dtype":"F16"});
    };
    append("encoder.embeddings.tok_embeddings.weight", &[8, 4]);
    append("encoder.embeddings.norm.weight", &[4]);
    append("encoder.final_norm.weight", &[4]);
    for layer in 0..2 {
        let prefix = format!("encoder.layers.{layer}");
        if layer == 1 {
            append(&format!("{prefix}.attn_norm.weight"), &[4]);
        }
        append(&format!("{prefix}.attn.Wqkv.weight"), &[12, 4]);
        append(&format!("{prefix}.attn.Wo.weight"), &[4, 4]);
        append(&format!("{prefix}.mlp_norm.weight"), &[4]);
        append(&format!("{prefix}.mlp.Wi.weight"), &[8, 4]);
        append(&format!("{prefix}.mlp.Wo.weight"), &[4, 4]);
    }
    append("type_emb.weight", &[3, 4]);
    append("head.layers.0.self_attn.in_proj_weight", &[12, 4]);
    append("head.layers.0.self_attn.in_proj_bias", &[12]);
    for key in ["head.layers.0.norm1", "head.layers.0.norm2", "scorer.0"] {
        append(&format!("{key}.weight"), &[4]);
        append(&format!("{key}.bias"), &[4]);
    }
    for (key, rows, cols) in [
        ("head.layers.0.self_attn.out_proj", 4, 4),
        ("head.layers.0.linear1", 16, 4),
        ("head.layers.0.linear2", 4, 16),
        ("scorer.1", 4, 4),
        ("scorer.3", 1, 4),
        ("act_head.0", 256, 8),
        ("act_head.2", 2, 256),
    ] {
        append(&format!("{key}.weight"), &[rows, cols]);
        append(&format!("{key}.bias"), &[rows]);
    }
    let mut file = fs::File::create(checkpoint.join("model.safetensors"))?;
    let header = serde_json::to_vec(&header)?;
    file.write_all(&(header.len() as u64).to_le_bytes())?;
    file.write_all(&header)?;
    file.write_all(&data)?;
    Ok(Options {
        checkpoint,
        output: root.join("export"),
        training: true,
        precision: Precision::Float,
    })
}

#[test]
fn produces_shared_trainable_graph_and_quantized_copy() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let mut opts = fixture(tmp.path())?;
    export(&opts)?;
    assert!(export(&opts).is_err());
    let normal = fs::read(opts.output.join("model.onnx"))?;
    let train = fs::read(opts.output.join("model.train.onnx"))?;
    let marker = b"scorer_features";
    assert!(!normal.windows(marker.len()).any(|window| window == marker));
    assert!(train.windows(marker.len()).any(|window| window == marker));
    assert_eq!(
        fs::read(opts.output.join("rl_agent_config.json"))?,
        fs::read(opts.checkpoint.join("rl_agent_config.json"))?
    );
    assert_eq!(
        fs::read(opts.output.join("tokenizer/tokenizer.json"))?,
        fs::read(opts.checkpoint.join("tokenizer/tokenizer.json"))?
    );
    let (meta, _) = config(&opts.output.join("training.json"))?;
    let scorer = fs::read(opts.output.join("scorer.bin"))?;
    assert_eq!(meta["hidden_size"], 4);
    assert_eq!(meta["weights"]["scorer.3.bias"]["offset"], 16);
    assert_eq!(scorer.len(), 20);
    assert_eq!(&scorer[16..], &0.25_f32.to_le_bytes());
    let size = fs::metadata(opts.output.join("model.onnx.data"))?.len();
    opts.output = tmp.path().join("int8");
    opts.precision = Precision::Tensor;
    opts.training = false;
    export(&opts)?;
    let data = fs::read(opts.output.join("model.onnx.data"))?;
    assert!((data.len() as u64) < size);
    let projection: Vec<_> = (0..48)
        .flat_map(|i| (i as f32 / 64.).to_le_bytes())
        .collect();
    assert!(data.windows(projection.len()).any(|w| w == projection));
    assert!(!opts.output.join("scorer.bin").exists());
    Ok(())
}

#[test]
fn special_token_config_is_preserved_in_laya_lookup_order() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let mut opts = fixture(tmp.path())?;
    let special = "tokenizer/tokenizer_config.json";
    let fallback = br#"{"mask_token":"<mask>"}"#;
    let nested = br#"{ "mask_token": "[MASK]" }"#;
    fs::write(opts.checkpoint.join("tokenizer_config.json"), fallback)?;
    export(&opts)?;
    assert_eq!(fs::read(opts.output.join(special))?, fallback);
    assert!(!opts.output.join("tokenizer_config.json").exists());
    opts.output = tmp.path().join("nested");
    fs::write(opts.checkpoint.join(special), b"[]")?;
    assert!(export(&opts).is_err());
    assert!(!opts.output.exists());
    fs::write(opts.checkpoint.join(special), nested)?;
    export(&opts)?;
    assert_eq!(fs::read(opts.output.join(special))?, nested);
    Ok(())
}

#[test]
fn unsupported_layout_leaves_no_partial_output() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let options = fixture(tmp.path())?;
    fs::write(
        options.checkpoint.join("rl_agent_config.json"),
        r#"{"option_layout":"parallel"}"#,
    )?;
    assert!(export(&options).is_err());
    assert!(!options.output.exists());
    Ok(())
}

#[test]
fn invalid_decision_config_never_publishes_a_graph() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let options = fixture(tmp.path())?;
    for (field, value) in [
        ("temperature", json!([1.0, 2.0])),
        ("temperature_by_options", json!([])),
        ("max_len", json!(-1)),
        ("head_max_len", json!(false)),
        ("head_layers", json!("1")),
        ("choice_adapter_width", json!(1)),
    ] {
        let mut cfg = json!({"head_layers":1});
        cfg[field] = value;
        fs::write(
            options.checkpoint.join("rl_agent_config.json"),
            cfg.to_string(),
        )?;
        assert!(export(&options).is_err(), "{field}");
        assert!(!options.output.exists());
    }
    Ok(())
}

#[test]
fn checks_vocabulary_and_special_tokens_against_encoder() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let options = fixture(tmp.path())?;
    let path = options.checkpoint.join("tokenizer/tokenizer.json");
    for tokenizer in [
        r#"{"model":{"vocab":{}}}"#,
        r#"{"model":{"vocab":{"bad":8}}}"#,
        r#"{"model":{"vocab":{"ok":1}},"added_tokens":[{"id":8}]}"#,
        r#"{"model":{"vocab":{"ok":1}}} {}"#,
    ] {
        fs::write(&path, tokenizer)?;
        assert!(export(&options).is_err());
        assert!(!options.output.exists());
    }
    fs::write(
        path,
        r#"{"model":{"type":"Unigram","vocab":[["a",0.0],["b",-1.0]]}}"#,
    )?;
    export(&options)
}

#[test]
#[ignore = "requires ORT_DYLIB_PATH pointing to a local ONNX Runtime CPU library"]
fn executes_dynamic_graphs_with_single_and_padded_markers() -> Result<()> {
    use ort::{session::Session, value::TensorRef};
    let env = ort::init_from(env::var_os("ORT_DYLIB_PATH").ok_or("missing ONNX runtime path")?)?
        .with_telemetry(false)
        .build()?;
    for precision in [Precision::Float, Precision::Tensor, Precision::Channel] {
        let tmp = tempfile::tempdir()?;
        let mut options = fixture(tmp.path())?;
        options.precision = precision;
        export(&options)?;
        for graph in ["model.onnx", "model.train.onnx"] {
            let mut session = Session::builder(&env)?
                .with_intra_threads(1)?
                .commit_from_file(options.output.join(graph))?;
            for (batch, len, markers) in [(1usize, 2usize, 1usize), (2, 5, 3)] {
                let ids = vec![1i64; batch * len];
                let mut mask = ids.clone();
                let mut positions = vec![0i64; batch * markers];
                let mut valid = vec![true; batch * markers];
                if batch > 1 {
                    mask[batch * len - 1] = 0;
                    valid[batch * markers - 1] = false;
                    positions[batch * markers - 1] = -1;
                }
                let qtype = vec![1i64; batch];
                let outputs=session.run(ort::inputs!{
                    "input_ids"=>TensorRef::from_array_view(([batch,len],ids.as_slice()))?,
                    "attention_mask"=>TensorRef::from_array_view(([batch,len],mask.as_slice()))?,
                    "marker_pos"=>TensorRef::from_array_view(([batch,markers],positions.as_slice()))?,
                    "marker_mask"=>TensorRef::from_array_view(([batch,markers],valid.as_slice()))?,
                    "qtype"=>TensorRef::from_array_view(([batch],qtype.as_slice()))?,
                })?;
                let (shape, logits) = outputs["logits"].try_extract_tensor::<f32>()?;
                assert_eq!(shape[..], [batch as i64, markers as i64]);
                for (active, &logit) in valid.iter().zip(logits) {
                    // GELU(1 / sqrt(0.5 + eps)) + 0.25
                    let expected = if *active { 1.553 } else { -1e4 };
                    assert!(
                        (logit - expected).abs()
                            < if precision != Precision::Float {
                                0.03
                            } else {
                                0.001
                            },
                        "{logit}"
                    );
                }
                let (shape, act) = outputs["act_logits"].try_extract_tensor::<f32>()?;
                assert_eq!(shape[..], [batch as i64, 2]);
                assert!(act.as_chunks::<2>().0.iter().all(|row| *row == [0.5, -0.5]));
                if graph == "model.train.onnx" {
                    let (shape, _) = outputs["scorer_features"].try_extract_tensor::<f32>()?;
                    assert_eq!(shape[..], [batch as i64, markers as i64, 4]);
                }
            }
        }
    }
    Ok(())
}
