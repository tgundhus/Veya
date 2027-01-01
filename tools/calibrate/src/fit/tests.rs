use super::*;

fn rows(record: Value, n: usize) -> Vec<Row> {
    (0..n).map(|_| Row::parse(&record).unwrap()).collect()
}

#[test]
fn malformed_records_are_refused() {
    for invalid in [
        json!([3, [1], [1]]),
        json!([0, [1, 0], [1]]),
        json!(["choice", [1, 0], [2, -1]]),
        json!(["choice", [1, 0], [0.3, 0.3]]),
        json!({"qtype":"score","logits":[],"target":[]}),
        json!({"qtype":1,"logits":[0],"target":[1],"k":false}),
        json!([2, [1, 0], [1, 0], 3]),
        json!([0, [1e200], [1]]),
    ] {
        assert!(Row::parse(&invalid).is_none());
    }
}

#[test]
fn noul_requires_two_unpadded_options_in_both_formats() {
    for record in [
        json!(["noul", [1], [1]]),
        json!([2, [1, 0, -1], [1, 0, 0]]),
        json!({"qtype":2,"logits":[1,0],"target":[1,0],"k":1}),
        json!({"qtype":"noul","logits":[1,0,0],"target":[1,0,0],"k":3}),
    ] {
        assert!(Row::parse(&record).is_none(), "{record}");
    }
    for record in [
        json!([2, [1, 0, -1], [1, 0, 0], 2]),
        json!({"qtype":"noul","logits":[1,0,0],"target":[1,0,0],"k":2}),
    ] {
        let row = Row::parse(&record).unwrap();
        assert_eq!(row.bucket, "noul:2");
        assert_eq!(row.logits.len(), 2);
    }
}

#[test]
fn rejects_invalid_temperatures_before_a_refit() {
    for bad in [
        json!(0),
        json!(-1),
        json!("0"),
        json!(" -0.1 "),
        json!(""),
        json!("NaN"),
        json!("inf"),
        json!("1e999"),
        Value::Null,
        json!(true),
    ] {
        assert!(Temperatures::from_config(&json!({"temperature":[1,bad,1]})).is_none());
        assert!(
            Temperatures::from_config(&json!({"temperature_by_options":{"score:2":bad}})).is_none()
        );
    }
    for bad in [json!([1, 2]), json!([1, 2, 3, 4]), json!("1")] {
        assert!(Temperatures::from_config(&json!({"temperature":bad})).is_none());
    }
}

#[test]
fn legacy_temperatures_use_runtime_bounds_without_rewriting_unfitted_values() {
    let mut config = json!({
        "temperature":[" 1.2 ", 0.2, "3e0"],
        "temperature_by_options":{"noul:2":"7.5"}
    });
    let mut c = Temperatures::from_config(&config).unwrap();
    let bounded = Temperatures::from_config(&json!({
        "temperature":[1.2, MIN_T, 3],
        "temperature_by_options":{"noul:2":MAX_T}
    }))
    .unwrap();
    let data = [0, 1, 2].map(|kind| Row::parse(&json!([kind, [3, 0], [1, 0]])).unwrap());
    assert_eq!(c.evaluate(&data), bounded.evaluate(&data));
    c.refit(&rows(json!([0, [2, 0], [1, 0]]), MIN_TYPE));
    c.apply(&mut config);
    assert_eq!(config["temperature"], json!([MIN_T, 0.2, 3.0]));
    assert_eq!(config["temperature_by_options"]["noul:2"], 7.5);
}

#[test]
fn fits_known_optimum_ignoring_padding_and_shift() {
    let mut c = Temperatures::from_config(&json!({})).unwrap();
    let mut data = rows(json!([0, [-10000, -10004, 100], [0.8, 0.2, 0], 2]), 5);
    data.extend(rows(json!(["choice", [4, 0], [0.8, 0.2]]), 5));
    c.refit(&data);
    assert!((c.by_type[0] - 4.0 / 4_f64.ln()).abs() < 1e-8);
    assert!(c.by_bucket.is_empty());
}

#[test]
fn floors_buckets_and_preserves_unrelated_types() {
    let mut config = json!({"temperature":[1,2,3],"temperature_by_options":{"choice:2":1.5,"score:3-5":1.4},"meta":42});
    let mut c = Temperatures::from_config(&config).unwrap();
    let mut data = rows(json!([0, [0, 1], [1, 0]]), 9);
    c.refit(&data);
    assert_eq!(c.by_bucket["choice:2"], 1.5);
    data.extend(rows(json!([0, [2, 0, 1], [1, 0, 0]]), MIN_BUCKET));
    c.refit(&data);
    assert_eq!(c.by_bucket["choice:3-5"], MIN_T);
    assert!(!c.by_bucket.contains_key("choice:2"));
    assert_eq!(c.by_bucket["score:3-5"], 1.4);
    assert_eq!(c.by_type[2], 3.0);
    c.apply(&mut config);
    assert_eq!(config["meta"], 42);
    assert_eq!(config["temperature_by_options"]["choice:3-5"], MIN_T);
}

#[test]
fn flat_rows_cannot_replace_a_type_or_its_existing_overrides() {
    let mut config = json!({
        "temperature":[2.5, 2, 1], "temperature_by_options":{"choice:2":1.4}, "meta":42
    });
    let mut c = Temperatures::from_config(&config).unwrap();
    let mut data = rows(json!(["choice", [1], [1]]), MIN_TYPE);
    data.extend(rows(json!([0, [3, 3, 9], [1, 0, 0], 2]), 1));
    let flat = c.refit(&data);
    assert_eq!(flat["fitted_types"], json!([]));
    assert_eq!(flat["n_informative_by_bucket"]["choice:2"], 0);

    data.extend(rows(json!([0, [2, 0], [1, 0]]), MIN_TYPE - 1));
    data.extend(rows(json!([1, [3, 2], [0, 1]]), MIN_TYPE));
    let fit = c.refit(&data);
    assert_eq!(fit["fitted_types"], json!(["score"]));
    assert_eq!(fit["n"], data.len());
    assert_eq!(fit["n_by_bucket"]["choice:2"], MIN_TYPE * 2);
    assert_eq!(fit["n_informative"], MIN_TYPE * 2 - 1);
    assert_eq!(fit["n_informative_by_bucket"]["choice:2"], MIN_TYPE - 1);
    assert_eq!(c.evaluate(&data)["n"], data.len());
    c.apply(&mut config);
    assert_eq!(config["temperature"], json!([2.5, MAX_T, 1.0]));
    assert_eq!(config["temperature_by_options"]["choice:2"], 1.4);
    assert_eq!(config["meta"], 42);
}

#[test]
fn bucket_floor_counts_only_informative_rows() {
    let mut c = Temperatures::from_config(&json!({})).unwrap();
    let record = json!([0, [2, 0], [1, 0]]);
    let mut data = rows(record.clone(), MIN_BUCKET - 1);
    data.push(Row::parse(&json!([0, [2, 2], [0, 1]])).unwrap());
    let fit = c.refit(&data);
    assert_eq!(fit["n_by_bucket"]["choice:2"], MIN_BUCKET);
    assert_eq!(fit["n_informative_by_bucket"]["choice:2"], MIN_BUCKET - 1);
    assert_eq!(c.by_type[0], MIN_T);
    assert!(c.by_bucket.is_empty());
    data.push(Row::parse(&record).unwrap());
    c.refit(&data);
    assert_eq!(c.by_bucket["choice:2"], MIN_T);
}

#[test]
fn neutral_on_flat_rows_and_clamps_extreme_optima() {
    let mut c = Temperatures::from_config(&json!({})).unwrap();
    let mut data = rows(json!([0, [1], [1]]), 12);
    data.extend(rows(json!(["score", [3, 1, 0], [0, 0, 1]]), 12));
    data.extend(rows(json!(["noul", [1, 2], [0, 1]]), 12));
    c.refit(&data);
    assert_eq!(c.by_type, [1.0, MAX_T, MIN_T]);
}
