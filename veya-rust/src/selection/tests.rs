use super::*;
use crate::{Engine, Runtime};
use Outcome::*;
use laya::{ActionInfo, ChoiceAnswer, StateUsage};

fn catalog(policy: &ChoicePolicy) -> PreparedChoice {
    policy
        .prepare("Which category?", &[("z", "last"), ("a", "first")])
        .unwrap()
}

fn labels(questions: &QuestionSet) -> Vec<&str> {
    assert_eq!(questions.len(), 1);
    questions
        .get(ID)
        .unwrap()
        .as_choice()
        .unwrap()
        .labels()
        .collect()
}

fn selected(choice: &str, confidence: f64, margin: f64) -> Outcome {
    Selected {
        choice: choice.into(),
        confidence,
        margin,
    }
}

fn answer(label: &str, scores: [f64; 3], confidence: f64) -> Answer {
    Answer::Choice(ChoiceAnswer::new(
        label,
        ["a", "z", "other"]
            .into_iter()
            .map(String::from)
            .zip(scores)
            .collect(),
        0.9,
        confidence,
        ActionInfo {
            act_probability: 0.99,
        },
    ))
}

#[test]
fn missing_model_is_an_error() {
    assert!(matches!(
        Engine::open("", "", 1.try_into().unwrap()),
        Err(Error::ModelDirectory)
    ));
}

#[test]
fn missing_runtime_is_an_error() {
    assert!(matches!(
        Engine::open(".", "missing-dylib", 1.try_into().unwrap()),
        Err(Error::Runtime(_))
    ));
    assert!(matches!(
        Runtime::new(std::path::Path::new("missing-dylib"), 1.try_into().unwrap()),
        Err(Error::Runtime(_))
    ));
}

#[test]
fn configured_token_limits_are_exclusive() {
    let config = LayaConfig::parse(r#"{"max_len":128,"head_max_len":40}"#).unwrap();
    let p = catalog(&ChoicePolicy::default());
    for (limit, boundary) in [(InputLimit::Head, 40), (InputLimit::Model, 128)] {
        assert!(!limit.reached(boundary - 1, &config));
        for input_tokens in [boundary, boundary + 1] {
            let usage = laya::Usage {
                input_tokens,
                output_tokens: 0,
            };
            let result = LayaResult::new("test", vec![], Default::default(), usage);
            assert_eq!(
                p.decode(&p.first[0], Ok(result), &config, limit).unwrap(),
                Truncated
            );
        }
    }
    assert!(!InputLimit::None.reached(u32::MAX, &config));
    let incomplete = LayaResult::new("test", vec![], Default::default(), Default::default());
    assert_eq!(
        p.decode(&p.first[0], Ok(incomplete), &config, InputLimit::None)
            .unwrap(),
        InvalidOutput
    );
}

#[test]
fn truncation_and_collapsed_options_are_always_rejected() {
    let mut usage = StateUsage {
        state_tokens: 32,
        state_tokens_dropped: 0,
        truncated: false,
        truncated_questions: vec![],
        options: Default::default(),
    };
    assert!(!truncated(&usage));
    usage.truncated = true;
    assert!(truncated(&usage));
    usage.truncated = false;
    usage.state_tokens_dropped = 1;
    assert!(truncated(&usage));
    usage.state_tokens_dropped = 0;
    usage.truncated_questions.push(ID.to_string());
    assert!(truncated(&usage));
    usage.truncated_questions.clear();
    usage.options.insert(
        ID.to_string(),
        laya::answers::OptionUsage {
            total: 3,
            distinct: 2,
            tokens_per_option: Some(4),
        },
    );
    assert!(truncated(&usage));
}

#[test]
fn only_missing_option_markers_are_a_budget_error() {
    let p = catalog(&ChoicePolicy::default());
    let config = LayaConfig::parse("{}").unwrap();
    let decode = |e| p.decode(&p.first[0], Err(e), &config, InputLimit::None);
    let truncated = LayaError::NoMarkers {
        id: ID.into(),
        actual_markers: 1,
        expected_markers: 3,
        head_max_len: 32,
        max_len: 64,
    };
    assert_eq!(decode(truncated).unwrap(), Truncated);
    assert!(matches!(
        decode(LayaError::Onnx("session failed".into())),
        Err(Error::Inference(_))
    ));
}

#[test]
fn rejects_bad_inputs_before_inference() {
    for options in [
        &[][..],
        &[("other", "")],
        &[(" ", "")],
        &[("x", ""), ("x", "")],
    ] {
        assert!(ChoicePolicy::default().prepare("?", options).is_err());
    }
    for policy in [
        ChoicePolicy {
            group_size: 0,
            ..Default::default()
        },
        ChoicePolicy {
            min_margin: f64::NAN,
            ..Default::default()
        },
        ChoicePolicy {
            min_confidence: 1.01,
            ..Default::default()
        },
    ] {
        assert!(policy.prepare("?", &[("x", "")]).is_err());
    }
}

#[test]
fn canonical_groups_and_singleton_reverse() {
    let policy = ChoicePolicy {
        group_size: 2,
        ..Default::default()
    };
    let p = policy
        .prepare("?", &[("🦀", ""), ("z", ""), ("\u{e000}", "")])
        .unwrap();
    assert_eq!(labels(&p.first[0]), ["z", "\u{e000}", "other"]);
    assert_eq!(labels(&p.reversed[0]), ["\u{e000}", "z", "other"]);
    assert_eq!(labels(&p.first[1]), ["🦀", "other"]);
    assert_eq!(labels(&p.reversed[1]), ["other", "🦀"]);
}

#[test]
fn grouping_preserves_borrowed_order_and_moves_only_singleton_fallbacks() {
    for (canonical_order, labels_in) in [
        (false, ["c", "a", "b", "e", "d"]),
        (true, ["a", "b", "c", "d", "e"]),
    ] {
        let policy = ChoicePolicy {
            group_size: 2,
            canonical_order,
            fallback_label: "skip".into(),
            ..Default::default()
        };
        let p = policy
            .prepare("?", &labels_in.map(|label| (label, "")))
            .unwrap();
        assert_eq!((p.first.len(), p.reversed.len()), (3, 3));
        for (i, pair) in labels_in.as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(labels(&p.first[i]), [pair[0], pair[1], "skip"]);
            assert_eq!(labels(&p.reversed[i]), [pair[1], pair[0], "skip"]);
        }
        assert_eq!(labels(&p.first[2]), [labels_in[4], "skip"]);
        assert_eq!(labels(&p.reversed[2]), ["skip", labels_in[4]]);
    }
}

#[test]
fn canonical_text_collisions_include_the_fallback_across_groups() {
    let policy = ChoicePolicy {
        group_size: 1,
        fallback_label: "annen".into(),
        fallback_description: "Ås".into(),
        ..Default::default()
    };
    for catalog in [
        vec![("Ås", ""), ("A\u{30a}s", "")],
        vec![("owner", "Ås"), ("owner: A\u{30a}s", "")],
        vec![("annen: A\u{30a}s", "")],
    ] {
        assert!(matches!(
            policy.prepare("?", &catalog),
            Err(Error::InvalidChoice(_))
        ));
    }
    let p = policy
        .prepare("?", &[("Ås", "west"), ("A\u{30a}s", "east")])
        .unwrap();
    assert_eq!(labels(&p.first[0]), ["A\u{30a}s", "annen"]);
}

#[test]
fn rendered_collisions_are_rejected_before_grouping() {
    let policy = ChoicePolicy {
        group_size: 1,
        ..Default::default()
    };
    for catalog in [
        vec![("owner", "Johan"), ("owner: Johan", "")],
        vec![("A", "B: C"), ("A: B", "C")],
        vec![("other: none of these", "")],
    ] {
        assert!(matches!(
            policy.prepare("?", &catalog),
            Err(Error::InvalidChoice(_))
        ));
    }
    assert!(
        policy
            .prepare("?", &[("owner: Johan", "work"), ("owner", "Johan")])
            .is_ok()
    );
}

#[test]
fn catalog_checks_match_full_nfc_rendering() {
    let entries = [
        ("Å", ""),
        ("A\u{30a}", ""),
        ("\u{212b}", "x"),
        ("Å", "x"),
        ("Å: x", ""),
        ("A\u{30a}: x", "y"),
        ("Å", "x: y"),
        ("Å: x: y", ""),
        ("a", "\u{301}"),
        ("a: \u{301}", ""),
        ("x\u{301}", "z"),
        ("x\u{301}: z", ""),
        ("x:", " "),
        ("x::  ", ""),
    ];
    let render = |(label, description): (&str, &str)| {
        if description.is_empty() {
            label.nfc().collect::<String>()
        } else {
            format!("{label}: {description}").nfc().collect()
        }
    };
    for a in entries {
        for b in entries {
            let distinct = a.0 != b.0 && render(a) != render(b);
            let sparse = [("first", ""), a, ("middle", ""), ("last", "")];
            assert_eq!(
                check_catalog(&[a, b], None).is_ok(),
                distinct,
                "{a:?} {b:?}"
            );
            assert_eq!(
                check_catalog(&sparse, Some(b)).is_ok(),
                distinct,
                "{a:?} {b:?}"
            );
        }
    }
    let shared = [("a", "x"), ("a: y", ""), ("a: z", ""), ("b", ""), ("c", "")];
    assert!(check_catalog(&shared, None).is_ok());
}

#[test]
fn one_pass_can_preserve_caller_order() {
    let p = catalog(&ChoicePolicy {
        canonical_order: false,
        verify_order: false,
        ..Default::default()
    });
    assert_eq!(labels(&p.first[0]), ["z", "a", "other"]);
    assert!(p.reversed.is_empty());
    let d = p.evaluate(|_| Ok(selected("z", 0.8, 0.6))).unwrap();
    assert_eq!(d.passes, 1);
}

#[test]
fn score_and_margin_guards() {
    let p = catalog(&ChoicePolicy {
        min_margin: 0.3,
        ..Default::default()
    });
    let check = |a| p.validate(&p.first[0], &a);
    assert_eq!(
        check(answer("a", [0.8, 0.1, 0.1], 0.9)),
        selected("a", 0.8, 0.7)
    );
    assert_eq!(
        check(answer("z", [0.1, 0.8, 0.1], 0.75)),
        selected("z", 0.75, 0.7)
    );
    assert_eq!(check(answer("a", [0.7, 0.2, 0.1], 0.9)), LowConfidence);
    assert_eq!(check(answer("a", [0.8, 0.1, 0.1], 0.6)), LowConfidence);
    assert_eq!(check(answer("a", [0.6, 0.4, 0.0], 0.9)), LowMargin);
    assert_eq!(check(answer("other", [0.5, 0.0, 0.5], 0.9)), LowMargin);
    assert_eq!(check(answer("other", [0.1, 0.1, 0.8], 0.9)), NoMatch);
    let stale =
        answer("a", [0.8, 0.1, 0.1], 0.8).with_gate_verdict(false, Some("passed"), Some(0.9));
    assert_eq!(check(stale), LowConfidence);
}

#[test]
fn malformed_outputs_never_select() {
    let p = catalog(&ChoicePolicy::default());
    let mut wrong_labels = answer("a", [0.8, 0.1, 0.1], 0.9);
    if let Answer::Choice(a) = &mut wrong_labels {
        a.probabilities.shift_remove("other");
        a.probabilities.insert("invented".into(), 0.1);
    }
    for (confidence, act_probability) in [(f64::NAN, 1.0), (0.9, f64::INFINITY)] {
        let invalid = Answer::Choice(ChoiceAnswer::new(
            "a",
            ["a", "z", "other"]
                .into_iter()
                .map(String::from)
                .zip([0.8, 0.1, 0.1])
                .collect(),
            confidence,
            0.8,
            ActionInfo { act_probability },
        ));
        assert_eq!(p.validate(&p.first[0], &invalid), InvalidOutput);
    }
    for a in [
        wrong_labels,
        answer("a", [f64::NAN, 0.1, 0.1], 0.9),
        answer("a", [1.1, -0.2, 0.1], 0.9),
        answer("a", [0.8, 0.2, 0.2], 0.9),
        answer("a", [0.8, 0.1, 0.1], f64::INFINITY),
        answer("z", [0.8, 0.1, 0.1], 0.9),
    ] {
        assert_eq!(p.validate(&p.first[0], &a), InvalidOutput);
    }
}

#[test]
fn no_retry_for_failed_first_pass_or_competing_groups() {
    let p = catalog(&ChoicePolicy {
        group_size: 1,
        ..Default::default()
    });
    for (results, expected) in [
        ([selected("a", 0.9, 0.8), selected("z", 0.9, 0.8)], Conflict),
        ([LowConfidence, LowMargin], LowMargin),
        ([NoMatch, LowConfidence], LowConfidence),
        ([selected("a", 0.9, 0.8), InvalidOutput], InvalidOutput),
    ] {
        let mut steps = results.into_iter();
        let d = p.evaluate(|_| Ok(steps.next().unwrap())).unwrap();
        assert_eq!(
            d,
            Decision {
                outcome: expected,
                passes: 1
            }
        );
    }
}

#[test]
fn verification_requires_agreement_and_uses_lower_scores() {
    let p = catalog(&ChoicePolicy::default());
    for (next, expected) in [
        (selected("a", 0.85, 0.7), selected("a", 0.8, 0.7)),
        (selected("z", 0.9, 0.8), OrderSensitive),
        (NoMatch, OrderSensitive),
        (Truncated, Truncated),
        (InvalidOutput, InvalidOutput),
    ] {
        let mut steps = [selected("a", 0.8, 0.75), next].into_iter();
        let d = p.evaluate(|_| Ok(steps.next().unwrap())).unwrap();
        assert_eq!(
            d,
            Decision {
                outcome: expected,
                passes: 2
            }
        );
    }
}
