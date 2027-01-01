use serde_json::json;
use veya_core::shortlist::{CachedEmbed, LayaShortlist, shortlist_choice, tournament};
use veya_core::{Engine, Error, Presets, Question, QuestionSet};

#[test]
fn lexical_ranking_keeps_order_for_ties_and_skips_small_catalogs() {
    let options = [("other", ""), ("login", "passord"), ("konto", "passord")];
    let result = shortlist_choice("PASSORD?", "", &options, 2).unwrap();
    assert_eq!(result.labels, ["login", "konto"]);
    let scores = result.scores.unwrap();
    assert_eq!(scores[0], scores[1]);
    assert!((scores[0] - 0.5_f64.sqrt()).abs() < 1e-12);
    let all = shortlist_choice("passord", "", &options, 3).unwrap();
    assert!(all.passthrough);
    assert_eq!(all.labels, ["other", "login", "konto"]);
    assert!(all.scores.is_none());
    let unique = shortlist_choice("åpne", "Hvilken?", &[("A", "ÅPNE"), ("B", "")], 1).unwrap();
    assert_eq!(unique.labels, ["A"]);
    assert!(shortlist_choice("a", "", &options, 0).is_err());
    assert!(shortlist_choice("a", "", &[("A", "A"), ("A", "B")], 1).is_err());
}

#[test]
fn equivalent_unicode_words_share_weight_without_changing_option_ids() {
    let labels = [("Ås", "kafé"), ("other", "unrelated"), ("A\u{30a}re", "by")];
    for query in ["ÅRE", "A\u{30a}RE"] {
        let rank = shortlist_choice(query, "", &labels, 1).unwrap();
        assert_eq!(rank.labels, ["A\u{30a}re"]);
        assert_eq!(rank.scores.unwrap(), [0.5_f64.sqrt()]);
    }
    let rank = shortlist_choice("A\u{30a}S Ås", "kafe\u{301}", &labels, 1).unwrap();
    assert_eq!(rank.labels, ["Ås"]);
    assert_eq!(rank.scores.unwrap(), [1.0]);
    let distinct = shortlist_choice("As", "", &[("Ås", ""), ("As", "")], 1).unwrap();
    assert_eq!(distinct.labels, ["As"]);
}

#[test]
fn sparse_lexical_ranks_include_zero_ties_after_repeated_matches() {
    let labels = [
        ("alpha", "another result first"),
        ("beta", "other result first"),
        ("gamma", "inbox work inbox inbox work"),
        ("delta", "other inbox work inbox"),
    ];
    let rank = shortlist_choice("inbox", "work", &labels, 3).unwrap();
    assert_eq!(rank.labels, ["gamma", "delta", "alpha"]);
    assert_eq!(
        rank.scores.unwrap(),
        [(2.0 / 3.0_f64).sqrt(), 0.5_f64.sqrt(), 0.0]
    );
    let miss = shortlist_choice("absent", "", &labels, 2).unwrap();
    assert_eq!(miss.labels, ["alpha", "beta"]);
    assert_eq!(miss.scores.unwrap(), [0.0, 0.0]);
}

#[test]
fn proportional_word_vectors_keep_caller_order_at_the_cutoff() {
    let options = [
        ("mail", "calendar chat home work notes events plans today"),
        ("chat", ""),
        ("files", ""),
    ];
    // 3 / sqrt(27) and 1 / sqrt(3) describe the same cosine.
    let rank = |k| shortlist_choice("mail calendar", "chat", &options, k).unwrap();
    assert_eq!(rank(1).labels, ["mail"]);
    let tied = rank(2);
    assert_eq!(tied.labels, ["mail", "chat"]);
    let scores = tied.scores.unwrap();
    assert_eq!(scores[0], scores[1]);
    assert!((scores[0] - (1.0_f64 / 3.0).sqrt()).abs() < 1e-12);
    let empty = shortlist_choice("", "", &options, 2).unwrap();
    assert_eq!(empty.labels, ["mail", "chat"]);
    assert_eq!(empty.scores.unwrap(), [0.0, 0.0]);
}

#[test]
fn sparse_lexical_queries_preserve_validation_cutoff_and_duplicate_weights() {
    let entries = [
        ("work", "CALENDAR calendar"),
        ("calendar", "calendar calendar"),
        ("notes", "quick notes"),
        ("music", "radio"),
    ];
    for state in ["", "...", "☀ !"] {
        let result = shortlist_choice(state, "", &entries, 2).unwrap();
        assert_eq!(result.labels, ["work", "calendar"]);
        assert_eq!(result.scores.unwrap(), [0.0, 0.0]);
        assert!(!result.passthrough);
        assert!(shortlist_choice(state, "", &[("a", ""), ("a", "")], 1).is_err());
    }
    let rank = shortlist_choice("", "calendar calendar", &entries, 2).unwrap();
    assert_eq!(rank.labels, ["calendar", "work"]);
    assert_eq!(rank.scores.unwrap(), [1.0, 0.5_f64.sqrt()]);
    let rank = shortlist_choice("radio notes", "quick", &entries, 2).unwrap();
    assert_eq!(rank.labels, ["notes", "music"]);
    assert_eq!(
        rank.scores.unwrap(),
        [(2.0_f64 / 3.0).sqrt(), (1.0_f64 / 6.0).sqrt()]
    );
}

#[test]
fn large_lexical_cutoffs_preserve_unicode_terms_and_binary_weights() {
    // The capital dotted I expands when lowercased. A plain i is a different
    // term. Repeating the Norwegian word must not change a document's weight.
    let names: Vec<_> = (0..1000).map(|i| format!("app{i}")).collect();
    let descriptions = ["istanbul", "Åpne åPNE", "notes", "åpne ÅPNE İSTANBUL"];
    let options: Vec<_> = names
        .iter()
        .enumerate()
        .map(|(i, name)| (name.as_str(), descriptions[i % 4]))
        .collect();
    let expected: Vec<_> = (3..1000)
        .step_by(4)
        .chain((1..1000).step_by(4))
        .chain((0..1000).step_by(2))
        .collect();
    for k in [1, 8, 250, 301, 500, 999] {
        let result = shortlist_choice("ÅPNE", "İstanbul", &options, k).unwrap();
        let scores = result.scores.unwrap();
        assert_eq!((result.labels.len(), scores.len()), (k, k));
        for (rank, &index) in expected[..k].iter().enumerate() {
            assert_eq!(result.labels[rank], names[index]);
            let cosine = match index % 4 {
                3 => 2.0 / 6.0_f64.sqrt(),
                1 => 0.5,
                _ => 0.0,
            };
            assert!((scores[rank] - cosine).abs() < 1e-12);
        }
    }
}

#[test]
fn embedding_ranking_uses_signed_cosines_and_a_caller_owned_cache() {
    let cache = CachedEmbed::with_maxsize(
        |texts| {
            Ok(texts
                .iter()
                .map(|text| match text.as_str() {
                    "opposite" => vec![-1.0],
                    "missing" => vec![f64::NAN],
                    "Which?\nhello" | "best: greeting" => vec![1.0],
                    other => panic!("unexpected embedding input {other:?}"),
                })
                .collect())
        },
        4,
    )
    .unwrap();
    let rank = |k| {
        LayaShortlist::shortlist_choice(
            &json!("hello"),
            [("opposite", ""), ("missing", ""), ("best", "greeting")],
            |texts| cache.embed(texts),
            k,
            Some(&json!("Which?")),
        )
        .unwrap()
    };
    assert_eq!(rank(3), ["opposite", "missing", "best"]);
    assert_eq!(cache.cache_info().size, 0);
    assert_eq!(rank(2), ["best", "missing"]);
    assert_eq!(rank(1), ["best"]);
    assert_eq!(cache.cache_info().hits, 4);
    cache.cache_clear();
    assert_eq!(cache.cache_info().size, 0);
}

#[test]
fn balanced_elimination_preserves_description_and_membership() {
    let options = [
        ("A", "a"),
        ("B", "b"),
        ("C", "c"),
        ("D", "d"),
        ("E", "e"),
        ("F", "f"),
        ("G", "g"),
    ];
    let mut sizes = Vec::new();
    let result = tournament(&options, 2, |groups| {
        sizes.push(groups.iter().map(Vec::len).collect::<Vec<_>>());
        assert!(groups.iter().flatten().all(|item| options.contains(item)));
        Ok(groups
            .iter()
            .map(|group| group.last().unwrap().0.to_string())
            .collect())
    })
    .unwrap();
    assert_eq!(sizes, [vec![1, 2, 2, 2], vec![2, 2]]);
    assert_eq!(result.labels, ["C", "G"]);
    assert_eq!(result.rounds, 2);
    assert_eq!(result.n, 7);
    let all = tournament(&options, 7, |_| panic!("unnecessary round")).unwrap();
    assert_eq!(all.rounds, 0);
    assert_eq!(all.labels.len(), 7);
}

#[test]
fn invalid_rounds_never_advance() {
    let options = [("A", ""), ("B", ""), ("C", ""), ("D", "")];
    assert!(tournament(&options, 1, |_| panic!("invalid group size")).is_err());
    assert!(tournament(&[], 2, |_| panic!("empty catalog")).is_err());
    assert!(matches!(
        tournament(&options, 2, |_| Ok(vec!["A".into()])),
        Err(Error::InvalidOutput)
    ));
    assert!(matches!(
        tournament(&options, 2, |_| Ok(vec!["C".into(), "A".into()])),
        Err(Error::InvalidOutput)
    ));
    assert!(matches!(
        tournament(&options, 2, |_| Err(Error::Truncated)),
        Err(Error::Truncated)
    ));
}

#[test]
fn unicode_renderings_are_checked_before_cutoff_without_rewriting_labels() {
    let options = [("Ås", ""), ("other", ""), ("A\u{30a}s", "")];
    for k in [1, options.len()] {
        assert!(matches!(
            shortlist_choice("Ås", "", &options, k),
            Err(Error::InvalidChoice(_))
        ));
    }
    assert!(matches!(
        tournament(&options, 2, |_| panic!("ambiguous input reached the model")),
        Err(Error::InvalidChoice(_))
    ));
    let pair = [("As", ""), ("A\u{30a}s", "")];
    assert_eq!(
        shortlist_choice("Ås", "", &pair, 1).unwrap().labels,
        ["A\u{30a}s"]
    );
}

#[test]
fn equivalent_renderings_cannot_be_resolved_by_elimination() {
    let options = [("inbox", "work"), ("personal", ""), ("inbox: work", "")];
    assert!(matches!(
        shortlist_choice("work", "Where?", &options, 1),
        Err(Error::InvalidChoice(_))
    ));
    assert!(matches!(
        tournament(&options, 2, |_| panic!("ambiguous input reached the model")),
        Err(Error::InvalidChoice(_))
    ));
}

#[test]
fn presets_keep_their_typed_question_contract() {
    let email = Presets::email(Some([("billing", "invoices"), ("support", "access")]));
    assert_eq!(
        email["category"]
            .as_choice()
            .unwrap()
            .labels()
            .collect::<Vec<_>>(),
        ["billing", "support"]
    );
    assert!(email["is_spam"].as_noul().is_some());
    assert!(email["urgency"].as_score().is_some());
    assert!(Presets::triage()["intent"].as_choice().is_some());
    assert!(Presets::guard()["prompt_injection"].as_noul().is_some());
    assert!(Presets::moderation()["severity"].as_score().is_some());
    assert!(Presets::router()["needs_tools"].as_noul().is_some());
}

#[test]
#[ignore = "requires local English ONNX export and ONNX Runtime"]
fn native_reductions_reject_ambiguous_options_before_narrowing() -> Result<(), Error> {
    let engine = Engine::open(
        std::env::var_os("VEYA_TEST_MODEL").expect("set VEYA_TEST_MODEL"),
        std::env::var_os("ORT_DYLIB_PATH").expect("set ORT_DYLIB_PATH"),
        2.try_into().unwrap(),
    )?;
    for (label, description) in [
        ("Ås: work", json!(null)),
        ("Ås: work", json!("")),
        ("A\u{30a}s", json!("work")),
        (" ", json!("company")),
    ] {
        let questions = QuestionSet::new().with(
            "mailbox",
            Question::choice(
                "Which mailbox?",
                [
                    ("Ås", json!("work")),
                    ("personal", json!(null)),
                    (label, description),
                ],
            )?,
        )?;
        assert!(matches!(
            engine.predict_shortlist("work", &questions, |_| panic!("unexpected embedding"), 2),
            Err(Error::InvalidChoice(_))
        ));
        assert!(matches!(
            engine.predict_tournament("work", &questions, 2),
            Err(Error::InvalidChoice(_))
        ));
    }
    Ok(())
}

#[test]
#[ignore = "requires local English ONNX export and ONNX Runtime"]
fn native_reductions_preserve_mixed_questions() -> Result<(), Error> {
    let engine = Engine::open(
        std::env::var_os("VEYA_TEST_MODEL").expect("set VEYA_TEST_MODEL"),
        std::env::var_os("ORT_DYLIB_PATH").expect("set ORT_DYLIB_PATH"),
        2.try_into().unwrap(),
    )?;
    let questions = QuestionSet::new()
        .with(
            "team",
            Question::choice_labels("Which team?", ["access", "billing", "shipping", "sales"])?,
        )?
        .with("urgent", Question::noul("Is this urgent?", "no", "yes"))?;
    let state = "Please refund the duplicate charge.";
    let result = engine.predict_shortlist(
        state,
        &questions,
        |texts| {
            Ok(texts
                .iter()
                .map(|text| match text.as_str() {
                    "shipping" | "access" => vec![0.0, 1.0],
                    _ => vec![1.0, 0.0],
                })
                .collect())
        },
        2,
    )?;
    let ranking = &result.shortlist().unwrap()["team"];
    assert_eq!(ranking.labels, ["billing", "sales"]);
    assert!(result.get("urgent").unwrap().as_noul().is_some());
    assert!(
        ranking
            .labels
            .contains(&result.get("team").unwrap().as_choice().unwrap().choice)
    );
    let result = engine.predict_tournament(state, &questions, 2)?;
    let bracket = &result.tournament().unwrap()["team"];
    assert_eq!((bracket.n, bracket.rounds, bracket.labels.len()), (4, 1, 2));
    assert!(
        bracket
            .labels
            .contains(&result.get("team").unwrap().as_choice().unwrap().choice)
    );
    assert!(result.get("urgent").unwrap().as_noul().is_some());
    Ok(())
}

#[test]
#[ignore = "requires local English ONNX export and ONNX Runtime"]
fn invalid_reduction_limits_take_precedence_over_catalog_errors() -> Result<(), Error> {
    let engine = Engine::open(
        std::env::var_os("VEYA_TEST_MODEL").expect("set VEYA_TEST_MODEL"),
        std::env::var_os("ORT_DYLIB_PATH").expect("set ORT_DYLIB_PATH"),
        2.try_into().unwrap(),
    )?;
    let questions = QuestionSet::new().with(
        "team",
        Question::choice_labels("Which team?", ["access", " ", "sales"])?,
    )?;
    assert!(matches!(
        engine.predict_shortlist("work", &questions, |_| panic!("unexpected embedding"), 0),
        Err(Error::InvalidInput)
    ));
    for size in [0, 1] {
        assert!(matches!(
            engine.predict_tournament("work", &questions, size),
            Err(Error::InvalidInput)
        ));
    }
    Ok(())
}

#[test]
#[ignore = "requires local English ONNX export and ONNX Runtime"]
fn extreme_embedding_scales_preserve_signed_ranks_and_ties() -> Result<(), Error> {
    let engine = Engine::open(
        std::env::var_os("VEYA_TEST_MODEL").expect("set VEYA_TEST_MODEL"),
        std::env::var_os("ORT_DYLIB_PATH").expect("set ORT_DYLIB_PATH"),
        2.try_into().unwrap(),
    )?;
    let questions = QuestionSet::new().with(
        "team",
        Question::choice_labels("Which team?", ["sales", "other", "support", "billing"])?,
    )?;
    for scale in [1.0, f64::MAX, f64::from_bits(1)] {
        let result = engine.predict_shortlist(
            "I paid twice.",
            &questions,
            |_| {
                Ok(vec![
                    vec![scale, 0.0],
                    vec![-scale, 0.0],
                    vec![0.0, 0.0],
                    vec![-1.0, 0.0],
                    vec![scale, f64::NAN],
                ])
            },
            3,
        )?;
        let rank = &result.shortlist().unwrap()["team"];
        assert_eq!(rank.labels, ["billing", "other", "sales"]);
        assert_eq!(rank.scores.as_deref().unwrap(), [1.0, 0.0, -1.0]);
    }
    Ok(())
}
