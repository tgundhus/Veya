//! Ordered supervision and sequential model inputs. Only supervise complete
//! states that fit the same question and token budget used at inference.
use laya::{HfTokenizer, LayaConfig, LayaTokenizer, Question, SequenceBuilder};
use serde::de::{self, Deserialize, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::error::Error;
use std::fmt;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Debug)]
pub struct Item {
    pub ids: Vec<i64>,
    pub positions: Vec<i64>,
    pub qtype: i64,
    pub target: Vec<f32>,
}

// Reject duplicate keys before a repeated question or answer silently overwrites
// the first label. serde_json's default Value deserializer keeps only the last.
struct Row(Value);

impl<'de> Deserialize<'de> for Row {
    fn deserialize<D: de::Deserializer<'de>>(de: D) -> std::result::Result<Self, D::Error> {
        struct Unique;
        impl<'de> Visitor<'de> for Unique {
            type Value = Row;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("JSON without duplicate keys")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Row, A::Error> {
                let mut object = Map::new();
                while let Some(key) = map.next_key::<String>()? {
                    if object.contains_key(&key) {
                        return Err(de::Error::custom("duplicate JSON key"));
                    }
                    object.insert(key, map.next_value::<Row>()?.0);
                }
                Ok(Row(Value::Object(object)))
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Row, A::Error> {
                let mut array = Vec::new();
                while let Some(Row(value)) = seq.next_element()? {
                    array.push(value);
                }
                Ok(Row(Value::Array(array)))
            }

            fn visit_unit<E>(self) -> std::result::Result<Row, E> {
                Ok(Row(Value::Null))
            }
            fn visit_bool<E>(self, v: bool) -> std::result::Result<Row, E> {
                Ok(Row(v.into()))
            }
            fn visit_i64<E>(self, v: i64) -> std::result::Result<Row, E> {
                Ok(Row(v.into()))
            }
            fn visit_u64<E>(self, v: u64) -> std::result::Result<Row, E> {
                Ok(Row(v.into()))
            }
            fn visit_f64<E>(self, v: f64) -> std::result::Result<Row, E> {
                Ok(Row(v.into()))
            }
            fn visit_str<E>(self, v: &str) -> std::result::Result<Row, E> {
                Ok(Row(v.into()))
            }
        }
        de.deserialize_any(Unique)
    }
}

fn empty(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::String(s) => s.trim().is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
        _ => false,
    }
}

fn label_text(label: &Value) -> Result<String> {
    match label {
        Value::String(s) if !s.trim().is_empty() => Ok(s.clone()),
        Value::Number(_) => Ok(laya::PythonJson::criterion(label)),
        Value::Bool(b) => Ok(if *b { "True" } else { "False" }.into()),
        _ => Err("expected a nonblank scalar label".into()),
    }
}

struct Definition {
    question: Question,
    // Typed values are used to validate teacher observations before counting.
    labels: Vec<Value>,
}

impl Definition {
    fn parse(raw: &Value) -> Result<Self> {
        let instructions = &raw["instructions"];
        if empty(instructions) {
            return Err("missing question instructions".into());
        }
        let criteria = &raw["criteria"];
        let kind = raw["type"].as_str();
        if kind != Some("noul") && raw.get("labels").is_some() {
            return Err("custom labels require a noul question".into());
        }
        if kind != Some("noul") && (raw.get("if_false").is_some() || raw.get("if_true").is_some()) {
            return Err("if_false and if_true require a noul question".into());
        }
        let (question, labels) = match (kind, criteria) {
            (Some("choice"), Value::Object(map)) => {
                let labels: Vec<_> = map.keys().cloned().map(Value::String).collect();
                if labels.iter().any(empty) {
                    return Err("empty choice label".into());
                }
                (Question::choice(instructions.clone(), map.clone())?, labels)
            }
            (Some("choice"), Value::Array(labels)) => {
                let names = labels.iter().map(label_text).collect::<Result<Vec<_>>>()?;
                (
                    Question::choice_labels(instructions.clone(), names)?,
                    labels.clone(),
                )
            }
            (Some("score"), Value::Array(levels)) if !levels.iter().any(Value::is_null) => (
                Question::score(instructions.clone(), levels.clone())?,
                (0..levels.len()).map(Value::from).collect(),
            ),
            (Some("noul"), Value::Object(_) | Value::Null) => {
                let mut descriptions = Map::new();
                if let Some(map) = criteria.as_object() {
                    for (key, value) in map {
                        let key = key.to_ascii_lowercase();
                        if !matches!(key.as_str(), "false" | "true")
                            || !value.is_string()
                            || descriptions.insert(key, value.clone()).is_some()
                        {
                            return Err("noul criteria require text keyed by true or false".into());
                        }
                    }
                }
                for (name, key) in [("if_false", "false"), ("if_true", "true")] {
                    if let Some(value) = raw.get(name)
                        && (!value.is_string()
                            || descriptions.insert(key.into(), value.clone()).is_some())
                    {
                        return Err("invalid or duplicate noul description".into());
                    }
                }
                let mut q = Question::noul(
                    instructions.clone(),
                    descriptions.remove("false").unwrap_or_default(),
                    descriptions.remove("true").unwrap_or_default(),
                );
                if let Some(labels) = raw.get("labels") {
                    let pair = labels.as_object().ok_or("invalid noul labels")?;
                    let name = |key: &str| {
                        pair.get(key)
                            .and_then(Value::as_str)
                            .filter(|s| s.len() <= 512 && !s.chars().any(char::is_control))
                            .map(str::trim)
                            .unwrap_or("")
                    };
                    let f = name("false");
                    let t = name("true");
                    if pair.len() != 2 || f.is_empty() || t.is_empty() || t == f {
                        return Err("noul needs two distinct nonblank labels".into());
                    }
                    q = q.with_noul_labels(f, t);
                }
                (q, vec![false.into(), true.into()])
            }
            _ => return Err("invalid question type or criteria".into()),
        };
        if labels.len() < 2 {
            return Err("training requires at least two options".into());
        }
        // Ignore presentation order during training but still reject malformed permutations.
        if let Some(order) = raw.get("option_order") {
            let mut indices = order
                .as_array()
                .ok_or("invalid option order")?
                .iter()
                .map(Value::as_u64)
                .collect::<Option<Vec<_>>>()
                .ok_or("invalid option index")?;
            indices.sort_unstable();
            if !indices.into_iter().eq(0..labels.len() as u64) {
                return Err("option order is not a permutation".into());
            }
        }
        Ok(Self { question, labels })
    }

    fn expected(&self, answer: &Value) -> Result<Vec<f32>> {
        let mut target = vec![0.0; self.labels.len()];
        let index = match &self.question {
            Question::Choice(q) => {
                let key = label_text(answer)?;
                q.labels().position(|v| v == key).ok_or("unknown choice")?
            }
            Question::Noul(_) => match answer {
                Value::Bool(b) => usize::from(*b),
                Value::Number(n) if n.as_f64() == Some(0.0) => 0,
                Value::Number(n) if n.as_f64() == Some(1.0) => 1,
                Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                    "true" | "yes" | "1" => 1,
                    "false" | "no" | "0" => 0,
                    _ => return Err("invalid boolean answer".into()),
                },
                _ => return Err("invalid boolean answer".into()),
            },
            Question::Score(_) => {
                let v = answer
                    .as_f64()
                    .or_else(|| answer.as_str()?.trim().parse::<f64>().ok())
                    .filter(|x| (0.0..=(target.len() - 1) as f64).contains(x))
                    .ok_or("score outside the level range")?;
                let lo = v.floor() as usize;
                target[lo] = (1.0 - v.fract()) as f32;
                if v.fract() != 0.0 {
                    target[lo + 1] = v.fract() as f32;
                }
                return Ok(target);
            }
        };
        target[index] = 1.0;
        Ok(target)
    }

    fn gold(&self, entry: &Value) -> Result<Vec<f32>> {
        let map = entry["probabilities"]
            .as_object()
            .ok_or("gold needs probabilities")?;
        // A sparse target assigns no mass to omitted outcomes, including
        // false and true. Only the explicitly supplied weights are normalized.
        let mut weights = vec![0.0; self.labels.len()];
        let mut assigned = HashSet::new();
        for (key, value) in map {
            let typed_key = serde_json::from_str::<Value>(key).ok();
            // JSON object keys cannot distinguish true from the string "true".
            // Never assign a weight based on which label happens to come first.
            let mut matches = self
                .labels
                .iter()
                .enumerate()
                .filter(|(_, v)| match v.as_str() {
                    Some(label) => label == key,
                    None => typed_key.as_ref() == Some(*v),
                });
            let (i, _) = matches.next().ok_or("gold contains an unknown label")?;
            if matches.next().is_some() {
                return Err("gold contains an ambiguous label".into());
            }
            if !assigned.insert(i) {
                return Err("gold assigns the same outcome twice".into());
            }
            weights[i] = value
                .as_f64()
                .filter(|x| x.is_finite() && *x >= 0.0)
                .ok_or("gold probabilities must be finite and nonnegative")?;
        }
        let sum: f64 = weights.iter().sum();
        if !sum.is_finite() {
            return Err("probability sum overflow".into());
        }
        if sum == 0.0 {
            return Err("gold needs at least one positive probability".into());
        }
        Ok(weights.into_iter().map(|v| (v / sum) as f32).collect())
    }

    fn target(&self, row: &Value, id: &str) -> Result<Option<Vec<f32>>> {
        if let Some(repeats) = row.get("teacher_answers") {
            let repeats = repeats
                .as_array()
                .filter(|a| !a.is_empty())
                .ok_or("expected teacher observations")?;
            let mut counts = vec![0usize; self.labels.len()];
            for repeat in repeats {
                let answer = repeat.get(id).ok_or("incomplete teacher observation")?;
                let i = self
                    .labels
                    .iter()
                    .position(|v| v == answer)
                    .ok_or("invalid typed teacher answer")?;
                counts[i] += 1;
            }
            return Ok(Some(
                counts
                    .into_iter()
                    .map(|c| c as f32 / repeats.len() as f32)
                    .collect(),
            ));
        }
        if let Some(gold) = row["gold"].get(id) {
            return self.gold(gold).map(Some);
        }
        row["expected"]
            .get(id)
            .map(|answer| self.expected(answer))
            .transpose()
    }
}

struct Encoder<T> {
    tokenizer: T,
    config: LayaConfig,
    smoothing: f64,
}

fn smooth(target: &mut [f32], fraction: f64) {
    if fraction != 0.0 {
        let uniform = fraction / target.len() as f64;
        for probability in target {
            *probability = ((1.0 - fraction) * f64::from(*probability) + uniform) as f32;
        }
    }
}

impl<T: LayaTokenizer> Encoder<T> {
    fn item(&self, state: &Value, question: &Question, target: Vec<f32>) -> Result<Item> {
        // Laya's public builder truncates silently. Reserve one extra token
        // to distinguish overflow from an exact fit in a single encoding.
        // This catches both a lost text suffix and a dropped chat prefix.
        let (ids, positions) = SequenceBuilder::build(
            &self.tokenizer,
            state,
            question,
            self.config.max_len.saturating_add(1),
            self.config.head_max_len,
            state.is_array(),
        )?;
        if ids.len() > self.config.max_len {
            return Err(format!(
                "question and state exceed the {}-token limit; shorten the example",
                self.config.max_len
            )
            .into());
        }
        if positions.len() != target.len() || positions.len() < 2 {
            return Err("not all training markers fit the sequence".into());
        }
        // The head budget can clip two different labels to identical token spans.
        let mut spans = HashSet::new();
        let sep = self.tokenizer.special().sep_id;
        let end = ids[positions[positions.len() - 1]..]
            .iter()
            .position(|id| *id == sep)
            .ok_or("truncated final option")?
            + positions[positions.len() - 1];
        if end + 2 >= ids.len() {
            return Err("no state tokens fit after the question".into());
        }
        for (i, &start) in positions.iter().enumerate() {
            let stop = positions.get(i + 1).copied().unwrap_or(end);
            if stop <= start + 1 || !spans.insert(&ids[start + 1..stop]) {
                return Err("options are indistinguishable after tokenization".into());
            }
        }
        Ok(Item {
            ids: ids.into_iter().map(i64::from).collect(),
            positions: positions.into_iter().map(|v| v as i64).collect(),
            qtype: question.question_type() as i64,
            target,
        })
    }

    fn json_row(&self, row: &Value, items: &mut Vec<Item>) -> Result<()> {
        let state = &row["state"];
        if empty(state) {
            return Err("missing or empty state".into());
        }
        let questions = row["questions"]
            .as_object()
            .filter(|m| !m.is_empty())
            .ok_or("missing questions")?;
        let teacher = row.get("teacher_answers");
        for name in ["expected", "gold"] {
            if let Some(values) = row.get(name) {
                if teacher.is_some() {
                    return Err("teacher answers cannot be mixed with expected or gold".into());
                }
                if values
                    .as_object()
                    .is_none_or(|m| m.keys().any(|key| !questions.contains_key(key)))
                {
                    return Err("invalid answer map or unknown question".into());
                }
            }
        }
        if let Some(repeats) = teacher.and_then(Value::as_array)
            && repeats
                .iter()
                .any(|a| a.as_object().is_none_or(|m| m.len() != questions.len()))
        {
            return Err(
                "every teacher observation must answer exactly the supplied questions".into(),
            );
        }
        let start = items.len();
        for (id, raw) in questions {
            if id.trim().is_empty() {
                return Err("empty question identifier".into());
            }
            if raw
                .get("id")
                .is_some_and(|v| v.as_str() != Some(id.as_str()))
            {
                return Err("question id must match its key".into());
            }
            let def = Definition::parse(raw)?;
            if let Some(mut target) = def.target(row, id)? {
                // Existing gold and teacher distributions already encode uncertainty.
                if teacher.is_none() && row["gold"].get(id).is_none() {
                    smooth(&mut target, self.smoothing);
                }
                items.push(self.item(state, &def.question, target)?);
            }
        }
        if items.len() == start {
            return Err("no labelled question in row".into());
        }
        Ok(())
    }

    fn csv(&self, text: &str) -> Result<Vec<Item>> {
        let records = csv_rows(text)?;
        let (header, rows) = records.split_first().ok_or("empty CSV")?;
        let column = |name: &str| {
            let mut indices = header.iter().enumerate().filter(|(_, v)| *v == name);
            match (indices.next(), indices.next()) {
                (Some((index, _)), None) => Ok(index),
                _ => Err(format!("CSV requires one {name} column")),
            }
        };
        let text = column("text")?;
        let label = column("label")?;
        let mut indices = std::collections::HashMap::new();
        let mut labels = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            if row.len() != header.len()
                || row[text].trim().is_empty()
                || row[label].trim().is_empty()
            {
                return Err(format!(
                    "invalid text, label or column count at CSV record {}",
                    i + 2
                )
                .into());
            }
            let key = row[label].trim();
            indices.entry(key).or_insert_with(|| {
                labels.push(key);
                labels.len() - 1
            });
        }
        let count = labels.len();
        if count < 2 || count > self.config.max_len {
            return Err("CSV needs at least two distinct labels fitting the sequence".into());
        }
        let question =
            Question::choice_labels("Classify the input into the correct category.", labels)?;
        rows.iter()
            .enumerate()
            .map(|(i, row)| {
                let mut target = vec![0.0; count];
                target[indices[row[label].trim()]] = 1.0;
                smooth(&mut target, self.smoothing);
                self.item(&Value::String(row[text].clone()), &question, target)
                    .map_err(|err| format!("CSV record {}: {err}", i + 2).into())
            })
            .collect()
    }
}

// CSV fields may span lines. Preserve embedded newlines, quoted commas and
// doubled quotes rather than silently splitting one example into several.
fn csv_rows(input: &str) -> Result<Vec<Vec<String>>> {
    let mut chars = input.trim_start_matches('\u{feff}').chars().peekable();
    let mut rows = Vec::new();
    let mut row = Vec::new();
    loop {
        let mut field = String::new();
        if chars.next_if_eq(&'"').is_some() {
            loop {
                match chars.next().ok_or("unterminated CSV string")? {
                    '"' if chars.next_if_eq(&'"').is_some() => field.push('"'),
                    '"' => break,
                    c => field.push(c),
                }
            }
        } else {
            while let Some(c) = chars.next_if(|&c| !matches!(c, ',' | '\r' | '\n' | '"')) {
                field.push(c);
            }
        }
        row.push(field);
        let end = chars.next();
        match end {
            Some(',') => continue,
            Some('\r') => {
                chars.next_if_eq(&'\n');
            }
            Some('\n') | None => {}
            _ => return Err("invalid quoting in CSV field".into()),
        }
        if row.len() > 1 || !row[0].is_empty() {
            rows.push(std::mem::take(&mut row));
        } else {
            row.clear();
        }
        if end.is_none() {
            break;
        }
    }
    Ok(rows)
}

fn is_csv(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("csv"))
}

fn csv_labels(text: &str) -> Result<Vec<String>> {
    let rows = csv_rows(text)?;
    let (header, records) = rows.split_first().ok_or("empty CSV")?;
    let column = header
        .iter()
        .position(|s| s == "label")
        .ok_or("missing label column")?;
    let mut seen = HashSet::new();
    let mut labels = Vec::new();
    for row in records {
        let label = row.get(column).ok_or("missing CSV label")?.trim();
        if seen.insert(label) {
            labels.push(label.to_owned());
        }
    }
    Ok(labels)
}

pub fn compatible_csv(train: &Path, validation: &Path) -> Result<()> {
    if is_csv(train)
        && is_csv(validation)
        && csv_labels(&fs::read_to_string(train)?)? != csv_labels(&fs::read_to_string(validation)?)?
    {
        return Err("CSV files must introduce the same labels in the same order".into());
    }
    Ok(())
}

pub fn load(model_dir: &Path, data: &Path, smoothing: f64) -> Result<Vec<Item>> {
    if !(0.0..1.0).contains(&smoothing) {
        return Err("label smoothing must be at least zero and less than one".into());
    }
    let tokenizer = model_dir.join("tokenizer");
    let special = crate::tokenizer_config(model_dir)?;
    let enc = Encoder {
        smoothing,
        config: LayaConfig::load(model_dir.join("rl_agent_config.json"))?,
        tokenizer: HfTokenizer::from_file_with_config(
            tokenizer.join("tokenizer.json"),
            special.as_deref(),
        )?,
    };
    if is_csv(data) {
        return enc.csv(&fs::read_to_string(data)?);
    }
    let mut items = Vec::new();
    for (i, line) in BufReader::new(File::open(data)?).lines().enumerate() {
        let line = line?;
        let text = line.trim_start_matches('\u{feff}').trim();
        if text.is_empty() || text.starts_with('#') {
            continue;
        }
        let Row(row) =
            serde_json::from_str(text).map_err(|err| format!("JSONL line {}: {err}", i + 1))?;
        enc.json_row(&row, &mut items)
            .map_err(|err| format!("JSONL line {}: {err}", i + 1))?;
    }
    if items.is_empty() {
        return Err("empty training dataset".into());
    }
    Ok(items)
}

#[cfg(test)]
mod tests {
    use super::*;
    use laya::SpecialTokens;
    use serde_json::json;

    // Each fixture byte costs exactly one token, independent of model files.
    struct Bytes(SpecialTokens);

    impl LayaTokenizer for Bytes {
        fn special(&self) -> &SpecialTokens {
            &self.0
        }

        fn encode(&self, text: &str) -> laya::Result<Vec<u32>> {
            Ok(text.bytes().map(u32::from).collect())
        }
    }

    fn encoder() -> Encoder<Bytes> {
        Encoder {
            tokenizer: Bytes(SpecialTokens {
                pad_id: 256,
                cls_id: 257,
                sep_id: 258,
                mask_id: 259,
                unk_id: 260,
                mask_token: "[MASK]".into(),
            }),
            config: LayaConfig::parse("{}").unwrap(),
            smoothing: 0.,
        }
    }

    #[test]
    fn invalid_label_smoothing_is_rejected_before_loading_files() {
        let missing = Path::new("missing-training-input");
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.01, 1.0, 1.1] {
            let err = load(missing, missing, value).unwrap_err();
            assert!(
                err.to_string().contains("label smoothing"),
                "{value}: {err}"
            );
        }
    }

    #[test]
    fn embedded_question_ids_must_match_the_supervised_key() {
        let enc = encoder();
        let mut row = json!({
            "state":"Please help",
            "questions":{"urgent":{"type":"noul","instructions":"Urgent?"}},
            "expected":{"urgent":true}
        });
        let mut items = Vec::new();
        enc.json_row(&row, &mut items).unwrap();
        row["questions"]["urgent"]["id"] = json!("urgent");
        enc.json_row(&row, &mut items).unwrap();
        assert_eq!(items[0].ids, items[1].ids);
        for bad in [json!("other"), json!(""), json!(1), Value::Null] {
            row["questions"]["urgent"]["id"] = bad;
            assert!(enc.json_row(&row, &mut items).is_err());
        }
        assert_eq!(items.len(), 2);
    }

    #[test]
    fn choice_and_score_reject_boolean_descriptions() {
        for kind in ["choice", "score"] {
            for field in ["if_false", "if_true"] {
                let mut raw =
                    json!({"type":kind,"instructions":"Level?","criteria":["low","high"]});
                assert!(Definition::parse(&raw).is_ok());
                raw[field] = json!("unexpected");
                assert!(Definition::parse(&raw).is_err());
            }
        }
    }

    #[test]
    fn ambiguous_gold_keys_cannot_select_by_label_order() {
        for criteria in [json!([true, "true"]), json!(["true", true])] {
            let def = Definition::parse(&json!({
                "type":"choice","instructions":"Which type?","criteria":criteria
            }))
            .unwrap();
            assert!(def.gold(&json!({"probabilities":{"true":1}})).is_err());
            let row = json!({"teacher_answers":[{"x":true},{"x":"true"}]});
            assert_eq!(def.target(&row, "x").unwrap().unwrap(), [0.5, 0.5]);
        }
    }

    #[test]
    fn exact_fit_preserves_ids_but_a_one_token_overflow_rejects_the_label() {
        let mut enc = encoder();
        let q = Question::choice_labels("Which team?", ["billing", "delivery"]).unwrap();
        let state = json!("Route the request");
        let full = enc.item(&state, &q, vec![1., 0.]).unwrap();
        enc.config.max_len = full.ids.len();
        let exact = enc.item(&state, &q, vec![1., 0.]).unwrap();
        assert_eq!(exact.ids, full.ids);
        assert_eq!(exact.positions, full.positions);
        for (suffix, target) in [
            ("!", vec![1., 0.]),
            (" to billing", vec![1., 0.]),
            (" to delivery", vec![0., 1.]),
        ] {
            let oversized = json!(format!("Route the request{suffix}"));
            let err = enc.item(&oversized, &q, target).unwrap_err();
            assert!(err.to_string().contains("token limit"));
        }
    }

    #[test]
    fn chat_must_retain_the_oldest_turn_even_when_the_newest_fits() {
        let mut enc = encoder();
        let mut row = json!({
            "state":["I paid twice", "Please help"],
            "questions":{"q":{"type":"noul","instructions":"Billing?"}},
            "expected":{"q":true}
        });
        let mut items = Vec::new();
        enc.json_row(&row, &mut items).unwrap();
        enc.config.max_len = items[0].ids.len();
        enc.json_row(&row, &mut items).unwrap();
        assert_eq!(items[0].ids, items[1].ids);
        row["state"][0] = json!("I paid twice!");
        let err = enc.json_row(&row, &mut items).unwrap_err();
        assert!(err.to_string().contains("token limit"));
        assert_eq!(items.len(), 2);
    }

    #[test]
    fn csv_reports_the_record_that_would_be_clipped() {
        let mut enc = encoder();
        let csv = "text,label\npaid,billing\nsent,delivery";
        enc.config.max_len = enc.csv(csv).unwrap()[0].ids.len();
        assert_eq!(enc.csv(csv).unwrap().len(), 2);
        let err = enc
            .csv("text,label\npaid,billing\nsent!,delivery")
            .unwrap_err();
        assert!(err.to_string().starts_with("CSV record 3:"));
        assert!(err.to_string().contains("token limit"));
    }

    #[test]
    fn smoothing_distributes_mass_over_the_current_options() {
        let mut target = [0.0, 0.75, 0.25];
        smooth(&mut target, 0.0);
        assert_eq!(target, [0.0, 0.75, 0.25]);
        smooth(&mut target, 0.3);
        assert_eq!(target, [0.1, 0.625, 0.275]);
    }

    #[test]
    fn csv_preserves_quoted_text_and_multiline_records() {
        let rows =
            csv_rows("\u{feff}text,label\r\n\"hei, \"\"Lars\"\"\nanna\",access\r\nb,billing")
                .unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0], ["text", "label"]);
        assert_eq!(rows[1], ["hei, \"Lars\"\nanna", "access"]);
        assert_eq!(
            csv_labels("label,text\nz,hello\na,world\nz,more").unwrap(),
            ["z", "a"]
        );
        assert!(csv_rows("a,\"bad").is_err());
        assert!(csv_rows("\"field\"tail,label").is_err());
    }

    #[test]
    fn canonical_order_and_normalization_are_preserved() {
        let def = Definition::parse(&json!({
            "type":"choice", "instructions":"Team?", "criteria":{"z":"last","a":"first"},
            "option_order":[1,0]
        }))
        .unwrap();
        assert_eq!(def.expected(&json!("a")).unwrap(), [0., 1.]);
        assert_eq!(
            def.gold(&json!({"probabilities":{"a":1,"z":3}})).unwrap(),
            [0.75, 0.25]
        );
        assert!(def.gold(&json!({"probabilities":{"a":-1}})).is_err());
        assert!(
            Definition::parse(&json!({"type":"choice","instructions":"Team?","criteria":["a"]}))
                .is_err()
        );
    }

    #[test]
    fn sparse_and_dense_probabilities_have_identical_supervision() {
        let def = Definition::parse(&json!({"type":"noul","instructions":"Haster det?"})).unwrap();
        let target = |p: Value| def.gold(&json!({"probabilities":p}));
        assert_eq!(target(json!({"true":1})).unwrap(), [0., 1.]);
        assert_eq!(target(json!({"false":0.2})).unwrap(), [1., 0.]);
        assert_eq!(target(json!({"false":0,"true":1})).unwrap(), [0., 1.]);
        assert_eq!(target(json!({"true":3,"false":1})).unwrap(), [0.25, 0.75]);
        for invalid in [
            json!({}),
            json!({"true":0}),
            json!({"false":0,"true":0}),
            json!({"true":1," true":2}),
            json!({"true":-1}),
            json!({"yes":1}),
        ] {
            assert!(target(invalid).is_err());
        }
    }

    #[test]
    fn norwegian_labels_and_descriptions_match_worker_rendering() {
        let case: Value =
            serde_json::from_str(include_str!("../../../veya-rust/tests/fixtures/noul.json"))
                .unwrap();
        for question in [&case["named"]["questions"]["urgent"], &case["wire"][0]] {
            let def = Definition::parse(question).unwrap();
            assert_eq!(
                json!(SequenceBuilder::render_options(&def.question)),
                case["rendered"]
            );
        }
        let mut invalid = case["named"]["questions"]["urgent"].clone();
        invalid["if_true"] = json!("duplicate");
        assert!(Definition::parse(&invalid).is_err());
        for labels in [
            Value::Null,
            json!({"true":"Ja"}),
            json!({"true":"Ja","false":" Ja "}),
            json!({"true":"\tJa","false":"Nei"}),
            json!({"true":"Ja","false":"ø".repeat(257)}),
        ] {
            let mut bad = case["named"]["questions"]["urgent"].clone();
            bad["labels"] = labels;
            assert!(Definition::parse(&bad).is_err());
        }
    }

    #[test]
    fn teacher_observations_preserve_types_and_reject_duplicates() {
        let def = Definition::parse(
            &json!({"type":"choice","instructions":"Team?","criteria":[1,"two"]}),
        )
        .unwrap();
        let row = json!({"teacher_answers":[{"x":1},{"x":"two"},{"x":"two"}]});
        assert_eq!(
            def.target(&row, "x").unwrap().unwrap(),
            [1.0 / 3.0, 2.0 / 3.0]
        );
        for wrong in [json!(1.0), json!(true), json!("1")] {
            assert!(
                def.target(&json!({"teacher_answers":[{"x":wrong}]}), "x")
                    .is_err()
            );
        }
        assert!(serde_json::from_str::<Row>(r#"{"teacher_answers":[{"x":1,"x":0}]}"#).is_err());
    }

    #[test]
    fn scores_interpolate_and_noul_labels_only_change_the_prompt() {
        let levels = Definition::parse(
            &json!({"type":"score","instructions":"Level?","criteria":["low","mid","high"]}),
        )
        .unwrap();
        assert_eq!(levels.expected(&json!(1.5)).unwrap(), [0., 0.5, 0.5]);
        assert!(levels.expected(&json!(3)).is_err());
        let flag = Definition::parse(&json!({
            "type":"noul","instructions":"Yes?","labels":{"true":"Ja","false":"Nei"}
        }))
        .unwrap();
        assert_eq!(flag.expected(&json!(true)).unwrap(), [0., 1.]);
        assert!(SequenceBuilder::render_options(&flag.question)[0].starts_with("Nei:"));
    }

    #[test]
    #[ignore = "requires local tokenizer under VEYA_TEST_MODEL"]
    fn examples_use_model_markers_in_canonical_order() {
        let model = std::env::var_os("VEYA_TEST_MODEL").expect("set VEYA_TEST_MODEL");
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
        let items = load(Path::new(&model), &root.join("train.jsonl"), 0.0).unwrap();
        assert_eq!(items.len(), 6);
        assert_eq!(
            items.iter().map(|item| item.qtype).collect::<Vec<_>>(),
            [0, 0, 2, 2, 1, 1]
        );
        let tokenizer = HfTokenizer::from_file_with_config(
            Path::new(&model).join("tokenizer/tokenizer.json"),
            crate::tokenizer_config(Path::new(&model))
                .unwrap()
                .as_deref(),
        )
        .unwrap();
        for item in &items {
            assert_eq!(item.positions.len(), item.target.len());
            assert!(item.positions.windows(2).all(|pair| pair[0] < pair[1]));
            for &pos in &item.positions {
                assert_eq!(
                    item.ids[pos as usize],
                    i64::from(tokenizer.special().mask_id)
                );
            }
        }
    }
}
