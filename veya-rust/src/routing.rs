//! Select a local checkpoint without loading either model.

use laya::LanguageDetection;
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfc_quick};

/// Explicit language tags win. Only an absent tag or `auto` needs a text scan.
pub fn use_multilingual(state: &str, language: &str) -> bool {
    let tag = language.trim();
    if !tag.is_empty() && !tag.eq_ignore_ascii_case("auto") {
        let primary = tag.split(['-', '_']).next().unwrap_or(tag);
        return !primary.eq_ignore_ascii_case("en");
    }

    // Bound the allocation made by Laya's bytes API to the same 4,000-character sample.
    let sample = if state.len() > 4000 {
        state
            .char_indices()
            .nth(4000)
            .map_or(state, |(end, _)| &state[..end])
    } else {
        state
    };
    // Normalize only the detection sample. The model and caller keep the
    // original state, including any spelling used for an identifier.
    let normalized;
    let sample = if sample.is_ascii() || is_nfc_quick(sample.chars()) == IsNormalized::Yes {
        sample
    } else {
        normalized = sample.nfc().collect::<String>();
        &normalized
    };
    let analysis = LanguageDetection::analyse_bytes(sample.as_bytes());
    if !analysis.is_english {
        // A name's diacritics and the words "min" or "vi" can tip an
        // undecided Latin sample. Keep named languages and other scripts.
        return !(analysis.language_undecided
            && analysis.script == "latin"
            && analysis.non_latin_fraction == 0.0
            && english_command(sample));
    }
    // Even an unaccented name or quoted word can look like a Norwegian
    // imperative. Check the complete English command only on a Nordic hit.
    analysis.script == "latin"
        && (nordic(sample, false)
            || (sample.contains('\n') && sample.lines().any(|line| nordic(line, true))))
        && (analysis.non_latin_fraction != 0.0 || !english_command(sample))
}

fn one_of(word: &str, candidates: &[&str]) -> bool {
    candidates.iter().any(|s| word.eq_ignore_ascii_case(s))
}

// "Call Si at noon" names a person. "Si at jeg kommer" is a Norwegian
// reporting clause. Accept only a complete time at the end of the request.
fn call_time<'a>(mut words: impl Iterator<Item = &'a str>) -> bool {
    let Some(time) = words.next() else {
        return false;
    };
    let named = one_of(time, &["noon", "midnight"]);
    let clock = time.trim_end_matches(|c: char| c.is_ascii_alphabetic() || c == '.');
    let day = |word: &str| one_of(word, &["today", "tomorrow"]);
    let mut words = words.peekable();
    let period = if named {
        None
    } else if clock == time {
        words.next_if(|word| !day(word))
    } else {
        Some(&time[clock.len()..])
    };
    if words.next().is_some_and(|word| !day(word)) || words.next().is_some() {
        return false;
    }
    if named {
        return true;
    }
    if period.is_some_and(|p| !one_of(p, &["am", "pm", "a.m", "p.m", "a.m.", "p.m."])) {
        return false;
    }
    let (hour, minutes) = clock.split_once(':').unwrap_or((clock, "00"));
    let range = if period.is_some() { 1..=12 } else { 0..=23 };
    (1..=2).contains(&hour.len())
        && minutes.len() == 2
        && hour
            .bytes()
            .chain(minutes.bytes())
            .all(|b| b.is_ascii_digit())
        && hour.parse::<u8>().is_ok_and(|n| range.contains(&n))
        && minutes.parse::<u8>().is_ok_and(|n| n < 60)
}

const STRONG_NORDIC: &[&str] = &[
    "jeg", "ikke", "hvorfor", "hvordan", "hvem", "dette", "skriv", "skrive",
];

fn name(word: &str) -> bool {
    word.starts_with(char::is_alphabetic)
        && word
            .chars()
            .all(|c| c.is_alphabetic() || matches!(c, '-' | '\'' | '’'))
}

// Names and a destination can account for all the diacritics in an otherwise
// English request. Only consume a complete short name, never a message body.
fn recipient<'a>(mut words: impl Iterator<Item = &'a str>) -> bool {
    if !words.next().is_some_and(name) {
        return false;
    }
    let mut count = 1;
    while let Some(word) = words.next() {
        if one_of(word, &["in", "on", "via"]) {
            return words.next().is_some_and(name) && words.next().is_none();
        }
        if word.eq_ignore_ascii_case("at") {
            return call_time(words);
        }
        // Title case and all-caps transcripts can capitalize a conjunction
        // or the first words of a message. Keep those available to detection.
        if count == 3
            || one_of(word, STRONG_NORDIC)
            || one_of(word, &["og", "eller", "samt", "ikkje", "aldri"])
            || !word.starts_with(char::is_uppercase)
            || !name(word)
        {
            return false;
        }
        count += 1;
    }
    true
}

fn english_command(text: &str) -> bool {
    if text.contains(['\n', '\r']) {
        return false;
    }
    let mut words = text
        .trim()
        .trim_end_matches(['.', '?', '!'])
        .split_whitespace()
        .peekable();
    words.next_if(|w| w.trim_end_matches(',').eq_ignore_ascii_case("please"));
    let Some(verb) = words.next() else {
        return false;
    };
    if one_of(verb, &["translate", "define"]) {
        return words.next().is_some_and(|term| {
            let term = term.trim_matches(['"', '\'', '“', '”', '‘', '’', '«', '»']);
            !term.is_empty() && term.chars().all(char::is_alphabetic)
        }) && words.next().is_none();
    }
    if one_of(verb, &["call", "contact"])
        || (one_of(verb, &["write", "reply"])
            && words.next_if(|w| w.eq_ignore_ascii_case("to")).is_some())
    {
        return recipient(words);
    }
    if one_of(verb, &["book", "schedule", "arrange"]) {
        // Only the final name may be non-ASCII. No trailing agenda or
        // message text is consumed as part of an attendee.
        let mut event = false;
        while let Some(word) = words.next() {
            if word.eq_ignore_ascii_case("with") {
                return event && recipient(words);
            }
            if !word.bytes().all(|b| b.is_ascii_alphabetic() || b == b'-') {
                return false;
            }
            event |= one_of(word, &["call", "meeting", "appointment"]);
        }
        return false;
    }
    if one_of(verb, &["show", "tell"])
        && words.next_if(|w| w.eq_ignore_ascii_case("me")).is_some()
        && words.next_if(|w| w.eq_ignore_ascii_case("what")).is_some()
    {
        let Some(name) = words.next() else {
            return false;
        };
        return name.starts_with(char::is_uppercase)
            && name.chars().all(char::is_alphabetic)
            && words
                .next()
                .is_some_and(|w| one_of(w, &["sent", "said", "wrote", "shared"]))
            && words.all(|w| one_of(w, &["me", "today", "yesterday", "last", "week"]));
    }
    if one_of(verb, &["find", "read", "show", "search"]) {
        let _ = words.next_if(|w| one_of(w, &["my", "the"]));
        return words
            .next()
            .is_some_and(|w| one_of(w, &["notes", "messages", "emails", "replies"]))
            && words.next().is_some_and(|w| w.eq_ignore_ascii_case("from"))
            && recipient(words);
    }
    if one_of(verb, &["send", "write", "forward"]) {
        let _ = words.next_if(|w| one_of(w, &["a", "an", "the"]));
        return words
            .next()
            .is_some_and(|w| one_of(w, &["note", "message", "email", "text", "reply"]))
            && words.next().is_some_and(|w| w.eq_ignore_ascii_case("to"))
            && recipient(words);
    }
    if verb.eq_ignore_ascii_case("open") {
        let _ = words.next_if(|w| one_of(w, &["my", "the", "a"]));
        if words
            .next_if(|w| one_of(w, &["chat", "conversation"]))
            .is_some()
        {
            return words.next().is_some_and(|w| w.eq_ignore_ascii_case("with"))
                && recipient(words);
        }
    }
    if one_of(verb, &["open", "use"]) {
        return words
            .next()
            .is_some_and(|w| w.eq_ignore_ascii_case("vi") || w.eq_ignore_ascii_case("min"))
            && words.next().is_none();
    }
    if !verb.eq_ignore_ascii_case("start") && !verb.eq_ignore_ascii_case("set") {
        return false;
    }
    let mut words = words.skip_while(|w| w.eq_ignore_ascii_case("a"));
    let Some(duration) = words.next() else {
        return false;
    };
    let suffix = duration.trim_start_matches(|c: char| c.is_ascii_digit());
    let minutes = if suffix.is_empty() {
        words.next().unwrap_or_default()
    } else {
        suffix
    };
    suffix.len() < duration.len()
        && minutes.eq_ignore_ascii_case("min")
        && words
            .next()
            .is_some_and(|w| w.eq_ignore_ascii_case("timer"))
        && words.next().is_none()
}

// Laya 0.7.1 handles scripts, diacritics, Swedish and mixed-language lines. Extend its
// English/undecided results with additional Bokmål evidence. Shared words
// can support a decision without implying any particular Scandinavian language.
#[derive(Clone, Default)]
struct Evidence {
    words: usize,
    english: usize,
    english_only: bool,
    english_except_i_for: bool,
    distinctive: bool,
    shared_noun: bool,
    previous_i: bool,
    before_at: bool,
    contextual_i: bool,
    today: bool,
    overlap: bool,
    strong_nordic: bool,
    unambiguous_english: bool,
    hits: usize,
    long_hit: bool,
}

impl Evidence {
    fn add(&mut self, word: &str) -> bool {
        self.words += 1;
        // In “i dag” the first word is a preposition, not an English pronoun.
        // Only use this phrase to support an independent Nordic cue.
        self.today |= self.previous_i && word == "dag";
        // A location such as “i Outlook” follows an existing phrase. Require
        // earlier Nordic evidence and a word after “i” before discounting it.
        self.contextual_i |= self.previous_i && self.words >= 4 && self.hits > 0;
        self.previous_i = word == "i";
        // "at" is also a Norwegian conjunction after a reporting verb.
        // Preserve the English cue in unrelated phrases such as "meet at".
        let conjunction = self.before_at && word == "at";
        self.before_at = matches!(word, "si" | "sier" | "svar" | "fortell" | "husk" | "tror");
        if conjunction {
            self.strong_nordic = true;
            self.hits += 1;
            return true;
        }
        // In Scandinavian sentences "to" means two, and "for" and "i" are common prepositions.
        self.strong_nordic |= STRONG_NORDIC.contains(&word);
        match word {
            "denne" | "disse" | "hvilket" | "hvilken" | "hvilke" | "lukk" | "hva" | "noen"
            | "dere" | "gjør" | "gjøre" | "trenger" | "trengte" | "trengs" | "hjelp"
            | "hjelper" | "hjelpe" | "takk" | "åpne" | "åpnet" | "åpner" | "igjen" | "sjekk"
            | "sjekke" | "sjekker" | "skjønner" | "skjønne" | "fortell" | "fortelle"
            | "spørsmål" | "skriv" | "skrive" | "beskjed" | "meldinger" | "meldingen"
            | "innboks" | "innboksen" | "kalenderen" | "avtaler" | "avtalen" => {
                self.distinctive = true
            }
            // "Melding" is also an English word. Require another Nordic cue.
            "melding" if !self.shared_noun => self.shared_noun = true,
            "jeg" | "ikke" | "hvor" | "hvorfor" | "hvordan" | "hvem" | "dette" | "skal"
            | "fordi" | "om" | "kommer" | "får" | "skulle" => self.overlap = true,
            // "min" also marks durations, and "vi" can be a name or an editor.
            // Count them only in support of other evidence.
            "kan" | "det" | "er" | "har" | "vil" | "og" | "som" | "til" | "med" | "meg" | "deg"
            | "min" | "vi" => {}
            "and" | "are" | "at" | "be" | "but" | "can" | "for" | "from" | "has" | "have" | "i"
            | "it" | "not" | "of" | "on" | "please" | "that" | "the" | "their" | "there"
            | "this" | "to" | "we" | "were" | "what" | "which" | "will" | "with" | "would"
            | "you" => {
                self.english += 1;
                self.english_only = true;
                self.unambiguous_english |= !matches!(word, "i" | "for" | "to");
                self.english_except_i_for |= !matches!(word, "i" | "for");
                return false;
            }
            "as" | "in" | "is" | "was" => {
                self.english += 1;
                return false;
            }
            _ => return false,
        }
        self.hits += 1;
        self.long_hit |= word.chars().count() >= 4;
        true
    }

    fn bokmal(&self, text: &str) -> bool {
        let distinctive = self.distinctive || (self.shared_noun && self.hits >= 2);
        if !distinctive || self.words < 2 {
            return false;
        }
        // The preposition must be the only English signal. Do not suppress
        // independent English words in requests discussing Norwegian text.
        if self.contextual_i && self.english == 1 {
            return true;
        }
        if self.words < 4 || (self.distinctive && self.today) {
            return !self.english_except_i_for;
        }
        self.hits >= self.english + 2
            || (self.hits >= self.english.max(2)
                && !text.is_ascii()
                && LanguageDetection::latin_profile(text).diacritic_rate >= 0.02)
    }
}

// Common imperatives and pronouns can look like English words or names
// on their own. Look for a compatible pair at the start of the utterance.
fn nordic_prefix(text: &str) -> bool {
    let mut words = text.split_whitespace().peekable();
    words.next_if(|word| {
        word.trim_end_matches([',', '!'])
            .eq_ignore_ascii_case("hei")
    });
    words.next_if(|word| word.trim_end_matches(',').eq_ignore_ascii_case("vennligst"));
    let (Some(verb), Some(next)) = (words.next(), words.next()) else {
        return false;
    };
    let next = next.trim_end_matches(['.', '?', '!']);
    // Use the whole verb-particle pair. "Meg" alone may be an English
    // name, and "opp" or "av" may be abbreviations in unrelated text.
    if verb.eq_ignore_ascii_case("les") && one_of(next, &["opp", "bare", "kun"]) {
        return words.next().is_some();
    }
    if verb.eq_ignore_ascii_case("flytt") {
        return one_of(next, &["det", "den", "denne", "dette", "disse"]) && words.next().is_some();
    }
    if verb.eq_ignore_ascii_case("skru") {
        return one_of(next, &["opp", "ned", "av", "på"]);
    }
    if verb.eq_ignore_ascii_case("vis") && matches!(next, "meg" | "oss" | "MEG" | "OSS") {
        return words.next().is_some();
    }
    if verb.eq_ignore_ascii_case("svar") && one_of(next, &["alle", "på", "meg"]) {
        return true;
    }
    if verb.eq_ignore_ascii_case("svar") && next.eq_ignore_ascii_case("i") {
        return words.next().is_some();
    }
    if verb.eq_ignore_ascii_case("send") {
        let message = |word: &str| one_of(word, &["epost", "e-post", "melding", "beskjed"]);
        if next.eq_ignore_ascii_case("en") {
            return words.next().is_some_and(|w| {
                let noun = w.trim_end_matches(['.', '?', '!']);
                message(noun) || noun.eq_ignore_ascii_case("sms")
            });
        }
        if message(next) {
            return words.next().is_none_or(|w| w.eq_ignore_ascii_case("til"));
        }
    }
    if one_of(verb, &["send", "svar", "ring"]) {
        // Keep "Send Til a message" and "Ring Meg" in English.
        return (next == "til" || next == "TIL") && words.next().is_some();
    }
    if verb.eq_ignore_ascii_case("spill") {
        return one_of(next, &["av", "musikk", "musikken"]);
    }
    if one_of(verb, &["neste", "forrige", "ny", "lukk"]) {
        return one_of(
            next,
            &["fane", "fanen", "vindu", "vinduet", "side", "siden"],
        );
    }
    if one_of(verb, &["start", "stopp", "avbryt", "fortsett", "pause"])
        && one_of(
            next,
            &[
                "opptak",
                "opptaket",
                "opptaking",
                "opptakene",
                "avspilling",
                "avspillingen",
                "opplesning",
                "opplesningen",
            ],
        )
    {
        return true;
    }
    if verb.eq_ignore_ascii_case("bruk") {
        // A spoken tool name may be a lowercase definite noun ("kartet")
        // instead of a capitalized product name.
        return next.starts_with(char::is_uppercase)
            || (next.len() >= 5
                && next.chars().all(char::is_alphabetic)
                && ["en", "et", "ene"]
                    .iter()
                    .any(|ending| next.ends_with(ending)));
    }
    if verb.eq_ignore_ascii_case("bytt") {
        return one_of(next, &["til", "mellom"]) && words.next().is_some();
    }
    if verb.eq_ignore_ascii_case("hvilken") {
        return one_of(next, &["app", "versjon", "fil", "mappe", "side"]);
    }
    if verb.eq_ignore_ascii_case("zoom") {
        if next.eq_ignore_ascii_case("litt") {
            return words
                .next()
                .is_some_and(|w| one_of(w.trim_end_matches(['.', '?', '!']), &["inn", "ut"]));
        }
        // Preserve the original lowercase commands. With capitalized
        // “Inn”, require a direction alone or a Norwegian continuation.
        return next == "inn"
            || next.eq_ignore_ascii_case("ut")
            || next.eq_ignore_ascii_case("inn")
                && words.next().is_none_or(|w| {
                    one_of(
                        w.trim_end_matches(['.', '?', '!']),
                        &[
                            "litt", "på", "PÅ", "og", "til", "en", "et", "ett", "to", "tre", "mer",
                            "for",
                        ],
                    ) || w.starts_with(|c: char| c.is_ascii_digit())
                });
    }
    let pronouns = ["vi", "du", "dere", "han", "hun", "jeg"];
    let verbs = ["kan", "vil", "har", "er", "skal", "kommer", "skulle"];
    if one_of(verb, &pronouns) {
        return one_of(next, &verbs);
    }
    if one_of(next, &pronouns) {
        return one_of(verb, &verbs);
    }
    let lookup = one_of(verb, &["les", "hent", "vis", "finn", "se"]);
    // A bare "Finn Kari" can also be a person's name. Look for a location
    // ("Finn Kari i chatten") or an article and a noun ("Finn en kontakt").
    if lookup && next.eq_ignore_ascii_case("de") {
        return words
            .next()
            .is_some_and(|w| one_of(w, &["siste", "nye", "neste", "forrige", "nyeste"]));
    }
    if matches!(
        next,
        "den" | "en" | "et" | "nytt" | "DEN" | "EN" | "ET" | "NYTT"
    ) {
        return (lookup || one_of(verb, &["opprett", "lag", "start"])) && words.next().is_some();
    }
    if verb.eq_ignore_ascii_case("finn") && name(next) {
        // Accept up to three name parts, including lowercase transcripts.
        // In “Finn Jones I tried again”, I starts an English sentence.
        for word in words.by_ref().take(3) {
            if word == "i" {
                return words.next().is_some();
            }
            if word == "I" {
                return words
                    .next()
                    .is_some_and(|w| w.starts_with(char::is_uppercase))
                    && words.next().is_none();
            }
            if !name(word) {
                break;
            }
        }
    }
    lookup
        && one_of(
            next,
            &[
                "ny", "nye", "siste", "min", "mine", "post", "posten", "epost", "eposten",
                "e-post", "e-posten", "melding", "alle", "kalender",
            ],
        )
}

fn nordic(text: &str, segment: bool) -> bool {
    if segment
        && (text.contains(['=', ';', '{', '}', '[', ']'])
            || text
                .as_bytes()
                .windows(2)
                .any(|pair| pair[0].is_ascii_alphanumeric() && pair[1] == b'('))
    {
        return false;
    }
    let mut evidence = Evidence::default();
    // For ordinary prose both readings are identical. Only start a
    // second tally at the first acronym that it actually excludes.
    let mut no_caps: Option<Evidence> = None;
    let mut first = None;
    let mut distinct = false;
    let mut has_lower = false;
    let mut long_word = false;
    let mut long_caps = false;
    // Ignore dotted identifiers and email addresses, while keeping a sentence-final period.
    for token in text.split(|c: char| !c.is_alphanumeric() && !matches!(c, '.' | '@' | '-' | '_')) {
        let token = token.trim_end_matches(['.', '@']);
        if token.contains(['.', '@']) {
            continue;
        }
        for word in token
            .split(|c: char| !c.is_alphabetic())
            .filter(|w| !w.is_empty())
        {
            let len = word.chars().count();
            let caps = word.chars().all(char::is_uppercase);
            has_lower |= !caps;
            long_word |= len >= 5;
            long_caps |= caps && len >= 5;
            let lower;
            let key = if word.bytes().all(|b| b.is_ascii_lowercase()) {
                word
            } else {
                lower = word.to_lowercase();
                lower.as_str()
            };
            if !long_caps {
                if caps && len > 1 {
                    no_caps.get_or_insert_with(|| evidence.clone());
                } else if let Some(prose) = &mut no_caps {
                    prose.add(key);
                }
            }
            if evidence.add(key) && segment {
                distinct |= !first.get_or_insert(word).eq_ignore_ascii_case(word);
            }
        }
    }

    // As in Laya's segment scan, an isolated line needs two distinct words in prose.
    if segment && (evidence.words < 4 || !distinct) {
        return false;
    }
    if !evidence.bokmal(text) {
        if !segment
            && !evidence.unambiguous_english
            && ((evidence.strong_nordic && evidence.words >= 3)
                || (evidence.overlap && evidence.today)
                || nordic_prefix(text))
        {
            return true;
        }
        return !segment
            && evidence.overlap
            && !evidence.english_only
            && (evidence.words < 4 || evidence.english == 0);
    }
    // Short all-caps words are usually acronyms. Keep a complete close
    // command or question, but never infer one from an identifier or line
    // inside a larger state.
    if !segment && evidence.english == 0 && no_caps.is_some() && !text.contains(['\n', '\r']) {
        let mut words = text
            .trim_end()
            .trim_end_matches(['.', '?', '!'])
            .split_whitespace();
        match (words.next(), words.next(), words.next()) {
            (Some("LUKK"), Some(target), None) if target.chars().all(char::is_alphabetic) => {
                return true;
            }
            (Some("HVA"), Some(verb), Some(subject))
                if verb.eq_ignore_ascii_case("er")
                    && one_of(subject, &["det", "den", "du"])
                    && words.next().is_none() =>
            {
                return true;
            }
            _ => {}
        }
    }
    if !has_lower {
        return long_word && evidence.long_hit;
    }
    long_caps || no_caps.is_none_or(|prose| prose.bokmal(text))
}

#[cfg(test)]
mod tests {
    use super::use_multilingual;

    #[test]
    fn explicit_language_wins() {
        for language in ["en", " EN-us ", "en_GB"] {
            assert!(!use_multilingual("Jeg trenger hjelp", language));
            assert!(!use_multilingual("Send til Johan", language));
        }
        for language in ["nb", "nb-NO", "de", "fr", "zh-Hant"] {
            assert!(use_multilingual("Please help me", language));
            assert!(use_multilingual("Send a note to Bjørn", language));
        }
    }

    #[test]
    fn norwegian_locations_keep_the_command_language() {
        for state in [
            "Send en melding til Johan",
            "Send en melding til Johan i Teams",
            "Send melding til Johan i Slack",
            "Sjekk kalenderen",
            "Sjekk kalenderen i Outlook",
            "Vis innboksen i nettleseren",
            "Sjekk e-posten i Outlook",
        ] {
            assert!(use_multilingual(state, "auto"), "{state}");
            assert!(!use_multilingual(state, "en-US"), "{state}");
        }
        for state in [
            "I need to check my calendar in Outlook",
            "Can I send a message to Johan in Teams?",
            "Johan and I use Teams",
            "What does kalenderen i Outlook mean?",
            "I saw kalenderen in Outlook",
            "Send a note to Johan in Teams",
        ] {
            assert!(!use_multilingual(state, "auto"), "{state}");
            assert!(use_multilingual(state, "nb-NO"), "{state}");
        }
    }

    #[test]
    fn short_commands_need_context_for_shared_words_and_names() {
        for state in [
            "Spill av musikk",
            "Spill musikken!",
            "Send til Johan",
            "Svar til Kari",
            "Les siste e-post",
            "Hent ny post",
            "Vis e-posten min",
            "Finn mine meldinger",
            "Kan vi starte?",
            "Vi har tid",
            "Kommer du inn i dag?",
            "Kommer han i morgen?",
            "Skal dere inn?",
        ] {
            assert!(use_multilingual(state, "auto"), "{state}");
        }
        for state in [
            "Set a 10 min timer",
            "Start 5 min timer",
            "Start a 15min timer",
            "Call Vi",
            "Open vi",
            "Call Finn",
            "Send Til a message",
            "Ring Meg",
            "Send a note to Les",
            "Send a note to Bjørn",
            "Please write an email to Zoë Sørensen.",
            "Forward the message to André",
            "Spill the tea",
        ] {
            assert!(!use_multilingual(state, "auto"), "{state}");
        }
    }

    #[test]
    fn norwegian_particles_do_not_override_names_or_an_english_question() {
        for text in [
            "Vis meg bildene fra hytteturen.",
            "Vis oss resultatet",
            "Svar alle og si at torsdag passer fint.",
            "Svar at det passer fint.",
            "Skru opp lysstyrken litt.",
            "Skru ned volumet",
            "skru av lyden",
            "Les opp det siste svaret.",
            "Les bare overskriften.",
            "Flytt det en time frem.",
            "Stopp opplesningen.",
        ] {
            assert!(use_multilingual(text, "auto"), "{text}");
            assert!(!use_multilingual(text, "en-US"), "{text}");
        }
        for text in [
            "What does skru av mean?",
            "Show Meg the photos",
            "Call Meg",
            "Can you translate svar alle?",
            "Open the AV panel",
            "Schedule a half-hour call with Bjørn.",
            "Show me what Élodie sent yesterday.",
        ] {
            assert!(!use_multilingual(text, "auto"), "{text}");
        }
    }

    #[test]
    fn locations_follow_one_name_not_an_english_sentence() {
        for text in [
            "Finn Lars Christian i Teams",
            "finn kari i teams",
            "Finn Anne-Lise Strand i Slack",
            "Finn Kari I Teams",
            "FINN KARI I CHATTEN",
            "Finn Kari i chatten",
        ] {
            assert!(use_multilingual(text, "auto"), "{text}");
            assert!(!use_multilingual(text, "en"), "{text}");
        }
        for text in [
            "Finn Jones I tried again",
            "Finn Hansen I need help",
            "Finn Hudson I remember",
            "FINN JONES I TRIED AGAIN",
            "Finn Lars Christian",
            "Finn Hansen in Teams",
        ] {
            assert!(!use_multilingual(text, "auto"), "{text}");
        }
    }

    #[test]
    fn zoom_directions_do_not_turn_a_hotel_name_into_a_command() {
        for text in ["Zoom Inn hotel", "Zoom Inn is open", "ZOOM INN HOTEL"] {
            assert!(!use_multilingual(text, "auto"), "{text}");
        }
        for text in [
            "Zoom inn!",
            "ZOOM UT",
            "Zoom inn litt",
            "Zoom inn to hakk",
            "Zoom inn et hakk",
            "Zoom inn for meg",
            "ZOOM INN ET HAKK",
            "Zoom litt ut",
            "Zoom inn på bildet",
            "Zoom inn og vis mer",
        ] {
            assert!(use_multilingual(text, "auto"), "{text}");
        }
    }

    #[test]
    fn short_norwegian_mail_and_calendar_requests_need_no_app_name() {
        for text in [
            "Send en e-post",
            "Send epost til Kari",
            "Send en melding",
            "Send melding",
            "Send en SMS",
            "Svar i Teams",
            "Vis kalender",
            "Vis min kalender",
        ] {
            assert!(use_multilingual(text, "auto"), "{text}");
            assert!(!use_multilingual(text, "en"), "{text}");
        }
        for text in [
            "Send an email",
            "Send SMS",
            "Send En a note",
            "Send Til a message",
            "Vis",
        ] {
            assert!(!use_multilingual(text, "auto"), "{text}");
        }
    }

    #[test]
    fn polite_punctuation_keeps_a_complete_commands_language() {
        for text in ["Please, call Bjørn", "Please, contact Åse."] {
            assert!(!use_multilingual(text, "auto"), "{text}");
        }
        for text in [
            "Hei, zoom inn",
            "Hei, les opp teksten",
            "Hei, vis meg bilder",
            "Hei, vennligst les opp brevet",
            "Please, call Bjørn og Åse",
        ] {
            assert!(use_multilingual(text, "auto"), "{text}");
        }
        assert!(!use_multilingual("Hei, what does zoom inn mean?", "auto"));
    }

    #[test]
    fn canonically_equivalent_commands_use_the_same_checkpoint() {
        for (composed, decomposed) in [
            ("Åpne Teams", "A\u{30a}pne Teams"),
            ("Gå til Mail", "Ga\u{30a} til Mail"),
            ("Call Åse", "Call A\u{30a}se"),
        ] {
            assert_eq!(
                use_multilingual(decomposed, "auto"),
                use_multilingual(composed, "auto"),
                "{composed}"
            );
            assert!(!use_multilingual(decomposed, "en-US"));
            assert!(use_multilingual(decomposed, "nb-NO"));
        }
    }

    #[test]
    fn short_uppercase_close_commands_keep_their_target() {
        for text in [
            "LUKK APP",
            "LUKK FANE!",
            "LUKK X",
            "LUKK TEAMS",
            "LUKK Teams",
            "LUKK DEN",
            "LUKK app",
        ] {
            assert!(use_multilingual(text, "auto"), "{text}");
            assert!(!use_multilingual(text, "en-US"), "{text}");
        }
        for text in [
            "LUKK",
            "LUKK_APP",
            "LUKK(APP)",
            "LUKK\nAPP",
            "LUKK APP NOW",
            "What does LUKK APP mean?",
        ] {
            assert!(!use_multilingual(text, "auto"), "{text}");
        }
    }

    #[test]
    fn short_uppercase_questions_still_need_a_complete_clause() {
        for text in ["HVA ER DET?", "HVA er det", "HVA ER DU?"] {
            assert!(use_multilingual(text, "auto"), "{text}");
            assert!(!use_multilingual(text, "en"), "{text}");
        }
        for text in [
            "HVA STATUS REPORT",
            "HVA ER",
            "HVA_ER_DET",
            "HVA ER DET STATUS",
        ] {
            assert!(!use_multilingual(text, "auto"), "{text}");
        }
    }

    #[test]
    fn norwegian_shortcuts_survive_uppercase_and_a_polite_lead_in() {
        for command in [
            "ZOOM INN",
            "ZOOM UT",
            "LES OPP TEKSTEN",
            "LES BARE OVERSKRIFTEN",
            "FINN EN KONTAKT",
            "FINN KARI I CHATTEN",
            "OPPRETT EN AVTALE",
            "LES DE SISTE MAILENE",
            "Vennligst zoom inn",
            "Vennligst, les opp teksten",
        ] {
            assert!(use_multilingual(command, "auto"), "{command}");
            assert!(!use_multilingual(command, "en-US"), "{command}");
        }
        for command in [
            "Finn Den",
            "FINN DEN",
            "Les de Vries",
            "Open Zoom Inn",
            "What does zoom inn mean?",
            "What does vennligst mean?",
        ] {
            assert!(!use_multilingual(command, "auto"), "{command}");
        }
    }

    #[test]
    fn short_norwegian_requests_need_a_compatible_pair() {
        for state in [
            "Bytt til e-post",
            "Bytt til neste fane",
            "Forrige fane",
            "Neste fane og zoom inn",
            "Ny fane",
            "Zoom inn",
            "Lukk vinduet",
            "Lukk denne fanen",
            "Hvilket program er i bruk?",
            "Hva betyr denne feilen?",
            "Vis alle kontakter",
            "Start opptak",
            "Avbryt opptaket",
            "Stopp avspillingen",
            "Bruk Editor",
            "Bruk kalkulatoren",
            "bruk kartet.",
            "Bruk innstillingene",
            "Les de siste meldingene",
            "Finn en kontakt",
            "Finn Kari i chatten",
            "Hvilken versjon er det?",
            "Opprett en ny avtale",
            "Start et nytt notat",
            "Les den siste mailen",
        ] {
            assert!(use_multilingual(state, "auto"), "{state}");
            assert!(!use_multilingual(state, "en"), "{state}");
        }
        for state in [
            "What does neste fane mean?",
            "Open Zoom Inn",
            "Start NY Times",
            "Start recording",
            "Les de Vries",
            "What does bruk mean?",
            "Bruk is a town",
            "Show my messages from Sølvi in Outlook",
            "Find emails from Ørjan",
            "What does denne mean?",
            "Finn Christian",
            "Finn Den",
            "Call Finn in the morning",
            "Bytt",
        ] {
            assert!(!use_multilingual(state, "auto"), "{state}");
        }
    }

    #[test]
    fn english_call_times_allow_dotted_periods_and_one_day_only() {
        for text in [
            "Call Si at 3 p.m.",
            "Call Si at 10:15 a.m.",
            "Call Si at 10am today",
            "Call Si at 12:15 tomorrow",
            "Call Si at 3P.M. tomorrow",
            "Call Si at noon today",
        ] {
            assert!(super::english_command(text), "{text}");
            assert!(!use_multilingual(text, "auto"), "{text}");
            assert!(use_multilingual(text, "nb"), "{text}");
        }
        for text in [
            "Call Si at 13 p.m.",
            "Call Si at 10:60 a.m.",
            "Call Si at 10 p.",
            "Call Si at tomorrow",
            "Call Si at noon today tomorrow",
            "Call Si at 3 p.m. tomorrow and reply",
            "Call Si at 10am i morgen",
            "Call Si at jeg kommer",
        ] {
            assert!(!super::english_command(text), "{text}");
        }
    }

    #[test]
    fn names_times_and_quoted_words_do_not_override_a_complete_english_command() {
        for text in [
            "Call John Denne",
            "Call Si at noon",
            "Call Si at 3 pm",
            "Call Si at 10:15AM",
            "Please contact Si at 12:30.",
            "Translate “denne”",
            "Define “lukk”",
            "Translate 'hvilken'",
        ] {
            assert!(!use_multilingual(text, "auto"), "{text}");
            assert!(use_multilingual(text, "nb-NO"), "{text}");
        }
        for text in [
            "Si at jeg kommer",
            "Lukk vinduet",
            "Hva betyr denne feilen?",
            "Call John Denne\nKan du hjelpe meg med dette?",
        ] {
            assert!(use_multilingual(text, "auto"), "{text}");
        }
    }

    #[test]
    fn upper_case_message_bodies_remain_available_for_language_detection() {
        for text in [
            "REPLY TO ANNA JEG KOMMER",
            "REPLY TO ANNA HVEM KOMMER?",
            "WRITE TO ANNA IKKE SEND",
            "Reply to Anna Jeg Kommer",
        ] {
            assert!(use_multilingual(text, "auto"), "{text}");
            assert!(!use_multilingual(text, "en"), "{text}");
        }
        for text in ["REPLY TO ANNA MARIE DENNE", "Write to Anna Marie Andersen"] {
            assert!(!use_multilingual(text, "auto"), "{text}");
        }
    }

    #[test]
    fn capitalized_norwegian_conjunctions_cannot_join_a_single_english_recipient() {
        for text in [
            "CALL BJØRN OG ÅSE",
            "Schedule a call with Bjørn Og Åse",
            "Call Bjørn og Åse",
        ] {
            assert!(use_multilingual(text, "auto"), "{text}");
            assert!(!use_multilingual(text, "en-US"), "{text}");
        }
        for text in ["CALL BJØRN ÅS", "Schedule a call with Bjørn Ås"] {
            assert!(!use_multilingual(text, "auto"), "{text}");
        }
    }

    #[test]
    fn a_complete_english_request_can_name_a_recipient_and_destination() {
        for state in [
            "Call Øystein Fjellby",
            "Contact Bjørn",
            "Please write to Åse",
            "Reply to Renée",
            "Open my chat with Bjørn",
            "Open the conversation with Åse",
            "Send a note to Øystein in Chat",
            "Write a message to Øystein Fjellby on Mobile.",
            "Call Bjørn via Phone",
        ] {
            assert!(!use_multilingual(state, "auto"), "{state}");
            assert!(use_multilingual(state, "nb-NO"), "{state}");
        }
        for state in [
            "Write to Bjørn: Åpne døren",
            "Call Bjørn og Åse",
            "Schedule a call with Bjørn og Åse",
            "Show me what Øyvind said: Hva mener du?",
            "Open my chat with Bjørn\nHjelp meg med dette",
            "Send a note to Øystein in Chat: Når kommer du?",
            "Reply to 李: 请帮我解决问题",
        ] {
            assert!(use_multilingual(state, "auto"), "{state}");
        }
    }

    #[test]
    fn a_recipient_does_not_discard_other_language_evidence() {
        for state in [
            "Send en melding til Bjørn",
            "Send a note to Bjørn: Kan du hjelpe meg med dette?",
            "Send a note to Bjørn\nKan du hjelpe meg med dette?",
            "请给 Bjørn 留言",
        ] {
            assert!(use_multilingual(state, "auto"), "{state}");
        }
    }

    #[test]
    fn auto_uses_laya_and_bokmal_evidence() {
        for state in [
            "Hva skjer?",
            "Takk for turen",
            "Sjekk beløpet",
            "Skriv til Anna",
            "Skriv til Anna i chatten",
            "Send en melding til Anna",
            "Vis kalenderen",
            "Vis innboksen",
            "Sjekk kalenderen i dag",
            "Sjekk innboksen i dag",
            "Vis kalenderen i dag",
            "Kan du hjelpe meg med dette?",
            "Jeg trenger en pause",
            "Jeg betalte to ganger for den samme bestillingen.",
            "Hvorfor er det to?",
            "Åpne døren",
            "Har dere vunnet?",
            "Jeg skal ikke",
            "Hvordan virker det?",
            "Jeg kan ikke logge ind",
            "kan inte logga in",
            "Quero o meu dinheiro de volta agora mesmo",
            "请帮我解决问题",
            "Please check this request and tell me what it means.\nKan du hjelpe meg med dette?",
        ] {
            assert!(use_multilingual(state, " AUTO "), "{state}");
            assert!(use_multilingual(state, ""), "{state}");
        }
    }

    #[test]
    fn names_acronyms_and_identifiers_are_not_enough() {
        for state in [
            "",
            "123!",
            "Meg has arrived",
            "I booked a meeting for Dag",
            "What does kalenderen i dag mean?",
            "Melding styles",
            "Melding melding",
            "The art of melding elements",
            "Please review skriv@example.org",
            "My colleague Noe",
            "HVA status report",
            "HVA STATUS REPORT",
            "What is takk?",
            "Please call jeg@ikke.example.org",
            "Stay at the inn",
            "Meg",
            "hva",
            "the min and max",
            "takk.example.org",
        ] {
            assert!(!use_multilingual(state, "auto"), "{state}");
        }
    }
}
