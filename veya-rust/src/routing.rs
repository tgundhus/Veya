//! Select a local checkpoint without loading either model.

use laya::LanguageDetection;

/// Explicit language tags win. Only an absent tag or `auto` needs a text scan.
pub fn use_multilingual(state: &str, language: &str) -> bool {
    let tag = language.trim();
    if !tag.is_empty() && !tag.eq_ignore_ascii_case("auto") {
        let primary = tag.split(['-', '_']).next().unwrap_or(tag);
        return !primary.eq_ignore_ascii_case("en");
    }

    // Bound the allocation made by Laya's bytes API to the same 4,000-character sample.
    let sample = match state.char_indices().nth(4000) {
        Some((end, _)) => &state[..end],
        None => state,
    };
    let analysis = LanguageDetection::analyse_bytes(sample.as_bytes());
    if !analysis.is_english {
        return true;
    }
    analysis.script == "latin"
        && (nordic(sample, false)
            || (sample.contains('\n') && sample.lines().any(|line| nordic(line, true))))
}

// Laya 0.7.1 handles scripts, diacritics, Swedish and mixed-language lines. Extend its
// English/undecided results with additional Bokmål evidence. Shared words
// can support a decision without implying any particular Scandinavian language.
#[derive(Default)]
struct Evidence {
    words: usize,
    english: usize,
    english_only: bool,
    english_except_i_for: bool,
    distinctive: bool,
    shared_noun: bool,
    previous_i: bool,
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
        self.previous_i = word == "i";
        // In Scandinavian sentences "to" means two, and "for" and "i" are common prepositions.
        self.strong_nordic |= matches!(
            word,
            "jeg" | "ikke" | "hvorfor" | "hvordan" | "hvem" | "dette" | "skriv" | "skrive"
        );
        match word {
            "hva" | "noen" | "dere" | "gjør" | "gjøre" | "trenger" | "trengte" | "trengs"
            | "hjelp" | "hjelper" | "hjelpe" | "takk" | "åpne" | "åpnet" | "åpner" | "igjen"
            | "sjekk" | "sjekke" | "sjekker" | "skjønner" | "skjønne" | "fortell" | "fortelle"
            | "spørsmål" | "skriv" | "skrive" | "beskjed" | "meldinger" | "meldingen"
            | "innboks" | "innboksen" | "kalenderen" | "avtaler" | "avtalen" => {
                self.distinctive = true
            }
            // "Melding" is also an English word. Require another Nordic cue.
            "melding" if !self.shared_noun => self.shared_noun = true,
            "jeg" | "ikke" | "hvor" | "hvorfor" | "hvordan" | "hvem" | "dette" | "skal"
            | "fordi" | "min" | "om" | "kommer" | "får" | "skulle" | "vi" => self.overlap = true,
            "kan" | "det" | "er" | "har" | "vil" | "og" | "som" | "til" | "med" | "meg" | "deg" => {
            }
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
        if self.words < 4 || (self.distinctive && self.today) {
            return !self.english_except_i_for;
        }
        self.hits >= self.english + 2
            || (self.hits >= self.english.max(2)
                && !text.is_ascii()
                && LanguageDetection::latin_profile(text).diacritic_rate >= 0.02)
    }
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
    let mut no_caps = Evidence::default();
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
            if evidence.add(key) && segment {
                distinct |= !first.get_or_insert(word).eq_ignore_ascii_case(word);
            }
            if !caps || len == 1 {
                no_caps.add(key);
            }
        }
    }

    // As in Laya's segment scan, an isolated line needs two distinct words in prose.
    if segment && (evidence.words < 4 || !distinct) {
        return false;
    }
    if !evidence.bokmal(text) {
        if !segment
            && evidence.strong_nordic
            && !evidence.unambiguous_english
            && evidence.words >= 3
        {
            return true;
        }
        return !segment
            && evidence.overlap
            && !evidence.english_only
            && (evidence.words < 4 || evidence.english == 0);
    }
    if !has_lower {
        return long_word && evidence.long_hit;
    }
    long_caps || no_caps.bokmal(text)
}

#[cfg(test)]
mod tests {
    use super::use_multilingual;

    #[test]
    fn explicit_language_wins() {
        for language in ["en", " EN-us ", "en_GB"] {
            assert!(!use_multilingual("Jeg trenger hjelp", language));
        }
        for language in ["nb", "nb-NO", "de", "fr", "zh-Hant"] {
            assert!(use_multilingual("Please help me", language));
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
