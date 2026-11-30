//! Cross-source artist identity key.
//!
//! The local catalog stores this key in `artist_credits.artist_key`. Code
//! that matches artists across sources must use the same function, so
//! that a key computed elsewhere finds the catalog rows.

/// Stable artist key: lowercased, common Latin diacritics folded, and runs of
/// punctuation collapsed while preserving non-Latin alphanumerics.
pub fn normalize_artist_key(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut pending_space = false;
    for character in value.to_lowercase().chars() {
        let folded = fold_diacritic(character);
        if folded.is_alphanumeric() {
            if pending_space && !out.is_empty() {
                out.push(' ');
            }
            out.push(folded);
            pending_space = false;
        } else {
            pending_space = true;
        }
    }
    out
}

fn fold_diacritic(character: char) -> char {
    match character {
        'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' | 'ā' => 'a',
        'é' | 'è' | 'ê' | 'ë' | 'ē' | 'ė' => 'e',
        'í' | 'ì' | 'î' | 'ï' | 'ī' => 'i',
        'ó' | 'ò' | 'ô' | 'ö' | 'õ' | 'ō' | 'ø' => 'o',
        'ú' | 'ù' | 'û' | 'ü' | 'ū' => 'u',
        'ñ' => 'n',
        'ç' => 'c',
        'ý' | 'ÿ' => 'y',
        'ß' => 's',
        _ => character,
    }
}

#[cfg(test)]
mod tests {
    use super::normalize_artist_key;

    #[test]
    fn folds_case_diacritics_and_punctuation() {
        assert_eq!(normalize_artist_key("Beyoncé & Co."), "beyonce co");
        assert_eq!(normalize_artist_key("  AC/DC  "), "ac dc");
        assert_eq!(normalize_artist_key("Motörhead"), "motorhead");
    }

    #[test]
    fn keeps_non_latin_names() {
        assert_eq!(normalize_artist_key("宇多田 ヒカル"), "宇多田 ヒカル");
    }

    #[test]
    fn punctuation_only_is_empty() {
        assert_eq!(normalize_artist_key(" -- "), "");
    }
}
