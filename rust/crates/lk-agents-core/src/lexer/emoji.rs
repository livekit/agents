//! Emoji: a run of pictographs with their joiners, selectors and keycap combiner.

use super::{Context, INLINE_WINDOW, Kind, Scan, Token};

pub(super) fn is_emoji(c: char) -> bool {
    matches!(c,
        '\u{1F000}'..='\u{1FBFF}'   // Mahjong Tiles .. Symbols for Legacy Computing, flags, tones
        | '\u{2600}'..='\u{26FF}'   // Miscellaneous Symbols
        | '\u{2700}'..='\u{27BF}'   // Dingbats
        | '\u{2B00}'..='\u{2BFF}'   // Miscellaneous Symbols and Arrows
        // Pictographs outside those blocks. ©, ® and ™ remain ordinary spoken text.
        | '\u{203C}' | '\u{2049}' | '\u{2139}' | '\u{24C2}'
        | '\u{3030}' | '\u{303D}' | '\u{3297}' | '\u{3299}'
        | '\u{2194}'..='\u{2199}' | '\u{21A9}' | '\u{21AA}' // Arrows
        | '\u{2934}' | '\u{2935}'
        | '\u{231A}' | '\u{231B}' | '\u{2328}' | '\u{23CF}' // Technical symbols
        | '\u{23E9}'..='\u{23F3}' | '\u{23F8}'..='\u{23FA}'
        | '\u{25AA}' | '\u{25AB}' | '\u{25B6}' | '\u{25C0}' // Geometric shapes
        | '\u{25FB}'..='\u{25FE}'
        | '\u{E0020}'..='\u{E007F}' // Subdivision flag tags
        | '\u{FE00}'..='\u{FE0F}'   // Variation selectors
        | '\u{200D}'                // Zero width joiner
        | '\u{20E3}'                // Combining enclosing keycap
    )
}

/// One run, held while it may still grow (a joiner sequence split across deltas is one emoji), and
/// cut where a character starts past the inline window.
pub(super) fn run(s: &str, ctx: Context, at_end: bool) -> Scan {
    let len = s
        .char_indices()
        .find(|(i, c)| *i >= INLINE_WINDOW || !is_emoji(*c))
        .map_or(s.len(), |(i, _)| i);
    if len == s.len() && !at_end {
        return Scan::NeedMore;
    }
    Scan::Match { len, tokens: vec![Token { kind: Kind::Emoji, raw: s[..len].to_owned(), ctx }] }
}
