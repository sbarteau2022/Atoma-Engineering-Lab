//! The fixed corpus. Written before the first run against the reference
//! (`evidence/intake/tokenizer/parity/CRITERION.txt`); a case is never removed
//! because it fails.

pub struct Case {
    pub name: String,
    pub text: String,
}

fn case(name: impl Into<String>, text: impl Into<String>) -> Case {
    Case {
        name: name.into(),
        text: text.into(),
    }
}

/// The 33 added tokens of Qwen3.5-0.8B, as its tokenizer.json lists them.
pub const ADDED: &[&str] = &[
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<tool_call>",
    "</tool_call>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
    "<|audio_pad|>",
];

pub fn named() -> Vec<Case> {
    let mut v = vec![
        case("empty", ""),
        case("latin", "The quick brown fox jumps over the lazy dog."),
        case("latin-accents-nfc", "Caf\u{e9} na\u{ef}ve fa\u{e7}ade \u{c5}ngstr\u{f6}m \u{1e9e}"),
        case("latin-accents-not-nfc", "Cafe\u{301} nai\u{308}ve fac\u{327}ade A\u{30a}ngstro\u{308}m"),
        case("marks-out-of-order", "a\u{301}\u{323} q\u{307}\u{323} x\u{327}\u{301}\u{316}"),
        case("mark-first", "\u{301}abc \u{308}"),
        case("mark-after-digit-and-space", "1\u{301} \u{301}2 (\u{308})"),
        case("cjk", "\u{4eca}\u{5929}\u{5929}\u{6c14}\u{5f88}\u{597d}\u{ff0c}\u{6211}\u{4eec}\u{53bb}\u{516c}\u{56ed}\u{3002}\u{65e5}\u{672c}\u{8a9e}\u{306e}\u{30c6}\u{30b9}\u{30c8}\u{3067}\u{3059}\u{3002}"),
        case("cjk-compat-not-nfc", "\u{f900}\u{fa0c} \u{2f800} \u{212b} \u{2126}"),
        case("kana-voiced-not-nfc", "\u{304b}\u{3099}\u{30cf}\u{309a} \u{ff76}\u{ff9e}"),
        case("hangul-composed", "\u{d55c}\u{ad6d}\u{c5b4} \u{d14c}\u{c2a4}\u{d2b8}"),
        case("hangul-jamo", "\u{1112}\u{1161}\u{11ab}\u{1100}\u{116e}\u{11a8} \u{1100}\u{1161}"),
        case("arabic", "\u{645}\u{631}\u{62d}\u{628}\u{627} \u{628}\u{627}\u{644}\u{639}\u{627}\u{644}\u{645}\u{60c} \u{643}\u{64a}\u{641} \u{62d}\u{627}\u{644}\u{643}\u{61f} \u{661}\u{662}\u{663}"),
        case("arabic-marks", "\u{628}\u{650}\u{633}\u{652}\u{645}\u{650} \u{627}\u{644}\u{644}\u{651}\u{64e}\u{647}\u{650}"),
        case("hebrew", "\u{5e9}\u{5c1}\u{5b8}\u{5dc}\u{5d5}\u{5b9}\u{5dd} \u{5e2}\u{5d5}\u{5dc}\u{5dd}"),
        case("devanagari", "\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947} \u{926}\u{941}\u{928}\u{93f}\u{92f}\u{93e}\u{964} \u{967}\u{968}\u{969}"),
        case("devanagari-nukta-not-nfc", "\u{958} \u{915}\u{93c} \u{95c} \u{921}\u{93c}"),
        case("thai", "\u{e2a}\u{e27}\u{e31}\u{e2a}\u{e14}\u{e35}\u{e04}\u{e23}\u{e31}\u{e1a} \u{e51}\u{e52}"),
        case("cyrillic-greek", "\u{41f}\u{440}\u{438}\u{432}\u{435}\u{442}, \u{43c}\u{438}\u{440}! \u{393}\u{3b5}\u{3b9}\u{3ac} \u{3c3}\u{3bf}\u{3c5} \u{3ba}\u{3cc}\u{3c3}\u{3bc}\u{3b5}"),
        case("greek-tonos-not-nfc", "\u{3b1}\u{301} \u{3c9}\u{342}\u{345} \u{1fbe} \u{387}"),
        case("emoji", "\u{1f600} \u{1f44d}\u{1f3fd} \u{2764}\u{fe0f} \u{1f1fa}\u{1f1f8}"),
        case("emoji-zwj", "\u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467}\u{200d}\u{1f466} \u{1f3f3}\u{fe0f}\u{200d}\u{1f308} a\u{200d}b"),
        case("keycap", "1\u{fe0f}\u{20e3} #\u{20e3} *\u{fe0f}\u{20e3}"),
        case("contractions-lower", "it's don't we're they've I'm she'll he'd"),
        case("contractions-upper", "IT'S DON'T WE'RE THEY'VE I'M SHE'LL HE'D"),
        case("contractions-mixed", "It'S dOn'T wE'Re tHeY'vE i'M sHe'Ll hE'D 'Re 'rE"),
        case("contraction-long-s", "it'\u{17f} 'ſt '\u{17f}'\u{17f}"),
        case("contraction-kelvin-and-others", "'\u{212a} '\u{130} 'S 'T'M'D 's't'm'd"),
        case("apostrophe-not-contraction", "'quote' 'x 'r 'l 'v 'rx 'vx 'lx 'said 'tis rock'n'roll '"),
        case("apostrophe-typographic", "it\u{2019}s don\u{2019}t \u{2018}q\u{2019}"),
        case("digits", "0 1 23 456 7890 3.14159 1,000,000 2026-12-13 0x1F 1e-9"),
        case("digits-other-scripts", "\u{660}\u{661}\u{662} \u{966}\u{967} \u{ff11}\u{ff12} \u{2160}\u{2161} \u{bd} \u{b2}\u{b3} \u{2460}"),
        case("punctuation-runs", "... !!! ??? --- === ;;; ((())) [[]] {{}} <<>> ~~~ ``` \"\"\" ''' ,,,"),
        case("punctuation-then-newlines", "end.\nnext;\n\nthird:\r\n\r\nfourth!\r\rfifth?\n"),
        case("space-then-punctuation", "a . b  . c   . d \t. e\n. f \n. g"),
        case("symbols", "\u{a9} \u{ae} \u{2122} \u{20ac}100 $5 \u{a3}3 \u{b1}2 \u{d7} \u{f7} \u{2260} \u{2264} \u{221e} \u{2192} \u{2190}\u{2191}"),
        case("math-letters", "\u{1d400}\u{1d401} \u{1d7d8}\u{1d7d9} \u{2102} \u{210e}"),
        case("code-rust", "fn main() {\n    let x: Vec<u32> = vec![1, 2, 3];\n    println!(\"{:?}\", x);\n}\n"),
        case("code-python", "def f(a, b=2):\n\tif a != b:\n\t\treturn a ** b  # power\n\treturn None\n"),
        case("code-json", "{\"key\": [1, 2.5, true, null], \"nested\": {\"a\": \"b\\n\"}}"),
        case("url-and-path", "https://example.com/a/b?c=d&e=f#g ~/dev/x_y-z.rs C:\\Users\\me"),
        case("mixed-scripts", "Hello \u{4e16}\u{754c}! \u{41f}\u{440}\u{438}\u{432}\u{435}\u{442} \u{645}\u{631}\u{62d}\u{628}\u{627} \u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947} \u{1f600} done."),
        case("leading-and-trailing-space", "  lead and trail  "),
        case("only-spaces", "     "),
        case("only-newlines", "\n\n\n"),
        case("crlf", "a\r\nb\r\n\r\nc\rd\n\re"),
        case("tabs", "a\tb\t\tc \t d\t"),
        case("exotic-spaces", "a\u{a0}b\u{2003}c\u{3000}d\u{2028}e\u{2029}f\u{85}g\u{1680}h\u{202f}i\u{205f}j\u{b}k\u{c}l"),
        case("zero-width", "a\u{200b}b\u{200c}c\u{feff}d\u{2060}e\u{ad}f"),
        case("control", "a\u{0}b\u{1}c\u{7f}d\u{1b}[0m"),
        case("private-and-noncharacter", "\u{e000} \u{f8ff} \u{fffd} \u{10ffff} \u{fdd0}"),
        case("long-word", "a".repeat(300)),
        case("long-punctuation", "=".repeat(257)),
        case("long-spaces", " ".repeat(129)),
        case("repeat-pairs", "abababababab aaa aaaa aaaaa bbbbbbb"),
        case("underscore-and-case", "snake_case camelCase PascalCase SCREAMING_CASE kebab-case"),
    ];
    for t in ADDED {
        v.push(case(format!("added-alone {t}"), *t));
        v.push(case(
            format!("added-in-text {t}"),
            format!("before{t}after"),
        ));
        v.push(case(
            format!("added-spaced {t}"),
            format!("before {t} after\n{t}\n"),
        ));
    }
    v.push(case("added-all-joined", ADDED.concat()));
    v.push(case("added-chat", "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHello!<|im_end|>\n"));
    v.push(case(
        "added-near-miss",
        "<|im_start <im_start|> <|IM_START|> <think <think >< think> <|endoftext|",
    ));
    v.push(case(
        "added-overlap",
        "<tts_text_bos_single><tts_text_bos><tts_text_bos_single_x <<think>> <|<|im_end|>|>",
    ));
    v.push(case(
        "added-with-marks",
        "<think>\u{301} e\u{301}<|im_end|>e\u{301}",
    ));
    v
}

const SPACES: [char; 6] = [' ', '\t', '\n', '\r', '\u{a0}', '\u{3000}'];

pub fn spaces() -> Vec<Case> {
    let mut runs: Vec<String> = vec![String::new()];
    let mut all = Vec::new();
    for _ in 0..4 {
        let mut next = Vec::new();
        for r in &runs {
            for c in SPACES {
                let mut s = r.clone();
                s.push(c);
                next.push(s);
            }
        }
        all.extend(next.iter().cloned());
        runs = next;
    }
    let mut v = Vec::new();
    for (i, run) in all.iter().enumerate() {
        v.push(case(format!("spaces-{i}-between"), format!("a{run}b")));
        v.push(case(format!("spaces-{i}-at-end"), format!("a{run}")));
        v.push(case(format!("spaces-{i}-before-mark"), format!("a{run}!")));
    }
    v
}

/// The pieces the sampled strings are built from.
const POOL: &[&str] = &[
    "a",
    "b",
    "Z",
    "the",
    "ing",
    "tion",
    "e",
    "s",
    "t",
    "re",
    "ve",
    "m",
    "ll",
    "d",
    "S",
    "T",
    "RE",
    "'",
    "'",
    "'",
    "\u{2019}",
    "\u{17f}",
    " ",
    " ",
    " ",
    " ",
    "  ",
    "\t",
    "\n",
    "\n",
    "\r",
    "\r\n",
    "\u{a0}",
    "\u{3000}",
    "0",
    "1",
    "9",
    "42",
    ".",
    ",",
    "!",
    "?",
    ";",
    ":",
    "-",
    "_",
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
    "<",
    ">",
    "|",
    "/",
    "\\",
    "\"",
    "#",
    "$",
    "%",
    "&",
    "*",
    "+",
    "=",
    "@",
    "^",
    "`",
    "~",
    "\u{e9}",
    "e\u{301}",
    "\u{301}",
    "\u{308}",
    "\u{323}",
    "\u{f1}",
    "\u{df}",
    "\u{4e2d}",
    "\u{6587}",
    "\u{3002}",
    "\u{3042}",
    "\u{30ab}",
    "\u{3099}",
    "\u{d55c}",
    "\u{1100}",
    "\u{1161}",
    "\u{11a8}",
    "\u{645}",
    "\u{631}",
    "\u{64e}",
    "\u{661}",
    "\u{928}",
    "\u{94d}",
    "\u{93c}",
    "\u{967}",
    "\u{e01}",
    "\u{e31}",
    "\u{436}",
    "\u{3b1}",
    "\u{5d0}",
    "\u{1f600}",
    "\u{200d}",
    "\u{fe0f}",
    "\u{1f3fd}",
    "\u{20ac}",
    "\u{2192}",
    "\u{b2}",
    "\u{bd}",
    "\u{2160}",
    "\u{200b}",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<|endoftext|>",
    "<tool_call>",
    "<|",
    "|>",
    "<think",
    "im_end",
];

pub fn sampled() -> Vec<Case> {
    // Numerical Recipes' 64-bit linear congruential generator, fixed seed.
    let mut state: u64 = 0x2026_1213_0000_0001;
    let mut next = |bound: u64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) % bound
    };
    (0..2000)
        .map(|i| {
            let n = 1 + next(24);
            let text: String = (0..n)
                .map(|_| POOL[next(POOL.len() as u64) as usize])
                .collect();
            case(format!("sampled-{i}"), text)
        })
        .collect()
}

/// Short inputs whose reference ids are written into the workspace's own test
/// (`crates/om-transduce/tests/real_tokenizer_expected.in`) by the `expected`
/// command of this harness.
pub const PINNED: &[&str] = &[
    "",
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "it's don't WE'RE they'Ve I'm she'll he'd 'said",
    "  two  spaces \t tab\n\nnewlines \r\n end  ",
    "Cafe\u{301} na\u{ef}ve \u{c5}ngstr\u{f6}m",
    "\u{4eca}\u{5929}\u{5929}\u{6c14}\u{5f88}\u{597d}\u{3002}",
    "\u{645}\u{631}\u{62d}\u{628}\u{627} \u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947} \u{d55c}\u{ad6d}\u{c5b4}",
    "\u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467} \u{2764}\u{fe0f}",
    "3.14159 x 2026-12-13 = 0x1F",
    "fn main() {\n    println!(\"{:?}\", vec![1, 2]);\n}\n",
    "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nOk",
    "a<|endoftext|> <tool_call>{}</tool_call> <|im_end",
];

/// The review's string for one scalar: the scalar after a letter, after a
/// space, after a digit, after an apostrophe, and between two marks.
pub fn scalar_case(c: char) -> String {
    format!("a{c}b {c}1{c}'{c} \u{301}{c}\u{323}")
}

/// Every Unicode scalar value, in order.
pub fn scalars() -> impl Iterator<Item = char> {
    (0..=0x10FFFFu32).filter_map(char::from_u32)
}

/// The 25 characters with the White_Space property.
const WHITE: [char; 25] = [
    '\u{9}', '\u{a}', '\u{b}', '\u{c}', '\u{d}', ' ', '\u{85}', '\u{a0}', '\u{1680}', '\u{2000}',
    '\u{2001}', '\u{2002}', '\u{2003}', '\u{2004}', '\u{2005}', '\u{2006}', '\u{2007}', '\u{2008}',
    '\u{2009}', '\u{200a}', '\u{2028}', '\u{2029}', '\u{202f}', '\u{205f}', '\u{3000}',
];

/// Letters of the contraction rule in every form that case folding reaches.
const FOLDS: [char; 19] = [
    's', 'S', '\u{17f}', 't', 'T', 'r', 'R', 'e', 'E', 'v', 'V', 'm', 'M', 'l', 'L', 'd', 'D',
    '\u{212a}', '\u{130}',
];

const WORDS: [&str; 8] = ["the", "A", "re", "ll", "x1", "Zz", "ing", "ve"];

pub fn random() -> Vec<Case> {
    let mut state: u64 = 0x0612_1320_2600_0002;
    let mut next = |bound: u64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) % bound
    };
    (0..60_000)
        .map(|i| {
            let n = 1 + next(16);
            let mut text = String::new();
            for _ in 0..n {
                match next(6) {
                    0 => {
                        // A uniformly drawn scalar: skip the surrogate gap.
                        let k = next(0x110000 - 0x800) as u32;
                        let cp = if k >= 0xD800 { k + 0x800 } else { k };
                        text.push(char::from_u32(cp).expect("the surrogate gap was skipped"));
                    }
                    1 => text.push(WHITE[next(WHITE.len() as u64) as usize]),
                    2 => {
                        text.push('\'');
                        text.push(FOLDS[next(FOLDS.len() as u64) as usize]);
                    }
                    3 => text.push_str(ADDED[next(ADDED.len() as u64) as usize]),
                    4 => {
                        let t = ADDED[next(ADDED.len() as u64) as usize];
                        let cut = 1 + next(t.len() as u64 - 1) as usize;
                        text.push_str(if next(2) == 0 { &t[..cut] } else { &t[cut..] });
                    }
                    _ => text.push_str(WORDS[next(WORDS.len() as u64) as usize]),
                }
            }
            case(format!("random-{i}"), text)
        })
        .collect()
}
