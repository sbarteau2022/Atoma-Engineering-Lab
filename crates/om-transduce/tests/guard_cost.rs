//! What holding a request's markers costs (packet GUARD-1, kill line K4): the
//! time to render a chat of about 1 MB that holds no marker.
//!
//! `OM_TOKENIZER_DIR=<folder> OM_GUARD_TEXT=<a text file> cargo test --release
//! -p om-transduce --test guard_cost -- --ignored --nocapture`
//!
//! The file has no name of the guard in it, so the same file runs on the
//! commit before the guard. It asserts nothing about time.
//!
//! Provenance: written in this repository (packet GUARD-1, 2026-12-24).

use om_ir::text::{ChatMessage, ChatRequest, Role};
use std::time::Instant;

#[test]
#[ignore = "a timing run; needs OM_TOKENIZER_DIR and OM_GUARD_TEXT"]
fn time_to_render_a_chat_of_one_megabyte() {
    let dir = std::path::PathBuf::from(std::env::var_os("OM_TOKENIZER_DIR").unwrap());
    let text = std::fs::read_to_string(std::env::var_os("OM_GUARD_TEXT").unwrap()).unwrap();
    // Every added token of this vocabulary starts with `<`.
    let text: Vec<char> = text.chars().filter(|&c| c != '<').take(1_000_000).collect();
    let messages: Vec<ChatMessage> = text
        .chunks(25_000)
        .enumerate()
        .map(|(i, c)| {
            let role = [Role::User, Role::Assistant][i % 2];
            ChatMessage::text(role, c.iter().collect::<String>())
        })
        .collect();
    let request = ChatRequest::new(messages, true);
    let program = om_transduce::compile(&om_discover::vocabulary(&dir).unwrap()).unwrap();
    let template = om_discover::template(&dir).unwrap();
    let mut ms = Vec::new();
    let mut ids = 0;
    for _ in 0..20 {
        let t = Instant::now();
        ids = program
            .render_chat(&template, &request, b"")
            .unwrap()
            .ids
            .len();
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    ms.sort_by(f64::total_cmp);
    println!(
        "ids={ids} median_ms={:.2} min_ms={:.2} max_ms={:.2}",
        (ms[9] + ms[10]) / 2.0,
        ms[0],
        ms[19]
    );
}
