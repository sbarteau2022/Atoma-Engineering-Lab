//! Asks the engineering library by hand, with no model:
//!
//!     cargo run --release -p om-ple --features library --example library_ask FOLDER [-full] "[DOMAIN:]WORDS" ...
//!
//! Prints the heads of what each question finds, and how long it took. The
//! first question also opens the library.
//!
//! Provenance: written in this repository (2027-01-02).
use std::path::Path;
use std::time::Instant;

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let full = args.iter().any(|a| a == "-full");
    args.retain(|a| a != "-full");
    let Some((folder, asked)) = args.split_first() else {
        eprintln!("usage: library_ask FOLDER [-full] [DOMAIN:]WORDS ...");
        std::process::exit(2);
    };
    for ask in asked {
        let (domain, words) = match ask.split_once(':') {
            Some((d, w)) if om_ple::library::DOMAINS.contains(&d) => (Some(d), w),
            _ => (None, ask.as_str()),
        };
        let began = Instant::now();
        let found = om_ple::library::search(Path::new(folder), words, domain);
        println!("? {ask} ({} ms)", began.elapsed().as_millis());
        match found {
            Ok(text) if full => println!("{text}"),
            Ok(text) => text
                .lines()
                .filter(|l| l.starts_with("## "))
                .for_each(|l| println!("  {l}")),
            Err(e) => println!("  {e}"),
        }
    }
}
