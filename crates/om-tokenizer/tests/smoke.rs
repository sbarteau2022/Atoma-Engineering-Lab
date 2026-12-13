use om_tokenizer::Tokenizer;
use std::fs;
use std::path::Path;

#[test]
fn a_missing_tokenizer_names_the_file() {
    let dir = std::env::temp_dir().join(format!("om-tokenizer-missing-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let err = Tokenizer::from_dir(&dir).unwrap_err();
    let text = err.to_string();
    assert!(text.contains("tokenizer.json"), "{text}");
    let _ = fs::remove_dir_all(&dir);
    let _ = Path::new("");
}

#[test]
fn a_malformed_tokenizer_is_refused() {
    let dir = std::env::temp_dir().join(format!("om-tokenizer-bad-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("tokenizer.json"), b"{not json").unwrap();
    let err = Tokenizer::from_dir(&dir).unwrap_err();
    assert!(err.to_string().contains("tokenizer.json"), "{}", err);
    let _ = fs::remove_dir_all(&dir);
}
