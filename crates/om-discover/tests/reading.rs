//! What one reading of a checkpoint folder opens, refuses and holds together
//! (fixes DIS-3 to DIS-6 of `evidence/crate-audit/om-discover/PREREG-FIX.txt`).
//!
//! `config.json` is the real Qwen3.6 extract in `testdata/` with a
//! quantization block; the weight file is a few bytes in the format's layout,
//! as in `checkpoint_dir.rs`.
//!
//! Provenance: written in this repository (2026-12-25, crate audit 5).

use om_discover::{
    discover, from_config_json, template, vocabulary, vocabulary_from_json, weights_from_config,
    TensorShape,
};
use om_engine_ir::fact::Fact;
use serde_json::{json, Value};
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};

const QWEN36: &str = include_str!("../testdata/qwen3_6_moe_text_config.json");
const HEADER: &str = r#"{"model.embed_tokens.weight":{"dtype":"U32","shape":[2,8],"data_offsets":[0,64]},"model.embed_tokens.scales":{"dtype":"BF16","shape":[2,1],"data_offsets":[64,68]},"model.embed_tokens.biases":{"dtype":"BF16","shape":[2,1],"data_offsets":[68,72]},"model.layers.0.linear_attn.conv1d.weight":{"dtype":"BF16","shape":[2,4,1],"data_offsets":[72,88]},"model.layers.0.input_layernorm.weight":{"dtype":"BF16","shape":[4],"data_offsets":[88,96]}}"#;
const INDEX: &str = "model.safetensors.index.json";

/// A checkpoint folder in cargo's scratch space, removed when dropped.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("om-discover-reading-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        let dir = Dir(path);
        dir.write("config.json", config(|_| {}));
        dir.write("model.safetensors", shard(HEADER));
        dir
    }

    fn at(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn write(&self, name: &str, bytes: impl AsRef<[u8]>) {
        fs::write(self.at(name), bytes).unwrap();
    }

    fn refusal(&self) -> String {
        discover(&self.0).unwrap_err().to_string()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn config(edit: impl FnOnce(&mut Value)) -> String {
    let mut v: Value = serde_json::from_str(QWEN36).unwrap();
    v["quantization"] = json!({"group_size": 64, "bits": 4});
    edit(&mut v);
    v.to_string()
}

fn shard(header: &str) -> Vec<u8> {
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.resize(out.len() + 96, 0);
    out
}

fn index() -> Value {
    let header: Value = serde_json::from_str(HEADER).unwrap();
    let names = header.as_object().unwrap().keys();
    json!({"weight_map": names.map(|n| (n.clone(), json!("model.safetensors"))).collect::<serde_json::Map<_, _>>()})
}

/// DIS-3. The description, the weights descriptor and the towers are of one
/// reading, and a file replaced or written since is refused.
#[test]
fn one_reading_gives_all_and_a_file_changed_after_it_is_refused() {
    let dir = Dir::new("swap");
    dir.write(INDEX, index().to_string());
    let before = discover(&dir.0).unwrap();
    let names: Vec<_> = before.files.iter().map(|f| f.path.clone()).collect();
    let read = ["config.json", "model.safetensors", INDEX];
    assert_eq!(names, read.map(|n| dir.at(n)));
    let check = || before.files.iter().try_for_each(|f| f.check_unchanged());
    check().unwrap();

    dir.write(
        "new",
        config(|v| v["text_config"]["rms_norm_eps"] = json!(0.5)),
    );
    fs::rename(dir.at("new"), dir.at("config.json")).unwrap();
    let Fact::Known(described) = before.description.numerics.norm_eps else {
        panic!("the extract's family has an epsilon");
    };
    assert_eq!(before.weights().unwrap().norm_eps.value, described.value());
    assert!(before.towers("").unwrap().prefixes.is_empty());
    let e = check().unwrap_err().to_string();
    assert!(
        e.starts_with("engine.files: a file of the checkpoint changed after it was read (read=")
            && e.contains("config.json"),
        "{e}"
    );

    // The same bytes in another file, and the same file gone.
    for name in read {
        let ck = discover(&dir.0).unwrap();
        let file = ck.files.iter().find(|f| f.path == dir.at(name)).unwrap();
        fs::copy(dir.at(name), dir.at("copy")).unwrap();
        fs::rename(dir.at("copy"), dir.at(name)).unwrap();
        assert!(file.check_unchanged().is_err(), "{name}");
        let kept = fs::read(dir.at(name)).unwrap();
        fs::remove_file(dir.at(name)).unwrap();
        let e = file.check_unchanged().unwrap_err().to_string();
        assert!(e.contains("found=Err("), "{e}");
        dir.write(name, kept);
    }

    // Written in place, with the length and the modification time put back.
    let ck = discover(&dir.0).unwrap();
    let at = dir.at("config.json");
    let (bytes, time) = (
        fs::read(&at).unwrap(),
        fs::metadata(&at).unwrap().modified(),
    );
    // Past the file system's clock tick, 10 ms at the most on Linux.
    std::thread::sleep(std::time::Duration::from_millis(50));
    fs::write(&at, bytes).unwrap();
    let file = fs::File::options().write(true).open(&at).unwrap();
    file.set_modified(time.unwrap()).unwrap();
    assert!(ck.files[0].check_unchanged().is_err());
}

/// DIS-11. A link turned between two looks: what is hashed and what is loaded
/// is the file that was read, wherever the link leads by then.
#[test]
fn a_link_turned_after_the_reading_leads_nobody_elsewhere() {
    let dir = Dir::new("link");
    let link = dir.at("model.safetensors");
    let own = fs::read(&link).unwrap();
    let mut altered = own.clone();
    *altered.last_mut().unwrap() ^= 1;
    dir.write("own", &own);
    dir.write("altered", &altered);
    let turn = |to: &str| {
        let _ = fs::remove_file(&link);
        symlink(dir.at(to), &link).unwrap();
    };
    turn("own");
    let of_own = discover(&dir.0).unwrap().weights_digest().unwrap();
    turn("altered");
    let ck = discover(&dir.0).unwrap();
    turn("own");
    assert_ne!(ck.weights_digest().unwrap(), of_own);
    assert_eq!(ck.weights().unwrap().shards, [dir.at("altered")]);
    turn("altered");

    // An index that is a link to nothing is an index that cannot be read.
    symlink(dir.at("nowhere"), dir.at(INDEX)).unwrap();
    let e = discover(&dir.0).unwrap_err().to_string();
    assert!(
        e.contains("model.safetensors.index.json: cannot be read"),
        "{e}"
    );
}

/// DIS-16. The number of values is limited, not only the bytes; and a file of
/// exactly the largest size is read.
#[test]
fn a_small_file_of_very_many_values_is_refused_and_the_largest_size_is_read() {
    let dir = Dir::new("values");
    let config = fs::read_to_string(dir.at("config.json")).unwrap();
    let largest = 8 << 20;
    let mut text = config.clone();
    text.push_str(&" ".repeat(largest - config.len()));
    dir.write("config.json", &text);
    discover(&dir.0).unwrap();
    dir.write("config.json", text + " ");
    let e = discover(&dir.0).unwrap_err().to_string();
    assert!(e.contains("larger than any such file"), "{e}");
    // The list itself is a value: with 3,999,999 in it, it is read.
    dir.write("config.json", format!("[{}0]", "0,".repeat(3_999_998)));
    let e = discover(&dir.0).unwrap_err().to_string();
    assert!(!e.contains("values"), "{e}");
    dir.write("config.json", format!("[{}0]", "0,".repeat(3_999_999)));
    let e = discover(&dir.0).unwrap_err().to_string();
    assert!(e.contains("it holds more than 4000000 values"), "{e}");
}

/// DIS-20. The header limit holds for the files of a folder together.
#[test]
fn many_large_headers_are_refused_as_one_would_be() {
    let dir = Dir::new("headers");
    let one = shard(&format!("{HEADER}{}", " ".repeat(40_000_000)));
    dir.write("model.safetensors", one);
    discover(&dir.0).unwrap();
    for more in ["b.safetensors", "c.safetensors"] {
        symlink(dir.at("model.safetensors"), dir.at(more)).unwrap();
    }
    let e = discover(&dir.0).unwrap_err().to_string();
    assert!(
        e.contains("the headers of the folder's weight files are together above the limit"),
        "{e}"
    );
}

/// DIS-4. Only regular files are opened, links followed, and no text file is
/// read past its stated size.
#[test]
fn a_pipe_a_device_and_an_oversized_file_are_refused_at_once() {
    let read = |dir: &Dir, name: &str| match name {
        "chat_template.jinja" => template(&dir.0).unwrap_err().to_string(),
        n if n.starts_with("tokenizer") => vocabulary(&dir.0).unwrap_err().to_string(),
        _ => dir.refusal(),
    };
    for (name, field, limit) in [
        ("config.json", "config.json", 8u64),
        (INDEX, INDEX, 64),
        ("tokenizer.json", "tokenizer.json", 128),
        ("tokenizer_config.json", "tokenizer_config.json", 16),
        ("chat_template.jinja", "chat_template.jinja", 1),
        ("model.safetensors", "safetensors", 0),
    ] {
        let dir = Dir::new(&format!("kinds-{name}"));
        dir.write("tokenizer.json", "{}");
        let path = dir.at(name);
        let _ = fs::remove_file(&path);
        let refused = |found: &str| {
            let e = read(&dir, name);
            let want = format!(
                "discover.{field}: is not a regular file (path={}, found={found})",
                path.display()
            );
            assert!(e.contains(&want), "{e}");
            fs::remove_file(&path).unwrap();
        };
        let made = std::process::Command::new("mkfifo").arg(&path).status();
        assert!(made.unwrap().success());
        refused("pipe");
        symlink("/dev/zero", &path).unwrap();
        refused("device");
        if limit > 0 {
            let limit = limit << 20;
            fs::File::create(&path).unwrap().set_len(limit + 1).unwrap();
            let e = read(&dir, name);
            assert!(
                e.starts_with(&format!("discover.{field}: is larger than"))
                    && e.ends_with(&format!("bytes={}, limit={limit})", limit + 1)),
                "{e}"
            );
        }
    }
    // A regular file whose stated size is zero and which gives megabytes.
    let endless = Path::new("/proc/kallsyms");
    if fs::read(endless).is_ok_and(|b| b.len() > 1 << 20) {
        let dir = Dir::new("proc");
        symlink(endless, dir.at("chat_template.jinja")).unwrap();
        let e = template(&dir.0).unwrap_err().to_string();
        assert!(e.contains("bytes=1048577, limit=1048576"), "{e}");
    }
}

/// DIS-5. `serde_json` keeps the last of two equal keys and says nothing.
#[test]
fn a_repeated_key_is_refused_by_name_in_every_file_at_every_depth() {
    let twice = |e: String, file: &str, key: &str| {
        assert!(
            e.starts_with(&format!("discover.{file}"))
                && e.contains(&format!("the key {key:?} occurs twice")),
            "{e}"
        );
    };
    let dir = Dir::new("twice");
    let whole = config(|_| {});
    for (from, to, key) in [
        ("{", r#"{"quantization":null,"#, "quantization"),
        (r#""bits":4"#, r#""bits":8,"bits":4"#, "bits"),
        (
            r#""text_config":{"#,
            r#""text_config":{"vocab_size":1,"#,
            "vocab_size",
        ),
        ("{", r#"{"a":[[{"b":1,"\u0062":1}]],"#, "b"),
    ] {
        dir.write("config.json", whole.replacen(from, to, 1));
        twice(dir.refusal(), "config", key);
    }
    dir.write("config.json", &whole);

    let name = "model.layers.0.input_layernorm.weight";
    let map = index().to_string();
    let again = format!(r#""weight_map":{{"{name}":"model.safetensors","#);
    dir.write(INDEX, map.replacen(r#""weight_map":{"#, &again, 1));
    twice(dir.refusal(), INDEX, name);
    fs::remove_file(dir.at(INDEX)).unwrap();

    for (from, to, key) in [
        (
            "{",
            r#"{"__metadata__":{"format":"a","format":"b"},"#,
            "format",
        ),
        (
            "{",
            r#"{"__metadata__":{},"__metadata__":{},"#,
            "__metadata__",
        ),
        (
            r#""dtype":"U32""#,
            r#""dtype":"F32","dtype":"U32""#,
            "dtype",
        ),
        (r#""shape":[2,8]"#, r#""shape":[1],"shape":[2,8]"#, "shape"),
    ] {
        dir.write("model.safetensors", shard(&HEADER.replacen(from, to, 1)));
        twice(dir.refusal(), "safetensors.header", key);
    }

    let tokenizer = |a: &str, b: &str| vocabulary_from_json(a, b).unwrap_err().to_string();
    let vocab = r#"{"model":{"vocab":{"a":0,"a":1}}}"#;
    twice(tokenizer(vocab, "{}"), "tokenizer.json", "a");
    // The second file is parsed only after the first is understood, so its own
    // case is on a real tokenizer (tests/real_tokenizer.rs).
}

/// The header is read into its own type: what the format does not have in it
/// is refused by name.
#[test]
fn a_header_entry_holds_the_formats_three_keys_and_a_bounded_shape() {
    let dir = Dir::new("entry");
    let with = |from: &str, to: &str| {
        dir.write("model.safetensors", shard(&HEADER.replacen(from, to, 1)));
        dir.refusal()
    };
    let e = with(r#""dtype":"U32""#, r#""dtype":"U32","strides":[1]"#);
    assert!(
        e.contains(r#""model.embed_tokens.weight": unknown field `strides`"#),
        "{e}"
    );
    let e = with("[2,8]", &format!("[2,8{}]", ",1".repeat(63)));
    assert!(
        e.contains("shape: invalid length 65, expected an array of at most 64 dimensions"),
        "{e}"
    );
    let e = with("{", r#"{"__metadata__":{"step":3},"#);
    assert!(
        e.contains("__metadata__: invalid type: integer `3`, expected a string"),
        "{e}"
    );
}

/// DIS-6. The folder is hashed and the index names what is loaded, so they
/// are the same files.
#[test]
fn the_index_and_the_folder_name_the_same_weight_files() {
    let dir = Dir::new("index");
    dir.write(INDEX, index().to_string());
    discover(&dir.0).unwrap();
    let empty = r#"{"__metadata__":{"format":"mlx"}}"#;
    let mut file = (empty.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(empty.as_bytes());
    dir.write("consolidated.safetensors", file);
    let e = dir.refusal();
    assert!(
        e.contains("the folder holds a weight file the index does not name")
            && e.ends_with("file=\"consolidated.safetensors\")"),
        "{e}"
    );
    fs::remove_file(dir.at("consolidated.safetensors")).unwrap();
    fs::remove_file(dir.at("model.safetensors")).unwrap();
    let e = dir.refusal();
    assert!(
        e.contains("a weight file the index names is missing from the folder")
            && e.ends_with("file=\"model.safetensors\")"),
        "{e}"
    );
}

/// DIS-6. One quantization reader and one epsilon: before, each row was read
/// one way for the description and another for the weights descriptor.
#[test]
fn the_description_and_the_weights_descriptor_read_a_configuration_alike() {
    let header: Value = serde_json::from_str(HEADER).unwrap();
    let tensors: Vec<TensorShape> = (header.as_object().unwrap().iter())
        .map(|(n, t)| {
            (
                n.clone(),
                serde_json::from_value(t["shape"].clone()).unwrap(),
            )
        })
        .collect();
    let weights =
        |text: &str| weights_from_config(text, &tensors, vec!["/x/model.safetensors".into()]);
    let gate = "model.layers.0.mlp.gate";
    for (path, value, field) in [
        ("/quantization/quant_method", json!("awq"), "quant_method"),
        ("/quantization/scheme", json!(4), "scheme"),
        ("/quantization/scheme", json!(null), "scheme"),
        ("/quantization/scheme", json!({"dtype": 4}), "scheme"),
        ("/text_config/rms_norm_eps", json!(0), "rms_norm_eps"),
        ("/text_config/rms_norm_eps", json!(-1e-6), "rms_norm_eps"),
        ("/text_config/rms_norm_eps", json!(1e-60), "rms_norm_eps"),
    ] {
        let (at, key) = path.rsplit_once('/').unwrap();
        let text = config(|v| v.pointer_mut(at).unwrap()[key] = value.clone());
        let described = from_config_json(&text).unwrap_err().to_string();
        assert!(described.contains(field), "{described}");
        assert_eq!(
            weights(&text).map_err(|e| e.to_string()),
            Err(described),
            "{path}={value}"
        );
    }
    // `true` is the block's own format; `false` has no rule.
    let rules = |v: Value| {
        let text = config(|c| c["quantization"][gate] = v);
        from_config_json(&text).unwrap();
        weights(&text).unwrap().quant_rules
    };
    let stated = rules(json!({"bits": 4, "group_size": 64}));
    assert_eq!((stated.len(), stated[0].bits), (1, 4));
    assert_eq!(rules(json!(true)), stated);
    assert_eq!(rules(json!(false)), []);

    // `null` is absent for `text_config` as for every other key.
    let mut flat: Value = serde_json::from_str(QWEN36).unwrap();
    let text = flat.as_object_mut().unwrap().remove("text_config").unwrap();
    flat.as_object_mut()
        .unwrap()
        .extend(text.as_object().unwrap().clone());
    let absent = from_config_json(&flat.to_string()).unwrap();
    flat["text_config"] = Value::Null;
    assert_eq!(from_config_json(&flat.to_string()).unwrap(), absent);
}
