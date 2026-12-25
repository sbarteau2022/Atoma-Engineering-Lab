//! The five checks of PREREG.txt, list A, on real files.
//! Provenance: written in this repository for the crate audit of om-discover (ONE_MIND 3.3.2).
//!
//! discover-probe edits CHECKPOINT SCRATCH | swap CHECKPOINT SCRATCH | attach CHECKPOINT
//!              | times CHECKPOINT | configs DIR
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

type Any<T> = Result<T, Box<dyn std::error::Error>>;

/// A copy of the checkpoint whose weights are links and whose config is ours.
fn copy_with(checkpoint: &Path, scratch: &Path, config: &str) -> Any<PathBuf> {
    fs::create_dir_all(scratch)?;
    for entry in fs::read_dir(checkpoint)? {
        let path = entry?.path();
        let to = scratch.join(path.file_name().unwrap());
        if path.is_file() && !path.ends_with("config.json") && !to.exists() {
            std::os::unix::fs::symlink(&path, to)?;
        }
    }
    fs::write(scratch.join("config.json"), config)?;
    Ok(scratch.to_path_buf())
}

/// What the steps of `om_server::mlx::attach_checkpoint` that decide whether a checkpoint is the
/// proven one read once: the digest of the weights and the vocabulary.
type Known = ([u8; 32], om_ir::text::Vocabulary);

fn attach(dir: &Path, read: Option<&Known>) -> Result<(String, String, Known), String> {
    let e = |e: om_ir::OmError| format!("{e}");
    let c = om_discover::discover(dir).map_err(e)?;
    let read = match read {
        Some(read) => read.clone(),
        None => {
            let vocabulary = om_discover::vocabulary(dir).map_err(e)?;
            (c.weights_digest().map_err(e)?, vocabulary)
        }
    };
    let row = om_server::mlx::proven(&c, &read.0, &read.1).map_err(e)?;
    let w = c.weights().map_err(e)?;
    c.towers(&w.prefix).map_err(e)?;
    Ok((row.row.to_string(), format!("{:?} {w:?}", c.description), read))
}

fn edits(v: &Value) -> Vec<Value> {
    match v {
        Value::Bool(b) => vec![(!b).into()],
        Value::Number(n) if n.is_u64() => {
            let n = n.as_u64().unwrap();
            vec![(n * 2).into(), (n / 2).into(), (n + 1).into()]
        }
        Value::Number(n) => vec![(n.as_f64().unwrap() * 2.0).into()],
        Value::Array(a) if a.first().is_some_and(Value::is_string) => {
            let mut b = a.clone();
            b.rotate_left(1);
            vec![b.into()]
        }
        _ => vec![],
    }
}

fn run_edits(checkpoint: &Path, scratch: &Path) -> Any<()> {
    let text = fs::read_to_string(checkpoint.join("config.json"))?;
    let root: Value = serde_json::from_str(&text)?;
    let (row, own, read) = attach(&copy_with(checkpoint, scratch, &text)?, None)?;
    println!("unedited: {row}");
    let mut paths = vec![];
    for (k, v) in root["text_config"].as_object().unwrap() {
        match v {
            Value::Object(o) => paths.extend(o.keys().map(|j| vec![k.clone(), j.clone()])),
            _ => paths.push(vec![k.clone()]),
        }
    }
    for path in paths {
        let at = format!("/text_config/{}", path.join("/"));
        for new in edits(root.pointer(&at).unwrap()) {
            let mut edited = root.clone();
            *edited.pointer_mut(&at).unwrap() = new.clone();
            let dir = copy_with(checkpoint, scratch, &edited.to_string())?;
            let out = match attach(&dir, Some(&read)) {
                Ok((row, said, _)) if said == own => format!("{row}, same description"),
                Ok((row, _, _)) => format!("{row}, OTHER DESCRIPTION"),
                Err(e) => format!("refused: {}", e.chars().take(150).collect::<String>()),
            };
            println!("{at} = {}: {out}", new.to_string().chars().take(60).collect::<String>());
        }
    }
    Ok(())
}

/// Another process may write config.json between two readings of one attach.
fn run_swap(checkpoint: &Path, scratch: &Path) -> Any<()> {
    let text = fs::read_to_string(checkpoint.join("config.json"))?;
    let dir = copy_with(checkpoint, scratch, &text)?;
    let first = om_discover::discover(&dir)?;
    let mut other: Value = serde_json::from_str(&text)?;
    other["text_config"]["rms_norm_eps"] = 0.5.into();
    fs::write(dir.join("config.json"), other.to_string())?;
    println!("description: {:?}", first.description.numerics.norm_eps);
    println!("weights descriptor, asked for after the swap: {:?}", first.weights()?.norm_eps);
    for file in &first.files {
        let name = file.path.file_name().unwrap().to_string_lossy();
        match file.check_unchanged() {
            Ok(()) => println!("{name}: unchanged"),
            Err(e) => println!("{e}"),
        }
    }
    Ok(())
}

fn times(checkpoint: &Path) -> Any<()> {
    let c = om_discover::discover(checkpoint)?;
    for round in 0..3 {
        let t = Instant::now();
        let v = om_discover::vocabulary(checkpoint)?;
        let vocab = t.elapsed();
        let t = Instant::now();
        c.weights_digest()?;
        let serial = t.elapsed();
        let t = Instant::now();
        let root = by_parts(&checkpoint.join("model.safetensors"))?;
        println!(
            "round {round}: vocabulary {vocab:?} ({} ids, {:02x?}), digest v1 {serial:?}, by parts {:?} ({:02x?})",
            v.id_count(), &v.digest()[..4], t.elapsed(), &root[..4]
        );
    }
    Ok(())
}

/// One SHA-256 a tensor on 4 threads, then one over names and digests.
fn by_parts(file: &Path) -> Any<[u8; 32]> {
    let mut f = fs::File::open(file)?;
    let mut n = [0u8; 8];
    f.read_exact(&mut n)?;
    let len = u64::from_le_bytes(n);
    let mut head = vec![0u8; len as usize];
    f.read_exact(&mut head)?;
    let head: Value = serde_json::from_slice(&head)?;
    let mut parts: Vec<(String, u64, u64)> = head.as_object().unwrap().iter()
        .filter(|(k, _)| *k != "__metadata__")
        .map(|(k, v)| {
            let at = |i: usize| v["data_offsets"][i].as_u64().unwrap();
            (k.clone(), 8 + len + at(0), at(1) - at(0))
        })
        .collect();
    parts.sort_by_key(|p| std::cmp::Reverse(p.2));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::Mutex::new(vec![]);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                let mut f = fs::File::open(file).unwrap();
                let mut buf = vec![0u8; 1 << 20];
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((name, from, size)) = parts.get(i) else { break };
                    f.seek(SeekFrom::Start(*from)).unwrap();
                    let (mut h, mut left) = (Sha256::new(), *size as usize);
                    while left > 0 {
                        let k = left.min(buf.len());
                        f.read_exact(&mut buf[..k]).unwrap();
                        h.update(&buf[..k]);
                        left -= k;
                    }
                    let d: [u8; 32] = h.finalize().into();
                    done.lock().unwrap().push((name.clone(), d));
                }
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort();
    let mut h = Sha256::new();
    for (name, d) in done {
        h.update((name.len() as u64).to_le_bytes());
        h.update(name);
        h.update(d);
    }
    Ok(h.finalize().into())
}

fn configs(dir: &Path) -> Any<()> {
    let mut files: Vec<_> = fs::read_dir(dir)?.map(|e| e.unwrap().path()).collect();
    files.sort();
    let mut described = 0;
    for file in &files {
        let text = fs::read_to_string(file)?;
        let name = file.file_stem().unwrap().to_string_lossy();
        let v: Value = serde_json::from_str(&text)?;
        let own = v.get("text_config").filter(|t| t.is_object()).unwrap_or(&v);
        match om_discover::from_config_json(&text) {
            Ok(d) => {
                described += 1;
                let f = d.facts();
                let heads = f.layers.iter().find(|l| l.kv_heads > 0).map(|l| (l.q_heads, l.kv_heads));
                println!(
                    "{name}\tDESCRIBED\tlayers {} of {}, hidden {:?} of {}, vocabulary {:?} of {}, heads {heads:?} of {}/{}",
                    f.layers.len(), own["num_hidden_layers"], d.hidden_size, own["hidden_size"],
                    f.vocab_size, own["vocab_size"], own["num_attention_heads"], own["num_key_value_heads"]
                );
            }
            Err(e) => println!("{name}\t{}\t{e}", v["model_type"]),
        }
    }
    println!("described {described} of {}", files.len());
    Ok(())
}

fn main() -> Any<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = |i: usize| PathBuf::from(args.get(i).expect("a path is missing; see the head of this file"));
    match args.first().map(String::as_str) {
        Some("edits") => run_edits(&path(1), &path(2)),
        Some("swap") => run_swap(&path(1), &path(2)),
        Some("attach") => attach(&path(1), None).map(|r| println!("{}", r.0)).map_err(Into::into),
        Some("times") => times(&path(1)),
        Some("configs") => configs(&path(1)),
        _ => Err("see the head of this file".into()),
    }
}
