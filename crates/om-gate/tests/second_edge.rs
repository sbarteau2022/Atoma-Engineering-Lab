//! A second edge on the same gate: other classes, another table, and no way
//! to be open to everyone. Its handler takes an admitted request and learns
//! who asked.
//!
//! Provenance: written in this repository (2026-12-25, packet GATE,
//! prediction 3 of ONE_MIND.md §8.4.55). It stands for the app edge of
//! packet EDGE and shares no type with `om-server`.

use om_gate::verify::{verify_frames, verify_log};
use om_gate::{
    Admitted, Checked, CredentialDigest, DenyCause, Gate, Principals, Role, Route, Shown,
};
use om_ir::digest::hex;
use std::path::PathBuf;

const READER: &[u8] = b"a-reader-of-the-second-edge-0123456789";
const OPERATOR: &[u8] = b"an-operator-of-the-second-edge-0123456789";
const OWNER: &[u8] = b"an-owner-of-the-second-edge-0123456789";

/// What an app edge serves: the page, reads, one act, and the approval that
/// only an owner gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum App {
    Page,
    Watch,
    Start,
    Approve,
    NoSuch,
}

impl Route for App {
    const EDGE: &'static str = "app-edge";
    const ALL: &'static [App] = &[App::Page, App::Watch, App::Start, App::Approve, App::NoSuch];
    type NoGate = std::convert::Infallible;

    fn word(self) -> &'static str {
        match self {
            App::Page => "page",
            App::Watch => "watch",
            App::Start => "start",
            App::Approve => "approve",
            App::NoSuch => "unknown",
        }
    }

    fn public(self) -> bool {
        self == App::Page
    }

    fn opens_to(self, role: Role) -> bool {
        match self {
            App::Page | App::Watch | App::NoSuch => true,
            App::Start => role != Role::Viewer,
            App::Approve => role == Role::Owner,
        }
    }
}

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let dir = std::env::temp_dir().join(format!("om-gate-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Dir(dir)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn principals(all: &[(&str, &str, &[u8])]) -> Principals {
    let mut text = format!("{}\n", om_gate::FILE_HEADER);
    for (role, name, token) in all {
        let digest = hex(&CredentialDigest::of(token).digest().0);
        text += &format!("{role} {name} {digest}\n");
    }
    Principals::parse(text.as_bytes()).unwrap()
}

/// The one shape a handler of this edge has. It cannot be called with a body
/// no gate has looked at, and it says who asked from what the gate gives it.
fn handler(asked: Admitted<App, &str>) -> String {
    let by = asked.principal().map_or("anyone".to_string(), |p| {
        let short = &hex(&p.credential().digest().0)[..8];
        format!("{} {} {short}", p.role().word(), p.name())
    });
    let seq = asked
        .decision()
        .map_or("unwritten".into(), |(n, _)| n.to_string());
    format!("{} for {by}, frame {seq}", asked.into_request())
}

fn ask(gate: &Gate<App>, class: App, token: Option<&[u8]>) -> Result<String, DenyCause> {
    let field = token.map(|t| [b"Bearer ", t].concat());
    let shown = field.as_deref().map_or(Shown::Absent, Shown::One);
    let body = class.word();
    let passed = match gate.check(class, shown, std::time::Instant::now()).unwrap() {
        Checked::Recorded(r) => r.pass(body),
        Checked::Spared(s) => s.pass(body),
    };
    passed.map(handler)
}

#[test]
fn gate_another_edge_has_its_own_table_and_its_handlers_know_who_asked() {
    let dir = Dir::new("second-edge");
    let log = dir.0.join("auth.log");
    let who = principals(&[
        ("viewer", "wall", READER),
        ("operator", "ci", OPERATOR),
        ("owner", "stand-in", OWNER),
    ]);
    let gate = Gate::<App>::open(&who, &log).unwrap();
    let digest = |token| hex(&CredentialDigest::of(token).digest().0)[..8].to_string();
    let (r, o, w) = (digest(READER), digest(OPERATOR), digest(OWNER));
    let may_not = Err(DenyCause::RoleMayNot);
    // Class, who asks, the answer. A frame's number is its place in the log.
    let asked = [
        (App::Page, None, Ok("page for anyone, frame 0".into())),
        (
            App::Page,
            Some(OWNER),
            Ok("page for anyone, frame 1".into()),
        ),
        (App::Watch, None, Err(DenyCause::NoCredential)),
        (
            App::Watch,
            Some(READER),
            Ok(format!("watch for viewer wall {r}, frame 3")),
        ),
        (App::Start, Some(READER), may_not.clone()),
        (
            App::Start,
            Some(OPERATOR),
            Ok(format!("start for operator ci {o}, frame 5")),
        ),
        (App::Approve, Some(READER), may_not.clone()),
        (App::Approve, Some(OPERATOR), may_not),
        (
            App::Approve,
            Some(OWNER),
            Ok(format!("approve for owner stand-in {w}, frame 8")),
        ),
        (
            App::NoSuch,
            Some(READER),
            Ok(format!("unknown for viewer wall {r}, frame 9")),
        ),
        (
            App::Approve,
            Some(b"nobody's".as_slice()),
            Err(DenyCause::WrongCredential),
        ),
    ];
    let frames = asked.len() as u64;
    for (class, token, answer) in asked {
        assert_eq!(ask(&gate, class, token), answer, "{class:?}");
    }
    let (_, head) = gate.finish().unwrap();
    let bytes = std::fs::read(&log).unwrap();
    let found = verify_log(&bytes, Some(&who), &head).unwrap();
    assert_eq!((found.version, found.frames), (2, frames));
    // The log says of itself which edge it is of and who might ask what.
    let policy = verify_frames(&bytes, None).unwrap().policy.unwrap().1;
    assert_eq!(policy.edge(), "app-edge");
    let table: Vec<_> = policy
        .table()
        .map(|(p, may)| (p.map(|p| p.name()), may))
        .collect();
    assert_eq!(
        table,
        [
            (None, vec!["page"]),
            (Some("ci"), vec!["watch", "start", "unknown"]),
            (
                Some("stand-in"),
                vec!["watch", "start", "approve", "unknown"]
            ),
            (Some("wall"), vec!["watch", "unknown"]),
        ]
    );
    // Principals that differ in one role or one name are others.
    for other in [
        principals(&[
            ("owner", "wall", READER),
            ("operator", "ci", OPERATOR),
            ("owner", "stand-in", OWNER),
        ]),
        principals(&[
            ("viewer", "wall-2", READER),
            ("operator", "ci", OPERATOR),
            ("owner", "stand-in", OWNER),
        ]),
        principals(&[("viewer", "wall", READER), ("operator", "ci", OPERATOR)]),
    ] {
        let e = verify_log(&bytes, Some(&other), &head)
            .unwrap_err()
            .to_string();
        assert!(e.contains("other principals than those given"), "{e}");
    }
}
