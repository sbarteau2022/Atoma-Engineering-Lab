//! The one transducer and its compiler (ONE_MIND.md §3.4.6 items 4 and 6).
//!
//! `om-transduce` is inside the boundary, pure, with no `serde_json`.
//! It has one run loop and one program format. At attach, AtomaIntelligence
//! identifies the tokenizer from the `Vocabulary` (rules AI-X1 to AI-X3) and
//! compiles a `TransducerProgram`, keyed by the vocabulary's digest.
//!
//! The run loop executes that program and has no branch on family, tokenizer
//! class or option. Ingress: UTF-8 bytes in, `Transduced { ids, spans, receipt }`
//! out. Egress: ids in, bytes out, incrementally, holding back an incomplete
//! UTF-8 sequence until it completes.

pub mod compiler;
pub mod program;
pub mod receipt;
pub mod run;
pub mod transducer;

pub use compiler::{compile, CompileError};
pub use program::TransducerProgram;
pub use receipt::{EgressReceipt, IngressReceipt};
pub use run::{transduce_egress, transduce_ingress, EgressState, IngressState};
pub use transducer::Transducer;
