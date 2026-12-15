//! Fixture crate root for the K-CODE extractor. Provenance: packet P8-03.
mod graph;
mod orphan;
mod util;

use crate::graph::parse;
use crate::graph::nope::deeper;
use crate::missing::thing::item;
use std::fmt::Write;

const S: &str = "use crate::string::nope";
