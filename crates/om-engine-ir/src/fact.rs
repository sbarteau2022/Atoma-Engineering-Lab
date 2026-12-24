//! A stated value, or the statement that there is none.
//!
//! Provenance: ours; moved from `om_core::ir` (2026-12-23), unchanged.

/// A value of the record, or the statement that there is none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fact<T> {
    Known(T),
    /// The part this field describes does not exist for this model or this
    /// kernel family.
    NotApplicable,
    /// Not stated by what the record was built from. A record with an unknown
    /// field cannot be built for an attach (`om_core::ir::IdentityRecord::new`).
    Unknown,
}

impl<T> Fact<T> {
    pub const fn is_unknown(&self) -> bool {
        matches!(self, Fact::Unknown)
    }
    pub const fn is_known(&self) -> bool {
        matches!(self, Fact::Known(_))
    }
    pub const fn is_not_applicable(&self) -> bool {
        matches!(self, Fact::NotApplicable)
    }
}

#[cfg(test)]
mod tests {
    use super::Fact;

    #[test]
    fn a_fact_is_exactly_one_of_known_unknown_and_not_applicable() {
        for (at, fact) in [Fact::Known(0), Fact::Unknown, Fact::NotApplicable]
            .iter()
            .enumerate()
        {
            let is = [fact.is_known(), fact.is_unknown(), fact.is_not_applicable()];
            assert_eq!(is, [at == 0, at == 1, at == 2], "{fact:?}");
        }
    }
}
