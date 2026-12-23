//! A residual record (ONE_MIND.md §3.7.5, §3.7.6 X-d).
//!
//! Provenance: written in this repository (packet P6-05, ONE_MIND.md §3.7.5).
//! No source file is carried.
//!
//! The fingerprint is the caller's bytes. They are stored and compared.
//! Nothing here hashes them or reads them as a number. The amplitude is one
//! scalar. There is no rate and no leak on the record: forgetting is one
//! factor on the hold that stores it (§3.7.5 P-2). The predictor version is
//! the ruler the residual was measured against.

use om_ir::OmError;
use std::fmt;

/// 32 opaque bytes. Not a digest this crate computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fingerprint(pub [u8; 32]);

/// Predictor the residual was measured against. Equality is the whole check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PredictorVersion(pub u64);

impl fmt::Display for PredictorVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// One residual: fingerprint, amplitude, predictor version, step last touched.
///
/// `new` takes those four and nothing else. A rate would be a fifth argument,
/// and there is not one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Record {
    fingerprint: Fingerprint,
    amplitude: f64,
    predictor: PredictorVersion,
    touched: u64,
}

impl Record {
    /// `amplitude` must be finite and strictly positive. The step is the
    /// caller's. The fingerprint and the version are not inspected.
    pub fn new(
        fingerprint: Fingerprint,
        amplitude: f64,
        predictor: PredictorVersion,
        touched: u64,
    ) -> Result<Self, OmError> {
        if !amplitude.is_finite() || amplitude <= 0.0 {
            return Err(refuse(
                "memory.record",
                "amplitude is not finite and strictly positive",
                format!("amplitude={amplitude}"),
            ));
        }
        Ok(Self {
            fingerprint,
            amplitude,
            predictor,
            touched,
        })
    }

    pub fn fingerprint(self) -> Fingerprint {
        self.fingerprint
    }

    pub fn amplitude(self) -> f64 {
        self.amplitude
    }

    pub fn predictor(self) -> PredictorVersion {
        self.predictor
    }

    pub fn touched(self) -> u64 {
        self.touched
    }

    /// Same fingerprint and predictor. The new amplitude was measured at `touched`.
    pub fn with_amplitude(self, amplitude: f64, touched: u64) -> Result<Self, OmError> {
        Self::new(self.fingerprint, amplitude, self.predictor, touched)
    }
}

fn refuse(site: &str, what: &str, detail: impl fmt::Display) -> OmError {
    OmError::Refused(format!("{site}: {what} ({detail})"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp(fill: u8) -> Fingerprint {
        Fingerprint([fill; 32])
    }

    #[test]
    fn a_record_is_four_fields_and_amplitude_must_be_positive() {
        let version = PredictorVersion(7);
        let record = Record::new(fp(1), 1.25, version, 4).unwrap();
        assert_eq!(record.fingerprint(), fp(1));
        assert_eq!(record.amplitude(), 1.25);
        assert_eq!(record.predictor(), version);
        assert_eq!(record.touched(), 4);
        assert_ne!(fp(1), fp(2));
        assert!(Record::new(fp(1), 0.0, version, 0).is_err());
        assert!(Record::new(fp(1), -1.0, version, 0).is_err());
        assert!(Record::new(fp(1), f64::NAN, version, 0).is_err());
        assert!(Record::new(fp(1), f64::INFINITY, version, 0).is_err());
        let again = record.with_amplitude(0.5, 9).unwrap();
        assert_eq!(again.fingerprint(), record.fingerprint());
        assert_eq!(again.predictor(), record.predictor());
        assert_eq!(again.amplitude(), 0.5);
        assert_eq!(again.touched(), 9);
    }
}
