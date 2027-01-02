//! What a caller of the crate sees: the codec writes nothing it would refuse.
//!
//! Provenance: written in this repository (2027-01-02, the crate sweep, finding TL-1 of
//! `crates/om-tile/.10x/notes/SITREP.md`).

use om_tile::{Address, Local, TileWord, Well};

fn written_is_read(corner: u8, point: [f64; 3]) -> bool {
    let Some(w) = Well::encode(corner, point) else {
        return false;
    };
    let address = Address {
        tile: TileWord::default(),
        local: Local::Well(w),
    };
    let bytes = address.to_bytes().unwrap();
    assert_eq!(Address::from_bytes(&bytes), Some(address), "{point:?}");
    true
}

/// A coordinate at the end of the floats' range lands, once its cell is
/// floored, on a value no float holds: such a point has no well.
#[test]
fn encode_gives_no_well_that_the_decoder_refuses() {
    assert!(!written_is_read(
        0,
        [-f64::MAX, -f64::from_bits(1), f64::MAX]
    ));
    assert!(!written_is_read(3, [0., -f64::MAX, f64::MAX]));
    assert!(written_is_read(0, [f64::MAX, 0., f64::MAX]));
    for x in [-f64::MAX / 2., -1e300, -1.5, 0., 1.5, 1e300, f64::MAX] {
        for h in [1e-300, 0.375, 1e300, f64::MAX] {
            written_is_read(5, [x, -x, h]);
        }
    }
}

/// Octaves further apart than a cell has bits: the lower cell is brought up by
/// 63 places, which leaves only its sign.
#[test]
fn a_shared_level_of_octaves_far_apart() {
    let at = |octave| Well::from_parts(0, octave, [1, 1], [0; 3]).unwrap();
    assert_eq!(at(-100).shared_level(&at(100)), Some(101));
}
