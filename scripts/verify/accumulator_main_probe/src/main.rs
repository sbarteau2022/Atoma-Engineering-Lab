//! Probe of om-torus kernel::Running / RunningQ: N equal keys of value 0.7 at
//! phase 0, total weight 1.5, eps 1e-3, no leak, read at reversal (pi) and at
//! the keys' phase (0). Reproduces evidence/d2-attention/linux-x86_64/
//! accumulator_main_probe.txt (night review 2026-12-25 of PR 225).
//!
//! Provenance: written in this repository by the night review of 2026-12-25,
//! from the probe's description in its output header and the card (part 2).
use om_torus::kernel::Kernel;

fn main() {
    let pi = std::f64::consts::PI;
    for n in [1u32, 2, 4, 8, 16, 24, 32] {
        for keys in [100u32, 1_000, 10_000, 100_000, 1_000_000] {
            let k = Kernel::new(n, 1e-3, 0.0).expect("kernel");
            let w = 1.5 / f64::from(keys);
            let mut f = k.start();
            let mut q = k.start_q();
            for _ in 0..keys {
                f.push(k, w, 0.0, 0.7).expect("f64 push");
                q.push(k, w, 0.0, 0.7).expect("Q push");
            }
            let err = (f.readout(k, pi).expect("f64 readout") - 0.7).abs();
            let at_pi = match q.readout(k, pi) {
                Ok(v) => format!("{v:.6}"),
                Err(e) => format!("{e:?}"),
            };
            let at_0 = match q.readout(k, 0.0) {
                Ok(v) => format!("{v:.9}"),
                Err(e) => format!("{e:?}"),
            };
            println!("n={n:2} N={keys:8} f64@pi err={err:.2e}  Q@pi={at_pi}  Q@0={at_0}");
        }
    }
    // One weight per key instead: the sums leave Q32.31 at the keys' phase.
    for n in [24u32, 32] {
        let k = Kernel::new(n, 1e-3, 0.0).expect("kernel");
        let mut q = k.start_q();
        for _ in 0..1000 {
            q.push(k, 1.0, 0.0, 0.7).expect("Q push");
        }
        println!(
            "n={n} 1000 keys w=1: @pi {:?} @0 {:?} wsum {}",
            q.readout(k, pi),
            q.readout(k, 0.0),
            q.weight_sum().to_f64()
        );
    }
}
