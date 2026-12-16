Provenance: ours, measured on the M1 on 2026-12-16 at main 83e34e1's kernel (native/rt unchanged by this branch).
Consumer: finding F4 of evidence/review/t-b-R15.txt (packets T-B, T-K1). Untimed.

Asked: change the last digit of kCircularGain in native/rt/rt_torus_kernel.metal and confirm that
native/rt/tests/run_torus_kernel.sh fails at degree 1 or more.

Found: IT DOES NOT FAIL. planted.txt is the run with ...239 for ...238: exit 0. clean.txt is the run after restoring.
Why: the gain is held to 60 binary places and sine and cosine are cut to 31 (sin_cos_pi shifts right by 29), so one
unit in the last place moves an output only when it lies on a rounding edge. No output of the vector file does.
sweep.txt: changes of 2^0 to 2^22 units pass, 2^23 and up fail (2^23 at degree 2, 2^28 at degree 1). So the vector
file proves what the kernel gives on its own inputs, and does not prove that the constant is right to the last digit.

What does see one digit: constants.py compares the shader's kCircularGain and its 48 kAtanPi numbers with om-fixed's
cordic.rs. They are equal as committed, and one unit in either is caught (constants.txt). It is run by hand here and
is not part of any gate.

Offered, not done: run the same comparison inside run_torus_kernel.sh, so a wrong digit is refused there.

Correction: the first commit of this folder held a constants.txt that said NOT EQUAL for the unmodified shader, beside
this text saying equal. constants.py had matched the names in a comment of cordic.rs and not their declarations. It now
reads the declarations; constants.txt is that run, and a second, separate parse of both files agrees.
