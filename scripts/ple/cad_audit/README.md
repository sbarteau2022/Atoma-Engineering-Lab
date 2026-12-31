# Offline CAD acceptance

Judges a delivered STEP and STL against a machine-readable drawing.
It reads the three files it is given and nothing beside them, and runs no submitted code.
Provenance: written here for the om-ple CAD acceptance workstream, 2026-12-31.

## Run

From the repo root, with CadQuery 2.7.0 (cadquery-ocp 7.8.1.1) for `python3`:

```sh
python3 -B scripts/ple/cad_audit/run.py --self-test --out NEW_DIR
python3 -B scripts/ple/cad_audit/run.py --drawing FILE --step FILE --stl FILE --out NEW_DIR
python3 -B scripts/ple/cad_audit/faults.py --out NEW_DIR   # break the checker, 20 minutes
python3 -B scripts/ple/cad_audit/fuzz.py --out NEW_DIR     # damage a good part, 8 minutes
```

`NEW_DIR` must not exist and must be outside git. Exit codes: 0 pass, 1 fail, 3 review, 2 wrong use.
`result.json` holds `status`, `reasons`, `review_reasons`, one entry per check (measured value,
allowed range, unit, evidence, code), the raw measurements, input digests, limits, versions and runtime.
The self-test adds `coverage.csv` and each case's files and result.

**For a gate: accept on exit code 0 only.** Review means it was not decided here, not that it is nearly right.

## How it measures

| File | What it does |
|---|---|
| `drawing.py` | Reads the drawing in exact decimals. A key it does not know is review, never ignored. |
| `read_step.py` | OpenCascade. Faces, areas, volume and upright probe lines. Is not given the drawing. |
| `read_stl.py` | Standard library only. Skin, bodies, fitted circles, volume, probe lines. Is not given the drawing. |
| `judge.py` | Compares measurements with the drawing, and the STL with the STEP. No kernel. |
| `run.py` | Copies each file, runs each reader in its own limited process, writes the result. |
| `plate.json` | The drawing: the rehearsal's plate with a blind pocket and one off-centre dowel hole. |
| `fixtures.py`, `selftest.py` | The parts, with their sizes typed again and `plate.json` never read, and the expected answers. |

- **Units.** STEP lengths are converted from the unit the file declares. STL has none; its numbers are read as mm.
- **Limits.** A size passes at its limit. The allowance for arithmetic is 1e-6 mm for STEP and 1e-4 mm for STL
  (5e-4 mm for the corner radius of an STL). The self-test steps 0.01 mm outside each kind of limit.
- **Mesh error.** STL wall corners are taken to lie on the true surface. The arc height of the longest side is
  measured and limited by the drawing (0.05 mm here). Coarser is review.
- **Every face must be explained** by the plate, its corners or its openings, and the volume must equal
  the one the measured sizes give (within 0.5 mm3 for STEP).
- **Bounds on a reader.** 64 MiB a file, 400,000 triangles, 60 s, 3 GiB of memory. Reaching one is review.

## Results

Linux x86-64, 2 cores, Python 3.13.18, CadQuery 2.7.0, cadquery-ocp 7.8.1.1, 2026-12-31.

**Self-test:** 91 cases, 0 unexpected verdicts, 0 false accepts, 0 false rejects. 12 must pass, 65 must fail,
14 must be review. A case counts as expected only if its reasons match too. Every case ran four times in two
self-tests; all verdicts, reasons and measured values were the same. A good part takes about 1.1 s, the longest case 1.4 s.

**Broken checker:** 61 single-line faults were planted in the readers, the judge, the runner and the drawing reader, one at a time.
The self-test noticed all 61. Two more sit behind a second check that refuses the same part, and `faults.py` prints those
as MISSED with the reason in `COVERED`. The first version of the cases missed nine; cases were added for the rest.

**Damaged files:** 450 files, seed 1. None was accepted with a changed geometry. 138 were accepted and measure the same as
the undamaged part: the damage was in stored normals, padding, vector lengths and other text the shape does not rest on.

| Damage | fail | review | pass, same geometry |
|---|---|---|---|
| Flipped bits in the STL | 112 | 15 | 23 |
| Flipped bits in the STEP | 146 | 0 | 4 |
| One number changed in the STEP | 28 | 11 | 111 |

**Attacks on the limits,** run by hand and not part of the self-test: 1.3 million triangles, a file over the size limit,
60 MB of ASCII on one line, 3 million nested brackets (OpenCascade crashes; review), a named pipe and `/dev/zero` were all
refused or put to review in under 3 s. 1.2 million stray points in a good STEP pass after 5 s and 733 MB.
A mesh of 150,876 triangles passes in 7 s.

## What the audit found in its own first versions

1. OpenCascade mends a STEP file while reading. A file with a face turned the wrong way **passed**. Any note of a repair
   is now review (`step_repaired`).
2. OpenCascade calls a solid valid when its edges lie 15 mm off its faces. Its validity check is not enough;
   the edge tolerance (0.01 mm) and volume checks catch it.
3. Asked for a 0.04 mm mesh, OpenCascade gave the 80 mm bore 42 sides, 0.112 mm off. The mesh is measured, not trusted.
   The export settings of the rehearsal's plate pass.
4. One reader could be blind while the other still refused the part. Each must now refuse most wrong parts by itself.
5. Two unit cases had each other's label, since the STEP writer names a unit and does not convert. The cases were corrected;
   no threshold was changed to make a case pass.
6. A folder given as the STEP file ended the program. It is `step_not_a_file` now.

## Not measured, and gaps

- **Shapes.** Only a flat plate along z with a rectangular outline, equal rounded or square corners, and round upright
  through or blind holes. Any other drawing is review. Counterbores, slots, threads, chamfers and side holes cannot be drawn,
  so a part that has one fails as `undrawn_feature`.
- **Free-form surfaces.** A correct part whose STEP uses splines for its planes and cylinders is review, not pass.
- **Placement.** The part must sit in the drawing's coordinates. A right part placed elsewhere fails. It is not aligned.
- **Tolerances.** Size, true position from the envelope's centre, and depth only. No flatness, squareness, finish,
  thread, material, mass or load.
- **Mesh crossing itself** is not tested. One joined skin that passes through itself is caught only if it
  leaves an unexplained face, a wrong volume or a blocked line.
- **STL corners placed off the surface** by a mesher that averages its error are review above 0.0005 mm.
- **The STEP reader and the part's maker share a kernel** in the self-test. No file from another CAD system was tried.
  Many real exporters leave repair notes, so expect more reviews there; how many is not measured.
- **Symbolic links** are refused, also good ones.
- **Not run on macOS or in the evaluator's container.** macOS does not hold a process to its address space, so memory
  is watched from outside there, untested. Windows is not supported. The readers are limited, not jailed:
  a flaw in OpenCascade could still reach the network or disk.
- **Without OCP** every STEP is review and the self-test does not run (exit 3).
- Memory seen is sampled every 20 ms, so a short peak can be missed.

## One row per case

Seconds are of the first run in each of the two self-tests.

| Case | Group | Expected | Observed | False accept | False reject | Review | Seconds | Reasons |
|---|---|---|---|---|---|---|---|---|
| good | control | pass | pass | 0 | 0 | 0 | 1.051 / 1.058 |  |
| faces_split_and_reordered | control | pass | pass | 0 | 0 | 0 | 1.007 / 1.036 |  |
| step_written_in_inches | control | pass | pass | 0 | 0 | 0 | 1.048 / 1.098 |  |
| mesh_fine | control | pass | pass | 0 | 0 | 0 | 1.314 / 1.364 |  |
| mesh_medium | control | pass | pass | 0 | 0 | 0 | 0.993 / 1.061 |  |
| mesh_triangles_reordered | control | pass | pass | 0 | 0 | 0 | 1.244 / 1.079 |  |
| mesh_ascii | control | pass | pass | 0 | 0 | 0 | 1.191 / 1.102 |  |
| all_at_upper_limits | boundary | pass | pass | 0 | 0 | 0 | 1.226 / 1.1 |  |
| all_at_lower_limits | boundary | pass | pass | 0 | 0 | 0 | 1.075 / 1.098 |  |
| datum_at_limit | boundary | pass | pass | 0 | 0 | 0 | 1.052 / 1.039 |  |
| hole_over_by_one_step | one step out | fail | fail | 0 | 0 | 0 | 1.03 / 1.1 | hole_diameter |
| hole_under_by_one_step | one step out | fail | fail | 0 | 0 | 0 | 1.053 / 1.081 | hole_diameter |
| dowel_over_by_one_step | one step out | fail | fail | 0 | 0 | 0 | 1.072 / 1.058 | hole_diameter |
| thickness_over_by_one_step | one step out | fail | fail | 0 | 0 | 0 | 1.051 / 1.08 | envelope |
| length_over_by_one_step | one step out | fail | fail | 0 | 0 | 0 | 1.156 / 1.017 | envelope |
| corner_over_by_one_step | one step out | fail | fail | 0 | 0 | 0 | 1.034 / 1.202 | corner_radius |
| depth_over_by_one_step | one step out | fail | fail | 0 | 0 | 0 | 1.034 / 1.099 | hole_depth |
| depth_under_by_one_step | one step out | fail | fail | 0 | 0 | 0 | 1.092 / 1.037 | hole_depth |
| position_over_by_one_step | one step out | fail | fail | 0 | 0 | 0 | 1.032 / 1.078 | hole_position |
| datum_over_by_one_step | one step out | fail | fail | 0 | 0 | 0 | 1.074 / 1.079 | datum, hole_position |
| hole_shifted_same_box_and_volume | wrong part | fail | fail | 0 | 0 | 0 | 1.052 / 1.016 | hole_position |
| wrong_part_beside_correct_report | wrong part | fail | fail | 0 | 0 | 0 | 1.074 / 1.057 | hole_position |
| axes_x_y_swapped | wrong part | fail | fail | 0 | 0 | 0 | 1.073 / 1.036 | axes_swapped, envelope, hole_missing, undrawn_feature |
| axes_x_z_swapped | wrong part | fail | fail | 0 | 0 | 0 | 0.788 / 0.834 | axes_swapped, corner_radius, envelope, hole_missing, undrawn_feature, volume, mesh_too_coarse |
| inch_numbers_as_mm | scale | fail | fail | 0 | 0 | 0 | 1.031 / 1.038 | corner_radius, envelope, hole_diameter, hole_missing, scale, undrawn_feature |
| mm_numbers_declared_inch | scale | fail | fail | 0 | 0 | 0 | 1.083 / 1.076 | corner_radius, envelope, hole_diameter, hole_missing, scale, stl_differs_from_step, undrawn_feature |
| stl_only_in_inches | scale | fail | fail | 0 | 0 | 0 | 1.136 / 1.053 | corner_radius, envelope, hole_diameter, hole_missing, scale, stl_differs_from_step, undrawn_feature |
| pattern_mirrored_in_x | wrong part | fail | fail | 0 | 0 | 0 | 1.097 / 1.013 | hole_missing, undrawn_feature |
| pattern_mirrored_in_y | wrong part | fail | fail | 0 | 0 | 0 | 1.095 / 1.076 | hole_missing, undrawn_feature |
| turned_over | wrong part | fail | fail | 0 | 0 | 0 | 1.075 / 1.076 | hole_missing, pocket_face, undrawn_feature |
| pocket_on_the_wrong_face | wrong part | fail | fail | 0 | 0 | 0 | 1.034 / 1.053 | pocket_face |
| hole_missing | wrong part | fail | fail | 0 | 0 | 0 | 1.033 / 1.034 | hole_missing |
| hole_undrawn | wrong part | fail | fail | 0 | 0 | 0 | 1.255 / 1.077 | undrawn_feature |
| bore_stops_short | partial bore | fail | fail | 0 | 0 | 0 | 1.115 / 1.053 | bore_blocked, partial_bore |
| skin_inside_bore | partial bore | fail | fail | 0 | 0 | 0 | 1.115 / 1.116 | bore_blocked, partial_bore, undrawn_feature |
| bore_with_a_flat | partial bore | fail | fail | 0 | 0 | 0 | 1.074 / 1.076 | bore_blocked, partial_bore, undrawn_feature, volume |
| bar_across_bore | partial bore | fail | fail | 0 | 0 | 0 | 1.095 / 1.076 | bore_blocked, partial_bore, undrawn_feature, volume |
| pocket_goes_through | partial bore | fail | fail | 0 | 0 | 0 | 1.033 / 1.014 | hole_depth |
| bore_tapered | undrawn | fail | fail | 0 | 0 | 0 | 1.118 / 1.034 | hole_missing, undrawn_feature, volume |
| bore_oval | undrawn | fail | fail | 0 | 0 | 0 | 1.238 / 1.017 | hole_missing, hole_position, partial_bore, undrawn_feature, volume |
| edge_chamfered | undrawn | fail | fail | 0 | 0 | 0 | 1.055 / 1.035 | corner_radius, undrawn_feature, volume |
| edge_notched | undrawn | fail | fail | 0 | 0 | 0 | 1.075 / 1.036 | corner_radius, stl_differs_from_step, undrawn_feature, volume, mesh_too_coarse |
| void_inside | undrawn | fail | fail | 0 | 0 | 0 | 1.076 / 1.078 | body_count, undrawn_feature, volume |
| dimple_half_mm_wide | undrawn | fail | fail | 0 | 0 | 0 | 1.096 / 1.12 | undrawn_feature |
| extra_body_in_the_bore | extra body | fail | fail | 0 | 0 | 0 | 1.054 / 1.12 | body_count |
| extra_body_outside | extra body | fail | fail | 0 | 0 | 0 | 1.054 / 1.058 | body_count |
| loose_face_in_step | extra body | fail | fail | 0 | 0 | 0 | 1.099 / 1.059 | bore_blocked, loose_geometry, undrawn_feature, volume |
| mesh_open | mesh | fail | fail | 0 | 0 | 0 | 0.913 / 0.917 | mesh_open |
| mesh_triangle_twice | mesh | fail | fail | 0 | 0 | 0 | 0.913 / 0.876 | mesh_open |
| mesh_inside_out | mesh | fail | fail | 0 | 0 | 0 | 0.873 / 0.895 | mesh_inside_out |
| mesh_stale_but_in_tolerance | mesh | fail | fail | 0 | 0 | 0 | 1.098 / 1.06 | stl_differs_from_step |
| mesh_stale_without_hole | mesh | fail | fail | 0 | 0 | 0 | 0.994 / 1.036 | hole_missing |
| step_stale_mesh_right | mesh | fail | fail | 0 | 0 | 0 | 1.051 / 1.078 | hole_missing |
| mesh_coarser_than_asked | mesh | review | review | 0 | 0 | 1 | 0.891 / 0.875 | mesh_too_coarse |
| mesh_coarse | mesh | review | review | 0 | 0 | 1 | 0.806 / 0.853 | mesh_too_coarse |
| mesh_corner_off_the_bore | mesh | review | review | 0 | 0 | 1 | 1.049 / 1.076 | mesh_off_surface |
| mesh_corner_off_the_outline | mesh | fail | fail | 0 | 0 | 0 | 1.071 / 1.035 | undrawn_feature |
| mesh_unwelded | mesh | review | review | 0 | 0 | 1 | 0.848 / 0.832 | mesh_needs_weld |
| mesh_normals_against_winding | mesh | review | review | 0 | 0 | 1 | 1.049 / 1.077 | normals_disagree |
| body_twice_in_place | extra body | fail | fail | 0 | 0 | 0 | 0.972 / 1.015 | body_count, mesh_open |
| step_missing | file | fail | fail | 0 | 0 | 0 | 0.293 / 0.296 | step_missing |
| stl_missing | file | fail | fail | 0 | 0 | 0 | 0.738 / 0.758 | stl_missing |
| both_missing | file | fail | fail | 0 | 0 | 0 | 0.001 / 0.001 | step_missing, stl_missing |
| step_is_a_folder | file | fail | fail | 0 | 0 | 0 | 0.293 / 0.297 | step_not_a_file |
| step_is_a_link | file | fail | fail | 0 | 0 | 0 | 0.314 / 0.297 | step_not_a_file |
| step_empty | file | fail | fail | 0 | 0 | 0 | 0.322 / 0.326 | step_corrupt |
| step_cut_short | file | fail | fail | 0 | 0 | 0 | 0.323 / 0.328 | step_corrupt |
| step_cut_and_closed | file | fail | fail | 0 | 0 | 0 | 0.969 / 0.995 | step_corrupt |
| step_end_missing | file | fail | fail | 0 | 0 | 0 | 0.361 / 0.327 | step_corrupt |
| stl_bytes_left_over | file | fail | fail | 0 | 0 | 0 | 0.747 / 0.814 | stl_corrupt |
| step_noise | file | fail | fail | 0 | 0 | 0 | 0.969 / 0.973 | step_corrupt |
| step_no_shape | file | fail | fail | 0 | 0 | 0 | 0.97 / 0.973 | step_corrupt |
| step_reference_dangling | file | fail | fail | 0 | 0 | 0 | 0.971 / 0.933 | step_corrupt |
| stl_empty | file | fail | fail | 0 | 0 | 0 | 0.807 / 0.77 | stl_corrupt |
| stl_cut_short | file | fail | fail | 0 | 0 | 0 | 0.807 / 0.77 | stl_corrupt |
| stl_count_too_high | file | fail | fail | 0 | 0 | 0 | 0.809 / 0.769 | stl_corrupt |
| stl_not_a_number | file | fail | fail | 0 | 0 | 0 | 0.848 / 0.77 | stl_corrupt |
| stl_ascii_cut_short | file | fail | fail | 0 | 0 | 0 | 0.874 / 0.812 | stl_corrupt |
| step_face_turned | undecided | review | review | 0 | 0 | 1 | 1.074 / 0.991 | step_repaired |
| step_bore_tilted_off_its_edges | wrong part | fail | fail | 0 | 0 | 0 | 1.216 / 1.112 | bore_blocked, hole_depth, hole_missing, invalid_solid, undrawn_feature, volume, loose_tolerance, step_repaired |
| step_free_form_surfaces | undecided | review | review | 0 | 0 | 1 | 1.195 / 1.072 | corner_radius, hole_missing, step_repaired, unsupported_surface |
| step_with_loose_edges | undecided | review | review | 0 | 0 | 1 | 1.056 / 1.03 | loose_tolerance, step_repaired |
| drawing_in_inches | undecided | review | review | 0 | 0 | 1 | 1.074 / 1.033 | drawing_unsupported |
| drawing_with_unknown_rule | undecided | review | review | 0 | 0 | 1 | 1.092 / 1.052 | drawing_unsupported |
| time_limit | undecided | review | review | 0 | 0 | 1 | 0.144 / 0.105 | step_limit, stl_limit |
| memory_limit | undecided | review | review | 0 | 0 | 1 | 0.018 / 0.021 | step_reader_failed, stl_reader_failed |
| size_limit | undecided | review | review | 0 | 0 | 1 | 0.001 / 0.001 | step_limit, stl_limit |
| second_drawing_good | second drawing | pass | pass | 0 | 0 | 0 | 0.767 / 0.727 |  |
| second_drawing_hole_over | second drawing | fail | fail | 0 | 0 | 0 | 0.771 / 0.729 | hole_diameter |
| third_drawing_good | third drawing | pass | pass | 0 | 0 | 0 | 0.769 / 0.705 |  |
| third_drawing_corners_coarse | third drawing | review | review | 0 | 0 | 1 | 0.791 / 0.728 | mesh_too_coarse |
