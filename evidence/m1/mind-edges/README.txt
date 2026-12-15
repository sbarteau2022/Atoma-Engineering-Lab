P8-04 (V3-5), the K-MIND edge files: STOPPED on the M1, 2026-12-15. No edge was read, no edge file exists.
Provenance: written in this repository for packet P8-04 (ONE_MIND.md 8.4.4), 2026-12-15. Consumer: the
packet's row and whoever takes it up again.

The packet says: establish where the data is, and if it is not on the M1, stop and report what the owner
must supply. What was looked for, by reading only (nothing was started, downloaded, opened or logged in to):

  1. The server at 127.0.0.1:8000. Nothing listens on port 8000 (lsof), /health does not answer, and no
     process is named surreal.
  2. The database's own command-line client, which the row asks for. Not found: not on PATH, not in
     /opt/homebrew/bin, /usr/local/bin, ~/.cargo/bin or ~/.surrealdb. There is no docker either.
  3. Store folders under the home folder (folders named .surrealdb, and folders holding .sst or LOCK files,
     outside ~/Library). Two belong to hypermind-nested-kv, both under ~/Desktop/GitHub:
       a. MetaSuperIntelligenceLabs-GlobalHack-A-thon-SoloDevTrack/hypermind-nested-kv/.surrealdb/data
          One table file of 2,365,324 bytes written 2026-12-01, a log of 720 bytes, last touched 2026-12-02.
          This is the likely home of the mind.
       b. The same path in "MetaSuperIntelligenceLabs-GlobalHack-A-thon-SoloDevTrack - post-iCloud-detach".
          One table file of 1,424 bytes from 2026-11-21: too small to hold a mind.
     Every file in both is marked "dataless" (ls -lO): macOS keeps the name and the size here and the
     contents are in iCloud. So the bytes are not on this disk now.
     Other store folders found are distillation results of globalmind-runtime (db-q1_2-candidate-v2) in
     several checkouts; they are not the mind's atom_edge table and were not opened.

Not established: that folder (a) holds atom_edge rows, how many, or which schema migration it is at.
Nothing short of opening it with the database's own program can say.

What the owner must supply, any one of:
  - the server of hypermind-nested-kv running on this Mac, with its credential put in the environment of the
    shell that runs the export, and the surreal client installed; or
  - a word that a copy of folder (a) may be downloaded from iCloud and opened with a surreal binary
    installed for it (the version that wrote the store), the original left untouched; or
  - the place the mind lives now, if it is neither.

Not written, because the row gives them a real export to be checked against: corpus_mind.rs, its test and
the subcommand. K-MIND stays undetermined in PR-MEM-3, as that block already allows; K-CODE does not wait.
