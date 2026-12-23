# Schedule feasibility audit

At MuxRT 30eafc75 the BF16 comparison directory contained 69 JSON reports with 384 answers in both orders. Add the installed 0.2.0 report as the seventieth observation. The manifest pins the files. Pass the directory and frozen question panel to bounds.py as documented in its header.

The 62 peer captures and the original source require retention of 109 answers. No fixed observation retains all of them. Dividing by powers of two gives an optimistic lower bound of zero losses. This calculation uses labels and cannot authorize any runtime selection. It ignores device time, workspace, compatibility, model identity and whether a plan can be built today.

The additional local preservation diagnostic includes answers unique to the installed engine. Even perfect selection by exact prompt length would then lose at least one answer. The additional diagnostic does not change the release criterion.

## Early rejection

Run rejection.py with the same two arguments and PYTHONPATH as bounds.py.
It verifies each frozen report and replays the offline prefilter against the
full retention result. A negative decision needs just one verified lost
positive. Source and live or archived peer disagreements are checked first
in panel order. Only input tokens cross the inference boundary.

Across the same 70 reports the first loss appeared within three probes in
every case. This took 111 lookups overall compared with 7,630 for an
exhaustive positive-only pass. These counts measure archived replay work,
not speedup or serving accuracy. No survivor can be qualified here. A new
candidate needs both orders of the full panel, fresh peer comparisons,
invalid-answer checks and the usual timing and lifecycle gates.
