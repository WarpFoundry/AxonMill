# Installed graph policies on Qwen3.5

Run `bash recheck.sh MUXRT_CHECKOUT QUESTIONS_JSON` with the AxonMill
50111a6 wheel installed. The script uses the MuxRT 5ea78f6a runtime
[captures](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/hyperflare-bf16/installed-graphs-5ea78f6a/),
two archived Hyperflare 0.7.8 references and the scalar control.
It checks that both rejection reports reproduce exactly. The 384 development
questions were used for policy selection.

The [2B matrix policy](2.json) retained all required answers. The
[4B mixer-matrix policy](4.json) missed question 11095. Reference scores
varied between passes at both sizes. The timing comparison uses only the
rebuilt reference, while answer retention includes both references.
