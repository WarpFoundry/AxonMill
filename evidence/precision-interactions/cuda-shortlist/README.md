# Which workers preserve answers on this CUDA target?

Only the default worker on Qwen3.5-0.8B qualifies for further timing.
No tested worker qualifies on 2B or 4B. The shortlist is specific to
the host and GPU configuration recorded in [report.json](report.json).
It does not grant release approval.

We ran two complete workers on one RTX 5060 Ti, driver 595.112.07,
context 1024, concurrency one, BF16 weights and KV, greedy top-1.
All six captures repeated each development question in reverse order.
The default worker reproduced the previous MuxRT answers and scores.
The reference inputs are the [same archived peer and source captures](../unified-prefill/)
used for the preceding experiment. No new peer or service timing run was made.

| Size | Default correct / 384 | Experimental correct / 384 | Lost default | Lost across peers | Lost source |
|---|---:|---:|---:|---:|---:|
| 0.8B | 109 | 105 | 5 | 3 | 0 |
| 2B | 131 | 132 | 2 | 2 | 1 |
| 4B | 185 | 192 | 1 | 1 | 2 |

## Effect of restoring batched attention

The experimental worker differs from the earlier unified experiment
only in allowing the original batched attention dispatch. For each
size, all 314 inputs below 256 tokens retained identical choices and
scores. All 70 longer inputs changed scores. The table compares mean
absolute selected-token log probability errors against Hyperflare on
the same common choices with stable reference scores.

| Size | Choices changed / 70 | Common choices | Unified error | Batched error |
|---|---:|---:|---:|---:|
| 0.8B | 4 | 65 | 0.03307 | 0.03056 |
| 2B | 1 | 66 | 0.02711 | 0.02145 |
| 4B | 0 | 67 | 0.01660 | 0.01901 |

## Reproduce

Use MuxRT a61f45d6, the installed 0efcfcf2 host and the original BF16
checkpoints. Build the default hybrid worker with the default architecture
settings and CUDA 13 with cuBLAS. For the experimental worker use the
[unified patch](../unified-prefill/experiment.patch) in a separate tree.
Restore the original grant condition by removing the leading
`false &&` from the grant expression in worker.cu. Build with
`MUXRT_HYBRID_ARCH=sm_120`. Run the [native capture driver](https://github.com/WarpFoundry/MuxRT/blob/a61f45d6/replays/benchmarks/decoder_panel/capture-worker.sh)
with `--cuda` for both binaries on every checkpoint. Each compressed
file contains the driver's full JSON output.

With AxonMill on the module path, run `bash evaluate.sh MUXRT_DIR QUESTIONS >new.json`
from this directory. Expect exit 1 because worker retention failed.
Then run `cmp new.json report.json`. The script also checks the archived
default responses and regenerates the length analysis in differences.json.
