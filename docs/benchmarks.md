# Reading the results

| Question | Evidence |
|---|---|
| Did both frontends produce a usable checkpoint? | [Joint verification](https://github.com/WarpFoundry/AxonMill/tree/main/evidence/qualified-0.1.0) |
| Did an optimization improve a specific plan? | [Candidate measurements and limitations](https://github.com/WarpFoundry/AxonMill/blob/main/evidence/README.md) |
| Did the installed graph policies retain earlier correct answers? | [2B and 4B replay](../evidence/precision-interactions/installed-graphs-5ea78f6a/) |
| Did the runtime retain answers and meet both latency targets? | [MuxRT comparisons](https://github.com/WarpFoundry/MuxRT/blob/main/docs/benchmarks.md) |

Keep the source checkpoint, tokenizer, capacity, precision, GPU and workload
fixed when comparing plans. Save graph digests and test the exported model
against direct loading before comparing to a different engine. The 2B and 4B
direct runs missed the peer targets. They do not isolate export overhead.
