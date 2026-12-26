# DINO night loop (one RTX 3090 Ti, 2,048 envs, both cameras, real task renders)
Score: `bash fastpath/src/dino/night_run.sh LABEL OPT [OPT...]` -> rows in logs/probes/dino_night/rows.jsonl.
Stock/option alternate per step in one process; a row is VALID only if no foreign process was on the card during timing.
Gate: KEEP mean>=0.99 and p1>=0.97; CALL 0.95-0.99; else DROP. Stock about 204-207 ms.

| idea | option ms (stock ms) | mean | p1 | verdict |
|---|---|---|---|---|
| eager (no compile), sanity | 355.5 (204.1) | 0.99985 | 0.99964 | DROP (slower; cosine = cross-kernel floor) |
| channels_last input | 207.1 (207.1) | 1.00000 | 1.00000 | DROP (no change, already used) |
| fp16 weights, compiled like stock | 204.1 (206.6) | 0.99992 | 0.99977 | DROP (1%) |
| compile=default (aten GEMM) | 257.0 (204.9) | 0.99995 | 0.99989 | DROP |
| fp16, default compile | 238.8 (206.6) | 0.99992 | 0.99977 | DROP |
| fp16 + fp16 GEMM accumulation, eager | 287.0 (206.7) | 0.99990 | 0.99974 | DROP |
| fp16 + fp16 GEMM accumulation (cuBLAS), default compile | 186.2 (207.6) | 0.99990 | 0.99974 | KEEP (-10%) |
| fp16 + fp16 GEMM accumulation (cuBLAS), compile ATEN-GEMM+max-autotune | 185.5 (206.5) | 0.99990 | 0.99974 | KEEP (-10%) |
| fp16 + Triton GEMM templates accumulating in fp16 (patch of Inductor `_get_acc_type`), first attempt patched wrong function, no effect | 203.2 (206.8) | 0.99992 | 0.99977 | DROP (patch not applied) |
| `tacc`: fp16 + Triton GEMM fp16 accumulation (patched `_get_acc_type`), max-autotune-no-cudagraphs | 159.8 (208.3) | 0.99990 | 0.99974 | KEEP (-23%) |
| tacc + one batched call for both cameras (merge=4096) | 157.9 (208.6) | 0.99990 | 0.99974 | DROP as add-on (-1.2 ms vs tacc, noise) |
| tacc + merge=2048 | 159.3 (209.5) | 0.99990 | 0.99974 | DROP (same as tacc) |
| tacc + pad every chunk to a multiple of 64 | 161.9 (207.9) | 0.99990 | 0.99974 | DROP (same as tacc) |
| tacc with coordinate-descent tuning | 159.4 (207.5) | 0.99990 | 0.99974 | DROP (same as tacc) |
| tacc with EXHAUSTIVE GEMM search | not finished (killed after >25 min waiting on another process's GPU jobs) | - | - | not scored |
| independent check of `fastpath/src/dino/fp16_triton_acc.install`, cosine only, timing INVALID (foreign process on the card: 311 vs 415 ms contended, ratio 0.75) | - | 0.99991 | 0.99974 | cosine confirmed |
