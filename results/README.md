# Results index

Folders are grouped by project part and named `<id>_<what it tests>`. The id
(a0, b4g, c3, ...) is the one used in `notes/log.md`, the slides and the paper,
and it is all the code needs: `analysis/common.res_dir("b4g")` and
`sim/sweep.py` find the folder by its id prefix. Each folder holds
`results.csv` (one row per run), `summary.csv` and the figures.

"BPT" = best-per-trace baseline (previously called the "oracle"; see the
README). Older files and figures in Parts A and B still say "oracle".

## Part A: how existing designs handle LLM traffic (`partA_characterisation/`)

| id | folder | what it tested |
|---|---|---|
| a0 | `a0_sanity_controls` | sanity checks: sequential / random reads on the 3 Ramulator mappings x 3 policies |
| a1 | `a1_chunked_random` | random reads in chunks of 64 B to 4 KB |
| a2 | `a2_kv_single_sequence` | one sequence's paged KV cache read (block size, allocation, order) |
| a3 | `a3_kv_batched_decode` | batched decode: many sequences' KV read together |
| a4 | `a4_moe_expert_fetch` | MoE expert-weight fetch |
| a5 | `a5_mixed_moe_decode_step` | a full mixed MoE decode step (attention weights + KV + experts) |

## Part B: the proposal, KVX128 + AdaptiveCAP (`partB_proposal/`)

| id | folder | what it tested | outcome |
|---|---|---|---|
| b1 | `b1_candidate_mappings` | first screen of candidate mappings | KVX128 + best cap per trace 1.42x BPT |
| b2 | `b2_head_to_head_and_ablation` | B2 head-to-head + B3 ablation, 25 traces | proposal 1.43x BPT |
| b4a | `b4a_lockstep_drift_check` | start skew and speed drift between streams | 2% drift lifts the baselines; proposal still leads |
| b4b | `b4b_row_hash_v2` | row-hash fix v2 and a no-hash layout | v2 worse; hash stays |
| b4b2 | `b4b2_row_hash_v3_v4` | row hashes v3, v4 on held-out seeds | v1 kept |
| b4c | `b4c_region_aware_mapping` | prior-art layout for weight regions | helps only at 1 channel |
| b4d | `b4d_16_channels` | 16 HBM3 channels | per-channel KVX128 behind 32 B interleave |
| b4e | `b4e_region_aware_policy` | RAdaptive (weights at CAP4, no training) | about +1%, optional |
| b4f | `b4f_16ch_final_confirmation` | final 16-channel check, fresh seeds | 1.46x / 1.22x BPT |
| b4g | `b4g_nonlinear_row_hash_v5` | non-linear row hash v5 | removes worst case, not better on average |
| b4h | `b4h_run_size_16ch` | KVX512 vs KVX128 at 16 channels | KVX128 kept |
| b4i | `b4i_layout_aware_kvp128` | LA: KVP128 for split per-head KV | +12% / +10% at 16 ch, adopted |
| b5 | `b5_lpddr5_ddr5` | is the idea HBM-specific? | smaller gains on LPDDR5 / DDR5 |
| b7a | `b7a_gb10_lockstep_bench` | lock-step aliasing on the real GB10 GPU | not seen on real hardware |
| b7b | `b7b_real_kernels_nvbit` | traces from real vLLM kernels (NVBit) | drift d ~ 0.5 |
| b7c | `b7c_real_vllm_inputs` | traces from real vLLM inputs | proposal holds |
| b8 | `b8_fresh_seed_confirmation` | final confirmation, fresh seeds 30-32 | all numbers within 1.5% |
| b9 | `b9_weight_run_size` | run size per region for weights | not adopted |

## Part C: row-policy predictors and region training (`partC_row_predictors/`)

Planned (see `KVX128_AdaptiveCAP_Run_Plan.docx`). A folder appears here when
its experiment runs.

| id | folder | what it tests |
|---|---|---|
| c0 | `c0_cap4_equivalence_check` | A0 with its cap fixed at 4 reproduces CAP4 exactly |
| c1 | `c1_headroom_existing_data` | A0 vs best fixed cap per trace, from Part B data (no new runs) |
| c2 | `c2_directed_tests` | synthetic run-length motifs: does each predictor learn what it should? |
| c3 | `c3_pilot_gate` | 3 traces x 6 policies incl. the policy oracle: is there headroom? |
| c4a | `c4a_policies_reference_mapping` | all core policies on KVX128 (1 ch) / LA (16 ch) |
| c4a2 | `c4a2_history_predictors` | A3-A7, only if the c3 gate passes |
| c4b | `c4b_policies_other_mappings` | best policies on RoBaRaCoCh, MOP4CLXOR, prior-art hash |
| c4c | `c4c_region_training` | KV / weight layouts x shared, RAdaptive, separate training |
| c4d | `c4d_heldout_seeds` | frozen designs on held-out seeds 36-38 |
| c4e | `c4e_real_replay` | frozen designs on real-input and real-kernel traces |

Run logs from the queue scripts are in `logs/`.
