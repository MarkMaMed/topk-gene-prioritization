# Historical and public file versions

The files in r6plan/ retain the digest claims from the original study. They refer to the files used then. The public versions use portable paths. The external selection protocol replaces two computer-specific paths with a data-root variable. The raw protocol is byte-identical. Some public scripts also contain safeguards for new study runs. The table compares SHA-256 prefixes for orientation. The original full digests remain in r6plan/ and those of this release are in SHA256SUMS.

| File | Historical | Public | Byte comparison |
|---|---|---|---|
| r6_raw_sciplex3_step1.py | f5a5ac335f54 | fe47d524b3fd | different |
| r6_raw_sciplex3_step2.py | f55beaf437f2 | 6ca633664b7a | different |
| r6_raw_step1_prep_inputs.py | c25a53c57b7c | 5c86e8467a74 | different |
| r6_raw_step2_predict_and_seal.py | 922f92d43aac | 02484e45ab24 | different |
| r6_raw_step3_calls_and_audit.py | 2fc8513a6526 | 347bc02a6d25 | different |
| r6_raw_step3b_audit.py | 7ade958e58b2 | f7ad3bc195d6 | different |
| verify_r6_seals.py | 5ea3d1c6d9ae | 3a52e4e865d9 | different |
| external_raw_protocol.txt | 928fafab0234 | 928fafab0234 | same |
| external_selection_protocol.txt | a059f9e8ac0c | f7b4479a27b7 | different |

The offline workflow checks the distributed summaries, scoring code, paper tables and plotted values. A successful run does not certify the chronology of the original study. Neither the original prediction archives nor the original checkpoints are included.

For a new raw replay, use [the documented Step 1, Step 2 and Step 3b sequence](docs/EXTERNAL_DATA.md) on a fresh private copy. Step 2 records the public scripts and new inputs for that run. Legacy processed-panel checks and historical addendum scripts require the original byte-exact files in a private work area. They are retained for reference. Running the historical verifier on a path-redacted protocol or modified script should fail. Do not edit a historical digest to make it pass.
