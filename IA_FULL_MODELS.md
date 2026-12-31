# Which model read which batch of the full read

The full read of SOK's Kannada books (workflow ia-full.yml, plan and models in release ia-full) has changed model twice:

- Batches 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46: round 4 (step 38292, 2.29% CER on the 16 MILE pages), kept in release ia-full as model-step38292.pt.
- Batches started from 2026-12-28 16:10 UTC to 2026-12-29 03:35 UTC: the average of rounds 4 and 5 (seeds/lstm-r4r5.pt, step 45343, 2.11% CER), kept in release ia-full as model-step45343.pt.
- Batches started from 2026-12-29 03:35 UTC (Om: "Switch to round 6"): round 6 from release model (step 57694, 2.08% CER), now model.pt in release ia-full. Batches read before this switch are not re-read, apart from the round-4 batches above.
- Batches started from 2026-12-30 01:27 UTC (Om: "Yes" to switching to round 7): round 7 averaged with its start from release model (step 70849, 1.93% CER), now model.pt in release ia-full; round 6 kept as model-step57694.pt. Batches read before this switch are not re-read.
- Batches started from 2026-12-31 16:43 UTC (Om: "Switch to round 8"): round 8 averaged with its start from release model-r8 (step 79309, 1.91% CER, sha256 23e2cc03...), now model.pt in release ia-full; round 7 kept as model-step70849.pt. Batches read before this switch are not re-read.

Each batch's batch.json names the sha256 and step of the model that read it ("model"); that is the record to go by.

models.json in release ia-full logs each swap (made with ia-full-model.yml), and from that swap on each batch's batch.json names its model's sha256 and step.

At the end of the plan the chain goes back to batch 0 (up to 3 times) for batches that failed or stopped early, and re-reads the round-4 batches listed in ia_full_redo.json with model.pt, replacing their zips. A listed batch whose zip is newer than ia_full_redo.json's "after" time has been re-read.

From commit e3291bc (runs started after Dec 28, about 5 PM UTC), each batch zip also holds spot.csv and spot-pages.jsonl: each page's script and language from langid.py (docs/SPOTTING.md). Batches read before that have none; run ia_spot.py on their folder to add them. Sanskrit, Tulu and Konkani tags are leads to check, not facts.
