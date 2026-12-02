# Reproduce the Fuzhou source-pixel review evidence

This archive freezes a **non-blind timing proposal**, before evaluating a new model against it. It does not replace any official reference or training target. All 58 original contacts were reviewed; root independently reviewed only the 21 entries named in `secondary-review.json`, including all 19 whose old frame lies outside the proposed interval. Previous model errors were already known, so this is not an independent accuracy test.

The original MP4 and publisher manual ball CSV are required at the paths recorded in `proposal.json`. Only those pixels and manual annotations are used as evidence. No automatic ball or contact predictions are imported by these scripts. The extraction script checks the three video/CSV identities against their published-file hashes. The 58 base sheets and 3 expanded sheets remain in the ignored `data/work/fuzhou_full_reference_review/` directory; each sheet has its path and SHA-256 in the proposal.

Run these commands from the repository root in PowerShell. Copying the archived scripts and manual notes into the work directory preserves the original module invocation and keeps generated images out of the tracked archive.

```powershell
$reviewWork = Join-Path (Get-Location) 'data/work/fuzhou_full_reference_review'
New-Item -ItemType Directory -Force -Path $reviewWork
Copy-Item -Path 'results/hit_detection/fuzhou-reference-review/*.py' -Destination $reviewWork
Copy-Item -Path 'results/hit_detection/fuzhou-reference-review/review-notes.json' -Destination $reviewWork
Copy-Item -Path 'results/hit_detection/fuzhou-reference-review/secondary-review.json' -Destination $reviewWork
D:/Users/hp/anaconda3/python.exe -m data.work.fuzhou_full_reference_review.contact_sheets
D:/Users/hp/anaconda3/python.exe -m data.work.fuzhou_full_reference_review.contact_sheets --tag 2_02_05 --shot 12 --crop 480 100 880 650
D:/Users/hp/anaconda3/python.exe -m data.work.fuzhou_full_reference_review.contact_sheets --tag 2_02_05 --shot 18 --radius 9 --crop 270 100 670 660
D:/Users/hp/anaconda3/python.exe -m data.work.fuzhou_full_reference_review.contact_sheets --tag 3_18_17 --shot 9 --radius 10 --crop 520 100 1000 700
D:/Users/hp/anaconda3/python.exe -m data.work.fuzhou_full_reference_review.assemble_proposal
D:/Users/hp/anaconda3/python.exe -m data.work.fuzhou_full_reference_review.verify_review
```

`assemble_proposal` checks source hashes, consecutive frame coverage, interval containment, and evidence hashes. `verify_review` confirms 58-event coverage, reference-event equality, all evidence hashes, second review for every outside-interval case, and no Git diff in the original reference files. It records the regenerated proposal hash. Reassembly gives the new report a new creation timestamp; its entire JSON hash will therefore differ from the frozen proposal even when all observations match. JPEG byte identity also depends on the OpenCV decoder/encoder version; use the archived image hashes to identify the actual reviewed evidence.

The extraction is repeatable; the judgments in `review-notes.json` and `secondary-review.json` are human/model-assisted visual review records and are not inferred by the scripts. Occluded contacts retain intervals instead of arbitrary hard labels. The representative frame, when present, is a defensible closest sampled frame and does not claim an exact subframe collision timestamp.

The interval proposal is suitable for a separately labelled sensitivity analysis after this freeze. Original-reference scores must remain separately available. These intervals must not be silently converted to new training targets or used to claim that a model has reached 100% general accuracy.
