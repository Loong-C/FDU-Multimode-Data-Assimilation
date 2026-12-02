# Three-clip Fuzhou source-pixel timing proposal

This is a non-blind review of all 58 original contacts, not a model-based relabelling. No frozen reference, training target, or original evaluation report was changed. Pixel timing uncertainty is retained as an interval. A blank representative is intentional. Root independently reviewed only the 21 explicitly listed contacts (4 + 7 + 10), not all 58.

Confirmed contacts: 58. Defensible representative frames: 28; interval-only contacts: 30. Original frames outside the proposed intervals: 19/58, all from the 42 rally-offset references; all 16 previously pixel-reviewed references remain within their intervals. These are timing-review findings, not model evaluation scores.

| Clip | Shot | Old frame | Reliable interval | Representative | Old inside |
|---|---:|---:|---|---:|---|
| 1_03_02 | 1 | 2 | 1–4 |  | yes |
| 1_03_02 | 2 | 22 | 21–22 |  | yes |
| 1_03_02 | 3 | 45 | 42–45 |  | yes |
| 1_03_02 | 4 | 54 | 54–55 | 55 | yes |
| 1_03_02 | 5 | 76 | 78–80 |  | NO |
| 1_03_02 | 6 | 91 | 90–91 | 90 | yes |
| 1_03_02 | 7 | 121 | 119–121 |  | yes |
| 1_03_02 | 8 | 146 | 146–146 | 146 | yes |
| 1_03_02 | 9 | 157 | 157–158 |  | yes |
| 1_03_02 | 10 | 182 | 181–182 | 181 | yes |
| 1_03_02 | 11 | 211 | 210–212 |  | yes |
| 1_03_02 | 12 | 245 | 245–246 | 246 | yes |
| 1_03_02 | 13 | 263 | 264–266 |  | NO |
| 1_03_02 | 14 | 283 | 284–285 | 284 | NO |
| 1_03_02 | 15 | 299 | 298–299 | 298 | yes |
| 1_03_02 | 16 | 321 | 321–321 | 321 | yes |
| 2_02_05 | 1 | 23 | 22–23 | 23 | yes |
| 2_02_05 | 2 | 39 | 39–40 | 39 | yes |
| 2_02_05 | 3 | 59 | 57–58 | 58 | NO |
| 2_02_05 | 4 | 79 | 79–80 |  | yes |
| 2_02_05 | 5 | 119 | 119–120 | 119 | yes |
| 2_02_05 | 6 | 131 | 131–132 |  | yes |
| 2_02_05 | 7 | 145 | 147–148 | 147 | NO |
| 2_02_05 | 8 | 168 | 168–169 |  | yes |
| 2_02_05 | 9 | 192 | 190–191 | 190 | NO |
| 2_02_05 | 10 | 210 | 211–212 |  | NO |
| 2_02_05 | 11 | 237 | 236–237 |  | yes |
| 2_02_05 | 12 | 282 | 283–285 |  | NO |
| 2_02_05 | 13 | 296 | 295–296 |  | yes |
| 2_02_05 | 14 | 318 | 319–320 | 319 | NO |
| 2_02_05 | 15 | 343 | 343–344 | 344 | yes |
| 2_02_05 | 16 | 369 | 367–369 |  | yes |
| 2_02_05 | 17 | 391 | 391–392 | 392 | yes |
| 2_02_05 | 18 | 429 | 430–432 |  | NO |
| 3_18_17 | 1 | 18 | 18–20 |  | yes |
| 3_18_17 | 2 | 46 | 46–47 | 46 | yes |
| 3_18_17 | 3 | 61 | 61–62 | 62 | yes |
| 3_18_17 | 4 | 80 | 78–79 |  | NO |
| 3_18_17 | 5 | 98 | 99–100 |  | NO |
| 3_18_17 | 6 | 109 | 110–111 | 111 | NO |
| 3_18_17 | 7 | 131 | 131–132 |  | yes |
| 3_18_17 | 8 | 154 | 152–153 |  | NO |
| 3_18_17 | 9 | 185 | 185–187 |  | yes |
| 3_18_17 | 10 | 201 | 198–199 | 198 | NO |
| 3_18_17 | 11 | 220 | 219–220 | 220 | yes |
| 3_18_17 | 12 | 244 | 244–245 |  | yes |
| 3_18_17 | 13 | 265 | 266–268 |  | NO |
| 3_18_17 | 14 | 302 | 302–303 | 302 | yes |
| 3_18_17 | 15 | 325 | 325–327 |  | yes |
| 3_18_17 | 16 | 350 | 350–351 | 351 | yes |
| 3_18_17 | 17 | 386 | 385–387 |  | yes |
| 3_18_17 | 18 | 414 | 414–415 | 414 | yes |
| 3_18_17 | 19 | 428 | 427–428 |  | yes |
| 3_18_17 | 20 | 450 | 452–454 | 453 | NO |
| 3_18_17 | 21 | 488 | 487–490 |  | yes |
| 3_18_17 | 22 | 506 | 507–509 | 507 | NO |
| 3_18_17 | 23 | 519 | 515–518 |  | NO |
| 3_18_17 | 24 | 526 | 526–527 | 526 | yes |

Full evidence, source hashes, uncertainty, and review status are in `proposal.json`; every contact has a numbered source-pixel sheet. Run the commands recorded there from the repository root to reproduce extraction. Automatic model predictions were not used as evidence.
