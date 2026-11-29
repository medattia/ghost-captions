# Ghost captions: key numbers (CLIP ViT-B/16, mask cut-off >= 128)

| Measure | Value | 95% CI |
|---|---|---|
| Ghost A rate | 6.0% | 5.4% to 6.6% |
| Ghost B rate | 15.1% | 14.2% to 16.0% |
| Any ghost rate | 21.1% | 20.1% to 22.2% |
| Share of the CutMix label on invisible birds | 3.8% | 3.5% to 4.0% |
| CutMix weight on a hidden A (Ghost A pairs) | 0.368 | 0.354 to 0.383 |
| CutMix weight on a hidden B (Ghost B pairs) | 0.103 | 0.098 to 0.109 |
| Part 2 rank agreement, CutMix | 0.721 | 0.709 to 0.734 |
| Part 2 rank agreement, OA-CutMix | 0.776 | 0.766 to 0.786 |
| Part 2 rank agreement, difference | 0.055 | 0.045 to 0.064 |
| Part 2 main bird: CLIP sides with OA-CutMix | 67.7% | 65.1% to 69.9% |
| Part 3 rank agreement, CutMix | 0.562 | 0.549 to 0.577 |
| Part 3 rank agreement, OA-CutMix | 0.624 | 0.613 to 0.635 |
| Part 3 rank agreement, difference | 0.061 | 0.052 to 0.071 |
| Part 3 main bird: CLIP sides with OA-CutMix | 65.1% | 63.5% to 66.9% |
| Extra weight on hidden A over floor, species names | 0.025 | 0.015 to 0.036 |
| Extra weight on hidden B over floor, species names | 0.014 | 0.008 to 0.020 |
| Extra weight on hidden A over floor, captions (a) | 0.049 | 0.039 to 0.059 |
| Extra weight on hidden B over floor, captions (a) | 0.038 | 0.032 to 0.044 |
| Part 4 part ghosts, captions of A | 30.6% | 29.6% to 31.5% |
| Part 4 part ghosts missed by OA-CutMix, captions of A | 24.5% | 23.6% to 25.4% |
| Part 4 OA-CutMix weight on missed part ghosts, captions of A | 0.306 | 0.295 to 0.317 |
| Part 4 part ghosts, captions of B | 45.3% | 44.3% to 46.4% |
| Part 4 part ghosts missed by OA-CutMix, captions of B | 30.2% | 29.2% to 31.1% |
| Part 4 OA-CutMix weight on missed part ghosts, captions of B | 0.272 | 0.262 to 0.281 |
