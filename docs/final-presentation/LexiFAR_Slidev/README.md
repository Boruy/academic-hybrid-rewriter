# LexiFAR final presentation

The English Slidev deck contains 16 talk slides and two Q&A slides. Slide 4 follows one edit from the source sentence through the six-block backbone to the rendered sentence. Use Play for the continuous walkthrough or the arrow keys for individual stages.

| Slide | Computation to follow |
| --- | --- |
| 5 | Follow a v4 vocabulary ID into its embedding row. Advance to move the highlight from “We” to “get” and “access” in a 1 × 6 × 192 tensor. |
| 6 | Compare a tanh state update with a causal attention row for “get”. |
| 7 | Combine the retained Mamba state and the contribution from the new token. |
| 8 | Concatenate four layer readouts, mix vocabulary and source-copy probabilities, and render the resulting edit. |

The embedding coordinates, attention scores, scalar states and edit on these slides are worked examples. Slides 13–14 use saved v8 validation evidence. Slide 15 reports the documented v9 validation checkpoint.

## Present from source

From this directory, with Node.js 22.22.0 or newer:

```powershell
npm.cmd ci
npm.cmd run dev
```

Open the [audience view](http://localhost:3030/) or [presenter view](http://localhost:3030/presenter). For an offline audience copy, rebuild after editing:

```powershell
npm.cmd run build
npm.cmd run preview
```

Open the [offline audience view](http://127.0.0.1:4518/#/1). It displays the most recent local build. On subsequent runs, Present-Audience.cmd starts that copy.
