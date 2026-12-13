# LexiFAR v11 in five minutes

Nine English slides trace an illustrative edit through the model, then compare two ways to review real proposals. Presenter View includes all four speakers, handoffs and cumulative timing. The audience build omits notes.

| Time | Speaker | Slide and cue |
| --- | --- | --- |
| 0:00–0:20 | Borui | 1. Ask how to change “get” to “gain” without damaging the sentence. |
| 0:20–0:45 | Borui | 2. Show the six layers. Advance once to zoom in on four feature projections and P4 fusion. |
| 0:45–1:10 | Lichen | 3. Trace token 1570 through three embedding tables. |
| 1:10–1:45 | Borui | 4. Carry recurrent state, pass edit feedback and mask future attention keys. |
| 1:45–2:15 | Haoxiang | 5. Update one Mamba state coordinate and fuse four 192-channel readouts. |
| 2:15–2:55 | Lingfeng | 6. Select a word range and choose replacement over deletion. |
| 2:55–3:35 | Haoxiang | 7. Explain the 13,200 training pairs and checkpoint selection on 93 validation pairs. |
| 3:35–4:15 | Lichen | 8. Compare three excerpts from one validation sentence. |
| 4:15–5:00 | Lingfeng | 9. Compare sentence guarding with per-edit review on 460 diagnostic test pairs. |

## Present the offline copy

With Node.js 22.22.0 or newer, run `Present-Audience.cmd` next to the built `audience/` folder and open [slide 1](http://127.0.0.1:4518/#/1). Keep the terminal open during the talk. Press Ctrl+C there to stop the server. If the folder is missing, follow the source and build instructions below.

## Present from source

Use PowerShell with Node.js 22.22.0 or newer. `--prefix` directs npm to the deck's `package.json` and `package-lock.json` from any terminal directory. Adjust `$deck` if your checkout is elsewhere.

```powershell
& {
    $deck = 'P:\MLProject\docs\final-presentation\LexiFAR_Slidev'
    & npm.cmd --prefix $deck ci
    if ($LASTEXITCODE -ne 0) { throw 'Slidev dependency installation failed. See the npm output above.' }
    & npm.cmd --prefix $deck run dev
}
```

Open the [audience view](http://localhost:3030/) or [presenter view](http://localhost:3030/presenter). The right and left arrow keys advance or revisit each computation. Slides 3–6 also have Play, Pause and Replay. Play advances one step every 8.5 seconds and stops at that slide’s final state.

## Refresh the offline audience copy

Run this block after installing the deck dependencies.

```powershell
& {
    $deck = 'P:\MLProject\docs\final-presentation\LexiFAR_Slidev'
    & npm.cmd --prefix $deck run build
    if ($LASTEXITCODE -ne 0) { throw 'Slidev build failed. See the npm output above.' }
    & npm.cmd --prefix $deck run preview
}
```

Open the [offline audience view](http://127.0.0.1:4518/#/1). After a rebuild, Present-Audience.cmd also serves this copy. An older audience folder will display its earlier deck until rebuilt.

## Evidence

The v4 tokenizer supplies the displayed token IDs. Internal values, pointer scores and “We gain access.” are teaching examples. Slide 2 uses a local copy of the [architecture SVG](../../figures/LexiFAR_Architecture.svg) so the deck can build on its own. Keep the two files identical when updating the model.

Slides 7–9 use the saved step 200 checkpoint in `runs/six_layer_joint_v11_v4_edit_context`. The selection curve comes from `validation_progress.jsonl`. The example comes from `evaluation/final-validation-ud_jcbns/predictions.jsonl`. The diagnostic comparison uses `evaluation/final-test-blf9yckq/metrics.json`. The second test directory contains identical predictions and adds no new examples. Earlier experiments inspected the test split.

An exact hit matches the start, stop and replacement. An extra edit is any proposed edit without that match. Sentence counts and edit counts use different denominators. The sentence guard produced 442 extra edits. Per-edit review returned 442 sentences unchanged. The equal numbers are a coincidence.

[Model architecture](../../LexiFAR_Architecture.md) · [Training and evaluation](../../LexiFAR_Training.md)
