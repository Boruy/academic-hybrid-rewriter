# LexiFAR in five minutes

Six English slides follow “We get access.” from a v4 token ID to a source-grounded word edit. Notes in Presenter View include the speaker handoffs and cumulative times.

| Time | Slide | What the audience follows |
| --- | --- | --- |
| 0:00–0:25 | 1. The task | Change one word and preserve the surrounding sentence. |
| 0:25–1:15 | 2. Input tensor | Trace ID 1570 through three lookups, add the channels and write one row. |
| 1:15–2:20 | 3. Recurrent state and attention | Carry a state to “get”, weight an edit residual, mask the future and mix visible values. |
| 2:20–3:15 | 4. Mamba and fusion | Retain and write a state, then join four 192-channel readouts. |
| 3:15–4:20 | 5. Boundary pointer | Watch source support change the winning start, close the range, generate the payload and splice the sentence. |
| 4:20–5:00 | 6. Validation results | Compare the parent, the trained pointer checkpoint and copying on the same 93 TETRA validation pairs. |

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

Open the [audience view](http://localhost:3030/) or [presenter view](http://localhost:3030/presenter). The right and left arrow keys advance or revisit each computation. Slides 2–5 also have Play, Pause and Replay. Play advances one step every 8.5 seconds and stops at that slide’s final state.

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

The v4 tokenizer supplies the displayed IDs. Internal activations, pointer scores and the example edit use teaching values. The optional source-conditioned pointer is part of the latest implementation. The pointer checkpoint completed 2,000 updates and selected step 1,500. [Architecture](../../LexiFAR_Architecture.md)

The final slide compares the two saved validation runs in `runs/six_layer_joint_v9_v4_open_vocabulary_pretrained_finetune` and `runs/six_layer_joint_v9_v4_span_boundary_pointer`. Each run stores its scores in `evaluation/validation-194-boundary-comparison/metrics.json`. [Training and evaluation](../../LexiFAR_Training.md)
