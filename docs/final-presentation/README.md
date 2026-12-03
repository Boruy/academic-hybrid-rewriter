# LexiFAR final presentation

The editable [Slidev deck](slides.md) is for CS 1675 Project Presentation IV. It has 12 talk slides and two appendix slides. The on-screen text and presenter notes are in English, matching the Week 13 presentation. The notes give speaker cues, click order and evidence references.

## Present

From the project root, use Node.js 22.22 or newer and npm. Installation requires registry access. The talk itself runs locally and uses system fonts.

```powershell
Set-Location -LiteralPath 'P:\MLProject\docs\final-presentation'
npm.cmd install
npm.cmd run dev
```

Open [the audience view](http://localhost:3030/) and [the presenter view](http://localhost:3030/presenter) in separate windows. Use the right arrow or Space to advance animations and the left arrow to rewind. Check the click sequence and slide layout in presenter mode before class.

On slide 4, advance eight times to follow one source representation through six blocks, then through feature fusion and edit rendering. Each advance sends a pulse along the active connection. Step back and advance again to replay a transfer. The layer colors and caption also record each step for reduced-motion displays and still exports.

With pnpm, use `pnpm.cmd install` and `pnpm.cmd run dev` from the same directory.

To build a browser version, run `npm.cmd run build` from this directory. It writes to the ignored project output directory. Serve that directory over HTTP when presenting the build.

## Export a PowerPoint backup

With the deck running, open [the browser exporter](http://localhost:3030/export) in a Chromium browser and select PPTX with click steps enabled.

Run the following from this directory after installing the deck dependencies. PowerPoint displays successive frames as separate slides. The live Slidev deck supplies the continuous motion and synchronized presenter view.

```powershell
npm.cmd install --no-save playwright-chromium
New-Item -ItemType Directory -Force '../../output/lexifar-final' | Out-Null
npm.cmd exec -- slidev export --format pptx --with-clicks --output '../../output/lexifar-final/LexiFAR_Final.pptx'
```

[Slidev export options](https://sli.dev/guide/exporting)

## Evidence and rehearsal

- The talk follows the final presentation prompts in the course syllabus (pp. 26–27). The syllabus separately calls for a report of up to two pages and a reproducible code repository.
- The numerical results come from the saved four-run validation study under `runs/six_layer_joint_v8_v3_recurrent_ablation/`. The RNN + Transformer row is the run with the current default block layout. The 87-example held-out evaluation of a selected current checkpoint and independent ratings remain pending in this deck.
- The edit program on slide 7 uses an authored example. The excerpt on slide 10 comes from a saved validation prediction on existing IteraTeR data. Local checkpoints and prediction files are required to reproduce the evaluation, and the slides themselves open without them.
- The team can rehearse by explaining why the copy baseline scores well, why P3 predicts a sentence while P4 predicts an edit program, and which conclusions the one-seed ablation supports. Review the speaking cues before presenting, in line with the syllabus policy on explainable project work (p. 10).

[Environment setup](../Environment_Setup.md) · [Dataset card](../Dataset_Card.md) · [Architecture](../LexiFAR_Architecture.md) · [Training and evaluation](../LexiFAR_Training.md)
