import contextlib
from dataclasses import replace
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from academic_rewriter.joint_words import word_replacements
from academic_rewriter.lexical import LexicalEdit
from academic_rewriter.rewrite import (_context_gain, _weak_positions, context_error, generate_predictions, load_checkpoint,
                                       resolve_rewrite_level, resolve_span_retry, rewrite_neural, select_edits,
                                       span_fact_error, span_quality_error)
from academic_rewriter.run import _prepare_batch, build_subword_tokenizer, parser, read_rows, rewrite_batches, run, validation_rank
from academic_rewriter.six_layer import SixLayerConfig, SixLayerRewriter, SourceCopyHead
from academic_rewriter.span_edits import (EditProgramDecoder, _CLOSE_COPIED_SPAN, apply_edit_program,
                                          constrained_edit_loss, edit_labels, encode_edit_program, exact_edit_metrics,
                                          span_boundary_anchors, span_copy_negatives, span_payload_copy_mask,
                                          span_payload_weights, rewrite_level_id, context_weights,
                                          boundary_and_deletion_loss)
from academic_rewriter.test import (evaluation_output_path, parser as evaluation_parser, run as evaluate_checkpoint,
                                    sentence_metrics)


WORDS = [dict(source='We get access.', target='We gain access.', synthetic=True, split='train')]


def config_for(tokenizer, *, span_edits=True, span_boundary_pointer=False, span_conditioned_payload=False):
    return SixLayerConfig(vocab_size=len(tokenizer) + (25 if span_edits else 0), d_model=16,
                          attention_heads=2, ffn_dim=32, dropout=0., max_positions=50,
                          depth='joint', prediction_stages=4, fuse_stage_outputs=True,
                          source_copy=True, contextual_edits=True, candidate_guidance=True,
                          span_edits=span_edits, span_boundary_pointer=span_boundary_pointer,
                          span_conditioned_payload=span_conditioned_payload,
                          word_replacements=word_replacements(WORDS))


class SpanEditTests(unittest.TestCase):
    def test_location_uses_original_word_offsets_and_ignores_special_tokens(self):
        source = 'We get results.'
        offsets = [(0, 0), (0, 2), (2, 4), (4, 6), (6, 15), (0, 0)]
        weak = _weak_positions(source, offsets, [0., .6, .2, .1, .4, 0.])
        self.assertEqual(weak, {(3, 6)})
        row = dict(fallback=None, edits=[dict(start=2, end=6, source=' get', target=' obtain')])
        result = select_edits(source, row, self.fail, weak)
        self.assertEqual(result['rejected_edits'][0]['reason'], 'weak_edit_position')
        self.assertFalse(_weak_positions(source, offsets, [0., .6, .4, .1, .4, 0.]))

    def test_selective_keeps_independent_typography_and_preserves_raw_metrics(self):
        source = 'A tweet uses fully-connected layers.'
        reference = 'A tweet uses fully connected layers.'
        raw = 'A twent to uses fully connected layers.'
        row = dict(source=source, reference=reference, prediction=raw, guarded_prediction=raw, fallback=None,
                   edits=[dict(start=1, end=7, source=' tweet', target=' twent to'),
                          dict(start=12, end=28, source=' fully-connected', target=' fully connected')],
                   generation_limit_reached=False, input_truncated=False, target_truncated=False)
        row.update(select_edits(source, row, self.fail))
        self.assertEqual(row['selective_prediction'], reference)
        self.assertEqual(row['rejected_edits'][0]['reason'], 'unanchored_phrase')
        metrics = sentence_metrics([row], 'deep', 0.)
        self.assertEqual(metrics['guarded_rewrite']['exact_edits']['extra'], 1)
        self.assertEqual(metrics['selective_rewrite']['exact_edits']['extra'], 0)
        self.assertEqual(metrics['selective_rewrite']['accepted_count'], 1)
        args = evaluation_parser().parse_args(['--checkpoint', 'tmp', '--selective-edits'])
        self.assertEqual(evaluation_output_path(args).name, 'test-192-selective')

    def test_selective_deletion_and_grammar_checks_precede_scoring(self):
        for source, old, new in [('We collect data.', ' collect', ''), ('We collect data.', ' collect', ' /'),
                                 ('A promising extension of X.', ' extension', ' the'),
                                 ('Results for 32 cases.', ' 32', ' 12'), ('It may work.', ' may', ' must'),
                                 ('We use data.', ' data.', ' the of')]:
            i = source.index(old)
            row = dict(fallback=None, edits=[dict(start=i, end=i + len(old), source=old, target=new)])
            self.assertEqual(select_edits(source, row, self.fail)['selective_prediction'], source)
        row = dict(fallback=None, edits=[dict(start=6, end=10, source=' the', target='')])
        source = 'We use the models.'
        self.assertEqual(select_edits(source, row, lambda *_: 1.)['selective_prediction'], 'We use models.')
        for gain in (None, 0., -1.):
            self.assertEqual(select_edits(source, row, lambda *_: gain)['selective_prediction'], source)
        row['fallback'] = 'no_end_token'
        self.assertEqual(select_edits(source, row, self.fail)['accepted_edits'], [])

    def test_selective_rechecks_combination_and_adjusts_offsets(self):
        source = 'We get models.'
        row = dict(fallback=None, edits=[dict(start=2, end=6, source=' get', target=' obtain'),
                                        dict(start=6, end=6, source='', target=' the')])
        positions = []
        def score(before, after, start, old, new):
            positions.append(start)
            return 1.
        self.assertEqual(select_edits(source, row, score)['selective_prediction'], 'We obtain the models.')
        self.assertEqual(positions, [2, 9])
        row['edits'][0]['target'] = ' the'
        self.assertEqual(select_edits(source, row, score)['rejected_edits'][0]['reason'], 'lost_content')
        row['edits'][0].update(source=' the', target=' a')
        result = select_edits('We the models.', row, score)
        self.assertEqual(result['rejected_edits'][0]['reason'], 'broken_word_context')

    def test_context_gain_uses_p3_with_unequal_lengths_and_eos(self):
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer = build_subword_tokenizer(WORDS, Path(tmp))
            config = replace(config_for(tokenizer, span_boundary_pointer=True, span_conditioned_payload=True),
                             span_copy_contrast=True, span_localization=True, rewrite_control=True, edit_context=True)
            model = SixLayerRewriter(config).eval()
            source = 'We test a'
            ids = tokenizer(source, return_tensors='pt')['input_ids'][0]
            with torch.no_grad():
                gain = _context_gain(model, tokenizer, ids, None, source, 'We test', 7, 2, 0)
                reverse = _context_gain(model, tokenizer, ids, None, 'We test', source, 7, 0, 2)
            self.assertTrue(math.isfinite(gain))
            self.assertAlmostEqual(gain, -reverse, places=5)

    def test_edit_context_catches_new_gaps_without_banning_original_terms(self):
        for source, revised in [('More in text than here.', 'More in the than here.'),
                                ('A promising extension of X.', 'A promising of X.'),
                                ('Models of words by Smith.', 'Models of by Smith.'),
                                ('We use the model.', 'We use the.')]:
            self.assertEqual(context_error(source, revised), 'broken_word_context')
        self.assertIsNone(context_error('See the table.', 'See a table of results.'))
        self.assertIsNone(context_error('Labels of by type.', 'New labels of by type.'))
        self.assertIsNone(context_error('Use x / y.', 'Use x and y.'))
        self.assertEqual(context_error('We use data.', 'We ✓ data.'), 'introduced_artifact')

    def test_context_weights_cover_right_neighbor_and_final_deletion(self):
        rows = [dict(source='A B C', target='A D C'), dict(source='A B C', target='A C'),
                dict(source='A B C', target='A B')]
        encoding = dict(input_ids=torch.tensor([[1, 4, 5, 6, 2], [1, 4, 6, 2, 0], [1, 4, 5, 2, 0]]),
                        attention_mask=torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0], [1, 1, 1, 1, 0]]),
                        offset_mapping=torch.tensor([[(0, 0), (0, 1), (2, 3), (4, 5), (0, 0)],
                                                     [(0, 0), (0, 1), (2, 3), (0, 0), (0, 0)],
                                                     [(0, 0), (0, 1), (2, 3), (0, 0), (0, 0)]]))
        self.assertEqual(context_weights(rows, encoding, 2).tolist(),
                         [[1, 1, 2, 2, 1], [1, 1, 2, 1, 0], [1, 1, 1, 2, 0]])

    def test_boundary_and_deletion_gradients_include_subsequent_starts(self):
        config = config_for(range(8))
        base = config.text_vocab_size
        scores = torch.zeros(4, config.vocab_size, requires_grad=True)
        # First start, stop, deletion followed by a new start, replacement.
        gold = torch.tensor([base, base + 1, base + 2, 4])
        mask = torch.tensor([False, False, True, True])
        loss = boundary_and_deletion_loss(scores, gold, mask, config)
        loss.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertLess(scores.grad[2, base + 2], 0.)
        self.assertLess(scores.grad[2, 2], 0.)
        self.assertGreater(scores.grad[3, 2], 0.)
        self.assertEqual(boundary_and_deletion_loss(scores[:1], torch.tensor([2]), mask[:1], config).item(), 0.)

    def test_deletion_requires_support_at_the_first_payload_step_only(self):
        config = replace(config_for(range(8), span_boundary_pointer=True, span_conditioned_payload=True),
                         span_copy_contrast=True, span_localization=True, rewrite_control=True, edit_context=True)
        base = config.text_vocab_size
        decoder = EditProgramDecoder(config, [2, 2, 2], 'cpu')
        for boundaries in ([base] * 3, [base + 1, base + 1, base]):
            logits = torch.full((3, config.vocab_size), -100.)
            logits[torch.arange(3), boundaries] = 0.
            decoder.choose(logits, first=False, remaining=8)
        logits = torch.full_like(logits, -100.)
        logits[:, 2] = 0.
        logits[:, 4:6] = torch.tensor([-.3, -.4])
        logits[1, 2] = 3.
        self.assertEqual(decoder.choose(logits, first=False, remaining=5).tolist(), [4, 2, 4])
        self.assertEqual(decoder.choose(logits, first=False, remaining=4).tolist(), [2, 2, 2])

    def test_range_selection_separates_localization_from_payload_and_deletion(self):
        scores = exact_edit_metrics([('We get data.', 'We obtain data.', 'We use data.'),
                                     ('We also test.', 'We test.', 'We test.')], detailed=True)
        self.assertEqual(scores['range_f05'], 1.)
        self.assertEqual(scores['f05'], .5)
        self.assertEqual(scores['deletions'], dict(matched=1, extra=0, missed=0))
        baseline = dict(validation_cross_entropy=1., guarded_exact_edits=scores, selection_range_f05=.4)
        self.assertLess(validation_rank(dict(baseline, selection_range_f05=.6)), validation_rank(baseline))

    def test_rewrite_training_levels_and_balanced_sampling(self):
        self.assertEqual(rewrite_level_id('Pre-trained model.', 'Pretrained MODEL!'), 0)
        self.assertEqual(rewrite_level_id('We often test.', 'We test.'), 0)
        self.assertEqual(rewrite_level_id('We get data.', 'We obtain data.'), 1)
        self.assertEqual(rewrite_level_id('We get data.', 'We collect samples.'), 2)
        groups = [[0, 3], [1], [2, 5]]
        batches = rewrite_batches(groups, 4, 42)
        first = [next(batches) for _ in range(3)]
        self.assertEqual(sorted(i % 3 for batch in first for i in batch), [0] * 4 + [1] * 4 + [2] * 4)
        self.assertEqual(first[0], next(rewrite_batches(groups, 4, 42)))
        self.assertEqual(groups, [[0, 3], [1], [2, 5]])

    def test_control_ranks_gold_against_retention_even_with_a_distractor(self):
        config = replace(config_for(range(8), span_boundary_pointer=True, span_conditioned_payload=True),
                         span_copy_contrast=True, span_localization=True, rewrite_control=True)
        prefix = torch.tensor([[config.bos_token_id]])
        gold = torch.tensor([[config.text_vocab_size]])
        counts = torch.tensor([2])
        for distractor in (0., 6.):
            logits = torch.zeros(1, 1, config.vocab_size)
            logits[0, 0, config.text_vocab_size + 1] = distractor
            logits.requires_grad_()
            plain = constrained_edit_loss(logits, prefix, gold, counts, config)
            ranked = constrained_edit_loss(logits, prefix, gold, counts, config,
                                           copy_negatives=torch.full_like(gold, config.eos_token_id))
            penalty = ranked - plain
            self.assertAlmostEqual(penalty.item(), .5 * math.log(2), places=5)
            penalty.backward()
            self.assertGreater(logits.grad[0, 0, config.eos_token_id].item(), 0)
            self.assertLess(logits.grad[0, 0, config.text_vocab_size].item(), 0)
            self.assertEqual(logits.grad[0, 0, config.text_vocab_size + 1].item(), 0)

    def test_rewrite_control_learns_only_from_training_levels(self):
        rows = [dict(source='We get data.', target=target)
                for target in ('We get data!', 'We obtain data.', 'We collect samples.')]
        with tempfile.TemporaryDirectory() as directory:
            tokenizer = build_subword_tokenizer(rows, directory)
        parent = replace(config_for(tokenizer, span_boundary_pointer=True, span_conditioned_payload=True),
                         span_copy_contrast=True, span_localization=True)
        config = replace(parent, rewrite_control=True)
        self.assertFalse(resolve_span_retry(config, None))
        self.assertEqual(resolve_rewrite_level(config, None), 'lexical')
        with self.assertRaises(ValueError):
            resolve_rewrite_level(parent, 'extended')
        inputs, _ = _prepare_batch(rows, tokenizer, 'cpu', 24, model_config=config, supervise_edits=True)
        self.assertEqual(inputs['rewrite_ids'].tolist(), [0, 1, 2])
        self.assertEqual(inputs['edit_copy_negatives'][:, 1].tolist(), [-100, 2, 2])
        held_out, _ = _prepare_batch(rows, tokenizer, 'cpu', 24, model_config=config)
        self.assertNotIn('rewrite_ids', held_out)
        self.assertNotIn('edit_copy_negatives', held_out)
        model = SixLayerRewriter(config).eval()
        self.assertEqual(torch.count_nonzero(model.rewrite_embeddings).item(), 0)
        model.sequence_losses(**inputs)['deep'].backward()
        grad = model.rewrite_embeddings.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertTrue(grad.abs().sum(1).gt(0).all())
        with torch.no_grad():
            model.rewrite_embeddings.normal_(std=.1)
            implicit = model(**held_out).logits
            explicit = model(**held_out, rewrite_ids=torch.ones(3, dtype=torch.long)).logits
            torch.testing.assert_close(implicit, explicit)
            varied = model(**held_out, rewrite_ids=inputs['rewrite_ids']).logits
            width = inputs['input_ids'].size(1)
            torch.testing.assert_close(implicit[:, :width], varied[:, :width])
            self.assertFalse(torch.allclose(implicit[0, width], varied[0, width]))

    def test_retry_defaults_only_for_localized_sentence_inference(self):
        old = config_for(range(8), span_boundary_pointer=True, span_conditioned_payload=True)
        localized = replace(old, span_copy_contrast=True, span_localization=True)
        self.assertTrue(resolve_span_retry(localized, None))
        self.assertFalse(resolve_span_retry(localized, False))
        self.assertFalse(resolve_span_retry(localized, None, aggregate=True))
        self.assertFalse(resolve_span_retry(localized, None, shallow=True))
        self.assertFalse(resolve_span_retry(old, None))
        self.assertTrue(resolve_span_retry(old, True))
        with self.assertRaises(ValueError):
            resolve_span_retry(localized, True, aggregate=True)
        with self.assertRaises(ValueError):
            resolve_span_retry(config_for(range(8), span_edits=False), True)

    def test_upgrade_localized_parent_and_evaluate_at_fixed_level(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent, output = root/'parent', root/'controlled'
            parent.mkdir()
            rows = [dict(id=str(i), source='We get data.', target=target)
                    for i, target in enumerate(('We get data!', 'We obtain data.', 'We collect samples.'))]
            (root/'train.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf8')
            (root/'validation.jsonl').write_text(json.dumps(rows[0])+'\n', encoding='utf8')
            words = root/'words.jsonl'
            words.write_text(json.dumps(WORDS[0])+'\n', encoding='utf8')
            tokenizer = build_subword_tokenizer(rows + WORDS, parent/'tokenizer')
            config = replace(config_for(tokenizer, span_boundary_pointer=True, span_conditioned_payload=True),
                             span_copy_contrast=True, span_localization=True)
            config.save(parent/'six_layer_config.json')
            torch.save(SixLayerRewriter(config).state_dict(), parent/'weights.pt')
            (parent/'result.json').write_text('{"model":"six_layer"}', encoding='utf8')
            args = parser().parse_args(['--data', str(root), '--output', str(output), '--word-data', str(words),
                                        '--init-checkpoint', str(parent), '--device', 'cpu', '--max-length', '24',
                                        '--steps', '1', '--batch-size', '3', '--checkpoint-selection', 'final',
                                        '--sampling', 'rewrite-balanced', '--rewrite-control'])
            with contextlib.redirect_stdout(io.StringIO()):
                result = run(args)
                metrics = evaluate_checkpoint(evaluation_parser().parse_args([
                    '--data', str(root), '--checkpoint', str(output), '--split', 'validation',
                    '--device', 'cpu', '--max-new-tokens', '26', '--rewrite-level', 'extended']))
            saved, _, _ = load_checkpoint(output, 'cpu')
            self.assertTrue(saved.config.rewrite_control)
            self.assertGreater(saved.rewrite_embeddings.abs().sum().item(), 0)
            self.assertEqual(result['rewrite_training_counts'], dict(minimal=1, lexical=1, extended=1))
            self.assertEqual(result['selected_rewrite_validation']['level'], 'lexical')
            self.assertFalse(metrics['span_retry'])
            self.assertEqual(metrics['rewrite_level'], 'extended')
            evaluated, = read_rows(output/'evaluation'/'validation-26-extended'/'predictions.jsonl')
            single = rewrite_neural(rows[0]['source'], None, output, 'cpu', rewrite_level='extended')
            self.assertEqual(single['prediction'], evaluated['guarded_prediction'])

            trial = root/'context'
            args = parser().parse_args(['--data', str(root), '--output', str(trial), '--word-data', str(words),
                                        '--init-checkpoint', str(output), '--device', 'cpu', '--max-length', '24',
                                        '--steps', '1', '--batch-size', '3', '--checkpoint-selection', 'best-range-f05',
                                        '--sampling', 'rewrite-balanced', '--edit-context'])
            with contextlib.redirect_stdout(io.StringIO()):
                result = run(args)
            self.assertEqual(result['selected_rewrite_validation']['level'], 'extended')
            self.assertIn('range_f05', result['selected_guarded_exact_edits'])
            saved, _, _ = load_checkpoint(trial, 'cpu')
            self.assertTrue(saved.config.edit_context)
            self.assertEqual(resolve_rewrite_level(saved.config, None), 'extended')

    def test_ranked_starts_filter_weak_illegal_and_unaffordable_boundaries(self):
        config = config_for(range(8))
        base, eos = config.text_vocab_size, config.eos_token_id
        logits = torch.full((5, config.vocab_size), -100.)
        logits[:, eos] = 0.
        logits[:, base:base + 3] = torch.tensor([-.5, -.5, -4.])
        logits[:, base + 3] = 10.  # Outside the source.
        logits[3, eos] = 5.
        decoder = EditProgramDecoder(config, [2, 2, 2, 2, 1], 'cpu')
        token = decoder.choose(logits, first=False, remaining=8, start_rank=torch.tensor([0, 1, 2, 0, 2]))
        self.assertEqual(token.tolist(), [base, base + 1, eos, eos, eos])
        self.assertEqual(decoder.await_stop.tolist(), [True, True, False, False, False])
        short = EditProgramDecoder(config, [2] * 5, 'cpu')
        token = short.choose(logits, first=False, remaining=2, start_rank=torch.tensor([0] * 5))
        self.assertEqual(token.tolist(), [eos] * 5)

    def test_retries_select_first_guarded_word_change_and_preserve_greedy_comparison(self):
        source = 'We may get results.'
        revised = 'We may obtain results.'
        surface = 'We may get results!'
        with tempfile.TemporaryDirectory() as directory:
            tokenizer = build_subword_tokenizer([dict(source=source, target=revised)], Path(directory))
            config = config_for(tokenizer)
            bos, eos = config.bos_token_id, config.eos_token_id

            def program(text):
                return [bos, *encode_edit_program(source, text, tokenizer, config, 24)]

            def padded(rows):
                width = max(map(len, rows))
                return torch.tensor([ids + [config.pad_token_id] * (width - len(ids)) for ids in rows])

            copied = [bos, bos, config.text_vocab_size, config.text_vocab_size + 1,
                      *tokenizer.encode('We', add_special_tokens=False), eos]
            def generate(**kwargs):
                if kwargs['span_start_rank'] is None:
                    return padded([program(source), program(revised), copied, program(surface)])
                self.assertEqual(kwargs['span_start_rank'].tolist(), [0, 1, 2, 1, 2, 3, 1, 2, 3])
                self.assertEqual(kwargs['word_guidance'].tolist(), [0, 0, 0, 2, 2, 2, 3, 3, 3])
                self.assertNotIn('labels', kwargs)
                return padded([program('We may get 2 results.'), program(revised), program('We may gain results.'),
                               program(surface), program('We get results.'), program('We may get.'),
                               program('We may not get results.'), program('We must get results.'), program(revised)])

            model = SimpleNamespace(config=config, generate=generate)
            sources = [source] * 4
            inputs = tokenizer(sources, return_tensors='pt')
            inputs.update(word_guidance=torch.arange(4), labels=torch.ones(4))
            results = generate_predictions(model, tokenizer, sources, inputs, 24, span_retry=True)
            rows = [row for row, _ in results]
            self.assertEqual([r['guarded_prediction'] for r in rows], [revised, revised, source, revised])
            self.assertEqual([r['retry_start_rank'] for r in rows], [2, None, None, 4])
            self.assertEqual([r['greedy_edit_status'] for r in rows], ['retain', 'edited', 'noop_edit', 'edited'])
            self.assertEqual(results[0][1][:len(program(revised))], program(revised))
            for row in rows:
                row.update(source=source, reference=revised, generation_limit_reached=False,
                           input_truncated=False, target_truncated=False)
            metrics = sentence_metrics(rows, 'deep', 1.)
            self.assertEqual(metrics['retry_selected_count'], 2)
            self.assertEqual(metrics['greedy_guarded']['copy_rate'], .5)
            self.assertEqual(metrics['greedy_guarded']['alphanumeric_copy_rate'], .75)
            self.assertEqual(metrics['guarded_rewrite']['alphanumeric_copy_rate'], .25)

    def test_exact_edits_score_payload_and_location_per_sentence(self):
        source = 'We get results.'
        target = 'We obtain results.'
        triples = [(source, target, 'We report results.'), (source, target, target),
                   ('We test.', 'We also test.', 'We also test.'),
                   ('We also test.', 'We test.', 'We test.')]
        scores = exact_edit_metrics(triples)
        self.assertEqual(scores, dict(matched_starts=4, matched_ranges=4, matched=3, missed=1, extra=1,
                                      precision=.75, recall=.75, f05=.75))
        wrong_stop = exact_edit_metrics([('We get results.', 'We obtain results.', 'We obtain data.')])
        self.assertEqual((wrong_stop['matched_starts'], wrong_stop['matched_ranges'], wrong_stop['matched']),
                         (1, 0, 0))
        self.assertEqual(exact_edit_metrics([(source, target, source)])['f05'], 0.)
        self.assertEqual(exact_edit_metrics([(source, source, source)])['f05'], 0.)
        self.assertAlmostEqual(exact_edit_metrics([(source, target, target), (source, source, target)])['f05'],
                               5 / 9)

    def test_guarded_and_raw_edit_metrics_are_separate(self):
        row = dict(source='We get results.', reference='We obtain results.', prediction='We obtain results.',
                   guarded_prediction='We get results.', fallback='example', edit_status='edited',
                   edits=[dict(source='get', target='obtain')], generation_limit_reached=False,
                   input_truncated=False, target_truncated=False)
        scores = sentence_metrics([row], 'deep', 1.)
        self.assertEqual(scores['exact_edits']['f05'], 1.)
        self.assertEqual(scores['guarded_rewrite']['exact_edits']['f05'], 0.)

    def test_validation_rank_prefers_edits_then_ce_and_keeps_step_zero_eligible(self):
        def entry(step, ce, f05):
            return dict(step=step, validation_cross_entropy=ce, guarded_exact_edits=dict(f05=f05))

        initial = entry(0, 2., .1)
        better = entry(100, 3., .2)
        self.assertIs(min([initial, better, entry(200, 4., .2)], key=validation_rank), better)
        self.assertIs(min([initial, entry(100, 2., .1)], key=validation_rank), initial)
        self.assertLess(validation_rank(dict(validation_cross_entropy=2.)),
                        validation_rank(dict(validation_cross_entropy=3.)))

    def test_payload_weight_preserves_control_and_padding_weights(self):
        config = SixLayerConfig(vocab_size=13, d_model=16, max_positions=10, depth='joint',
                                prediction_stages=4, fuse_stage_outputs=True, span_edits=True,
                                word_replacements=word_replacements(WORDS))
        base = config.text_vocab_size
        labels = torch.tensor([[1, base, base + 1, 4, 2], [1, 2, -100, -100, -100]])
        expected = torch.tensor([[1., 1., 1., 2., 1.], [1., 1., 0., 0., 0.]])
        torch.testing.assert_close(span_payload_weights(labels, config, 2.), expected)

    def test_copy_scale_transfers_pointer_probability_to_vocabulary(self):
        config = SixLayerConfig(vocab_size=8, d_model=16)
        copy = SourceCopyHead(config)
        features = torch.zeros(1, 1, config.d_model)
        logits = torch.zeros(1, 1, config.vocab_size)
        tokens = torch.tensor([[4]])
        allowed = torch.ones(1, 1, 1, dtype=torch.bool)
        with torch.no_grad():
            copy.gate.bias.zero_()
            for scale in (1., .5, 0.):
                expected = torch.full_like(logits, (1. - .5 * scale) / config.vocab_size)
                expected[..., 4] += .5 * scale
                actual = copy(features, logits, features, tokens, allowed, copy_scale=scale).exp()
                torch.testing.assert_close(actual, expected)

    def test_local_payload_copy_preserves_only_the_in_range_mass(self):
        config = SixLayerConfig(vocab_size=8, d_model=16)
        copy = SourceCopyHead(config)
        features = torch.zeros(3, 1, config.d_model)
        keys = torch.zeros(3, 5, config.d_model)
        logits = torch.zeros(3, 1, config.vocab_size)
        tokens = torch.tensor([[1, 4, 5, 6, 2]]).expand(3, -1)
        anchors = torch.tensor([[1, 3, 4]]).expand(3, -1)
        allowed = copy.copyable(tokens, torch.ones_like(tokens), None)[:, None, :]
        ranges = torch.tensor([[0, 1], [1, 2], [1, 1]])
        mask = span_payload_copy_mask(anchors, ranges, tokens.size(1))
        self.assertEqual(mask[:, 0].tolist(), [[False, True, False, False, False],
                                               [False, False, True, True, False],
                                               [False, False, False, False, False]])
        with torch.no_grad():
            copy.gate.bias.zero_()
            for scale in (1., .5, 0.):
                pointer_mass = .5 * scale / 3
                expected = torch.tensor([1 - pointer_mass, 1 - 2 * pointer_mass, 1.])
                expected = expected[:, None, None].expand_as(logits).clone() / config.vocab_size
                expected[0, 0, 4] += pointer_mass
                expected[1, 0, 5:7] += pointer_mass
                actual = copy(features, logits, keys, tokens, allowed, copy_scale=scale,
                              payload_copy_mask=mask).exp()
                torch.testing.assert_close(actual, expected)

    def test_reports_a_copied_edit_separately_from_retain(self):
        source = 'Keep this phrase.'
        with tempfile.TemporaryDirectory() as directory:
            tokenizer = build_subword_tokenizer([dict(source=source, target=source)], Path(directory))
            config = config_for(tokenizer)
            base, bos, eos = config.text_vocab_size, config.bos_token_id, config.eos_token_id
            payload = tokenizer.encode('Keep', add_special_tokens=False)
            copied_edit = [bos, bos, base, base + 1, *payload, eos]
            target = 'Keep no phrase.'
            guarded_edit = [bos, *encode_edit_program(source, target, tokenizer, config, 24)]
            repetition = 'Keep this phrase phrase.'
            repeated_edit = [bos, *encode_edit_program(source, repetition, tokenizer, config, 24)]
            programs = [[bos, bos, eos], copied_edit, guarded_edit, repeated_edit]
            width = max(map(len, programs))
            sequences = torch.tensor([ids + [config.pad_token_id] * (width - len(ids)) for ids in programs])
            model = SimpleNamespace(config=config, generate=lambda **kwargs: sequences)
            sources = [source] * len(programs)
            inputs = tokenizer(sources, return_tensors='pt')
            results = generate_predictions(model, tokenizer, sources, inputs, 24)
            self.assertEqual([row['prediction'] for row, _ in results], [source, source, target, repetition])
            self.assertEqual([row['guarded_prediction'] for row, _ in results], sources)
            self.assertEqual([row['edit_status'] for row, _ in results], ['retain', 'noop_edit', 'edited', 'edited'])
            self.assertEqual([row['fallback'] for row, _ in results],
                             [None, None, 'changed_negation', 'new_word_repetition'])
            self.assertEqual(results[1][0]['copied_spans'], [dict(start=0, end=4)])
            self.assertFalse(results[0][0]['copied_spans'])
            self.assertEqual(results[-1][0]['quality_error'], 'new_word_repetition')
            self.assertIsNone(results[-1][0]['fact_error'])

    def test_scores_final_edit_positions_against_the_reference(self):
        row = dict(source='We get access to those datasets.', reference='We gain access to the datasets.',
                   prediction='We gain access to those samples.', edit_status='edited',
                   edits=[dict(source='get', target='gain'), dict(source='datasets', target='samples')],
                   generation_limit_reached=False, input_truncated=False, target_truncated=False)
        scores = sentence_metrics([row], 'deep', 1.)['source_edit_positions']
        self.assertEqual(scores, dict(matched=1, missed=1, extra=1, precision=.5, recall=.5))

    def test_identifies_protected_changes_in_raw_edits(self):
        cases = [
            ('The method uses 12 samples.', 'The method uses 13 samples.', 'changed_numbers'),
            ('We evaluate seven architectures.', 'We evaluate diverse architectures.', 'changed_number_words'),
            ('This approach is upto 12 times faster than the baseline.',
             'This approach is up to 12 optimal for the baseline.', 'changed_numeric_comparison'),
            ('Bio-T5 extracts the annotations.', 'The model extracts the annotations.', 'changed_technical_identifier'),
            ('Under 30 words.', 'Under 30-energy words.', 'changed_technical_identifier'),
            ('Use QUEST++ here.', 'Use QUEST+ here.', 'changed_technical_identifier'),
            ('We use C++.', 'We employ C++.', None),
            ('We use the image features.', 'We use the VQA image features.', 'changed_technical_identifier'),
            ('We cite Chen et al. (2009).', 'We cite Li et al. (2009).', 'changed_citation'),
            ('We use a non projective parse.', 'We use a projective parse.', 'changed_negated_term'),
            ('We use a non projective parse.', 'We use a non-projective parse.', None),
            ('We use a non-projective parse.', 'We use a nonprojective parse.', None),
            ('The work of Chen and Li (2009) applies.', 'The work of Chen & Li (2009) applies.', None),
            ('This approach is upto 12 times faster than the baseline.',
             'This method is up to 12 times faster than the baseline.', None),
            ("The model doesn't improve accuracy.", 'The model does not improve accuracy.', None),
            ('We use a corpus this kind.', 'We use a corpus of this kind.', None),
        ]
        for source, candidate, expected in cases:
            with self.subTest(source=source, candidate=candidate):
                self.assertEqual(span_fact_error(source, candidate), expected)

    def test_surface_guard_preserves_existing_text_and_blocks_new_corruption(self):
        cases = [
            ('We study parsing.', 'We study (parsing.', [], 'unbalanced_delimiters'),
            ('The label is "data".', 'The label is "\ufffddata".', [], 'introduced_replacement_character'),
            ('We use Levenshtein distance.', 'We use Levenshte in distance.',
             [LexicalEdit(6, 18, ' Levenshtein', ' Levenshte in')], 'split_capitalized_word'),
            ('The data suggests that that example matters.', 'The data suggest that that example matters.', [], None),
            ('The code uses [an open marker.', 'The code uses an open marker.', [], None),
            ('We analyze templates.', 'We analyze template-based examples.', [], None),
        ]
        for source, candidate, edits, expected in cases:
            with self.subTest(candidate=candidate):
                self.assertEqual(span_quality_error(source, candidate, edits), expected)

    def test_edit_targets_round_trip_with_literal_kept_text(self):
        source = '  We use a corpus this kind to describe  physical appearance.\n'
        target = '  We employ a corpus of this kind to describe  physical appearance.\n'
        with tempfile.TemporaryDirectory() as directory:
            tokenizer = build_subword_tokenizer([dict(source=source, target=target)], Path(directory))
            config = config_for(tokenizer)
            tokens = encode_edit_program(source, target, tokenizer, config, max_length=24)
            prediction, edits = apply_edit_program(source, tokens, tokenizer, config)
            self.assertEqual(prediction, target)
            self.assertEqual([(edit.source, edit.target) for edit in edits], [(' use', ' employ'), ('', ' of')])
            self.assertEqual(edits[1].start, source.index(' this'))
            self.assertTrue(prediction.endswith('  physical appearance.\n'))
            deletion = target.replace(' this kind', '')
            tokens = encode_edit_program(target, deletion, tokenizer, config, max_length=24)
            self.assertEqual(apply_edit_program(target, tokens, tokenizer, config)[0], deletion)
            no_edits = [config.bos_token_id, config.eos_token_id, config.pad_token_id]
            self.assertEqual(apply_edit_program(source, no_edits, tokenizer, config), (source, []))

    def test_invalid_ranges_and_joined_words_fail_atomically(self):
        source = 'Keep this phrase.'
        with tempfile.TemporaryDirectory() as directory:
            tokenizer = build_subword_tokenizer([dict(source=source, target=source)], Path(directory))
            config = config_for(tokenizer)
            base, bos, eos = config.text_vocab_size, config.bos_token_id, config.eos_token_id
            payload = tokenizer.encode('splice', add_special_tokens=False)
            invalid = [([bos, base + 1, base + 2], 'Incomplete edit program'),
                       ([bos, base + 1, eos], 'Incomplete edit range'),
                       ([bos, base + 1, base + 8, eos], 'exceed the source'),
                       ([bos, base, base + 2, base + 1, base + 2, eos], 'overlap'),
                       ([bos, base + 1, base + 1, base + 1, base + 2, eos], 'overlap'),
                       ([bos, base + 1, base + 2, *payload, eos], 'join text'),
                       ([bos, base, base, *payload, eos], 'join text')]
            for tokens, reason in invalid:
                with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                    apply_edit_program(source, tokens, tokenizer, config)

    def test_decoder_masks_out_of_order_positions_and_retains_eos(self):
        config = SixLayerConfig(vocab_size=13, d_model=16, max_positions=10, depth='joint',
                                prediction_stages=4, fuse_stage_outputs=True, span_edits=True,
                                word_replacements=word_replacements(WORDS))
        decoder = EditProgramDecoder(config, [2, 1], 'cpu', special_ids=[3])
        base = config.text_vocab_size

        def choose(first_choices, second_choices, *, first=False, remaining=8):
            logits = torch.full((2, config.vocab_size), -1.)
            for row, preferences in enumerate((first_choices, second_choices)):
                for score, token in enumerate(reversed(preferences)):
                    logits[row, token] = score
            return decoder.choose(logits, first=first, remaining=remaining).tolist()

        self.assertEqual(choose([4], [4], first=True), [1, 1])
        self.assertEqual(choose([4, base + 1], [base + 3, base]), [base + 1, base])
        self.assertEqual(decoder.payload_ranges().tolist(), [[-1, -1], [-1, -1]])
        self.assertEqual(choose([base, 2, base + 2], [2, base]), [base + 2, base])
        self.assertEqual(decoder.payload_ranges().tolist(), [[1, 2], [0, 0]])
        self.assertEqual(choose([3, base + 1, 4], [2, base, 5]), [4, 5])
        self.assertEqual(choose([base + 2, 2], [base + 1, 2], remaining=2), [2, 2])

    def test_constrained_loss_excludes_forced_bos_and_empty_insertions(self):
        config = SixLayerConfig(vocab_size=13, d_model=16, max_positions=10, depth='joint',
                                prediction_stages=4, fuse_stage_outputs=True, span_edits=True,
                                word_replacements=word_replacements(WORDS))
        boundary = config.text_vocab_size + 1
        prefix = torch.tensor([[1, 4, 5, 2, 1, boundary, boundary, 4]])
        targets = torch.tensor([[-100, -100, -100, 1, boundary, boundary, 4, 2]])
        logits = torch.zeros(1, prefix.size(1), config.vocab_size, requires_grad=True)
        loss = constrained_edit_loss(logits, prefix, targets, torch.tensor([2]), config, special_ids=[3])
        self.assertTrue(torch.isfinite(loss))
        # Start-edit, insertion-stop, mandatory text, and end-program are distinct decisions.
        action_loss = (math.log(4 / 3) + math.log(2) + math.log(6)) / 4
        with torch.no_grad():
            combined = constrained_edit_loss(logits, prefix, targets, torch.tensor([2]), config,
                                             special_ids=[3], action_weight=.25)
        torch.testing.assert_close(combined, loss.detach() + .25 * action_loss)
        loss.backward()
        self.assertEqual(logits.grad[0, 3].abs().sum().item(), 0.)  # Forced BOS.
        self.assertEqual(logits.grad[0, 6, 2:4].abs().sum().item(), 0.)  # EOS and UNK inside an empty insertion.
        self.assertLess(logits.grad[0, 6, 4].item(), 0.)
        self.assertLess(logits.grad[0, 7, 2].item(), 0.)

    def test_opening_decision_aggregates_edit_starts_and_can_keep_the_source(self):
        config = SixLayerConfig(vocab_size=13, d_model=16, max_positions=10, depth='joint',
                                prediction_stages=4, fuse_stage_outputs=True, span_edits=True,
                                word_replacements=word_replacements(WORDS))
        decoder = EditProgramDecoder(config, [2, 2], 'cpu')
        base = config.text_vocab_size
        logits = torch.full((2, config.vocab_size), -100.)
        logits[:, config.eos_token_id] = 0.
        logits[0, base:base + 3] = -.5
        logits[1, base:base + 3] = -2.
        self.assertEqual(decoder.choose(logits, first=False, remaining=10).tolist(),
                         [config.eos_token_id, config.eos_token_id])
        self.assertEqual(decoder.choose(logits, first=False, remaining=10, aggregate_start=True).tolist(),
                         [base, config.eos_token_id])

    def test_localization_extra_loss_distinguishes_starts_but_keeps_retain_target(self):
        config = replace(config_for(range(8), span_boundary_pointer=True, span_conditioned_payload=True),
                         span_copy_contrast=True)
        prefix = torch.tensor([[config.bos_token_id]])
        scores = torch.zeros(1, 1, config.vocab_size)
        counts = torch.tensor([2])
        def loss(target, localization):
            return constrained_edit_loss(scores, prefix, torch.tensor([[target]]), counts,
                                         replace(config, span_localization=localization),
                                         action_weight=.25, copy_negatives=torch.full_like(prefix, -100))

        # Three equally likely starts. Localizing one costs an extra log(3).
        base = config.text_vocab_size
        torch.testing.assert_close(loss(base, True), loss(base, False) + .25 * math.log(3))
        torch.testing.assert_close(loss(config.eos_token_id, True), loss(config.eos_token_id, False))

    def test_start_residual_is_source_only_centered_and_excludes_stop_decisions(self):
        config = replace(config_for(range(8), span_boundary_pointer=True, span_conditioned_payload=True),
                         span_copy_contrast=True, span_localization=True)
        model = SixLayerRewriter(config).eval()
        base = config.text_vocab_size
        anchors = torch.full((1, config.edit_position_count), -1)
        anchors[0, :3] = torch.tensor([1, 2, 3])
        tokens = torch.tensor([[1, 4, 5, 2, 1, base, base + 1, 6, 2]])
        mask = torch.ones_like(tokens)
        segments = torch.zeros_like(tokens)
        segments[:, 4:] = 1
        with torch.no_grad():
            initial = model.sequence_logits(tokens, mask, segments, boundary_anchors=anchors)
            parent = SixLayerRewriter(replace(config, span_localization=False)).eval()
            parent.load_state_dict({name: param for name, param in model.state_dict().items()
                                    if not name.startswith('span_start_head.')})
            torch.testing.assert_close(initial, parent.sequence_logits(tokens, mask, segments,
                                                                      boundary_anchors=anchors))
            model.span_start_head[-1].weight.fill_(.5)
            revised = model.sequence_logits(tokens, mask, segments, boundary_anchors=anchors)
            torch.testing.assert_close(initial[:, :4], revised[:, :4])
            torch.testing.assert_close(initial[:, 5], revised[:, 5])
            self.assertFalse(torch.allclose(initial[:, 4], revised[:, 4]))
            keys = torch.randn(1, 9, config.d_model)
            scores = model._span_start_scores(keys, anchors)
            torch.testing.assert_close(scores, model._span_start_scores(keys[:, :4], anchors))
            self.assertLess(scores.sum().abs().item(), 1e-5)
            self.assertEqual(torch.count_nonzero(scores[:, 3:]).item(), 0)

    def test_source_prefill_can_skip_logits_for_mixed_length_batches(self):
        config = replace(config_for(range(8), span_boundary_pointer=True, span_conditioned_payload=True),
                         span_copy_contrast=True, span_localization=True)
        model = SixLayerRewriter(config).eval()
        source = torch.tensor([[1, 4, 5, 2], [1, 6, 2, 0]])
        anchors = torch.full((2, config.edit_position_count), -1)
        anchors[:, :3] = torch.tensor([[1, 2, 3], [1, 2, -1]])
        mask = source.ne(0)
        with torch.no_grad():
            model.span_start_head[-1].weight.fill_(.2)
            states = [None] * 6
            for index in range(source.size(1)):
                token = source[:, index]
                logits, states = model.step(token, torch.full_like(token, index), torch.zeros_like(token),
                                            mask[:, index], states, cache_only=True)
                self.assertIsNone(logits)
            bos = torch.ones(2, dtype=torch.long)
            cached, _ = model.step(bos, mask.sum(1), bos, bos.bool(), states, boundary_anchors=anchors,
                                   payload_ranges=torch.full((2, 2), -1))
            for row, length in enumerate(mask.sum(1).tolist()):
                tokens = torch.cat((source[row, :length], bos[:1]))[None]
                segments = torch.zeros_like(tokens)
                segments[:, -1] = 1
                full = model.sequence_logits(tokens, torch.ones_like(tokens), segments,
                                             boundary_anchors=anchors[row:row + 1])
                torch.testing.assert_close(cached[row], full[0, -1], atol=1e-5, rtol=1e-5)

    def test_copy_negatives_mark_source_divergence_only_on_real_edits(self):
        class CharacterTokenizer:
            all_special_ids = (0, 1, 2, 3)

            def __len__(self):
                return 132

            def encode(self, text, *, add_special_tokens):
                return [ord(char) + 4 for char in text]

            def decode(self, ids, *, clean_up_tokenization_spaces):
                return ''.join(chr(token - 4) for token in ids)

        tokenizer = CharacterTokenizer()
        config = config_for(tokenizer)
        rows = [
            dict(source='We use data.', target='We apply data.'),
            dict(source='We use new data.', target='We use newer data.'),
            dict(source='We often use data.', target='We use data.'),
            dict(source='We use data.', target='We use more data.'),
            dict(source='We use data.', target='We use data.'),
        ]
        labels = edit_labels(rows, tokenizer, config, 24)
        negatives = span_copy_negatives(rows, labels, tokenizer, config)
        self.assertEqual(negatives.ne(-100).nonzero().tolist(), [[0, 4], [1, 7], [2, 3]])
        self.assertEqual(negatives[0, 4].item(), ord('u') + 4)
        self.assertEqual(negatives[1, 7].item(), _CLOSE_COPIED_SPAN)
        self.assertEqual(negatives[2, 3].item(), ord(' ') + 4)
        self.assertEqual(labels[2, 3].item(), config.eos_token_id)

    def test_copy_contrast_penalizes_copying_or_closing_a_verbatim_span(self):
        config = SixLayerConfig(vocab_size=13, d_model=16, max_positions=10, depth='joint',
                                prediction_stages=4, fuse_stage_outputs=True, span_edits=True,
                                word_replacements=word_replacements(WORDS))
        base = config.text_vocab_size
        prefix = torch.tensor([[1, 4, 5, 2, 1, base + 1, base + 2]])
        targets = torch.tensor([[-100, -100, -100, 1, base + 1, base + 2, 4]])
        logits = torch.zeros(1, prefix.size(1), config.vocab_size)
        counts = torch.tensor([2])
        plain = constrained_edit_loss(logits, prefix, targets, counts, config, special_ids=[3])
        for unwanted, alternatives in ((5, 5), (_CLOSE_COPIED_SPAN, 4), (-100, 6)):
            with self.subTest(unwanted=unwanted):
                negatives = torch.full_like(targets, -100)
                negatives[0, -1] = unwanted
                contrast = constrained_edit_loss(logits, prefix, targets, counts, config, special_ids=[3],
                                                 copy_negatives=negatives)
                torch.testing.assert_close(contrast, plain + .5 * math.log(6 / alternatives))

    def test_boundary_pointer_anchors_are_causal_and_match_cached_logits(self):
        sources = ['Café adds two.', 'Keep.']
        with tempfile.TemporaryDirectory() as directory:
            tokenizer = build_subword_tokenizer([dict(source=source, target=source) for source in sources], directory)
        config = config_for(tokenizer, span_boundary_pointer=True)
        encoding = tokenizer(sources, padding=True, return_offsets_mapping=True, return_tensors='pt')
        anchors = span_boundary_anchors(sources, encoding, config)
        tokens, mask = encoding['input_ids'], encoding['attention_mask'].bool()
        self.assertEqual((anchors >= 0).sum(1).tolist(), [4, 2])
        self.assertEqual(anchors[0, 3].item(), int(mask[0].sum()) - 1)
        self.assertEqual(anchors[1, 1].item(), int(mask[1].sum()) - 1)
        model = SixLayerRewriter(config).eval()
        with torch.no_grad():
            full = model.sequence_logits(tokens, mask, boundary_anchors=anchors)
            states = [None] * 6
            for index in range(tokens.size(1)):
                positions = tokens.new_full((len(sources),), index)
                cached, states = model.step(tokens[:, index], positions, torch.zeros_like(positions), mask[:, index],
                                            states, boundary_anchors=anchors)
                valid = mask[:, index]
                torch.testing.assert_close(cached[valid], full[valid, index], atol=1e-5, rtol=1e-5)
            self.assertLess(full[0, 0, config.text_vocab_size].item(), -80.)
            self.assertGreater(full[0, anchors[0, 0], config.text_vocab_size].item(), -80.)

    def test_span_conditioned_payload_matches_full_and_cached_decoding(self):
        for localized in (False, True):
            with self.subTest(localized=localized):
                self._check_cached_payload(localized)
        self._check_cached_payload(True, controlled=True)

    def _check_cached_payload(self, localized, controlled=False):
        pairs = [dict(source='We use data.', target='We use the data.'),
                 dict(source='We summarize findings.', target='We report the findings.')]
        with tempfile.TemporaryDirectory() as directory:
            tokenizer = build_subword_tokenizer(pairs, directory)
        config = config_for(tokenizer, span_boundary_pointer=True, span_conditioned_payload=True)
        config = replace(config, span_copy_contrast=localized, span_localization=localized, rewrite_control=controlled)
        model = SixLayerRewriter(config).eval()
        with torch.no_grad():
            model.span_payload_projection.weight.fill_(.1)
            if localized:
                model.span_start_head[-1].weight.fill_(.1)
            if controlled:
                model.rewrite_embeddings.normal_(std=.1)
            for pair in pairs:
                with self.subTest(source=pair['source'], target=pair['target']):
                    source = pair['source']
                    inputs = tokenizer([source], return_offsets_mapping=True, return_tensors='pt')
                    anchors = span_boundary_anchors([source], inputs, config)
                    program = encode_edit_program(source, pair['target'], tokenizer, config, 24)
                    source_width = inputs['input_ids'].size(1)
                    tokens = torch.cat((inputs['input_ids'], torch.tensor([program])), dim=1)
                    mask = torch.ones_like(tokens, dtype=torch.bool)
                    segments = torch.zeros_like(tokens)
                    segments[:, source_width:] = 1
                    levels = torch.tensor([2]) if controlled else None
                    full = model.sequence_logits(tokens, mask, segments, boundary_anchors=anchors, rewrite_ids=levels)
                    vectors = model._rewrite_vectors(tokens, levels)
                    counts = (anchors >= 0).sum(1) - 1
                    decoder = EditProgramDecoder(config, counts, 'cpu', special_ids=tokenizer.all_special_ids)
                    states = [None] * 6
                    for index in range(tokens.size(1)):
                        token = tokens[:, index]
                        ranges = None
                        if index >= source_width:
                            forced = torch.full((1, config.vocab_size), -100.)
                            forced[0, token.item()] = 100.
                            chosen = decoder.choose(forced, first=index == source_width,
                                                    remaining=tokens.size(1) - index)
                            self.assertEqual(chosen.tolist(), token.tolist())
                            ranges = decoder.payload_ranges()
                        cached, states = model.step(token, torch.full_like(token, index), segments[:, index],
                                                    mask[:, index], states, boundary_anchors=anchors,
                                                    payload_ranges=ranges, rewrite_vectors=vectors)
                        torch.testing.assert_close(cached, full[:, index], atol=1e-5, rtol=1e-5)

    def test_adapt_a_fused_checkpoint_and_export_applied_edits(self):
        row = dict(id='sample', source='We use a corpus this kind.', target='We use a corpus of this kind.')
        replacement = dict(id='replace', source='We use a method.', target='We employ a method.')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent, output = root/'parent', root/'output'
            parent.mkdir()
            tokenizer = build_subword_tokenizer([row, *WORDS], parent/'tokenizer')
            original = SixLayerRewriter(config_for(tokenizer, span_edits=False))
            original.config.save(parent/'six_layer_config.json')
            torch.save(original.state_dict(), parent/'weights.pt')
            before = (parent/'weights.pt').read_bytes()
            (parent/'result.json').write_text('{"model":"six_layer"}', encoding='utf-8')
            words = root/'words.jsonl'
            words.write_text(json.dumps(WORDS[0])+'\n', encoding='utf-8')
            for split in ('train', 'validation'):
                examples = [row, replacement] if split == 'train' else [row]
                content = ''.join(json.dumps(example)+'\n' for example in examples)
                (root/(split+'.jsonl')).write_text(content, encoding='utf-8')
            args = parser().parse_args(['--data', str(root), '--output', str(output), '--word-data', str(words),
                                        '--init-checkpoint', str(parent), '--span-edits', '--device', 'cpu',
                                        '--steps', '1', '--batch-size', '2', '--max-length', '24',
                                        '--checkpoint-selection', 'final', '--span-payload-weight', '2',
                                        '--span-localization'])
            with contextlib.redirect_stdout(io.StringIO()):
                result = run(args)
                metrics = evaluate_checkpoint(evaluation_parser().parse_args([
                    '--data', str(root), '--checkpoint', str(output), '--split', 'validation',
                    '--device', 'cpu', '--max-new-tokens', '26', '--span-copy-scale', '.5']))
            saved, _, _ = load_checkpoint(output, 'cpu')
            self.assertEqual(saved.config.text_vocab_size, len(tokenizer))
            self.assertEqual(saved.config.edit_position_count, 25)
            self.assertEqual(result['added_edit_boundary_embeddings'], 25)
            self.assertEqual(result['span_payload_weight'], 2.)
            self.assertEqual(result['span_action_loss_weight'], .25)
            self.assertEqual(result['span_copy_contrast_weight'], .5)
            self.assertEqual(result['span_opening_loss_weight'], .25)
            self.assertTrue(saved.config.span_boundary_pointer)
            self.assertTrue(saved.config.span_conditioned_payload)
            self.assertTrue(saved.config.span_copy_contrast)
            self.assertTrue(saved.config.span_localization)
            self.assertEqual(result['span_opening_target'], 'exact-start-or-eos')
            self.assertGreater(torch.count_nonzero(saved.span_start_head[-1].weight).item(), 0)
            self.assertGreater(torch.count_nonzero(saved.span_payload_projection.weight).item(), 0)
            self.assertEqual(before, (parent/'weights.pt').read_bytes())
            evaluated, = read_rows(output/'evaluation'/'validation-26-copy-scale-0.5-retry'/'predictions.jsonl')
            single = rewrite_neural(row['source'], None, output, 'cpu', max_new_tokens=26, span_copy_scale=.5)
            self.assertEqual(single['prediction'], row['source'] if single['fallback'] else evaluated['prediction'])
            self.assertEqual(single['edits'], [] if single['fallback'] else evaluated['edits'])
            self.assertEqual(single['prediction'], evaluated['guarded_prediction'])
            self.assertTrue(metrics['span_retry'])
            self.assertEqual(single['retry_start_rank'], evaluated['retry_start_rank'])
            self.assertEqual(single['greedy_guarded_prediction'], evaluated['greedy_guarded_prediction'])
            self.assertIn('edit_error', evaluated)
            self.assertEqual(single['fact_error'], evaluated['fact_error'])
            self.assertEqual(single['quality_error'], evaluated['quality_error'])
            self.assertEqual(single['edit_status'], evaluated['edit_status'])
            self.assertIn('fact_error_counts', metrics)
            self.assertEqual(metrics['reference_edit_operation_counts'], dict(insert=1, delete=0, replace=0))
            self.assertIn('guarded_rewrite', metrics)
            self.assertEqual(metrics['span_copy_scale'], .5)
            self.assertTrue(metrics['span_local_copy'])
            self.assertTrue(metrics['span_conditioned_payload'])
            self.assertTrue(metrics['span_copy_contrast'])
            self.assertTrue(metrics['span_localization'])
            self.assertFalse(metrics['span_aggregate_start'])
            self.assertEqual(metrics['selected_step'], 1)
            self.assertEqual(len(metrics['weights_sha256']), 64)
            self.assertEqual(sum(metrics['edit_status_counts'].values()), 1)
            self.assertNotIn('candidate', single)
