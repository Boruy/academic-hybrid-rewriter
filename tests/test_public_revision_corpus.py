"""Regression coverage for the public revision import and split boundaries."""
import importlib.util
import io
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile


def script(name):
    path = Path(__file__).resolve().parents[1] / 'scripts' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = script('build_public_revision_corpus')
launcher = script('train_six_layer')


class PublicRevisionCorpusTests(unittest.TestCase):
    def test_aesw_reconstructs_edits_and_supplies_real_word_supervision(self):
        with TemporaryDirectory() as temporary:
            xml = Path(temporary) / 'train.xml'
            xml.write_text('<data><par pid="p1">'
                           '<sentence sid="1">We <del>get</del><ins>obtain</ins> the results with this method.</sentence>'
                           '<sentence sid="2">We get the same result with this method.</sentence>'
                           '<sentence sid="3">We <del>did not</del><ins>did</ins> detect any effects here.</sentence>'
                           '</par></data>', encoding='utf8')
            rows = list(builder.aesw_rows(xml))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['source'], 'We get the results with this method.')
        self.assertEqual(rows[0]['target'], 'We obtain the results with this method.')
        words = builder.lexical_rows(rows)
        self.assertEqual(words[1]['focus'], 'get')
        self.assertEqual(words[1]['focus_start'], 3)
        self.assertTrue(all(not row['synthetic'] for row in words))

    def test_tetra_reports_malformed_files_and_preserves_one_reference(self):
        with TemporaryDirectory() as temporary:
            archive = Path(temporary) / 'tetra.zip'
            with ZipFile(archive, 'w') as zipped:
                for editor, correction in [('A', 'obtain'), ('B', 'derive')]:
                    zipped.writestr(f'tetra/original/p1-{editor}.xml', '<doc><abstract>'
                                    '<text>We</text><edit crr="' + correction + '">get</edit>'
                                    '<text>the results with this method.</text></abstract></doc>')
                zipped.writestr('tetra/original/p1-C.xml', '<doc><edit type= crr="get" /></doc>')
            malformed = []
            test = builder.held_out_rows(builder.tetra_rows(archive, malformed), set())
        self.assertEqual(malformed, ['p1-C.xml'])
        self.assertEqual(len(test), 1)
        self.assertEqual(test[0]['target'], 'We obtain the results with this method.')
        self.assertIn('TETRA:p1', test[0]['group_id'])
        self.assertEqual(list(builder.aligned('We get the results with this method. It is robust.',
                                              'We obtain the results with this robust method.')), [])

    def test_tetra_split_assigns_whole_papers_and_excludes_shared_text(self):
        rows = [builder.row('TETRA', 'professional_edit', 'test', f'p{paper}', f'p{paper}:{index}',
                            f'Source {paper} {index}', f'Reference {paper} {index}')
                for paper in range(5) for index in range(2)]
        validation, test = builder.tetra_splits(rows)
        self.assertEqual((len(validation), len(test)), (2, 8))
        validation_groups = {item['group_id'] for item in validation}
        self.assertEqual(len(validation_groups), 1)
        self.assertTrue(validation_groups.isdisjoint(item['group_id'] for item in test))
        self.assertTrue(all(item['split'] == 'validation' for item in validation))
        duplicate = dict(validation[0], id='duplicate', source=test[0]['target'])
        rebuilt_validation, rebuilt_test = builder.tetra_splits(reversed([*rows, duplicate]))
        self.assertEqual({item['id'] for item in rebuilt_validation}, {item['id'] for item in validation})
        self.assertEqual({item['id'] for item in rebuilt_test}, {item['id'] for item in test})

    def test_casimir_uses_only_language_intents_and_held_out_text_stays_excluded(self):
        sample = {'text-sentence-1': 'We get the results with this method.',
                  'text-sentence-2': 'We obtain the results with this method.',
                  'id_version_1': 'p', 'sentence_pair_id': '1', 'edits-combination': [{'intention': 'Language'}]}
        rejected = dict(sample, **{'edits-combination': [{'intention': 'Language'}, {'intention': 'Content'}]})
        content = b''.join((json.dumps(item) + '\n').encode() for item in (rejected, sample))
        fingerprint = sha256()
        counts = {'scanned_rows': 0}
        rows = list(builder.casimir_rows(io.BytesIO(content), fingerprint, counts, 2))
        self.assertEqual(len(rows), 1)
        self.assertEqual(counts['scanned_rows'], 2)
        self.assertEqual(fingerprint.hexdigest(), sha256(content).hexdigest())
        held_out = builder.text_key(sample['text-sentence-2'])
        self.assertEqual(builder.training_rows(rows, {held_out}, set(), 1), [])
        self.assertEqual(builder.training_rows(rows, set(), set(), 1), rows)

    def test_public_launcher_requires_all_sources_and_checks_split_bytes(self):
        with TemporaryDirectory() as temporary:
            data = Path(temporary)
            config = {'corpus_format': builder.CORPUS_FORMAT}
            config_path = data / 'experiment.json'
            builder.dump(config_path, config)
            manifest = dict(config, experiment_sha256=builder.file_hash(config_path), data_sha256={})
            sources = dict(train=('AESW', 'CASIMIR'), validation=('TETRA',), test=('TETRA',))
            for part, names in sources.items():
                path = data / f'{part}.jsonl'
                builder.dump(path, [dict(source_corpus=name, split=part) for name in names], lines=True)
                manifest['data_sha256'][part] = builder.file_hash(path)
            launcher.verify_corpus(config_path, config, data, manifest)
            test_path = data / 'test.jsonl'
            builder.dump(test_path, [dict(source_corpus='AESW', split='test')], lines=True)
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                launcher.verify_corpus(config_path, config, data, manifest)
            manifest['data_sha256']['test'] = builder.file_hash(test_path)
            with self.assertRaisesRegex(ValueError, 'sources or split labels'):
                launcher.verify_corpus(config_path, config, data, manifest)


if __name__ == '__main__':
    unittest.main()
