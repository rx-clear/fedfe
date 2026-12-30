"""Public conformance records. Offline checks need neither native crypto nor images."""
import csv
from importlib.util import find_spec
from math import comb
from unittest import TestCase

from fedfe.analysis import pf_checks as audit
from research.pf_g1.validation.cases import Case, HERE


class ReleasePolicyTests(TestCase):
    @classmethod
    def setUpClass(cls):
        with (audit.ARCHIVE / 'attempts.csv').open(encoding='utf-8', newline='') as f:
            cls.rows = list(csv.DictReader(f))

    def test_two_runs_and_state_enumeration(self):
        report = audit.audit(audit.ARCHIVE)
        self.assertEqual(report, audit.audit(HERE / 'repeat'))
        self.assertEqual(audit.compare_runs(audit.ARCHIVE, HERE / 'repeat'), (1377, 2748))
        self.assertEqual((report['cases'], report['outputs'], report['checked_coordinates']),
                         (1352, 212, 1952))
        review = report['review_state_check']
        self.assertEqual(review['report_vectors'], 5**5)
        self.assertEqual(review['second_release'], review['first_retry'])
        self.assertEqual(review['second_abort'], review['first_retry'] * 15)

    def test_scalar_counts_by_closed_form(self):
        # Given k admitted clients, choose j valid replies. Each of the
        # other k-j is either offline or scheduled for an invalid reply.
        approved = sum(comb(5, k)*comb(k, j)*2**(k-j)
                       for k in (4, 5) for j in range(3, k+1))
        scalar = [r for r in self.rows if r['case'].startswith('Scalar/')]
        self.assertEqual(len(scalar), 4**5)
        self.assertEqual(sum(r['outcome'] == 'ok' for r in scalar), approved)
        for row in scalar:
            states = row['case'].split('/')[-1]
            self.assertEqual(bool(row['output']), states.count('I') <= 1 and states.count('V') >= 3)

    def test_missing_repeated_and_reordered_records(self):
        for changed in (self.rows[:-1], self.rows + [self.rows[-1]],
                        [self.rows[1], self.rows[0]] + self.rows[2:],
                        [dict(self.rows[0], session=self.rows[1]['session'])] + self.rows[1:]):
            with self.assertRaises(ValueError):
                audit.check_rows(changed)

    def test_audit_rejects_inconsistent_gate_and_output_logs(self):
        for status, fields in [('retry', dict(sent='1')), ('abort', dict(output='0')),
                               ('ok', dict(output='99999')), ('ok', dict(key_rows='1')),
                               ('key_rejected', dict(events='decoder')),
                               ('response_stop', dict(valid='3')), ('threshold_stop', dict(sent='2'))]:
            changed = list(self.rows)
            i = next(i for i, row in enumerate(changed) if row['outcome'] == status)
            changed[i] = dict(changed[i], **fields)
            with self.subTest(status=status, fields=fields), self.assertRaises(ValueError):
                audit.check_rows(changed)

    def test_terminal_classes_do_not_hide_partial_progress(self):
        stops = [r for r in self.rows if not r['output']]
        self.assertEqual(sum('grant' in r['events'] for r in stops), 354)
        self.assertTrue(all('decoder' not in r['events'] for r in stops))
        self.assertTrue(all('interpolate' not in r['events'] for r in stops
                            if r['outcome'] != 'key_rejected'))

    def test_live_backend_with_observation(self):
        if not find_spec('pyblst'):
            self.skipTest('Install requirements-matched.txt to repeat live checks')
        from experiments import pf_checks as live
        live.setup()
        for case in (Case('Scalar', 'mixed', 'IVVVD', (1,), (1, 2, 3, 4)),
                     Case('Scalar', 'mixed', 'IVVDD', (1,), (1, 2, 3)),
                     Case('Scalar', 'key', 'invalid'),
                     Case('Vector', 'review', '3-0', (3,))):
            for n, actual in enumerate(live.execute(case), 1):
                actual.pop('session')
                self.assertEqual({k: str(v) for k, v in actual.items()}, audit.expected(case, n))
