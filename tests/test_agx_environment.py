import copy
import unittest
from perceptbudget.agx_environment import compiled_cleanup_gate


class CleanupEvidence(unittest.TestCase):
    def setUp(self):
        self.report = dict(status='passed', frozen=True, version='3.2.7',
            cases=[dict(suite='libero_spatial', task_id=0, passed=True)],
            render_cleanup=dict(errors=[], shared_egl=True, freed=4))

    def check(self, report):
        return compiled_cleanup_gate(report, [('libero_spatial', 0)], '3.2.7')

    def test_current_passed_task_evidence_is_accepted(self):
        self.assertEqual(self.check(self.report)['candidate'], 'hard_reset_shared_egl')

    def test_other_version_or_failed_cache_is_rejected(self):
        for change in [dict(version='other'), dict(status='invalid'), dict(frozen=False)]:
            with self.assertRaises(ValueError):
                self.check(dict(self.report, **change))

    def test_missing_or_failed_task_is_rejected(self):
        for cases in [[], [dict(suite='libero_spatial', task_id=0, passed=False)]]:
            with self.assertRaises(ValueError):
                self.check(dict(self.report, cases=cases))

    def test_cleanup_error_or_absent_free_evidence_is_rejected(self):
        for change in [dict(errors=['failure']), dict(freed=0)]:
            bad=copy.deepcopy(self.report);bad['render_cleanup'].update(change)
            with self.assertRaises(ValueError):
                self.check(bad)
