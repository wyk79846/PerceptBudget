import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from perceptbudget.model import bind_checkpoint_norm_stats

class CheckpointStatistics(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'stats.json'
        self.stats={'_profile':'lerobot_h50_quantiles_v044','state':{'q01':[0.]*8,'q99':[1.]*8},'actions':{'q01':[-.5]*7,'q99':[.75]*7}}
        self.path.write_text(json.dumps(self.stats))
        self.config={'checkpoint_profile':self.stats['_profile'],'norm_stats_path':str(self.path)}
    def test_explicit_checkpoint_overrides_a_conflicting_neighbour(self):
        pipe=SimpleNamespace(norm_stats={'actions':{'q01':[-1.]*7,'q99':[1.]*7}})
        note=bind_checkpoint_norm_stats(pipe,self.config)
        self.assertEqual(pipe.norm_stats,self.stats);self.assertEqual(note['path'],str(self.path))
    def test_bad_profile_or_dimensions_reject_before_rebinding(self):
        for change in ['profile','dimensions']:
            stats=json.loads(json.dumps(self.stats))
            if change=='profile':stats['_profile']='other'
            else:stats['actions']['q99']=[1.]*8
            self.path.write_text(json.dumps(stats));pipe=SimpleNamespace(norm_stats='original')
            with self.assertRaises(ValueError):bind_checkpoint_norm_stats(pipe,self.config)
            self.assertEqual(pipe.norm_stats,'original')
    def test_other_checkpoint_profiles_keep_their_existing_binding(self):
        pipe=SimpleNamespace(norm_stats='original')
        self.assertIsNone(bind_checkpoint_norm_stats(pipe,{'checkpoint_profile':'other'}))
        self.assertEqual(pipe.norm_stats,'original')
