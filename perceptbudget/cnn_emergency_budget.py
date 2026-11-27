"""Separate complete-service estimates for CNN-stop unguided HIGH Full."""
from collections import deque
import hashlib
import json
from pathlib import Path

from perceptbudget.deadline_controller import percentile

POLICY='cnn_unguided_full_commit_v1'
PROFILES=('baseline','gpu_emc','deep_idle')


def load_calibration(path):
    path=Path(path).resolve();raw=path.read_bytes();result=json.loads(raw)
    result.update(source_file=str(path),sha256=hashlib.sha256(raw).hexdigest())
    EmergencyServiceBudget(result)
    return result


class EmergencyServiceBudget:
    def __init__(self,calibration,*,probability=.95):
        if calibration.get('version')!=POLICY or calibration.get('H')!=50 or calibration.get('N')!=5 or calibration.get('precision')!='bfloat16':
            raise ValueError('Require measured H50/N5/BF16 unguided emergency services')
        rows=calibration.get('samples',[])
        if not rows or any(r.get('guided') is not False or r.get('compute_profile')!='baseline'
                or r.get('model_mode')!='Full' or r.get('entry_profile') not in PROFILES for r in rows):
            raise ValueError('Emergency calibration must contain only unguided HIGH Full commits')
        self.probability=probability
        self.initial_pool=percentile([r['actual_service_seconds'] for r in rows],probability)
        self.samples={p:deque((r['actual_service_seconds'] for r in rows if r['entry_profile']==p),maxlen=128) for p in PROFILES}
        self.sha256=calibration.get('sha256')

    def review(self,entry_profile):
        if entry_profile not in PROFILES:raise ValueError('Unknown emergency entry profile')
        values=list(self.samples[entry_profile])
        quantile=percentile(values,self.probability) if values else None
        return dict(policy=POLICY,entry_profile=entry_profile,compute_profile='baseline',mode='Full',guided=False,
            probability=self.probability,initial_pool_quantile_seconds=self.initial_pool,
            profile_quantile_seconds=quantile,profile_sample_count=len(values),
            service_seconds=max(self.initial_pool,quantile or self.initial_pool),calibration_sha256=self.sha256,
            scope='complete_service_to_control_commit',ordinary_service_samples_used=False)

    def observe(self,entry_profile,seconds):
        if entry_profile not in PROFILES:raise ValueError('Unknown emergency entry profile')
        percentile([seconds],self.probability)
        self.samples[entry_profile].append(float(seconds))
