"""Protect trial identity and lossless storage in the 50-state evaluation."""
import gzip
import json
from pathlib import Path

import pytest

from perceptbudget.m5_evaluation import block_complete, block_schedule, compress_trace, trial_key, trial_plan


def test_each_task_is_m4_then_q10_before_next_task():
    plan=dict(suites=['libero_spatial','libero_object'],task_ids=[0,1],methods=['m4_final','q10'])
    assert block_schedule(plan)[:4]==[
        ('libero_spatial',0,'m4_final'),('libero_spatial',0,'q10'),
        ('libero_spatial',1,'m4_final'),('libero_spatial',1,'q10')]


def test_completed_failure_is_retained_but_missing_state_is_not_skipped():
    rows=[dict(suite='libero_spatial',task_id=0,initial_state_index=0,outcome='timeout')]
    assert block_complete(rows,'libero_spatial',0,[0])
    assert not block_complete(rows,'libero_spatial',0,[0,1])


def test_official_task_and_initial_state_coverage():
    protocol=json.loads((Path(__file__).resolve().parents[1]/'m5_eval.json').read_text())
    tasks=[(suite,task) for suite in protocol['suites'] for task in range(10)]
    trials=trial_plan(tasks,list(range(50)))
    assert len(trials)==len(set(trials))==2000
    assert trials[:50]==[('libero_spatial',0,i) for i in range(50)]
    assert trials[-1]==('libero_10',9,49)


def test_resume_does_not_skip_other_states_of_completed_task():
    row=dict(suite='libero_object',task_id=2,view='full',initial_state_index=0)
    completed={trial_key(row)}
    pending=[t for t in trial_plan([('libero_object',2)],[0,1,2])
             if (*t,'full') not in completed]
    assert pending==[('libero_object',2,1),('libero_object',2,2)]


@pytest.mark.parametrize('states',[[0,0],[-1],[50],[]])
def test_bad_initial_state_plan_rejected(states):
    with pytest.raises(ValueError):
        trial_plan([('libero_spatial',0)],states)


def test_trace_is_preserved_losslessly(tmp_path):
    path=tmp_path/'trace.jsonl'
    raw=b'{"step":1,"outcome":"timeout"}\n'*100
    path.write_bytes(raw)
    compress_trace(path)
    assert not path.exists()
    with gzip.open(tmp_path/'trace.jsonl.gz','rb') as stream:
        assert stream.read()==raw
