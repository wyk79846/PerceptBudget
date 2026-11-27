import json
import sys
from unittest.mock import patch

import pytest

from perceptbudget.core_refresh import configure, review, validate
from perceptbudget.closed_loop import DeadlineRuntime
from tests.test_core_refresh import config
from tests.test_ordinary_turns import action


def test_window20_only_extends_motion_exclusion_and_preserves_service_and_gripper():
    events=[dict(kind=k,target_step=s) for k,s in
            [('slowdown',121),('turn',130),('turn',131),
             ('gripper_close',105),('gripper_open',110)]]
    args=dict(prediction_id=1,origin=100,source_step=107,period=.05,
              response_seconds=.5,margin_seconds=.025)
    old=review(events,**args)
    new=review(events,**args,window_steps=20)
    assert old['window_end_step']==121 and new['window_end_step']==131
    assert [r['suppress'] for r in new['events']]==[True,True,False,False,False]
    assert new['response_seconds']==old['response_seconds']==.5
    assert new['margin_seconds']==old['margin_seconds']==.025
    assert new['rules'][2]=='observation20_service_window'
    assert old==review(events,**args,window_steps=10)


@pytest.mark.parametrize('window',[0,5,30,20.,True,None])
def test_unsupported_windows_are_rejected(window):
    with pytest.raises(ValueError):
        configure({},window_steps=window)


def test_runtime_freezes_configured_window_without_changing_service_budget():
    cfg=config()
    configure(cfg,window_steps=20)
    validate(cfg)
    runtime=DeadlineRuntime(cfg)
    actions=[action()]*50
    runtime.committed(dict(prediction_id=0,observation_step=0,
        observation_monotonic=0.,actions=actions),dict(commit_step=0,commit_monotonic=0.))
    queue={i:(a,0,0,i) for i,a in enumerate(actions)}
    first=runtime.decide(now=0.,step=0,queue=queue,rows=[],inflight=False,rtc_delay_steps=5)
    later=runtime.decide(now=.25,step=5,queue=queue,rows=[],inflight=False,rtc_delay_steps=5)
    assert first['core_refresh_review']['window_base_steps']==20
    assert first['core_refresh_review']['window_end_step']==31
    assert first['core_refresh_review']==later['core_refresh_review']
    assert first['service_seconds']==.5


def test_action_revision_remains_exempt_from_the_motion_window(monkeypatch):
    from tests import test_core_action_revision as original
    baseline=original.decide_with_revision(True)
    original_configure=original.configure
    def window20_configure(cfg,**kwargs):
        return original_configure(cfg,**kwargs,window_steps=20)
    monkeypatch.setattr(original,'configure',window20_configure)
    candidate=original.decide_with_revision(True)
    assert candidate['core_refresh_review']['window_end_step']==baseline['core_refresh_review']['window_end_step']+10
    assert candidate['critical_step']==baseline['critical_step']==25
    assert candidate['candidate_event_kinds']==['action_revision']
    assert candidate['action_signal_review']==baseline['action_signal_review']
    assert candidate['forecast_consistency_review']==baseline['forecast_consistency_review']


def test_cli_defaults_and_explicit20_reach_the_worker(tmp_path,capsys):
    from scripts import run_m4
    base=['run_m4.py','--acceptance-group','m3','--energy-refresh','--core-refresh-four']
    for suffix,expected in [([],10),(['--feedback-window-steps','10'],10),
                            (['--feedback-window-steps','20'],20)]:
        with patch.object(sys,'argv',base+suffix+['--dry-run']):
            assert run_m4.main()==0
        report=json.loads(capsys.readouterr().out)
        assert report['core_refresh_window_steps']==expected
    cfg=run_m4.load_config(repo_root=run_m4.ROOT)
    cfg['output_root']=str(tmp_path)
    calls=[]
    def before_model(command,*unused,**kwargs):
        calls.append(command)
        if '--worker' in command:
            raise RuntimeError('before model load')
        return 0
    with patch.object(sys,'argv',base+['--feedback-window-steps','20','--task-indices','0']),\
         patch.object(run_m4,'load_config',return_value=cfg),\
         patch('perceptbudget.clock_access.authorize'),\
         patch('scripts.profile_clock_screen.monitored_worker',side_effect=before_model):
        with pytest.raises(RuntimeError,match='before model load'):
            run_m4.main()
    worker=next(c for c in calls if '--worker' in c)
    assert worker[worker.index('--feedback-window-steps')+1]=='20'
    assert cfg['m3_core_refresh_window_steps']==20
