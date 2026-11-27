import json
import sys
from unittest.mock import patch

import pytest

from perceptbudget.action_events import EventConfig
from perceptbudget.feedback_refresh import review_cues
from tests.test_ordinary_turns import action


def test_window10_shrinks_only_the_ordinary_window_and_keeps_service_and_consistency():
    events=[dict(kind=k,target_step=s) for k,s in
            [('slowdown',120),('turn',125),('gripper_close',125),('turn',135)]]
    reference=dict(prediction_id=1,origin=90,actions=[action()]*50,
                   events=[dict(kind='turn',target_step=133)])
    reports={}
    for minimum in [10,20]:
        reports[minimum]=review_cues(events,prediction_id=2,origin=100,source_step=112,
            period=.05,response_seconds=.5,margin_seconds=.025,minimum_steps=minimum,
            actions=[action()]*50,reference=reference,config=EventConfig(),policy='overlap_pacing_v3')
    assert reports[10]['fresh_plan_end_step']==121
    assert reports[20]['fresh_plan_end_step']==131
    assert [e['suppress'] for e in reports[10]['events']]==[True,False,False,True]
    assert [e['suppress'] for e in reports[20]['events']]==[True,True,False,True]
    assert reports[10]['events'][-1]['reason']=='consistent_forecast'
    assert reports[10]['response_seconds']==reports[20]['response_seconds']==.5


def test_cli_exposes_window10_without_enabling_critical5_or_changing_the_default(monkeypatch,capsys):
    from scripts import run_m4
    base=['run_m4.py','--acceptance-group','m3','--energy-refresh','--consistent-gripper','--dry-run']
    monkeypatch.setattr(sys,'argv',base+['--feedback-window-steps','10'])
    assert run_m4.main()==0
    report=json.loads(capsys.readouterr().out)
    assert report['feedback_minimum_steps']==10
    assert report['feedback_policy']=='overlap_pacing_v3'
    assert report['H']==50 and report['N']==5 and report['max_refresh_interval']==50
    monkeypatch.setattr(sys,'argv',base)
    assert run_m4.main()==0
    assert json.loads(capsys.readouterr().out)['feedback_minimum_steps']==20
    monkeypatch.setattr(sys,'argv',['run_m4.py','--feedback-window-steps','10','--dry-run'])
    with pytest.raises(SystemExit):run_m4.main()


def test_parent_forwards_window10_to_the_actual_worker(tmp_path):
    from scripts import run_m4
    config=run_m4.load_config(repo_root=run_m4.ROOT)
    config['output_root']=str(tmp_path)
    calls=[]
    def stop_before_model(command,*unused,**kwargs):
        calls.append(command)
        if '--worker' in command:raise RuntimeError('stopped before model load')
        assert '--prepare-environments' in command
        return 0
    args=['run_m4.py','--acceptance-group','m3','--energy-refresh','--consistent-gripper',
          '--feedback-window-steps','10','--task-indices','0']
    with patch.object(sys,'argv',args),patch.object(run_m4,'load_config',return_value=config),\
         patch('perceptbudget.clock_access.authorize'),\
         patch('scripts.profile_clock_screen.monitored_worker',side_effect=stop_before_model):
        with pytest.raises(RuntimeError,match='stopped before model load'):run_m4.main()
    worker=next(c for c in calls if '--worker' in c)
    assert worker[worker.index('--feedback-window-steps')+1]=='10'
    assert '--consistent-gripper' in worker
    assert '--post-critical-refresh-steps' not in worker
    assert config['m3_feedback_minimum_steps']==10
