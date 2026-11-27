import json
import sys
from unittest.mock import patch

import pytest

from perceptbudget.action_events import EventConfig
from perceptbudget.feedback_refresh import review_cues
from tests.test_ordinary_turns import action


def test_disable_consistency_retains_window_and_existing_gripper_exceptions():
    events=[dict(kind=k,target_step=s) for k,s in [('gripper_close',120),('gripper_close',124),('turn',125),('slowdown',126),('gripper_open',110)]]
    reference=dict(prediction_id=1,origin=90,actions=[action()]*50,events=events[:4])
    kwargs=dict(prediction_id=2,origin=100,source_step=107,period=.05,response_seconds=.5,
        margin_seconds=.025,minimum_steps=10,actions=[action()]*50,reference=reference,
        config=EventConfig(),policy='overlap_pacing_v3')
    old=review_cues(events,**kwargs);new=review_cues(events,**kwargs,prediction_consistency_enabled=False)
    assert old['fresh_plan_end_step']==new['fresh_plan_end_step']==121
    assert [r['suppress'] for r in old['events']]==[True,True,True,True,False]
    assert [r['suppress'] for r in new['events']]==[True,False,False,False,False]
    assert new['events'][0]['reason']=='fresh_plan_window'
    assert not any(r['reason']=='consistent_forecast' for r in new['events'])


def test_cli_passes_no_consistency_into_actual_worker(tmp_path,capsys):
    from scripts import run_m4
    args=['run_m4.py','--acceptance-group','m3','--energy-refresh','--consistent-gripper',
        '--feedback-window-steps','10','--no-prediction-consistency']
    with patch.object(sys,'argv',args+['--dry-run']):assert run_m4.main()==0
    report=json.loads(capsys.readouterr().out)
    assert report['prediction_consistency_enabled'] is False
    config=run_m4.load_config(repo_root=run_m4.ROOT);config['output_root']=str(tmp_path);calls=[]
    def before_model(command,*unused,**kwargs):
        calls.append(command)
        if '--worker' in command:raise RuntimeError('before model load')
        return 0
    with patch.object(sys,'argv',args+['--task-indices','0']),patch.object(run_m4,'load_config',return_value=config),\
         patch('perceptbudget.clock_access.authorize'),patch('scripts.profile_clock_screen.monitored_worker',side_effect=before_model):
        with pytest.raises(RuntimeError,match='before model load'):run_m4.main()
    worker=next(c for c in calls if '--worker' in c)
    assert '--no-prediction-consistency' in worker
    assert config['m3_prediction_consistency_enabled'] is False
