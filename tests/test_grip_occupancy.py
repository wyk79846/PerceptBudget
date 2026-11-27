import numpy as np
import pytest
import torch

from perceptbudget.grip_occupancy import GripOccupancyMonitor, GripOccupancyCNN, occupancy_state


IMAGE=np.zeros((256,256,3),dtype=np.uint8)


def monitor_with_predictions(probabilities,**kwargs):
    values=iter(probabilities)
    return GripOccupancyMonitor(predictor=lambda _:torch.tensor([next(values)]),confidence=.95,**kwargs)


def control(monitor,step,z=0.,g=1.):
    state=[0.,0.,z,0.,0.,0.,.01,-.01]
    action=[0.,0.,0.,0.,0.,0.,g]
    monitor.on_control(action,state,step=step)
    return state,action


def sample(monitor,step,z=0.,g=1.,eligible=True):
    state,action=control(monitor,step,z,g)
    return monitor.observe(IMAGE,state,action,step=step,eligible=eligible)


def test_closure_immediately_images_but_empty_approach_is_not_an_alarm():
    monitor=monitor_with_predictions([[.01,.99],[.01,.99],[.01,.99],[.01,.99]])
    control(monitor,2,g=-1.)
    control(monitor,3)
    assert monitor.due(3)
    assert not sample(monitor,3)['alarm']
    assert not monitor.due(4)
    assert not sample(monitor,8)['alarm']  # Closing near the table is not failed carry.
    assert not sample(monitor,13,z=.03)['alarm']
    row=sample(monitor,18,z=.04)
    assert row['alarm'] and row['carrying_window']
    assert not monitor.due(23)  # One alarm per closure; no repeated replanning loop.


def test_unknown_breaks_empty_confirmation_and_release_starts_new_cycle():
    monitor=monitor_with_predictions([[.01,.99],[.5,.5],[.01,.99],[.01,.99],[.01,.99]])
    control(monitor,1,g=-1.)
    assert not sample(monitor,2,z=.03)['alarm']
    row=sample(monitor,7,z=.03)
    assert row['predicted_state']=='unknown' and row['confirmation_count']==0
    assert not sample(monitor,12,z=.03)['alarm']
    assert sample(monitor,17,z=.03)['alarm']
    control(monitor,18,z=.03,g=-1.)
    assert not monitor.due(19)
    row=sample(monitor,19,z=.04)
    assert row['close_step']==19 and not row['carrying_window'] and not row['alarm']


def test_held_and_carrying_descent_do_not_trigger_empty_alarm():
    monitor=monitor_with_predictions([[.99,.01],[.99,.01],[.99,.01]])
    control(monitor,1,g=-1.)
    for step,z in [(2,.04),(7,.02),(12,-.01)]:
        row=sample(monitor,step,z)
        assert row['carrying_window'] and not row['alarm']


@pytest.mark.parametrize('states',[(a,b) for a in ('empty','unknown','held')
                                           for b in ('empty','unknown','held')])
def test_empty_unknown_confirmation_accepts_both_orders_but_requires_one_empty(states):
    values=dict(empty=[.01,.99],unknown=[.5,.5],held=[.99,.01])
    monitor=monitor_with_predictions([values[s] for s in states],
        confirmation_policy='empty_or_unknown')
    control(monitor,0,g=-1.)
    assert not sample(monitor,1,z=.03)['alarm']
    row=sample(monitor,6,z=.04)
    expected='held' not in states and 'empty' in states
    assert row['alarm'] is expected
    assert row['confirmation_policy']=='empty_or_unknown'
    if expected:
        assert row['confirmation_states']==list(states)
        assert row['confirmation_empty_count']>=1
        assert not monitor.due(11)


def test_held_sample_resets_empty_unknown_confirmation():
    monitor=monitor_with_predictions([[.01,.99],[.99,.01],[.5,.5],[.01,.99]],
        confirmation_policy='empty_or_unknown')
    control(monitor,0,g=-1.)
    assert not sample(monitor,1,z=.03)['alarm']
    assert sample(monitor,6,z=.04)['confirmation_count']==0
    assert not sample(monitor,11,z=.04)['alarm']
    assert sample(monitor,16,z=.04)['alarm']


def test_ineligible_sample_resets_empty_unknown_confirmation():
    monitor=monitor_with_predictions([[.01,.99],[.5,.5],[.5,.5],[.01,.99]],
        confirmation_policy='empty_or_unknown')
    control(monitor,0,g=-1.)
    assert not sample(monitor,1,z=.03)['alarm']
    assert sample(monitor,6,z=.04,eligible=False)['confirmation_count']==0
    assert not sample(monitor,11,z=.04)['alarm']
    assert sample(monitor,16,z=.04)['alarm']


def test_empty_before_lift_does_not_confirm_unknown_after_lift():
    monitor=monitor_with_predictions([[.01,.99],[.5,.5],[.01,.99]],
        confirmation_policy='empty_or_unknown')
    control(monitor,0,g=-1.)
    assert sample(monitor,1,z=.01)['confirmation_count']==0
    assert not sample(monitor,6,z=.03)['alarm']
    assert sample(monitor,11,z=.04)['alarm']


def test_new_grasp_does_not_reuse_previous_empty_vote():
    monitor=monitor_with_predictions([[.01,.99],[.5,.5],[.01,.99]],
        confirmation_policy='empty_or_unknown')
    control(monitor,0,g=-1.)
    assert not sample(monitor,1,z=.03)['alarm']
    control(monitor,2,z=.03,g=-1.)
    control(monitor,3,z=.03)
    assert not sample(monitor,8,z=.06)['alarm']
    assert sample(monitor,13,z=.07)['alarm']


@pytest.mark.parametrize('grid',[2,4])
def test_cpu_checkpoint_loading_does_not_change_vla_rng(tmp_path,grid):
    path=tmp_path/'model.pt'
    torch.save(dict(state_dict=GripOccupancyCNN(pool_grid=grid).state_dict(),confidence=.95,
                    input_size=128,pool_grid=grid),path)
    state=torch.random.get_rng_state()
    monitor=GripOccupancyMonitor(path)
    assert torch.equal(torch.random.get_rng_state(),state)
    assert all(p.device.type=='cpu' for p in monitor.model.parameters())


def test_predicted_class_uses_its_own_abstention_threshold():
    probs=torch.tensor([[.95,.05],[.05,.95],[.005,.995]])
    assert occupancy_state(probs,[.90,.98])==['held','unknown','empty']


@pytest.mark.parametrize('architecture',['TemporalGripCNN','SmallTemporalGripCNN','MediumTemporalGripCNN'])
def test_temporal_checkpoint_uses_actual_previous_image_and_jaw_width(tmp_path,architecture):
    from perceptbudget.grip_temporal import TemporalGripCNN,SmallTemporalGripCNN,MediumTemporalGripCNN
    model_type={'TemporalGripCNN':TemporalGripCNN,'SmallTemporalGripCNN':SmallTemporalGripCNN,
                'MediumTemporalGripCNN':MediumTemporalGripCNN}[architecture]
    path=tmp_path/'temporal.pt'
    torch.save(dict(state_dict=model_type().state_dict(),architecture=architecture,
                    confidence=[.9,.9],temperature=1.,input_size=160),path)
    rng_state=torch.random.get_rng_state()
    monitor=GripOccupancyMonitor(path);seen=[]
    assert torch.equal(torch.random.get_rng_state(),rng_state)
    assert all(p.device.type=='cpu' for p in monitor.model.parameters())
    with torch.inference_mode():
        assert monitor.model(torch.zeros(1,6,160,160),torch.zeros(1,2)).shape==(1,2)
    class Capture(torch.nn.Module):
        def forward(self,images,gripper):
            seen.append((images.clone(),gripper.clone()))
            return torch.tensor([[10.,0.]])
    monitor.model=Capture()
    control(monitor,1,g=-1.)
    state,action=control(monitor,2,z=.03);state[6:]=[.02,-.02]
    monitor.observe(IMAGE,state,action,step=2)
    assert seen[-1][0].shape==(1,6,160,160)
    assert torch.equal(seen[-1][0][:,:3],seen[-1][0][:,3:])
    state,action=control(monitor,7,z=.04);state[6:]=[.01,-.01]
    row=monitor.observe(np.full_like(IMAGE,255),state,action,step=7)
    assert seen[-1][0][:,:3].max()==0 and seen[-1][0][:,3:].min()==1
    assert torch.allclose(seen[-1][1],torch.tensor([[.25,-.25]]))
    assert row['temporal_previous_step']==2
    control(monitor,8,g=-1.)
    state,action=control(monitor,9,z=.04)
    monitor.observe(np.full_like(IMAGE,80),state,action,step=9)
    assert torch.equal(seen[-1][0][:,:3],seen[-1][0][:,3:])
    assert seen[-1][1][0,1]==0
