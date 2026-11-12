from threading import Event, Timer
import time

import numpy as np
import pytest
import torch

from perceptbudget.grip_background import BackgroundGripMonitor
from perceptbudget.grip_occupancy import GripOccupancyMonitor


IMAGE=np.zeros((256,256,3),dtype=np.uint8)


def control(monitor, step, g=1., z=.03):
    state=[0.,0.,z,0.,0.,0.,.02,-.02]
    action=[0.,0.,0.,0.,0.,0.,g]
    monitor.on_control(action,state,step=step)
    return state,action


def metadata():
    now=time.monotonic()
    return dict(acquisition=dict(start_monotonic=now,stop_monotonic=now))


def test_control_continues_without_waiting_and_only_main_thread_adopts_alarm():
    started,release=Event(),Event()
    def predict(_):
        started.set();assert release.wait(2)
        return torch.tensor([[.001,.999]])
    monitor=GripOccupancyMonitor(predictor=predict,confidence=.95)
    control(monitor,0,g=-1.,z=0.)
    state,action=control(monitor,1)
    worker=BackgroundGripMonitor(monitor)
    try:
        worker.submit(IMAGE,state,action,step=1,metadata=metadata())
        assert started.wait(1)
        control(monitor,2,z=.04)
        assert worker.poll(2) is None and monitor.bad==0 and not monitor.samples
        release.set();worker.pending['future'].result(timeout=2)
        assert monitor.bad==0  # A completed worker cannot mutate live control state.
        row,_,_=worker.poll(2)
        assert row['step']==1 and row['applied_step']==2 and row['steps_advanced']==1
        assert monitor.bad==1 and not row['alarm'] and not worker.due(5)
        state,action=control(monitor,6,z=.04)
        worker.submit(IMAGE,state,action,step=6,metadata=metadata())
        worker.pending['future'].result(timeout=2)
        row,_,_=worker.poll(7)
        assert row['alarm'] and monitor.alarmed and not worker.due(20)
    finally:
        release.set();worker.shutdown(7)


def test_result_from_previous_grasp_is_discarded_after_open_and_reclose():
    started,release=Event(),Event()
    def predict(_):
        started.set();assert release.wait(2)
        return torch.tensor([[.001,.999]])
    monitor=GripOccupancyMonitor(predictor=predict,confidence=.95)
    state,action=control(monitor,1)
    worker=BackgroundGripMonitor(monitor)
    try:
        worker.submit(IMAGE,state,action,step=1,metadata=metadata());assert started.wait(1)
        control(monitor,2,g=-1.);control(monitor,3)
        release.set();worker.pending['future'].result(timeout=2)
        assert worker.poll(3) is None
        assert monitor.bad==0 and not monitor.alarmed and not monitor.samples
        assert monitor.close['step']==3 and monitor.previous_rgb is None
        assert worker.jobs[0]['reason']=='grasp_cycle_changed'
    finally:
        release.set();worker.shutdown(3)


def test_temporal_images_and_jaw_features_match_synchronous_inputs():
    class Capture(torch.nn.Module):
        def __init__(self):super().__init__();self.seen=[]
        def forward(self,images,gripper):
            self.seen.append((images.clone(),gripper.clone()))
            return torch.tensor([[10.,0.]])
    sync=GripOccupancyMonitor(predictor=lambda _:None,confidence=.95)
    async_monitor=GripOccupancyMonitor(predictor=lambda _:None,confidence=.95)
    for m in (sync,async_monitor):
        m.temporal=True;m.input_size=160;m.model=Capture();control(m,0,g=-1.,z=0.)
    worker=BackgroundGripMonitor(async_monitor)
    try:
        for step,value in ((1,0),(6,255)):
            state,action=control(sync,step)
            control(async_monitor,step)
            image=np.full_like(IMAGE,value)
            expected=sync.observe(image,state,action,step=step)
            worker.submit(image,state,action,step=step,metadata=metadata())
            worker.pending['future'].result(timeout=2)
            row,_,_=worker.poll(step+1)
            for key in ('probabilities','predicted_state','temporal_previous_step','gripper_features','alarm'):
                assert row[key]==expected[key]
        for before,after in zip(sync.model.seen,async_monitor.model.seen):
            assert all(torch.equal(a,b) for a,b in zip(before,after))
    finally:worker.shutdown(7)


def test_episode_end_records_unused_work_without_applying_an_alarm():
    monitor=GripOccupancyMonitor(predictor=lambda _:torch.tensor([[.001,.999]]),confidence=.95)
    state,action=control(monitor,1)
    previous_threads=torch.get_num_threads()
    worker=BackgroundGripMonitor(monitor)
    worker.submit(IMAGE,state,action,step=1,metadata=metadata());worker.shutdown(2)
    assert not monitor.samples and worker.jobs[0]['reason']=='episode_ended'
    assert worker.jobs[0]['detector_seconds']>=0 and len(worker.discarded)==1
    assert torch.get_num_threads()==previous_threads


def test_worker_errors_are_reported_instead_of_silently_disabling_monitoring():
    def broken(_):raise ValueError('inference failed')
    monitor=GripOccupancyMonitor(predictor=broken,confidence=.95)
    state,action=control(monitor,1);worker=BackgroundGripMonitor(monitor)
    worker.submit(IMAGE,state,action,step=1,metadata=metadata())
    with pytest.raises(ValueError,match='inference failed'):
        worker.pending['future'].result(timeout=2)
    with pytest.raises(ValueError,match='inference failed'):worker.poll(2)
    worker.shutdown(2)


def test_refresh_keeps_capture_step_separate_from_result_application():
    from perceptbudget.three_frequency import ThreeFullRuntime
    runtime=ThreeFullRuntime.__new__(ThreeFullRuntime)
    runtime.visual_response_enabled=True;runtime.visual_pending=None
    runtime.arm_visual_alarm(dict(alarm=True,background=True,sample_id=1,step=20,
        applied_step=21,acquisition=dict(stop_monotonic=5.),reason='cnn_confirmed_empty_carry'))
    assert runtime.visual_pending['sample_step']==20
    assert runtime.visual_pending['request_step']==runtime.visual_pending['applied_step']==21


def test_second_empty_confirmation_is_resolved_before_next_action():
    started,release=Event(),Event()
    calls=[]
    def predict(_):
        calls.append(True)
        if len(calls)>1:
            started.set();assert release.wait(2)
        return torch.tensor([[.001,.999]])
    monitor=GripOccupancyMonitor(predictor=predict,confidence=.95)
    control(monitor,0,g=-1.,z=0.);state,action=control(monitor,1)
    assert not monitor.observe(IMAGE,state,action,step=1)['alarm']
    worker=BackgroundGripMonitor(monitor)
    timer=None
    try:
        state,action=control(monitor,6)
        worker.submit(IMAGE,state,action,step=6,metadata=metadata());assert started.wait(1)
        timer=Timer(.03,release.set);timer.start()
        row,_,_=worker.poll(6)
        assert row['alarm'] and row['applied_step']==row['step']==6
        assert row['confirmation_wait_seconds']>.001
    finally:
        release.set()
        if timer is not None:timer.join()
        worker.shutdown(6)
