"""CPU grip inference off the control thread; control decisions stay on it."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import time


class BackgroundGripMonitor:
    def __init__(self, monitor):
        import torch
        # This process-wide CPU setting also prevents OpenMP teams competing
        # with MuJoCo. The CUDA expert and model weights are unchanged.
        self.previous_cpu_threads=torch.get_num_threads()
        torch.set_num_threads(1)
        self.monitor = monitor
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='grip-cnn')
        self.pending = None
        self.jobs = []
        self.discarded = []

    def due(self, step):
        return self.pending is None and self.monitor.due(step)

    def submit(self, image, state, action, *, step, metadata):
        if self.pending is not None:
            raise RuntimeError('Only one grip inference may be pending')
        snapshot = copy(self.monitor)
        snapshot.close = dict(self.monitor.close)
        snapshot.samples = []
        image = image.copy()
        state, action = list(state), list(action)
        job = dict(step=step, close_step=snapshot.close['step'],
                   submitted_monotonic=time.monotonic(), status='pending',
                   acquisition=dict(metadata['acquisition']))
        self.jobs.append(job)

        def infer():
            import torch
            row = snapshot.observe(image, state, action, step=step, eligible=True)
            row['cpu_threads']=torch.get_num_threads()
            return row, snapshot, time.monotonic()

        self.pending = dict(future=self.executor.submit(infer), job=job,
                            image=image, metadata=dict(metadata))

    def poll(self, step, *, apply=True):
        pending = self.pending
        if pending is None:
            return None
        wait_started=time.monotonic()
        close=self.monitor.close
        confirming=(apply and self.monitor.bad>0 and close is not None
                    and close['step']==pending['job']['close_step'])
        if not pending['future'].done():
            if not confirming:return None
            # Only a second empty-grasp confirmation may briefly hold control.
            # Normal monitoring never blocks the next action.
            pending['future'].result()
        waited=time.monotonic()-wait_started if confirming else 0.
        self.pending = None
        row, snapshot, completed = pending['future'].result()
        job = pending['job']
        job.update(completed_monotonic=completed, detector_seconds=row['detector_seconds'],
                   predicted_state=row['predicted_state'], probabilities=row['probabilities'],
                   confirmation_wait_seconds=waited,cpu_threads=row['cpu_threads'])
        close = self.monitor.close
        valid = apply and close is not None and close['step'] == job['close_step'] and not self.monitor.alarmed
        if not valid:
            reason = 'episode_ended' if not apply else 'grasp_cycle_changed'
            job.update(status='discarded', reason=reason)
            self.discarded.append(dict(sample=row, image=pending['image'], reason=reason))
            return None
        # The worker owns its snapshot. Never replace live control/closure state.
        self.monitor.bad = snapshot.bad
        self.monitor.alarmed = snapshot.alarmed
        self.monitor.last_step = snapshot.last_step
        self.monitor.previous_rgb = snapshot.previous_rgb
        self.monitor.previous_width = snapshot.previous_width
        row.update(background=True, sample_id=len(self.monitor.samples),
                   applied_step=step, applied_monotonic=time.monotonic(),
                   submitted_monotonic=job['submitted_monotonic'],
                   completed_monotonic=completed, steps_advanced=step-row['step'],
                   confirmation_wait_seconds=waited)
        self.monitor.samples.append(row)
        job.update(status='applied', applied_step=step)
        return row, pending['image'], pending['metadata']

    def shutdown(self, step):
        import torch
        try:
            self.executor.shutdown(wait=True)
            self.poll(step, apply=False)
        finally:
            torch.set_num_threads(self.previous_cpu_threads)
