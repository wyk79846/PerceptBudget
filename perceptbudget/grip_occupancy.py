"""Optional wrist occupancy classifiers, independent of the VLA and FlashRT."""
import torch
from torch import nn


class GripOccupancyCNN(nn.Module):
    def __init__(self, pool_grid=2):
        super().__init__()
        blocks=[];previous=3
        for width in (8,16,32,64):
            blocks.extend([nn.Conv2d(previous,width,3,stride=2,padding=1,bias=False),
                           nn.BatchNorm2d(width),nn.ReLU()])
            previous=width
        self.features=nn.Sequential(*blocks)
        self.head=nn.Sequential(nn.AdaptiveAvgPool2d((pool_grid,pool_grid)),nn.Flatten(),
                                nn.Linear(64*pool_grid*pool_grid,32),nn.ReLU(),nn.Linear(32,2))

    def forward(self,images):
        return self.head(self.features(images))


def occupancy_state(probabilities,confidence):
    """Return held/empty/unknown; confidence is calibrated, not a visibility oracle."""
    score,index=probabilities.max(-1)
    thresholds=torch.as_tensor(confidence,device=score.device,dtype=torch.float64)
    if thresholds.ndim:thresholds=thresholds[index]
    else:thresholds=thresholds.expand_as(score)
    return [(("held","empty")[int(i)] if float(p)>=confidence else 'unknown')
            for p,i,confidence in zip(score,index,thresholds)]


class GripOccupancyMonitor:
    """RGB occupancy during a commanded grasp, independent of simulator labels.

    Start imaging on closure, but alarm only after actual upward arm motion.
    Confirmation can require two empty samples, or allow an empty/unknown pair.
    An opening command resets the cycle.
    CPU execution keeps the CNN off the VLA's GPU stream during Continue.
    """
    def __init__(self, checkpoint=None, *, interval=5, confirmation=2, predictor=None,
                 confidence=None, confirmation_policy='empty_twice'):
        import time
        if confirmation_policy not in ('empty_twice','empty_or_unknown'):
            raise ValueError('Unknown grip confirmation policy')
        self.interval=interval;self.confirmation=confirmation
        self.confirmation_policy=confirmation_policy;self.confirmation_window=[]
        self.close=None;self.last_control=None;self.last_step=None
        self.bad=0;self.alarmed=False;self.samples=[]
        self.predictor=predictor
        self.model=None
        self.temporal=False;self.previous_rgb=None;self.previous_width=None
        if predictor is None:
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
            self.temporal=saved.get('architecture') in ('TemporalGripCNN','SmallTemporalGripCNN','MediumTemporalGripCNN')
            with torch.random.fork_rng(devices=[]):
                if self.temporal:
                    from perceptbudget.grip_temporal import TemporalGripCNN,SmallTemporalGripCNN,MediumTemporalGripCNN
                    model_type={'TemporalGripCNN':TemporalGripCNN,'SmallTemporalGripCNN':SmallTemporalGripCNN,
                                'MediumTemporalGripCNN':MediumTemporalGripCNN}[saved['architecture']]
                    self.model=model_type().eval()
                else:self.model=GripOccupancyCNN(pool_grid=saved.get('pool_grid',2)).eval()
            self.model.load_state_dict(saved['state_dict'])
            self.confidence=saved['confidence']
            self.temperature=float(saved.get('temperature',1.))
            self.input_size=int(saved['input_size'])
        else:
            self.confidence=confidence;self.input_size=128;self.temperature=1.
        self.loaded_monotonic=time.monotonic()

    def on_control(self, action, state=None, *, step=None):
        g=float(action[6]);z=float(state[2])
        if g<=-.2:
            self.close=None;self.bad=0;self.alarmed=False;self.last_step=None
            self.confirmation_window.clear()
            self.previous_rgb=None;self.previous_width=None
        elif g>=.2 and self.close is None:
            self.close=dict(step=step,z=self.last_control['z'] if self.last_control else z,
                            carrying_window=False)
        if self.close is not None and g>=.2 and z-self.close['z']>=.02:
            self.close['carrying_window']=True
        self.last_control=dict(step=step,z=z,g=g)

    def due(self, step):
        return bool(self.close is not None and not self.alarmed
                    and (self.last_step is None or step-self.last_step>=self.interval))

    def grasp_check_due(self):
        return False

    def observe(self, image, state, action, *, step, eligible=True):
        import time
        import numpy as np
        from PIL import Image
        started=time.monotonic()
        if self.close is None or float(action[6])<.2:
            raise ValueError('Occupancy images require an active closed-gripper cycle')
        rgb=np.asarray(Image.fromarray(image).resize((self.input_size,self.input_size),
                       Image.Resampling.BILINEAR))
        inputs=torch.from_numpy(rgb.transpose(2,0,1).copy()).float().unsqueeze(0)/255.
        width=abs(float(state[6])-float(state[7]));previous_step=None
        gripper=None
        if self.temporal:
            previous=self.previous_rgb if self.previous_rgb is not None else rgb
            previous_step=self.last_step if self.previous_rgb is not None else step
            old_width=self.previous_width if self.previous_width is not None else width
            before=torch.from_numpy(previous.transpose(2,0,1).copy()).float().unsqueeze(0)/255.
            inputs=torch.cat((before,inputs),dim=1)
            gripper=torch.tensor([[width/.08,(width-old_width)/.08]],dtype=torch.float32)
        prepared=time.monotonic()
        with torch.inference_mode():
            if self.temporal:logits=self.model(inputs,gripper)
            elif self.predictor is not None:logits=None
            else:logits=self.model(inputs)
            probs=(self.predictor(inputs) if logits is None else (logits/self.temperature).softmax(1))
        probabilities=probs[0].tolist()
        predicted=occupancy_state(probs,self.confidence)[0]
        cutoff=(self.confidence[int(probs[0].argmax())] if isinstance(self.confidence,(list,tuple))
                else self.confidence)
        stage=bool(self.close['carrying_window'])
        if self.confirmation_policy=='empty_twice':
            self.bad=self.bad+1 if eligible and stage and predicted=='empty' else 0
            confirmed=self.bad>=self.confirmation
        else:
            if eligible and stage and predicted in ('empty','unknown'):
                self.confirmation_window.append(predicted)
                self.confirmation_window=self.confirmation_window[-self.confirmation:]
            else:
                self.confirmation_window.clear()
            self.bad=len(self.confirmation_window)
            confirmed=(self.bad>=self.confirmation and 'empty' in self.confirmation_window)
        alarm=bool(not self.alarmed and confirmed)
        if alarm:self.alarmed=True
        row=dict(step=step,eligible=bool(eligible),alarm=alarm,
            reason='cnn_confirmed_empty_carry' if alarm else 'cnn_'+predicted,
            predicted_state=predicted,probabilities=probabilities,
            confidence_threshold=cutoff,class_confidence_thresholds=self.confidence,
            temperature=self.temperature,confirmation_count=self.bad,
            confirmation_policy=self.confirmation_policy,
            **(dict(confirmation_states=list(self.confirmation_window),
                    confirmation_empty_count=self.confirmation_window.count('empty'))
               if self.confirmation_policy=='empty_or_unknown' else {}),
            temporal_previous_step=previous_step,gripper_width_m=width,
            gripper_features=gripper[0].tolist() if gripper is not None else None,
            close_step=self.close['step'],close_z_m=self.close['z'],
            eef_lift_m=float(state[2])-self.close['z'],carrying_window=stage,
            gripper_command=float(action[6]),device='cpu',
            input_kind='temporal_wrist_rgb_and_gripper' if self.temporal else 'raw_wrist_rgb',
            network_input_shape=list(inputs.shape),
            input_shape=list(rgb.shape),preprocess_seconds=prepared-started,
            forward_seconds=time.monotonic()-prepared,detector_seconds=time.monotonic()-started)
        self.samples.append(row);self.last_step=step
        if self.temporal:self.previous_rgb=rgb.copy();self.previous_width=width
        return row
