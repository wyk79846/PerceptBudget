"""Temporal wrist monitors: residual image encoders and measured jaw aperture."""
import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self,source,target,stride=1):
        super().__init__()
        self.main=nn.Sequential(nn.Conv2d(source,target,3,stride,padding=1,bias=False),
            nn.BatchNorm2d(target),nn.ReLU(),nn.Conv2d(target,target,3,padding=1,bias=False),
            nn.BatchNorm2d(target))
        self.skip=(nn.Identity() if source==target and stride==1 else
            nn.Sequential(nn.Conv2d(source,target,1,stride,bias=False),nn.BatchNorm2d(target)))

    def forward(self,x):
        return torch.relu(self.main(x)+self.skip(x))


class TemporalGripCNN(nn.Module):
    """Previous/current RGB share one encoder; proprioception contains no labels."""
    def __init__(self, *, channels=(16,32,64,96,128)):
        super().__init__()
        a,b,c,d,e=channels
        self.features=nn.Sequential(nn.Conv2d(6,a,5,2,2,bias=False),nn.BatchNorm2d(a),nn.ReLU(),
            ResidualBlock(a,b,2),ResidualBlock(b,c,2),ResidualBlock(c,d,2),
            ResidualBlock(d,e))
        self.visual=nn.Sequential(nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(e*16,64),
            nn.ReLU(),nn.Dropout(.1))
        self.proprioception=nn.Sequential(nn.Linear(2,16),nn.ReLU())
        self.classifier=nn.Linear(80,2)

    def forward(self,images,gripper):
        visual=self.visual(self.features(images))
        state=self.proprioception(gripper)
        return self.classifier(torch.cat((visual,state),dim=1))


class SmallTemporalGripCNN(TemporalGripCNN):
    """Opt-in half-width encoder; temporal inputs and state features are unchanged."""
    def __init__(self):
        super().__init__(channels=(8,16,32,48,64))


class MediumTemporalGripCNN(TemporalGripCNN):
    """Opt-in 302k-parameter encoder with the original temporal and jaw inputs."""
    def __init__(self):
        super().__init__(channels=(12,24,48,64,80))
