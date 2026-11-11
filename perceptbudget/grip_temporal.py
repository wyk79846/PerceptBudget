"""Larger wrist monitor: residual image encoder plus measured jaw aperture."""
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
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(6,16,5,2,2,bias=False),nn.BatchNorm2d(16),nn.ReLU(),
            ResidualBlock(16,32,2),ResidualBlock(32,64,2),ResidualBlock(64,96,2),
            ResidualBlock(96,128))
        self.visual=nn.Sequential(nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(2048,64),
            nn.ReLU(),nn.Dropout(.1))
        self.proprioception=nn.Sequential(nn.Linear(2,16),nn.ReLU())
        self.classifier=nn.Linear(80,2)

    def forward(self,images,gripper):
        visual=self.visual(self.features(images))
        state=self.proprioception(gripper)
        return self.classifier(torch.cat((visual,state),dim=1))
