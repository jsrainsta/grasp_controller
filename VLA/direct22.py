import torch
from torch import nn
NAME='V2.2_20261215'

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(5766))
        self.register_buffer('std',torch.ones(5766))
        self.visual=nn.Sequential(nn.Dropout(.25),nn.Linear(5120,96),nn.LayerNorm(96),nn.GELU())
        self.side=nn.Sequential(nn.Linear(640,32),nn.LayerNorm(32),nn.GELU())
        self.action=nn.Sequential(nn.Linear(145,96),nn.GELU(),nn.Dropout(.15),nn.Linear(96,11))

    def fit(self,z,q):
        x=torch.cat((z,q),1)
        self.mean.copy_(x.mean(0))
        self.std.copy_(x.std(0).clamp_min(1e-5))
        self.std[-6:].clamp_min_(3)

    def forward(self,a,z,q):
        x=(torch.cat((z,q),1)-self.mean)/self.std
        return a+self.action(torch.cat((self.visual(x[:,:5120]),self.side(x[:,5120:-6]),x[:,-6:],a),1))
