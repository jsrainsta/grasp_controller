import torch
from torch import nn
ACTIONS=('READY','LOOK_UP','LOOK_DOWN','NOT_FOUND')
TARGETS=('med_003','erythromycin','hydrocortisone_butyrate')

def features(grid,out,target,focus=False):
    m=out[torch.arange(len(grid),device=grid.device),target]
    weight=m[:,0].flatten(1).softmax(1).view(-1,1,8,8)
    if focus:
        col=weight.sum(2,keepdim=True)
        attention=nn.functional.max_pool2d(col,(1,3),stride=1,padding=(0,1))
        grid=grid*(.12+attention)
    cls=nn.functional.one_hot(target,3).float()[:,:,None,None].expand(-1,-1,8,8)
    return torch.cat([grid,cls*4,weight*10,m[:,:1].clamp(-8,8),m[:,1:]*weight*40],1)

class Decision(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(width+9,64,1),nn.GroupNorm(8,64),nn.GELU(),
            nn.Conv2d(64,48,3,padding=1),nn.GELU(),nn.AdaptiveAvgPool2d((8,2)),nn.Flatten(),
            nn.Dropout(.25),nn.Linear(768,64),nn.GELU(),nn.Linear(64,4))
    def forward(self,x):return self.net(x)

