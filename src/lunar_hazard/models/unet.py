import torch
from torch import nn
import torch.nn.functional as F

class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        groups=next(g for g in range(min(8,cout),0,-1) if cout%g==0)
        super().__init__(nn.Conv2d(cin,cout,3,padding=1,bias=False),nn.GroupNorm(groups,cout),nn.ReLU(inplace=True),
                         nn.Conv2d(cout,cout,3,padding=1,bias=False),nn.GroupNorm(groups,cout),nn.ReLU(inplace=True))

class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_channels=16, depth=4):
        super().__init__(); channels=[base_channels*2**i for i in range(depth)]
        self.encoders=nn.ModuleList(); prev=in_channels
        for c in channels: self.encoders.append(ConvBlock(prev,c)); prev=c
        self.bottleneck=ConvBlock(channels[-1],channels[-1]*2); prev=channels[-1]*2
        self.upconvs=nn.ModuleList(); self.decoders=nn.ModuleList()
        for c in reversed(channels):
            self.upconvs.append(nn.ConvTranspose2d(prev,c,2,2)); self.decoders.append(ConvBlock(c*2,c)); prev=c
        self.head=nn.Conv2d(base_channels,out_channels,1)
    def forward(self,x):
        original=x.shape[-2:]; multiple=2**len(self.encoders); ph=(-original[0])%multiple; pw=(-original[1])%multiple
        x=F.pad(x,(0,pw,0,ph)); skips=[]
        for encoder in self.encoders: x=encoder(x); skips.append(x); x=F.max_pool2d(x,2)
        x=self.bottleneck(x)
        for up,decoder,skip in zip(self.upconvs,self.decoders,reversed(skips)): x=decoder(torch.cat([up(x),skip],1))
        return self.head(x)[...,:original[0],:original[1]]
    @property
    def parameter_count(self): return sum(p.numel() for p in self.parameters())
