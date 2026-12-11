import torch
from lunar_hazard.models import UNet

def test_arbitrary_size_and_no_sigmoid():
    model=UNet(base_channels=8,depth=3); x=torch.randn(2,1,65,71); y=model(x)
    assert y.shape==(2,1,65,71) and (y.min()<0 or y.max()>1)
