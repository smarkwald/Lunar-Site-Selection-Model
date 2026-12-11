import torch
from lunar_hazard.training.losses import masked_bce_loss, dice_loss

def test_ignore_pixels_do_not_change_loss():
    logits=torch.tensor([[[[0.,100.]]]]); target=torch.tensor([[[1,255]]])
    assert torch.allclose(masked_bce_loss(logits,target),torch.tensor(0.6931472),atol=1e-5)

def test_all_ignored_is_differentiable_zero():
    logits=torch.randn(1,1,2,2,requires_grad=True); loss=dice_loss(logits,torch.full((1,2,2),255)); loss.backward()
    assert loss.item()==0 and logits.grad is not None
