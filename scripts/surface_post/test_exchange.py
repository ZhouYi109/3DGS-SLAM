"""CPU checks for the two geometric approximations. Run in SurfacePost env."""
import unittest
import torch
from exchange import affinity,coverage_prices


def surface(position):
    x = torch.as_tensor(position,dtype=torch.float64)
    q = x.new_zeros((len(x),4))
    q[:,0] = 1
    s = x.new_tensor([.04,.02,.003]).repeat(len(x),1)
    return dict(xyz=x,quat=q,scale=s,opacity=x.new_full((len(x),),.8))


class TestExchange(unittest.TestCase):
    def test_removal(self):
        grid = [[i*.2,0,0] for i in range(10)]
        live = surface(grid)
        new = surface([[i*.2,.4,0] for i in range(10)])
        n = live['xyz'].new_tensor([[0,0,1.]])
        sample = (live['xyz'][:1],n,.025)
        price,reward,base = coverage_prices(live,new,sample,False)
        self.assertGreater(price[0],0)
        self.assertEqual(reward.sum(),0)
        for i in range(10):
            rest = {k:torch.cat([v[:i],v[i+1:]]) for k,v in live.items()}
            remaining = affinity(rest,sample)[0].max()
            torch.testing.assert_close(base-remaining,price[i])

    def test_support(self):
        live = surface([[.04,0,.003]]*8)
        n = live['xyz'].new_tensor([[0,0,1.]])
        sample = (torch.zeros_like(n),n,.025)
        w = affinity(live,sample,footprint=True)[0]
        expected = .8*torch.exp(w.new_tensor(-.5*(1+(.012/.025)**2)))
        torch.testing.assert_close(w,expected.expand_as(w))
        # Rotate the scene and probe 90 degrees about y.
        live['xyz'][:] = live['xyz'].new_tensor([.003,0,-.04])
        live['quat'][:] = live['quat'].new_tensor([1,0,1,0])*2**(-.5)
        sample = (torch.zeros_like(n),n.new_tensor([[1,0,0]]),.025)
        torch.testing.assert_close(affinity(live,sample,footprint=True)[0],w)

    def test_addition(self):
        live = surface([[1,0,0]]*8)
        proposed = surface([[0,0,0]]+[[1,0,0]]*7)
        n = live['xyz'].new_tensor([[0,0,1.]])
        sample = (torch.zeros_like(n),n,.025)
        price,reward,base = coverage_prices(live,proposed,sample,False)
        self.assertEqual(price.sum(),0)
        torch.testing.assert_close(base+reward.sum(),affinity(proposed,sample)[0].max())


if __name__=='__main__':
    unittest.main()
