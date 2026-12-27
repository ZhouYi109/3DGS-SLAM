"""Exact conditional exposure of ordered splats under correlated object deletion."""
from itertools import product

import torch


def prefix(x, keys):
    # Exclusive segmented sum. FP64 prevents drift across unrelated rays.
    i = torch.arange(len(x), device=x.device)
    starts = torch.where(keys != keys.roll(1), i, 0).cummax(0).values
    s = torch.cat([x.new_zeros(1, dtype=torch.float64), x.double().cumsum(0)])[:-1]
    return (s-s[starts]).float()


def exposure(alpha, ray, label, keep, power=2):
    """Return E[w_i^power | object's presence], exact on the supplied ray lists."""
    logt = power * torch.log1p(-alpha)
    key = ray.long()*len(keep)+label
    order = torch.argsort(key, stable=True)
    own = torch.empty_like(alpha)
    own[order] = prefix(logt[order], key[order])
    prob = keep[label]

    def mix(v):
        return torch.where(prob == 1, v, (1-prob+prob*v.exp()).log())

    log_all = prefix(mix(own+logt)-mix(own), ray)
    return alpha.pow(power)*(log_all-mix(own)+own).exp()


def enumerated(alpha, ray, label, keep, power):
    out = torch.zeros_like(alpha)
    for bits in product((0, 1), repeat=len(keep)):
        on = keep.new_tensor(bits)
        prob = torch.where(on.bool(), keep, 1-keep).prod()
        w = alpha*on[label]
        out += prob*(w*prefix(torch.log1p(-w), ray).exp()).pow(power)/keep[label]
    return out


def check():
    torch.manual_seed(83)
    worst = 0.
    for power in (1, 2):
        for _ in range(20):
            a = torch.rand(192)*.98
            ray = torch.arange(len(a))//12
            label = torch.randint(0, 5, a.shape)
            keep = torch.tensor([1., .5, .8, .6, .3])
            truth = enumerated(a, ray, label, keep, power)
            pred = exposure(a, ray, label, keep, power)
            worst = max(worst, float((truth-pred).abs().max()))
            torch.testing.assert_close(pred, truth, atol=3e-6, rtol=1e-5)
    return worst


if __name__ == '__main__':
    print(check())
