"""Independent finite-roster oracle with no imports from the implementation under test.

Times are arbitrary ordered integers on one clock, origin is the manifest release.
For the strongest block-count baseline, a block's submitted reports reveal its
number of wins/losses, not their positions. A contiguous baseline can also use
its exact prefix. The code takes the first verdict from either source of evidence.
"""
from functools import lru_cache
from itertools import product
from fractions import Fraction


@lru_cache(maxsize=1024)
def cutoffs(n, target):
    p, h = 1, 0
    out = [n+1]
    for k in range(1, n+1):
        while p < target << k:
            p *= 3
            h += 1
        out.append(h)
    return out


def crossing(bits, threshold):
    wealth = Fraction(1)
    for bit in bits:
        wealth *= Fraction(1+2*bit, 2)
        if wealth >= threshold:
            return True
    return False


def all_worlds(partial, threshold):
    answers = {crossing(world, threshold) for world in product(*[(0,1) if x is None else (x,) for x in partial])}
    return answers.pop() if len(answers) == 1 else None


def exact(partial, h):
    known = possible = 0
    could = False
    for k, v in enumerate(partial, 1):
        known += v == 1
        possible += v != 0
        if known >= h[k]:
            return True
        could |= possible >= h[k]
    return None if could else False


def contiguous(partial, h):
    n = len(partial)
    k = wins = 0
    while k < n and partial[k] is not None:
        wins += partial[k]
        k += 1
        if wins >= h[k]:
            return True
    return False if wins + n-k < h[n] else None


def block_bound(partial, h, width):
    # Include the exact contiguous baseline when requesting a comparable decision.
    known = possible = 0
    could = False
    for a in range(0, len(partial), width):
        block = partial[a:a+width]
        high = len(block) - block.count(0)
        known += block.count(1)
        if known >= h[a+len(block)]:
            return True
        # For an optimistic completion all available wins are placed at the
        # front of the block. Wealth increases until that point and decreases after.
        if a+high:
            could |= possible + high >= h[a+high]
        possible += high
    return None if could else False


def combined(partial, h, width):
    # Preserve the exact contiguous prefix then summarize remaining blocks.
    # Inside any fully known block preserve every original internal prefix.
    n = len(partial)
    k = known = 0
    while k < n and partial[k] is not None:
        known += partial[k]
        k += 1
        if known >= h[k]:
            return True
    possible = known
    could = False
    while k < n:
        end = min(n, ((k//width)+1)*width)
        block = partial[k:end]
        if None not in block:
            for offset, win in enumerate(block, k+1):
                known += win
                possible += win
                if known >= h[offset]:
                    return True
                could |= possible >= h[offset]
        else:
            high = len(block)-block.count(0)
            if k+high:
                could |= possible+high >= h[k+high]
            known += block.count(1)
            possible += high
            if known >= h[end]:
                return True
        k = end
    return None if could else False


def verify():
    states = coarse_worlds = 0
    # Direct enumeration, with a Fraction-valued trajectory in every completion.
    for n in range(1,8):
        for target in (2, 3, 5, 20):
            h = cutoffs(n,target)
            for state in product((0,1,None), repeat=n):
                result = exact(state,h)
                assert result is all_worlds(state,target)
                simple = contiguous(state,h)
                assert simple is None or simple is result
                states += 1
                for width in (1,2,3,4,n):
                    block = block_bound(state,h,width)
                    assert block is None or block is result
                    if width==1:
                        assert block is result
                    coarse_worlds+=1
    return {'partial_states':states,'block_checks':coarse_worlds}


def decision_times(labels, ends, origin, widths=(2,8,16,32)):
    n = len(ends)
    h = cutoffs(n,20)
    clocks = sorted(set([origin]+ends))
    result = {}
    outcome = exact(labels,h)
    for name, method in [('exact', exact), ('contiguous', contiguous)]+[
        (f'block_{width}', lambda state,h,width=width: combined(state,h,width)) for width in widths
    ]:
        low,high=0,len(clocks)-1
        while low<high:
            mid=(low+high)//2
            t=clocks[mid]
            partial=[y if e<=t else None for y,e in zip(labels,ends)]
            if method(partial,h) is None:
                low=mid+1
            else:
                high=mid
        t=clocks[low]
        assert method([y if e<=t else None for y,e in zip(labels,ends)],h) is outcome
        result[name]=t
    assert all(result['exact']<=v<=result['contiguous'] for v in result.values())
    return outcome,result


if __name__=='__main__':
    import json
    print(json.dumps(verify(),indent=2))
