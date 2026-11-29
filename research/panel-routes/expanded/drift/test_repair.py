"""Exhaust every physical placement through five slots, including old-to-old moves."""
import unittest


from repair import plan


def partitions(n):
    if not n:
        yield ()
        return
    bit=1<<(n-1)
    for groups in partitions(n-1):
        yield (*groups,bit)
        for i in range(len(groups)):
            yield (*groups[:i],groups[i]|bit,*groups[i+1:])


def changed_masks(original, final):
    """Match any subset of new groups to distinct old physical domains."""
    def search(index, used, same):
        if index == len(final):
            yield ((1<<sum(g.bit_count() for g in original))-1) ^ same
            return
        yield from search(index+1,used,same)
        for i, before in enumerate(original):
            if not used >> i & 1:
                yield from search(index+1,used|1<<i,same|(before&final[index]))
    return set(search(0,0,0))


class RepairTests(unittest.TestCase):
    def test_against_physical_assignments(self):
        for n in range(1,6):
            partitions_n=list(partitions(n))
            for initial in partitions_n:
                best={}
                for final in partitions_n:
                    for moved in changed_masks(initial,final):
                        # Enumerate every possible masked set of drifted voters.
                        affected={k:0 for k in range(n+1)}
                        drift=moved
                        while True:
                            k=drift.bit_count()
                            affected[k]=max(affected[k],max((g|drift).bit_count() for g in final))
                            if not drift:
                                break
                            drift=(drift-1)&moved
                        for k in range(n+1):
                            max_lost=max(affected[j] for j in range(k+1))
                            for t in range((n-1)//2-max_lost+1):
                                best[k,t]=min(best.get((k,t),n+1),moved.bit_count())
                for k in range(n+1):
                    for t in range(n+1):
                        sizes=[s.bit_count() for s in initial]
                        self.assertEqual(plan(sizes,k,t).moves,best.get((k,t)),(sizes,k,t))

    def test_full_ten_slot_frontier(self):
        self.assertEqual([plan([5,5],k).moves for k in range(5)],[2,4,6,8,None])
        self.assertEqual([plan([5,5],1,t).moves for t in range(4)],[4,6,8,None])
        self.assertEqual(plan([5,5],1,1).new_routes,(2,2,2))
        self.assertEqual(plan([5,5],1).new_routes,(4,))
        self.assertEqual(plan([3,3,2,2],10).moves,0)


if __name__=="__main__":
    unittest.main()
