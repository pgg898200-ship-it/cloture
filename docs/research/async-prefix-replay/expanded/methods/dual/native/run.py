"""Build, verify, and measure four native monitors on the same complete stream."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from engine.gate import _barrier_steps


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--slots',type=int,default=10_000_000)
    parser.add_argument('--trials',type=int,default=3)
    parser.add_argument('--out',type=Path,default=Path(__file__).with_name('results.json'))
    args = parser.parse_args()
    if not 513 <= args.slots <= 100_000_000 or args.trials < 1:
        parser.error('expected 513 to 100 million slots and at least one trial')
    opts = ['-std=c++17','-O3','-DNDEBUG','-Wall','-Wextra','-pedantic']
    with TemporaryDirectory() as tmp:
        compiler = 'g++'
        binary = Path(tmp)/'reduce'
        barriers = Path(tmp)/'barriers.bin'
        start = perf_counter()
        subprocess.run([compiler,*opts,Path(__file__).with_name('reduce.cpp'),'-o',binary],check=True)
        compile_time = perf_counter()-start
        start = perf_counter()
        steps = bytes(_barrier_steps(args.slots,20))
        barriers.write_bytes(steps)
        export_time = perf_counter()-start
        digest = sha256(steps).hexdigest()
        del steps
        doc = {'platform':platform.platform(), 'compiler':subprocess.check_output([compiler,'--version'],text=True).splitlines()[0],
               'flags':opts, 'threshold':20,'compile_wall_s':compile_time,
               'barrier_export_wall_s':export_time,'barrier_sha256':digest,
               'verification':json.loads(subprocess.check_output([binary,barriers,'verify'])),
               'runs':[]}
        names = ['indexed','ordered','coarse','hybrid']
        for _ in range(args.trials):
            for name in names:
                doc['runs'].append(json.loads(subprocess.check_output([binary,barriers,name])))
                args.out.write_text(json.dumps(doc,indent=2)+'\n')
            names = names[1:]+names[:1]


if __name__ == '__main__':
    main()
