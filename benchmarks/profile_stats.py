"""Read an nsys profile of benchmarks/profile_omm.py (exported to SQLite) and print where a step's time goes:
  python benchmarks/profile_stats.py omm_prof.sqlite
(nsys export --type sqlite omm_prof.nsys-rep, or nsys stats, writes the .sqlite.)
Prints: kernel time per step; list rebuilds by cause (drift, barostat step, re-sort, after a move); and on steps with
no rebuild, the time from the gather to the pair kernel's start, the pair kernels per step, the pair kernel's own time,
and how long after the mesh's last kernel the pairs finish (> 0: the pairs are the step's last branch).
"""
import bisect, collections, sqlite3, statistics as S, sys

import os
if not os.path.isfile(sys.argv[1]): sys.exit(f'{sys.argv[1]}: no such file (nsys profile --export=sqlite writes it)')
db = sqlite3.connect(f'file:{sys.argv[1]}?mode=ro', uri=True)   # read-only, so a wrong name is not created empty
if not db.execute("select 1 from sqlite_master where name = 'CUPTI_ACTIVITY_KIND_KERNEL'").fetchone():
    sys.exit(f'{sys.argv[1]}: no kernels recorded (an empty or unfinished profile, or nsys without --trace=cuda)')
rows = db.execute("select s.value, k.start, k.end, k.streamId from CUPTI_ACTIVITY_KIND_KERNEL k "
                  "join StringIds s on s.id = k.shortName order by k.start").fetchall()
steps = [st for n, st, en, _ in rows if n == 'stepUnits']
if not steps: sys.exit('no stepUnits kernels: not a profile of omm\'s fused loop')
N = len(steps)
idx = lambda t: bisect.bisect_right(steps, t)
tot = collections.defaultdict(float); cnt = collections.Counter()
for n, st, en, _ in rows: tot[n] += (en - st) / 1e3; cnt[n] += 1
print(f'{N} steps; kernel time per step (us), top 20:')
for n in sorted(tot, key=tot.get, reverse=True)[:20]: print(f'  {n:28s} {tot[n] / N:7.1f}   launches/step {cnt[n] / N:5.2f}')
span = (rows[-1][2] - rows[0][1]) / 1e3 / N
print(f'wall (first kernel to last) per step: {span:.1f} us')

reb = set(idx(st) for n, st, en, _ in rows if n == 'buildLists' and en - st > 15000)
baro = set(idx(st) for n, st, en, _ in rows if n == 'ommBaroTrial')
res = set(idx(st) for n, st, en, _ in rows if n == 'layoutColumns')
c = collections.Counter('re-sort' if r in res else 'barostat step' if r in baro else 'after a move' if r - 1 in baro else 'drift' for r in reb)
print(f'rebuild steps {len(reb)} of {N}: ' + ', '.join(f'{k} {v}' for k, v in c.most_common()))

by = collections.defaultdict(list)
for r in rows: by[idx(r[1])].append(r)
wait, ends, own, npair = [], [], [], []
for i, ks in by.items():
    if i in reb or i in baro or i in res or i == 0 or i >= N: continue
    g = [k for k in ks if k[0] == 'gatherSlots']; p = [k for k in ks if k[0] == 'groupForcesT']; m = [k for k in ks if k[0] == 'interpolateForces']
    if not (g and p and m): continue
    work = max(p, key=lambda k: k[2] - k[1])
    wait.append((work[1] - g[0][2]) / 1e3); own.append((work[2] - work[1]) / 1e3)
    ends.append((max(k[2] for k in p) - m[-1][2]) / 1e3); npair.append(len(p))
if wait:
    print(f'steps with no rebuild ({len(wait)}), medians: gather end -> pair kernel start {S.median(wait):.1f} us; '
          f'pair kernel {S.median(own):.1f} us; pairs end {S.median(ends):+.1f} us after the mesh; '
          f'pair launches per step {S.median(npair):.0f}')
