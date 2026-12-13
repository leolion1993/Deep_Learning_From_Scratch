import re, glob, os
rows = {}
for f in sorted(glob.glob('os.path.join(os.path.dirname(os.path.abspath(__file__)), '[sl]*_*_*.txt')')):
    c, j, k = os.path.basename(f)[:-4].split('_')
    L = open(f).read().strip().split('\n')
    last = [l for l in L if l.strip().startswith('t=')]
    if not last: continue
    m = re.search(r'pattern ON\s+(\d+)/(\d+)\s+background ON\s+(\d+)/(\d+)(?:\s+\[A (\d+)/10\])?', last[-1])
    full = re.search(r'first seen at: (\d+)', L[-1])
    p, ps, b, bs, a = m.groups()
    bg = int(b) - (int(a) if a else 0)
    s = f"{p}/{ps} bg{bg}" + (f" A{a}" if a else "") + (f" @{full.group(1)}" if full else "")
    rows.setdefault((c, j), {})[k] = s
for (c, j), d in sorted(rows.items()):
    print(f"{c:5s} jump {j:4s}: " + " | ".join(f"{k} {d.get(k,'-')}" for k in "ABCDEFGHIJK"))
