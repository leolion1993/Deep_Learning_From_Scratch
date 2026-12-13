import re, glob, os, sys
d = sys.argv[1]
def pat(f):
    L = [l for l in open(f).read().split('\n')]
    last = [l for l in L if l.strip().startswith('t=')]
    if not last or ('first seen' not in L[-2] + L[-1] and 'never' not in L[-2] + L[-1]): return '..'
    m = re.search(r'pattern ON\s+(\d+)/(\d+)\s+background ON\s+(\d+)/\d+(?:\s+\[A (\d+)/10\])?', last[-1])
    p, ps, b, a = m.groups(); bg = int(b) - (int(a) if a else 0)
    bgmax = max(int(re.search(r'background ON\s+(\d+)', l).group(1)) - (int(re.search(r'\[A (\d+)', l).group(1)) if '[A' in l else 0) for l in last)
    return f"{p}/{ps} bg{bg}(max{bgmax})" + (f" A{a}" if a else "")
def wta(f):
    L = open(f).read().split('\n'); r = [l for l in L if l.startswith('t=')]
    if len(r) < 6: return '..'
    m = re.findall(r'n(\d): A(\d+) B(\d+) C(\d+) D(\d+) bg(\d+)', r[-1])
    return " ".join(f"n{n}:{'ABCD'[[int(x) for x in (a,b,c,dd)].index(max(int(x) for x in (a,b,c,dd)))]}{max(int(x) for x in (a,b,c,dd))}bg{bg}" for n,a,b,c,dd,bg in m)
for tag in sorted({os.path.basename(f).rsplit('_',1)[0] for f in glob.glob(f'{d}/*_?.txt')}):
    print(tag, "|", " | ".join(f"{k} {pat(f'{d}/{tag}_{k}.txt')}" for k in "ABCDEFGHIJK" if os.path.exists(f'{d}/{tag}_{k}.txt')))
for f in sorted(glob.glob(f'{d}/*wta*')):
    print(os.path.basename(f), wta(f))
