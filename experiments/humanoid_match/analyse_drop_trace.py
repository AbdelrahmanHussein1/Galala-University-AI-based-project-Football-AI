"""Summarise the drop-ball traces: where the ball lay and what the nearest players were doing."""
import csv, glob, collections, statistics as st
rows = []
for f in sorted(glob.glob('experiments/humanoid_match/drop_trace_*.csv')):
    rows += list(csv.DictReader(open(f)))
n = len(rows)
print("drop balls:", n)
f = lambda r, k: float(r[k]) if r[k] != '' else float('nan')
edge = [f(r, 'edgeDist') for r in rows]
print("ball distance to the nearest board: median %.1f m; within 2 m: %d (%.0f%%), within 3.5 m: %d (%.0f%%)" % (
    st.median(edge), sum(e < 2 for e in edge), 100 * sum(e < 2 for e in edge) / n, sum(e < 3.5 for e in edge), 100 * sum(e < 3.5 for e in edge) / n))
corner = sum(1 for r in rows if abs(f(r, 'ballX')) > 5.5 and abs(f(r, 'ballZ')) > 9.5)
print("in a corner (|x|>5.5 and |z|>9.5): %d (%.0f%%)" % (corner, 100 * corner / n))
print("ball speed at drop: median %.2f m/s" % st.median(f(r, 'ballSpeed') for r in rows))
for k in ('p1Activity', 'p2Activity', 'p3Activity', 'p4Activity'):
    print(k, dict(collections.Counter(r[k] for r in rows)))
print("nearest player distance: median %.1f m; within 2 m: %d, within 1 m: %d" % (
    st.median(f(r, 'p1Dist') for r in rows), sum(f(r, 'p1Dist') < 2 for r in rows), sum(f(r, 'p1Dist') < 1 for r in rows)))
print("nearest player speed: median %.2f m/s; nearly still (<0.3): %d" % (st.median(f(r, 'p1Speed') for r in rows), sum(f(r, 'p1Speed') < 0.3 for r in rows)))
print("last toucher:", dict(collections.Counter(r['lastToucher'] for r in rows)))
print("nearest is last toucher's team:", sum(r['p1Team'] == r['lastToucher'] for r in rows))
