import json
from statistics import median

d = json.load(open('backend/cache/73dec642074ea0ea15a09fd86e079b23a90074d9a75036e63c91a143d5500ad1.json'))
dur = d['audio']['durationSeconds']
fb = d['features']
beats = d['beats']
downs = d['downbeats']


def lb(v, t):
    lo, hi = 0, len(v)
    while lo < hi:
        m = (lo + hi) // 2
        if v[m] < t:
            lo = m + 1
        else:
            hi = m
    return lo


def avg(vs, a, b):
    i0 = lb(fb['times'], a)
    i1 = min(len(fb['times']), lb(fb['times'], b))
    return sum(vs[i0:i1]) / max(1, i1 - i0)


print('duration', round(dur, 2))
seg = [b for b in beats if 75 <= b <= 135]
iv = [b2 - b1 for b1, b2 in zip(seg, seg[1:]) if 0.15 < b2 - b1 < 1.2]
print('median beat interval 75-135s', round(median(iv), 3), 'bpm', round(60 / median(iv), 1))
print('sections:')
for s in d['songProfile']['sections']:
    print('  %5.2f-%5.2f  E=%0.3f C=%0.3f bands=%s motif=%d' % (
        s['start'], s['end'], s['energy'], s['change'],
        [round(x, 2) for x in s['bands']], s['motif']))
print('RMS/bright/onset by 5s (65-140):')
for t in range(65, 140, 5):
    print('  %3d-%3d: rms=%0.3f bright=%0.3f onset=%0.3f' % (
        t, t + 5, avg(fb['rms'], t, t + 5), avg(fb['brightness'], t, t + 5),
        avg(fb['onsetStrength'], t, t + 5)))
print('Beats 78-118:', [round(b, 2) for b in beats if 78 <= b <= 118])
print('Downs 78-118:', [round(b, 2) for b in downs if 78 <= b <= 118])
# Full-track downbeats, for score snapping.
targets = [1.5, 30, 46, 64, 80.3, 90.5, 102, 115.2, 126, 138.7, 150, 162, 192, 210, 234, 258, 270, 276]
print('Snap targets -> nearest downbeat:')
for t in targets:
    best = min(downs, key=lambda d: abs(d - t))
    print('  target %6.2f -> %6.2f (d=%+.2f)' % (t, best, best - t))
# RMS at the launch boundaries to confirm the energy jump.
for a, b in [(62, 78), (78, 84), (84, 102), (102, 114), (126, 138), (138, 150), (162, 210), (270, 276)]:
    print('rms %3d-%3d: %0.3f' % (a, b, avg(fb['rms'], a, b)))