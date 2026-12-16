"""MP4 box reader: python mp4.py in.mp4 [fast.mp4]. Prints the tracks; with a second name moves the index to the front (Fast Start)."""
import sys, struct


def boxes(d, a, b):
    while a + 8 <= b:
        n, k = struct.unpack('>I4s', d[a:a + 8]); h = 8
        if n == 1: n = struct.unpack('>Q', d[a + 8:a + 16])[0]; h = 16
        if n == 0: n = b - a
        yield k.decode('latin1'), a, h, n; a += n


def find(d, path, a=0, b=None):
    b = len(d) if b is None else b
    for k, p, h, n in boxes(d, a, b):
        if k == path[0]:
            if len(path) == 1: yield p, h, n
            else: yield from find(d, path[1:], p + h, p + n)


d = bytearray(open(sys.argv[1], 'rb').read()); top = [(k, p, n) for k, p, h, n in boxes(d, 0, len(d))]
if len(sys.argv) > 2:
    mo = next(q for q in top if q[0] == 'moov'); md = next(q for q in top if q[0] == 'mdat')
    if mo[1] > md[1]:
        m = bytearray(d[mo[1]:mo[1] + mo[2]])
        for nm, fmt in (('stco', 'I'), ('co64', 'Q')):
            for p, h, n in find(m, ['moov', 'trak', 'mdia', 'minf', 'stbl', nm]):
                c = struct.unpack('>I', m[p + h + 4:p + h + 8])[0]; f = '>%d%s' % (c, fmt); q = p + h + 8; z = struct.calcsize(f)
                m[q:q + z] = struct.pack(f, *(v + mo[2] for v in struct.unpack(f, m[q:q + z])))
        d = d[:md[1]] + m + d[md[1]:mo[1]] + d[mo[1] + mo[2]:]
    open(sys.argv[2], 'wb').write(d); top = [(k, p, n) for k, p, h, n in boxes(d, 0, len(d))]
print('order', [k for k, _, _ in top], 'bytes', len(d))
for p, h, n in find(d, ['moov', 'trak']):
    g = lambda *q: next(find(d, list(q), p + h, p + n)); a, b, c = g('mdia', 'mdhd'); v = d[a + b]
    ts, du = struct.unpack('>IQ', d[a + b + 20:a + b + 32]) if v else struct.unpack('>II', d[a + b + 12:a + b + 20])
    a, b, c = g('mdia', 'minf', 'stbl', 'stsd'); cod = d[a + b + 12:a + b + 16].decode(); a2, b2, c2 = g('mdia', 'minf', 'stbl', 'stsz'); cnt = struct.unpack('>I', d[a2 + b2 + 8:a2 + b2 + 12])[0]
    e = a + b + 8; info = '%dx%d' % struct.unpack('>HH', d[e + 32:e + 36]) if cod.startswith('avc') else '%d ch %d Hz' % (struct.unpack('>H', d[e + 24:e + 26])[0], struct.unpack('>H', d[e + 32:e + 34])[0])
    print(cod, info, 'samples', cnt, 'seconds %.3f' % (du / ts), 'per second %.2f' % (cnt / (du / ts)))
