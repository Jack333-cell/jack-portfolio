"""Minimal uncompressed multi-page TIFF writer/reader (little-endian, one strip per page)."""
import struct
import numpy as np

_DT = {np.dtype('uint16'): (16, 1), np.dtype('float32'): (32, 3)}


def write_tiff(path, stack, description=""):
    stack = np.ascontiguousarray(stack)
    if stack.ndim == 2:
        stack = stack[None]
    n, h, w = stack.shape
    bits, fmt = _DT[stack.dtype]
    desc = description.encode('ascii') + b'\x00'
    with open(path, 'wb') as f:
        f.write(b'II*\x00')
        f.write(struct.pack('<I', 0))  # placeholder first IFD offset
        prev_ptr = 4
        for i in range(n):
            data = stack[i].astype(stack.dtype.newbyteorder('<')).tobytes()
            d_off = f.tell()
            f.write(data)
            desc_off = None
            if i == 0 and description:
                desc_off = f.tell()
                f.write(desc)
            if f.tell() % 2:
                f.write(b'\x00')
            ifd_off = f.tell()
            tags = [(256, 4, 1, w), (257, 4, 1, h), (258, 3, 1, bits), (259, 3, 1, 1),
                    (262, 3, 1, 1)]
            if desc_off is not None:
                tags.append((270, 2, len(desc), desc_off))
            tags += [(273, 4, 1, d_off), (277, 3, 1, 1), (278, 4, 1, h),
                     (279, 4, 1, len(data)), (284, 3, 1, 1), (339, 3, 1, fmt)]
            f.write(struct.pack('<H', len(tags)))
            for tag, typ, cnt, val in tags:
                if typ == 3:
                    f.write(struct.pack('<HHIHH', tag, typ, cnt, val, 0))
                else:
                    f.write(struct.pack('<HHII', tag, typ, cnt, val))
            nxt = f.tell()
            f.write(struct.pack('<I', 0))
            cur = f.tell()
            f.seek(prev_ptr)
            f.write(struct.pack('<I', ifd_off))
            f.seek(cur)
            prev_ptr = nxt


def read_tiff(path):
    raw = np.fromfile(path, dtype=np.uint8)
    b = raw.tobytes()
    assert b[:4] == b'II*\x00'
    off = struct.unpack_from('<I', b, 4)[0]
    pages, desc = [], ""
    while off:
        nt = struct.unpack_from('<H', b, off)[0]
        t = {}
        for k in range(nt):
            tag, typ, cnt = struct.unpack_from('<HHI', b, off + 2 + 12 * k)
            if typ == 3 and cnt == 1:
                val = struct.unpack_from('<H', b, off + 2 + 12 * k + 8)[0]
            else:
                val = struct.unpack_from('<I', b, off + 2 + 12 * k + 8)[0]
            t[tag] = (typ, cnt, val)
        w, h, bits = t[256][2], t[257][2], t[258][2]
        fmt = t.get(339, (3, 1, 1))[2]
        dt = '<u2' if (bits == 16 and fmt == 1) else '<f4'
        if 270 in t and not desc:
            typ, cnt, val = t[270]
            desc = b[val:val + cnt].rstrip(b'\x00').decode('ascii')
        so = t[273][2]
        pages.append(np.frombuffer(b, dtype=dt, count=w * h, offset=so).reshape(h, w))
        off = struct.unpack_from('<I', b, off + 2 + 12 * nt)[0]
    return np.array(pages), desc
