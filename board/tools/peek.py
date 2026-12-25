"""Read-only: prints each register as soon as it is read, so a bus error names its address. Reads are limited to the
DDR controller (0xFD070000-0xFD070FFF), the DDR QoS controller, the PL port registers and the USB wrappers.
    python3 -u peek.py ADDR [ADDR ...]   (hex)"""
import mmap, os, struct, sys
f = os.open("/dev/mem", os.O_RDONLY | os.O_SYNC)
ok = lambda a: 0xFD070000 <= a < 0xFD071000 or 0xFD090000 <= a < 0xFD091000 or 0xFD360000 <= a < 0xFD3C0000 or 0xFF9D0000 <= a < 0xFF9D0100 or 0xFF9E0000 <= a < 0xFF9E0100
for s in sys.argv[1:]:
    a = int(s, 16)
    if not ok(a): print(hex(a), "refused"); continue
    b = a & ~0xFFF; m = mmap.mmap(f, 0x1000, mmap.MAP_SHARED, mmap.PROT_READ, offset=b)
    print(hex(a), hex(struct.unpack_from("<I", m, a - b)[0]), flush=True); m.close()
