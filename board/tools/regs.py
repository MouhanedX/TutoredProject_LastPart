"""ZynqMP memory-port registers (the same addresses as the 5 Dec tests, all known to read safely).
    python3 regs.py                      print them
    python3 regs.py ADDR VALUE [...]     write one or more registers (hex), then print
Writes are limited to the PL port registers (AFIFM, 0xFD36xxxx-0xFD3Bxxxx) and the DDR QoS controller's throttling
registers (QOS_CTRL 0xFD090004, RD_HPR/RD_LPR/WR thresholds 0xFD090008-0xFD090010) and the port 0 bits of DDRC_URGENT
(0xFD090510: bit 0 = port 0 writes urgent, bit 1 = port 0 reads urgent); a reboot restores everything."""
import mmap, os, struct, sys
f = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
def rd(a):
    b = a & ~0xFFF; m = mmap.mmap(f, 0x1000, offset=b); v = struct.unpack_from("<I", m, a - b)[0]; m.close(); return v
def wr(a, v):
    if not (0xFD360000 <= a < 0xFD3C0000 or 0xFD090004 <= a <= 0xFD090010 or (a == 0xFD090510 and v <= 3)):
        sys.exit("refused: only AFIFM, DDR QoS throttling and DDRC_URGENT port 0 bits may be written")
    b = a & ~0xFFF; m = mmap.mmap(f, 0x1000, offset=b); struct.pack_into("<I", m, a - b, v); m.close()
a = sys.argv[1:]
for i in range(0, len(a) - 1, 2): wr(int(a[i], 16), int(a[i + 1], 16))
for base, n in [(0xFD360000,'HPC0'),(0xFD370000,'HPC1'),(0xFD380000,'HP0'),(0xFD390000,'HP1'),(0xFD3A0000,'HP2'),(0xFD3B0000,'HP3')]:
    print(n, 'RDISSUE', rd(base+4), 'RDQOS', rd(base+8), 'WRISSUE', rd(base+0x18), 'WRQOS', rd(base+0x1C))
print('DDR QoS: PORT_TYPE', hex(rd(0xFD090000)), 'QOS_CTRL', hex(rd(0xFD090004)), 'RD_HPR', rd(0xFD090008), 'RD_LPR', rd(0xFD09000C), 'WR', rd(0xFD090010), 'URGENT', hex(rd(0xFD090510)))
