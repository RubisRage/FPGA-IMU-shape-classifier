import serial, struct

START1, START2 = 0xAA, 0x55
PAYLOAD = 24
FRAME   = 2 + PAYLOAD + 2

ser = serial.Serial("/dev/ttyUSB1", 4000000, timeout=1)
buf = bytearray()

while True:
    buf += ser.read(ser.in_waiting or 1)
    i = buf.find(bytes([START1, START2]))
    if i < 0 or len(buf) - i < FRAME:
        # keep last byte in case the start marker was split
        if len(buf) > 1:
            del buf[:-1]
        continue
    if buf[i + FRAME - 2] != 0x0D or buf[i + FRAME - 1] != 0x0A:
        del buf[:i + 1]                  # false sync, drop one byte
        continue
    ax, ay, az, gx, gy, gz = struct.unpack_from("<6f", buf, i + 2)
    print(f"A=({ax:+.3f},{ay:+.3f},{az:+.3f}) g G=({gx:+.3f},{gy:+.3f},{gz:+.3f}) dps")
    del buf[:i + FRAME]
