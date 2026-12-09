import struct, serial, time, sys, threading

START1, START2 = 0xAA, 0x55
PAYLOAD = 24
FRAME   = 2 + PAYLOAD + 2

def _parser():
    buf = bytearray()
    def step(chunk):
        nonlocal buf
        out = []
        buf += chunk
        while True:
            i = buf.find(bytes((START1, START2)))
            if i < 0:
                if len(buf) > 1: del buf[:-1]
                break
            if len(buf) - i < FRAME:
                if i: del buf[:i]
                break
            if buf[i + FRAME - 2] != 0x0D or buf[i + FRAME - 1] != 0x0A:
                del buf[:i + 1]
                continue
            out.append(struct.unpack_from("<6f", buf, i + 2))
            del buf[:i + FRAME]
        return out
    return step

def _drain_while(ser, prompt):
    """Keep reading/discarding in the background while the user does the
    physical action, so nothing accumulates in the OS/driver buffer."""
    stop = threading.Event()
    def reader():
        while not stop.is_set():
            n = ser.in_waiting
            if n: ser.read(n)
            else: time.sleep(0.005)
    t = threading.Thread(target=reader, daemon=True)
    t.start()
    try:
        input(prompt)
    finally:
        stop.set(); t.join(timeout=1.0)
        ser.reset_input_buffer()          # safety net

def acquire(ser, duration, gyro_motion_dps=10.0,
            still_frames=50, wait_timeout=60.0):
    """Wait until the board is still (|gyro| below threshold for
    still_frames consecutive frames), then average for `duration` s.
    Any motion frame resets everything."""
    step = _parser()
    sums  = [0.0]*6
    n     = 0
    still = 0
    t_avg = None
    t0    = time.time()
    thr2  = gyro_motion_dps * gyro_motion_dps
    while True:
        for f in step(ser.read(ser.in_waiting or 1)):
            gx, gy, gz = f[3], f[4], f[5]
            if gx*gx + gy*gy + gz*gz > thr2:
                sums = [0.0]*6; n = 0; still = 0; t_avg = None
                continue
            if t_avg is None:
                still += 1
                if still < still_frames:
                    continue
                t_avg = time.time()
            for k in range(6):
                sums[k] += f[k]
            n += 1
        if t_avg is None and time.time() - t0 > wait_timeout:
            raise RuntimeError(
                f"never settled (|g| > {gyro_motion_dps} dps for "
                f"{wait_timeout:.0f}s). Board still moving?")
        if t_avg is not None and time.time() - t_avg >= duration:
            return [s/n for s in sums], n

def collect(ser, seconds, **kw):
    return acquire(ser, seconds, **kw)

def main():
    port = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyUSB1"
    ser  = serial.Serial(port, 4000000, timeout=1)
    time.sleep(0.2); ser.reset_input_buffer()

    # ---- 1) GYRO BIAS ----
    # _drain_while(ser, "GYRO: board on stable surface, motionless. "
    #                   "Enter to start: ")
    # # g, n = collect(ser, 180)
    # bgx, bgy, bgz = g[3], g[4], g[5]
    # print(f"\ngyro  ({n} samples)")
    # print(f"  b_gx={bgx:+.6f}  b_gy={bgy:+.6f}  b_gz={bgz:+.6f}  dps")

    # ---- 2) ACCEL FLAT ----
    _drain_while(ser, "ACCEL pos1: flat, +Z up, at rest. Enter to start: ")
    a1, n1 = collect(ser, 5.0)
    print(f"\nflat    ({n1})  A=({a1[0]:+.4f},{a1[1]:+.4f},{a1[2]:+.4f})")

    # ---- 3) ACCEL FLIPPED ----
    _drain_while(ser, "ACCEL pos2: flip 180 deg about X (or Y), at rest. "
                      "Enter to start: ")
    a2, n2 = collect(ser, 5.0)
    print(f"flipped ({n2})  A=({a2[0]:+.4f},{a2[1]:+.4f},{a2[2]:+.4f})")

    ba   = [(a1[k] + a2[k]) * 0.5 for k in range(3)]
    half = [(a1[k] - a2[k]) * 0.5 for k in range(3)]
    gmag = max(abs(v) for v in half)
    units = "g" if 0.8 < gmag < 1.2 else ("m/s^2" if 8.0 < gmag < 11.0 else "?")

    print(f"\n|r1-r2|/2 ~ {gmag:.4f}  -> units '{units}'")
    print("\n== copy into integration ==")
    # print(f"  gyro_bias  = [{bgx:+.6f}, {bgy:+.6f}, {bgz:+.6f}]  # dps")
    print(f"  accel_bias = [{ba[0]:+.6f}, {ba[1]:+.6f}, {ba[2]:+.6f}]  # {units}")

if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        print("hello")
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
