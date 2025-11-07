import serial
import struct
import time

PORT = "/dev/" \
"ttyAMA10"
BAUDRATE = 115200

def read_tfluna(port=PORT, baud=BAUDRATE):
    ser = serial.Serial(port, baud, timeout=0.5)
    print(f"✅ Connected to {port} at {baud} baud")

    buffer = bytearray()
    valid_frames = 0
    bad_frames = 0

    while True:
        data = ser.read(1)
        if not data:
            continue

        buffer += data

        if len(buffer) > 20:
            buffer = buffer[-9:]

        while len(buffer) >= 9:
            if buffer[0] == 0x59 and buffer[1] == 0x59:
                frame = buffer[:9]
                buffer = buffer[9:]

                checksum = sum(frame[:8]) & 0xFF
                if checksum == frame[8]:
                    dist = struct.unpack('<H', frame[2:4])[0]
                    strength = struct.unpack('<H', frame[4:6])[0]
                    temp_raw = struct.unpack('<h', frame[6:8])[0]
                    temp = temp_raw / 8 - 256
                    valid_frames += 1

                    print(f"{dist:5d} cm | strength {strength:5d} | temp {temp:5.1f} °C")
                else:
                    bad_frames += 1
                    print(f"⚠️  Checksum mismatch ({bad_frames} bad, {valid_frames} good). Resyncing...")
                    buffer = buffer[1:]
            else:
                buffer = buffer[1:]

if __name__ == "__main__":
    try:
        read_tfluna()
    except KeyboardInterrupt:
        print("\n🛑 Stopped by user.")
