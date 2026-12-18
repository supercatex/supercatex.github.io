from robstride_dynamics import RobstrideBus, Motor, ParameterType
import os
import subprocess


# sudo ip link set can0 up type can bitrate 1000000
# sudo ip link set can0 down

def scan_motors(channel: str):
    global can_ports
    try:
        res = RobstrideBus.scan_channel(channel)
        for k, v in res.items():
            print(k, v[1])
        can_ports[channel] = res
    except Exception as e:
        print(e)


if __name__ == "__main__":
    can_ports = {}
    for i in range(12):
        can_port = f"can{i}"
        print(can_port)
        subprocess.call(f"sudo ip link set {can_port} down", shell=True)
        subprocess.call(f"sudo ip link set {can_port} up type can bitrate 1000000", shell=True)
        scan_motors(can_port)
        print()
        print()

    print(can_ports)
    for k, v in can_ports.items():
        print(k)
        for kk, vv in v.items():
            print(k, v)
            