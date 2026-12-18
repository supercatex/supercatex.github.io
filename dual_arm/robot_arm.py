from robstride_dynamics import RobstrideBus, Motor, ParameterType
import time 
import requests
import numpy as np 
from robot_ik import *
import sys 


# sudo ip link set can0 up type can bitrate 1000000
# sudo ip link set can0 down


class RobotArm(object):
    def __init__(self, config):
        self.config = config
        self.bus = RobstrideBus(
            channel=self.config["can"], 
            bitrate=self.config["bitrate"],
            motors=self.config["motors"],
            # calibration=config["calibration"]
        )

    def connect(self):
        self.bus.connect()

        print("Using PP mode.")
        for k, _ in self.config["motors"].items():
            print(k)
            self.bus.disable(k)
            self.bus.write(k, ParameterType.MODE, 1)
            self.bus.write(k, ParameterType.PP_VELOCITY_MAX, self.config["PP_VELOCITY_MAX"])
            self.bus.enable(k)

    def get_joints(self):
        pos = []
        for k, _ in self.config["motors"].items():
            x = self.bus.read(k, ParameterType.MECHANICAL_POSITION)
            pos.append(x)
        return pos 

    def move_joints(self, q1, q2, q3, q4, q5, q6, q7):
        cur_pos = self.get_joints()
        q = [q1, q2, q3, q4, q5, q6, q7]
        for i, (k, _) in enumerate(self.config["motors"].items()):
            if i >= len(q): continue

            limit_min, limit_max, op = self.config["limits"][k]
            limit_min, limit_max = np.deg2rad(limit_min), np.deg2rad(limit_max)
            q[i] = max(limit_min, min(q[i], limit_max)) * op

            x = cur_pos[i]
            print(_, ":", x)
            if abs(x + np.pi * 2) < abs(x): q[i] -= np.pi * 2 
            if abs(x - np.pi * 2) < abs(x): q[i] += np.pi * 2

            self.bus.write(k, ParameterType.POSITION_TARGET, q[i])

    def move_endpoint(self, side: Literal["left", "right"], x, y, z, rx, ry, rz, continuous_tracking=False):
        xyz = (x, y, z)
        target_rot = rpy_to_rot_matrix(rx, ry, rz)
        q_init = self.get_joints()[:7]
        frame: Literal["torso", "shoulder"] = "torso"
    
        q_sol, pos_err, ori_err, converged = solve_arm_ik(
            target_xyz=xyz,
            target_rot=target_rot,
            side=side,
            lengths=DEFAULT_LINK_LENGTHS,
            q_init=q_init,
            frame=frame,
            continuous_tracking=continuous_tracking,
        )
        return q_sol, pos_err, ori_err, converged


def sync_with_server_arm_state():
    global arm_R, arm_L

    hz = 20
    while True:
        t1 = time.time()

        res = requests.get(url="http://127.0.0.1:5000/api/state")
        data = res.json()
        
        q_R = data["right_rad"]
        q_L = data["left_rad"]
        arm_R.move_joints(*q_R)
        arm_L.move_joints(*q_L)

        time.sleep(max(0.0, 1.0 / hz - (time.time() - t1)))


if __name__ == "__main__":
    can_left = "can2"
    can_right = "can3"

    if len(sys.argv) >= 3:
        can_left = sys.argv[1]
        can_right = sys.argv[2]

    arm_R = RobotArm(
        config={
            "can": can_right,
            "bitrate": 1_000_000,
            "motors": {
                "R1": Motor(id=21, model="rs-02"),
                "R2": Motor(id=22, model="rs-00"),
                "R3": Motor(id=23, model="rs-00"),
                "R4": Motor(id=24, model="rs-00"),
                "R5": Motor(id=25, model="rs-05"),
                "R6": Motor(id=26, model="rs-05"),
                "R7": Motor(id=27, model="rs-05"),
                "R8": Motor(id=28, model="rs-05")
            },
            "limits": {
                "R1": (-125.0, + 45.0, +1), # (-180.0, 45.0),   # J1 肩俯仰 (Y)
                "R2": (-145.0, +  0.0, -1), # (-10.0, 190.0),   # J2 肩外展 (X, +Y側)
                "R3": (- 85.0, + 85.0, +1), # (-90.0, 90.0),    # J3 臂自轉 (Z)
                "R4": (-130.0, +  0.0, +1), # (-135.0, 0.0),    # J4 肘俯仰 (Y)
                "R5": (- 85.0, + 85.0, +1), # (-90.0, 90.0),    # J5 前臂轉 (Z)
                "R6": (- 40.0, + 40.0, +1), # J6 腕俯仰 (Y)
                "R7": (- 45.0, + 45.0, -1), # J7 腕側擺 (X)
                "R8": (- 90.0, + 90.0, +1)
            },
            "PP_VELOCITY_MAX": 1.0
        }
    )
    arm_L = RobotArm(
        config={
            "can": can_left,
            "bitrate": 1_000_000,
            "motors": {
                "L1": Motor(id=11, model="rs-02"),
                "L2": Motor(id=12, model="rs-00"),
                "L3": Motor(id=13, model="rs-00"),
                "L4": Motor(id=14, model="rs-00"),
                "L5": Motor(id=15, model="rs-05"),
                "L6": Motor(id=16, model="rs-05"),
                "L7": Motor(id=17, model="rs-05"),
                "L8": Motor(id=18, model="rs-05")
            },
            "limits": {
                "L1": (-125.0, + 45.0, -1), # (-180.0, 45.0),   # J1 肩俯仰 (Y)
                "L2": (-  0.0, +145.0, -1), # (-10.0, 190.0),   # J2 肩外展 (X, +Y側)
                "L3": (- 85.0, + 85.0, +1), # (-90.0, 90.0),    # J3 臂自轉 (Z)
                "L4": (-130.0, +  0.0, -1), # (-135.0, 0.0),    # J4 肘俯仰 (Y)
                "L5": (- 85.0, + 85.0, +1), # (-90.0, 90.0),    # J5 前臂轉 (Z)
                "L6": (- 40.0, + 40.0, -1), # J6 腕俯仰 (Y)
                "L7": (- 45.0, + 45.0, -1), # J7 腕側擺 (X)
                "L8": (- 90.0, + 90.0, +1)
            },
            "PP_VELOCITY_MAX": 1.0
        }
    )

    arm_R.connect()
    arm_L.connect()
    # print("R:", arm_R.get_joints())
    # while True:
        # time.sleep(1)
        # print("L:", [round(x, 2) for x in arm_L.get_joints()])

    input("PRESS ENTER")

    sync_with_server_arm_state()

    # R_q = [-0.98, -0.99, +0.14, -1.58, -1.21, +0.69, -0.35]
    # R_q[1] *= -1
    # R_q[6] *= -1
    # arm.move_joints(*R_q)
    # while True:
    #     time.sleep(1)

    # q_sol, pos_err, ori_err, converged = arm.move_endpoint("right", +0.30, -0.15, -0.00, 0.0, -np.pi / 2, 0.0)
    # print(q_sol)
    # print(pos_err, ori_err, converged)

    # q_sol[1] *= -1
    # q_sol[6] *= -1
    # arm.move_joints(*q_sol)

    # input()
    # arm.move_joints(*([0.0]*7))
    # while True:
    #     time.sleep(1)
