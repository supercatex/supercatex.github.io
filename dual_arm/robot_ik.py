import math
from typing import Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np
import requests


ArmSide = Literal["left", "right"]
ControlMode = Literal["independent", "mirror"]
TrajectoryProfile = Literal["linear", "cubic", "quintic"]
RefFrame = Literal["torso", "shoulder"]


# ============================================================================
# 1. 機器人幾何參數與物理限位常數 (與 robot_fk_server.py 完全對齊)
# ============================================================================
DEFAULT_LINK_LENGTHS: Dict[str, float] = {
    "W": 0.18,            # 雙肩中心距 (m)
    "L1": 0.20,           # 大臂長度 (m)
    "L2": 0.20,           # 前臂總長 (m)
    "L3": 0.16,           # 腕部至 TCP 夾爪尖端長度 (m)
    "J1_cant_deg": 10.0,  # J1 肩俯仰軸線安裝偏角 (deg，J2 垂直向下為零點)
}

# 左右臂 7-DoF 物理關節活動範圍限位 [J1..J7] (單位: 度 deg)
JOINT_LIMITS_DEG: Dict[ArmSide, List[Tuple[float, float]]] = {
    "left": [
        (-180.0, 45.0),   # J1 肩俯仰 (Y)
        (-10.0, 190.0),   # J2 肩外展 (X, +Y側)
        (-90.0, 90.0),    # J3 臂自轉 (Z)
        (-135.0, 0.0),    # J4 肘俯仰 (Y)
        (-90.0, 90.0),    # J5 前臂轉 (Z)
        (-40.0, 40.0),    # J6 腕俯仰 (Y)
        (-45.0, 45.0),    # J7 腕側擺 (X)
    ],
    "right": [
        (-180.0, 45.0),   # J1 肩俯仰 (Y)
        (-190.0, 10.0),   # J2 肩外展 (X, -Y側)
        (-90.0, 90.0),    # J3 臂自轉 (Z)
        (-135.0, 0.0),    # J4 肘俯仰 (Y)
        (-90.0, 90.0),    # J5 前臂轉 (Z)
        (-40.0, 40.0),    # J6 腕俯仰 (Y)
        (-45.0, 45.0),    # J7 腕側擺 (X)
    ],
}

# 雙臂矢狀面 (XZ) 鏡像對稱符號係數 [J1, J2, J3, J4, J5, J6, J7]
MIRROR_SIGNS: List[float] = [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0]


# ============================================================================
# 2. 運動學與空間數學工具 (FK / 幾何雅可比 / DLS IK / 四元數 SLERP)
# ============================================================================
def clamp_joint_rad(val_rad: float, side: ArmSide, joint_idx: int) -> float:
    """將單一關節弧度限制在指定手臂的合法活動範圍內"""
    min_deg, max_deg = JOINT_LIMITS_DEG[side][joint_idx]
    return max(math.radians(min_deg), min(math.radians(max_deg), float(val_rad)))


def clamp_arm_rad(q_rad: Sequence[float], side: ArmSide) -> List[float]:
    """將 7 維關節弧度向量限制在合法物理限位內"""
    if len(q_rad) != 7:
        raise ValueError(f"{side} 臂關節陣列長度必須為 7，目前為 {len(q_rad)}")
    return [clamp_joint_rad(q_rad[i], side, i) for i in range(7)]


def mirror_arm_rad(q_rad: Sequence[float], target_side: ArmSide) -> List[float]:
    """依矢狀面鏡像規則轉換 7 維關節向量並套用目標手臂限位"""
    raw = [float(q_rad[i]) * MIRROR_SIGNS[i] for i in range(7)]
    return clamp_arm_rad(raw, target_side)


def time_scaling(u: float, profile: TrajectoryProfile = "quintic") -> float:
    """
    歸一化時間縮放函數 s(u) ∈ [0, 1], u ∈ [0, 1]:
      - 'linear' : 等速線性插值
      - 'cubic'  : 三次多項式平滑加減速 (起終點速度為 0)
      - 'quintic': 五次多項式平滑加減速 (起終點速度與加速度皆為 0)
    """
    t = max(0.0, min(1.0, float(u)))
    if profile == "linear":
        return t
    if profile == "cubic":
        return 3.0 * t * t - 2.0 * t * t * t
    if profile == "quintic":
        t3 = t * t * t
        return t3 * (10.0 - 15.0 * t + 6.0 * t * t)
    raise ValueError(f"不支援的軌跡插值曲線類型: {profile}")


def _mat4_mul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    return [
        [sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)]
        for i in range(4)
    ]


def rpy_to_rot_matrix(rx: float, ry: float, rz: float) -> List[List[float]]:
    """將固定軸 X-Y-Z (Roll=rx, Pitch=ry, Yaw=rz，弧度) 轉換為 3x3 旋轉矩陣 R = Rz(rz) @ Ry(ry) @ Rx(rx)"""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy,     cy * sx,                cy * cx],
    ]


def rot_matrix_to_rpy(R: List[List[float]]) -> Tuple[float, float, float]:
    """從 3x3 旋轉矩陣提取固定軸 X-Y-Z (rx, ry, rz) 歐拉角 (弧度)"""
    r11, r21, r31 = R[0][0], R[1][0], R[2][0]
    r32, r33 = R[2][1], R[2][2]
    r12, r22 = R[0][1], R[1][1]

    sy = math.sqrt(r11 * r11 + r21 * r21)
    if sy >= 1e-6:
        rx = math.atan2(r32, r33)
        ry = math.atan2(-r31, sy)
        rz = math.atan2(r21, r11)
    else:
        rx = math.atan2(-r22, r12)
        ry = math.atan2(-r31, sy)
        rz = 0.0
    return (rx, ry, rz)


def rot_matrix_to_quat(R: List[List[float]]) -> Tuple[float, float, float, float]:
    """將 3x3 旋轉矩陣轉換為單位四元數 (w, x, y, z)"""
    r00, r01, r02 = R[0][0], R[0][1], R[0][2]
    r10, r11, r12 = R[1][0], R[1][1], R[1][2]
    r20, r21, r22 = R[2][0], R[2][1], R[2][2]
    trace = r00 + r11 + r22

    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r21 - r12) / s
        y = (r02 - r20) / s
        z = (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
        w = (r21 - r12) / s
        x = 0.25 * s
        y = (r01 + r10) / s
        z = (r02 + r20) / s
    elif r11 > r22:
        s = math.sqrt(1.0 + r11 - r00 - r22) * 2.0
        w = (r02 - r20) / s
        x = (r01 + r10) / s
        y = 0.25 * s
        z = (r12 + r21) / s
    else:
        s = math.sqrt(1.0 + r22 - r00 - r11) * 2.0
        w = (r10 - r01) / s
        x = (r02 + r20) / s
        y = (r12 + r21) / s
        z = 0.25 * s

    norm = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    return (w / norm, x / norm, y / norm, z / norm)


def quat_to_rot_matrix(q: Tuple[float, float, float, float]) -> List[List[float]]:
    """將單位四元數 (w, x, y, z) 轉換為 3x3 旋轉矩陣"""
    w, x, y, z = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy)],
        [2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)],
    ]


def quat_slerp(
    q0: Tuple[float, float, float, float],
    q1: Tuple[float, float, float, float],
    t: float,
) -> Tuple[float, float, float, float]:
    """單位四元數球面線性插值 (SLERP)，確保三維空間姿態沿最短測地線平滑旋轉"""
    w0, x0, y0, z0 = q0
    w1, x1, y1, z1 = q1
    dot = w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1

    if dot < 0.0:
        w1, x1, y1, z1 = -w1, -x1, -y1, -z1
        dot = -dot

    if dot > 0.9995:
        w = w0 + t * (w1 - w0)
        x = x0 + t * (x1 - x0)
        y = y0 + t * (y1 - y0)
        z = z0 + t * (z1 - z0)
        norm = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
        return (w / norm, x / norm, y / norm, z / norm)

    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    sin_theta_0 = math.sin(theta_0)
    s0 = math.sin((1.0 - t) * theta_0) / sin_theta_0
    s1 = math.sin(t * theta_0) / sin_theta_0
    return (
        s0 * w0 + s1 * w1,
        s0 * x0 + s1 * x1,
        s0 * y0 + s1 * y1,
        s0 * z0 + s1 * z1,
    )


def compute_arm_fk_and_jacobian(
    q_rad: Sequence[float],
    side: ArmSide,
    lengths: Dict[str, float],
    frame: RefFrame = "torso",
) -> Tuple[List[List[float]], List[List[float]]]:
    """計算單側 7-DoF 機械臂的 4x4 齊次變換矩陣 T_ee 與 6x7 幾何雅可比矩陣 J"""
    q1, q2, q3, q4, q5, q6, q7 = q_rad
    W, L1, L2, L3 = lengths["W"], lengths["L1"], lengths["L2"], lengths["L3"]
    j1_cant_rad = math.radians(float(lengths.get("J1_cant_deg", 10.0)))
    side_sign = 1.0 if side == "left" else -1.0

    def rot_x(t: float) -> List[List[float]]:
        c, s = math.cos(t), math.sin(t)
        return [[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]]

    def rot_y(t: float) -> List[List[float]]:
        c, s = math.cos(t), math.sin(t)
        return [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]]

    def rot_z(t: float) -> List[List[float]]:
        c, s = math.cos(t), math.sin(t)
        return [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]

    def trans_y(dy: float) -> List[List[float]]:
        return [[1, 0, 0, 0], [0, 1, 0, dy], [0, 0, 1, 0], [0, 0, 0, 1]]

    def trans_z(dz: float) -> List[List[float]]:
        return [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, dz], [0, 0, 0, 1]]

    T = trans_y(side_sign * (W / 2.0)) if frame == "torso" else [
        [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]
    ]

    joint_steps = [
        (rot_x(side_sign * j1_cant_rad), rot_y(q1), (0.0, 1.0, 0.0)),
        (rot_x(-side_sign * j1_cant_rad), rot_x(q2), (1.0, 0.0, 0.0)),
        (None, rot_z(q3), (0.0, 0.0, 1.0)),
        (trans_z(-L1), rot_y(q4), (0.0, 1.0, 0.0)),
        (trans_z(-L2), rot_z(q5), (0.0, 0.0, 1.0)),
        (None, rot_y(q6), (0.0, 1.0, 0.0)),
        (None, rot_x(q7), (1.0, 0.0, 0.0)),
    ]

    axes: List[Tuple[float, float, float]] = []
    pivots: List[Tuple[float, float, float]] = []

    for pre_tf, rot_tf, local_axis in joint_steps:
        if pre_tf is not None:
            T = _mat4_mul(T, pre_tf)
        ax, ay, az = local_axis
        wx = T[0][0] * ax + T[0][1] * ay + T[0][2] * az
        wy = T[1][0] * ax + T[1][1] * ay + T[1][2] * az
        wz = T[2][0] * ax + T[2][1] * ay + T[2][2] * az
        axes.append((wx, wy, wz))
        pivots.append((T[0][3], T[1][3], T[2][3]))
        T = _mat4_mul(T, rot_tf)

    T_ee = _mat4_mul(T, trans_z(-L3))
    px, py, pz = T_ee[0][3], T_ee[1][3], T_ee[2][3]

    J = [[0.0] * 7 for _ in range(6)]
    for i in range(7):
        wx, wy, wz = axes[i]
        rx_p = px - pivots[i][0]
        ry_p = py - pivots[i][1]
        rz_p = pz - pivots[i][2]
        J[0][i] = wy * rz_p - wz * ry_p
        J[1][i] = wz * rx_p - wx * rz_p
        J[2][i] = wx * ry_p - wy * rx_p
        J[3][i] = wx
        J[4][i] = wy
        J[5][i] = wz

    return T_ee, J


def _solve_linear_6x6(A: List[List[float]], b: List[float]) -> List[float]:
    """高斯消去法 (含部分主元選取) 求解 6x6 線性方程組 A * x = b"""
    n = 6
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[pivot_row] = M[pivot_row], M[col]
        piv = M[col][col]
        if abs(piv) < 1e-12:
            continue
        inv_piv = 1.0 / piv
        for j in range(col, n + 1):
            M[col][j] *= inv_piv
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                factor = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= factor * M[col][j]
    return [M[i][n] for i in range(n)]


def _orientation_error_vec(R_target: List[List[float]], R_cur: List[List[float]]) -> List[float]:
    """計算 SO(3) 旋轉誤差向量 e_w = log(R_target @ R_cur^T) (弧度)"""
    R_err = [
        [sum(R_target[i][k] * R_cur[j][k] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]
    trace = R_err[0][0] + R_err[1][1] + R_err[2][2]
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
    theta = math.acos(cos_theta)

    vx = R_err[2][1] - R_err[1][2]
    vy = R_err[0][2] - R_err[2][0]
    vz = R_err[1][0] - R_err[0][1]

    if theta < 1e-6:
        return [0.5 * vx, 0.5 * vy, 0.5 * vz]
    if math.pi - theta > 1e-4:
        scale = theta / (2.0 * math.sin(theta))
        return [scale * vx, scale * vy, scale * vz]

    ux = math.sqrt(max(0.0, (R_err[0][0] + 1.0) * 0.5))
    uy = math.sqrt(max(0.0, (R_err[1][1] + 1.0) * 0.5))
    uz = math.sqrt(max(0.0, (R_err[2][2] + 1.0) * 0.5))
    if ux >= uy and ux >= uz:
        uy = math.copysign(uy, R_err[0][1] + R_err[1][0])
        uz = math.copysign(uz, R_err[0][2] + R_err[2][0])
    elif uy >= ux and uy >= uz:
        ux = math.copysign(ux, R_err[0][1] + R_err[1][0])
        uz = math.copysign(uz, R_err[1][2] + R_err[2][1])
    else:
        ux = math.copysign(ux, R_err[0][2] + R_err[2][0])
        uy = math.copysign(uy, R_err[1][2] + R_err[2][1])
    norm = math.sqrt(ux * ux + uy * uy + uz * uz) or 1.0
    return [theta * ux / norm, theta * uy / norm, theta * uz / norm]


def solve_arm_ik(
    target_xyz: Sequence[float],
    target_rot: Optional[List[List[float]]],
    side: ArmSide,
    lengths: Dict[str, float],
    q_init: Sequence[float],
    frame: RefFrame = "torso",
    max_iters: int = 120,
    continuous_tracking: bool = False,
) -> Tuple[List[float], float, float, bool]:
    """
    阻尼最小二乘法 (DLS) + 零空間姿態正則化 7-DoF 逆向運動學求解器
    參數:
      - continuous_tracking: 若為 True (連續軌跡追蹤模式)，僅從 q_init 單一種子求解以確保關節速度連續不跳變
    返回:
      (q_rad, pos_err_m, ori_err_rad, converged)
    """
    side_sign = 1.0 if side == "left" else -1.0
    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    solve_ori = target_rot is not None

    q_comfort = clamp_arm_rad(
        [-0.35, side_sign * 0.25, 0.0, -0.65, 0.0, 0.0, 0.0],
        side,
    )

    if continuous_tracking:
        seeds: List[List[float]] = [clamp_arm_rad(q_init, side)]
    else:
        seeds = [
            clamp_arm_rad(q_init, side),
            q_comfort[:],
            clamp_arm_rad([-1.1, side_sign * 0.35, 0.0, -1.05, 0.0, 0.0, 0.0], side),
            clamp_arm_rad([-1.5, side_sign * 0.85, 0.0, -0.85, 0.0, 0.0, 0.0], side),
            clamp_arm_rad([0.0, 0.0, 0.0, -0.35, 0.0, 0.0, 0.0], side),
        ]

    w_pos = 1.0
    w_ori = 0.28 if solve_ori else 0.0
    damping_sq = 0.015 ** 2
    null_gain = 0.04 if continuous_tracking else 0.06

    best_q = seeds[0][:]
    best_cost = float("inf")
    best_pos_err = float("inf")
    best_ori_err = float("inf")

    for seed_idx, seed_q in enumerate(seeds):
        q = seed_q[:]
        pos_err = float("inf")
        ori_err = 0.0

        for _ in range(max_iters):
            T_cur, J = compute_arm_fk_and_jacobian(q, side, lengths, frame=frame)
            ex = tx - T_cur[0][3]
            ey = ty - T_cur[1][3]
            ez = tz - T_cur[2][3]
            pos_err = math.sqrt(ex * ex + ey * ey + ez * ez)

            if solve_ori and target_rot is not None:
                R_cur = [T_cur[0][:3], T_cur[1][:3], T_cur[2][:3]]
                ew = _orientation_error_vec(target_rot, R_cur)
                ori_err = math.sqrt(ew[0] * ew[0] + ew[1] * ew[1] + ew[2] * ew[2])
            else:
                ew = [0.0, 0.0, 0.0]
                ori_err = 0.0

            if pos_err < 1e-5 and (not solve_ori or ori_err < 1e-4):
                break

            e_vec = [
                w_pos * ex,
                w_pos * ey,
                w_pos * ez,
                w_ori * ew[0],
                w_ori * ew[1],
                w_ori * ew[2],
            ]
            Jw = [
                [w_pos * J[0][j] for j in range(7)],
                [w_pos * J[1][j] for j in range(7)],
                [w_pos * J[2][j] for j in range(7)],
                [w_ori * J[3][j] for j in range(7)],
                [w_ori * J[4][j] for j in range(7)],
                [w_ori * J[5][j] for j in range(7)],
            ]

            A = [[0.0] * 6 for _ in range(6)]
            for r in range(6):
                for c in range(r, 6):
                    s = sum(Jw[r][k] * Jw[c][k] for k in range(7))
                    if r == c:
                        s += damping_sq
                    A[r][c] = s
                    A[c][r] = s

            y = _solve_linear_6x6(A, e_vec)
            dq_task = [sum(Jw[r][j] * y[r] for r in range(6)) for j in range(7)]

            g_post = [null_gain * (q_comfort[j] - q[j]) for j in range(7)]
            Jg = [sum(Jw[r][j] * g_post[j] for j in range(7)) for r in range(6)]
            z = _solve_linear_6x6(A, Jg)
            dq_null = [g_post[j] - sum(Jw[r][j] * z[r] for r in range(6)) for j in range(7)]

            dq = [dq_task[j] + dq_null[j] for j in range(7)]
            max_step = max(abs(v) for v in dq)
            if max_step > 0.25:
                scale = 0.25 / max_step
                dq = [v * scale for v in dq]

            q = clamp_arm_rad([q[j] + dq[j] for j in range(7)], side)

        cost = pos_err + 0.15 * ori_err
        if cost < best_cost:
            best_cost = cost
            best_q = q[:]
            best_pos_err = pos_err
            best_ori_err = ori_err

        if seed_idx == 0 and best_pos_err < 5e-4 and (not solve_ori or best_ori_err < 5e-3):
            break

    converged = best_pos_err < 2e-3 and (not solve_ori or best_ori_err < 2e-2)
    return best_q, best_pos_err, best_ori_err, converged


if __name__ == "__main__":

    xyz = (0.4, 0.20, 0.10)
    target_rot = rpy_to_rot_matrix(0.00, -np.pi / 2, 0.00)
    side: Literal["left", "right"] = "left"
    q_init = [0.0] * 7
    frame: Literal["torso", "shoulder"] = "torso"

    q_sol, pos_err, ori_err, converged = solve_arm_ik(
        target_xyz=xyz,
        target_rot=target_rot,
        side=side,
        lengths=DEFAULT_LINK_LENGTHS,
        q_init=q_init,
        frame=frame,
        continuous_tracking=False,
    )
    print(q_sol)
    print(pos_err, ori_err, converged)

    """
    更新伺服器全局變量中的雙臂電機位置:
    支援 JSON 欄位:
      - left_rad:  [float x 7] (左臂目標弧度)
      - left_deg:  [float x 7] (左臂目標角度，若同時提供則以 left_rad 優先)
      - right_rad: [float x 7] (右臂目標弧度)
      - right_deg: [float x 7] (右臂目標角度，若同時提供則以 right_rad 優先)
      - link_lengths: {"W": ..., "L1": ..., "L2": ..., "L3": ..., "J1_cant_deg": ...} (選填)
    """
    data = {
        "left_rad": q_sol,
        "right_rad": [0.0] * 7,
        "link_lengths": DEFAULT_LINK_LENGTHS,
    }
    res = requests.post(url="http://127.0.0.1:5000/api/motors", json=data)
    print(res.text)
