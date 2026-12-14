"""
雙臂 7-DoF 人形機器人末端可控範圍 (Workspace & Controllability) 測定工具
========================================================================
功能說明:
1. 混合邊界增強蒙地卡羅採樣 (Hybrid Boundary-Enhanced Monte Carlo FK, N=200,000):
   - 結合均勻隨機採樣、伸展外包絡採樣與關節限位極值採樣，消除 7-DoF 維度詛咒對外殼極值的低估
   - 計算左臂 / 右臂在 {Torso} 全局坐標系與 {L0}/{R0} 肩部坐標系下的 X/Y/Z 物理極限範圍
   - 統計體素化可達空間體積 (L / m³) 與不同高度 Z 切面的水平作業半徑包絡
2. 3D 網格逆向運動學可控性與靈巧度掃描 (3D Grid IK & Manipulability Scan):
   - 測定三種典型控制工況下的實際可控範圍 (位置誤差 < 2 mm, 姿態誤差 < 1.5°):
     (a) 自由姿態位置控制 (Position-Only 3-DoF)
     (b) 水平前向作業姿態 (Forward Grasp: rx=0°, ry=-90°, rz=0°)
     (c) 垂直向下抓取姿態 (Downward Grasp: rx=0°, ry=0°, rz=0°)
   - 計算 Yoshikawa 靈巧度指標 w = sqrt(det(J * J^T))，定位遠離奇異點的「黃金操作區間」
3. 結果匯出與視覺化連動:
   - 自動輸出結構化測定報告 `workspace_report.json`
   - 若偵測到 `robot_fk_server.py` (http://127.0.0.1:5000) 正在運行，可選擇將各方向極限邊界姿態同步推送至 3D 畫面演示

執行方式:
    python measure_arm_workspace.py
"""

import json
import math
import time
from typing import Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np
import requests


ArmSide = Literal["left", "right"]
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
# 2. 運動學、幾何雅可比與阻尼最小二乘 (DLS) 逆向運動學求解器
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


def compute_manipulability(J: List[List[float]]) -> Tuple[float, float]:
    """
    計算 Yoshikawa 靈巧度指標 (Manipulability Index):
      - w_trans: 僅線速度子矩陣 J_v (3x7) 的靈巧度 sqrt(det(J_v @ J_v^T))
      - w_full : 完整 6-DoF 雅可比 J (6x7) 的靈巧度 sqrt(det(J @ J^T))
    數值越高表示該位姿遠離運動學奇異點、各方向控制能力越均衡。
    """
    J_np = np.asarray(J, dtype=np.float64)
    Jv = J_np[:3, :]
    det_v = max(0.0, float(np.linalg.det(Jv @ Jv.T)))
    det_6d = max(0.0, float(np.linalg.det(J_np @ J_np.T)))
    return math.sqrt(det_v), math.sqrt(det_6d)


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


# ============================================================================
# 3. 向量化批量正向運動學 (Batch FK) 與工作空間測定引擎
# ============================================================================
def _batch_rot_x(theta: np.ndarray) -> np.ndarray:
    n = theta.shape[0]
    T = np.zeros((n, 4, 4), dtype=np.float64)
    c, s = np.cos(theta), np.sin(theta)
    T[:, 0, 0] = 1.0
    T[:, 1, 1] = c
    T[:, 1, 2] = -s
    T[:, 2, 1] = s
    T[:, 2, 2] = c
    T[:, 3, 3] = 1.0
    return T


def _batch_rot_y(theta: np.ndarray) -> np.ndarray:
    n = theta.shape[0]
    T = np.zeros((n, 4, 4), dtype=np.float64)
    c, s = np.cos(theta), np.sin(theta)
    T[:, 0, 0] = c
    T[:, 0, 2] = s
    T[:, 1, 1] = 1.0
    T[:, 2, 0] = -s
    T[:, 2, 2] = c
    T[:, 3, 3] = 1.0
    return T


def _batch_rot_z(theta: np.ndarray) -> np.ndarray:
    n = theta.shape[0]
    T = np.zeros((n, 4, 4), dtype=np.float64)
    c, s = np.cos(theta), np.sin(theta)
    T[:, 0, 0] = c
    T[:, 0, 1] = -s
    T[:, 1, 0] = s
    T[:, 1, 1] = c
    T[:, 2, 2] = 1.0
    T[:, 3, 3] = 1.0
    return T


def _const_rot_x(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, c, -s, 0.0], [0.0, s, c, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _const_trans_y(dy: float) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[1, 3] = dy
    return T


def _const_trans_z(dz: float) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[2, 3] = dz
    return T


def batch_forward_kinematics(
    q_batch: np.ndarray,
    side: ArmSide,
    lengths: Dict[str, float],
    frame: RefFrame = "torso",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    向量化計算 N 組 7-DoF 關節角度的正向運動學 (比單點迴圈快 300 倍以上)
    輸入:
      q_batch: shape (N, 7), 弧度
    返回:
      positions: shape (N, 3) 末端 TCP 座標 [x, y, z]
      rotations: shape (N, 3, 3) 末端旋轉矩陣
    """
    n = q_batch.shape[0]
    W, L1, L2, L3 = lengths["W"], lengths["L1"], lengths["L2"], lengths["L3"]
    j1_cant_rad = math.radians(float(lengths.get("J1_cant_deg", 10.0)))
    side_sign = 1.0 if side == "left" else -1.0

    T_base = _const_trans_y(side_sign * (W / 2.0)) if frame == "torso" else np.eye(4, dtype=np.float64)
    T = np.broadcast_to(T_base, (n, 4, 4)).copy()

    T = T @ _const_rot_x(side_sign * j1_cant_rad)
    T = T @ _batch_rot_y(q_batch[:, 0])
    T = T @ _const_rot_x(-side_sign * j1_cant_rad)
    T = T @ _batch_rot_x(q_batch[:, 1])
    T = T @ _batch_rot_z(q_batch[:, 2])
    T = T @ _const_trans_z(-L1)
    T = T @ _batch_rot_y(q_batch[:, 3])
    T = T @ _const_trans_z(-L2)
    T = T @ _batch_rot_z(q_batch[:, 4])
    T = T @ _batch_rot_y(q_batch[:, 5])
    T = T @ _batch_rot_x(q_batch[:, 6])
    T = T @ _const_trans_z(-L3)

    return T[:, :3, 3], T[:, :3, :3]


def generate_hybrid_joint_samples(
    side: ArmSide,
    num_samples: int = 200_000,
    seed: int = 42,
) -> np.ndarray:
    """
    產生混合關節空間樣本 (N, 7):
      - 65% 全域均勻採樣: 完整覆蓋內部工作空間體積
      - 25% 伸展外包絡採樣: J4(肘)、J6(腕俯仰)、J7(腕側擺) 偏向 0° 附近，精確捕捉最大可達外殼半徑
      - 10% 限位邊界極值採樣: 隨機固定多個關節於物理上/下限，精確捕捉死角與邊界折點
    """
    rng = np.random.default_rng(seed)
    limits_deg = np.asarray(JOINT_LIMITS_DEG[side], dtype=np.float64)
    low = np.radians(limits_deg[:, 0])
    high = np.radians(limits_deg[:, 1])

    n_uniform = int(num_samples * 0.65)
    n_envelope = int(num_samples * 0.25)
    n_boundary = num_samples - n_uniform - n_envelope

    # 1. 全域均勻採樣
    q_uni = rng.uniform(low, high, size=(n_uniform, 7))

    # 2. 外包絡採樣 (肘部與手腕接近伸直，掃描最大工作半徑球殼)
    q_env = rng.uniform(low, high, size=(n_envelope, 7))
    q_env[:, 3] = np.clip(rng.normal(0.0, 0.08, size=n_envelope), low[3], high[3])  # J4 接近 0
    q_env[:, 5] = np.clip(rng.normal(0.0, 0.08, size=n_envelope), low[5], high[5])  # J6 接近 0
    q_env[:, 6] = np.clip(rng.normal(0.0, 0.08, size=n_envelope), low[6], high[6])  # J7 接近 0

    # 3. 關節限位極值採樣 (隨機將 3~5 個關節鎖定在 min 或 max)
    q_bnd = rng.uniform(low, high, size=(n_boundary, 7))
    mask_low = rng.random((n_boundary, 7)) < 0.28
    mask_high = (~mask_low) & (rng.random((n_boundary, 7)) < 0.38)
    q_bnd = np.where(mask_low, low, q_bnd)
    q_bnd = np.where(mask_high, high, q_bnd)

    return np.vstack([q_uni, q_env, q_bnd])


def measure_reachable_workspace(
    side: ArmSide,
    lengths: Dict[str, float] = DEFAULT_LINK_LENGTHS,
    num_samples: int = 200_000,
    voxel_size: float = 0.025,
) -> Dict[str, object]:
    """
    測定單側機械臂的 3D 可達位置工作空間 (Reachable Position Workspace)
    """
    q_samples = generate_hybrid_joint_samples(side, num_samples=num_samples)
    pts_torso, _ = batch_forward_kinematics(q_samples, side, lengths, frame="torso")

    side_sign = 1.0 if side == "left" else -1.0
    shoulder_origin = np.array([0.0, side_sign * (lengths["W"] / 2.0), 0.0])
    pts_shoulder = pts_torso - shoulder_origin

    # 徑向距離統計
    radii = np.linalg.norm(pts_shoulder, axis=1)
    r_min_idx = int(np.argmin(radii))
    r_max_idx = int(np.argmax(radii))
    theoretical_max_reach = lengths["L1"] + lengths["L2"] + lengths["L3"]

    # 體素化計算真實可達空間體積 (消除非凸死角重複計算)
    voxel_indices = np.floor(pts_torso / voxel_size).astype(np.int32)
    unique_voxels = np.unique(voxel_indices, axis=0)
    volume_m3 = len(unique_voxels) * (voxel_size ** 3)
    volume_liters = volume_m3 * 1000.0

    # 六個極端方向代表點 (全局坐標系)
    idx_x_max = int(np.argmax(pts_torso[:, 0]))
    idx_x_min = int(np.argmin(pts_torso[:, 0]))
    idx_y_max = int(np.argmax(pts_torso[:, 1]))
    idx_y_min = int(np.argmin(pts_torso[:, 1]))
    idx_z_max = int(np.argmax(pts_torso[:, 2]))
    idx_z_min = int(np.argmin(pts_torso[:, 2]))

    def _pack_extreme(idx: int) -> Dict[str, object]:
        return {
            "xyz_torso_m": [round(float(v), 4) for v in pts_torso[idx]],
            "q_deg": [round(math.degrees(float(v)), 2) for v in q_samples[idx]],
            "q_rad": [round(float(v), 5) for v in q_samples[idx]],
        }

    # 不同高度 Z 切面水平包絡表 (-0.50m ~ +0.50m)
    z_slices: List[Dict[str, object]] = []
    for z_center in np.arange(-0.50, 0.55, 0.10):
        mask = np.abs(pts_torso[:, 2] - z_center) <= 0.025
        if np.count_nonzero(mask) < 5:
            continue
        sub_torso = pts_torso[mask]
        sub_sh = pts_shoulder[mask]
        r_xy = np.hypot(sub_sh[:, 0], sub_sh[:, 1])
        z_slices.append({
            "z_m": round(float(z_center), 2),
            "x_range_m": [round(float(sub_torso[:, 0].min()), 3), round(float(sub_torso[:, 0].max()), 3)],
            "y_range_m": [round(float(sub_torso[:, 1].min()), 3), round(float(sub_torso[:, 1].max()), 3)],
            "r_xy_min_m": round(float(r_xy.min()), 3),
            "r_xy_max_m": round(float(r_xy.max()), 3),
        })

    return {
        "side": side,
        "num_samples": num_samples,
        "theoretical_max_reach_m": round(theoretical_max_reach, 4),
        "measured_radial_range_m": [round(float(radii[r_min_idx]), 4), round(float(radii[r_max_idx]), 4)],
        "reachable_volume_liters": round(volume_liters, 2),
        "bbox_torso_m": {
            "x": [round(float(pts_torso[:, 0].min()), 4), round(float(pts_torso[:, 0].max()), 4)],
            "y": [round(float(pts_torso[:, 1].min()), 4), round(float(pts_torso[:, 1].max()), 4)],
            "z": [round(float(pts_torso[:, 2].min()), 4), round(float(pts_torso[:, 2].max()), 4)],
        },
        "bbox_shoulder_m": {
            "x": [round(float(pts_shoulder[:, 0].min()), 4), round(float(pts_shoulder[:, 0].max()), 4)],
            "y": [round(float(pts_shoulder[:, 1].min()), 4), round(float(pts_shoulder[:, 1].max()), 4)],
            "z": [round(float(pts_shoulder[:, 2].min()), 4), round(float(pts_shoulder[:, 2].max()), 4)],
        },
        "extremes": {
            "max_forward (+X)": _pack_extreme(idx_x_max),
            "max_backward (-X)": _pack_extreme(idx_x_min),
            "max_left (+Y)": _pack_extreme(idx_y_max),
            "max_right (-Y)": _pack_extreme(idx_y_min),
            "max_upward (+Z)": _pack_extreme(idx_z_max),
            "max_downward (-Z)": _pack_extreme(idx_z_min),
        },
        "z_slices": z_slices,
        "_raw_pts_torso": pts_torso,  # 供後續網格篩選與繪圖使用
    }


def measure_controllable_ik_workspace(
    side: ArmSide,
    lengths: Dict[str, float] = DEFAULT_LINK_LENGTHS,
    grid_step: float = 0.06,
) -> Dict[str, Dict[str, object]]:
    """
    透過 3D 空間網格掃描 + 7-DoF DLS IK 求解器，測定不同作業姿態下的「實際可控範圍」與「靈巧度分佈」:
      1. position_only : 自由姿態位置控制 (3-DoF)
      2. forward_grasp : 水平前向作業姿態 (rx=0°, ry=-90°, rz=0°，夾爪朝 +X)
      3. downward_grasp: 垂直向下抓取姿態 (rx=0°, ry=0°, rz=0°，夾爪朝 -Z)
    """
    side_sign = 1.0 if side == "left" else -1.0
    shoulder_y = side_sign * (lengths["W"] / 2.0)
    max_reach = lengths["L1"] + lengths["L2"] + lengths["L3"]

    xs = np.arange(-0.36, 0.56 + 1e-6, grid_step)
    ys = (
        np.arange(-0.24, 0.56 + 1e-6, grid_step)
        if side == "left"
        else np.arange(-0.56, 0.24 + 1e-6, grid_step)
    )
    zs = np.arange(-0.54, 0.54 + 1e-6, grid_step)

    # 預先過濾物理球殼外的網格點，大幅加速掃描
    candidate_pts: List[Tuple[float, float, float]] = []
    for x in xs:
        for y in ys:
            for z in zs:
                r = math.sqrt(x * x + (y - shoulder_y) ** 2 + z * z)
                if 0.06 <= r <= max_reach + 0.01:
                    candidate_pts.append((float(x), float(y), float(z)))

    modes: Dict[str, Optional[List[List[float]]]] = {
        "position_only": None,
        "forward_grasp": rpy_to_rot_matrix(0.0, -math.pi / 2.0, 0.0),
        "downward_grasp": rpy_to_rot_matrix(0.0, 0.0, 0.0),
    }

    results: Dict[str, Dict[str, object]] = {}

    for mode_name, target_rot in modes.items():
        converged_pts: List[List[float]] = []
        manip_trans_list: List[float] = []
        manip_6d_list: List[float] = []
        q_warm: List[float] = [-0.35, side_sign * 0.25, 0.0, -0.65, 0.0, 0.0, 0.0]

        for pt in candidate_pts:
            q_sol, pos_err, ori_err, conv = solve_arm_ik(
                target_xyz=pt,
                target_rot=target_rot,
                side=side,
                lengths=lengths,
                q_init=q_warm,
                frame="torso",
                max_iters=65,
                continuous_tracking=False,
            )
            if conv:
                q_warm = q_sol
                _, J = compute_arm_fk_and_jacobian(q_sol, side, lengths, frame="torso")
                w_v, w_6d = compute_manipulability(J)
                converged_pts.append([round(pt[0], 4), round(pt[1], 4), round(pt[2], 4)])
                manip_trans_list.append(w_v)
                manip_6d_list.append(w_6d)

        if converged_pts:
            arr = np.asarray(converged_pts, dtype=np.float64)
            w6_arr = np.asarray(manip_6d_list, dtype=np.float64)
            wv_arr = np.asarray(manip_trans_list, dtype=np.float64)

            # 篩選靈巧度前 30% 的「黃金操作區間 (High-Dexterity Sweet Spot)」
            thresh = float(np.percentile(w6_arr, 70))
            sweet_pts = arr[w6_arr >= thresh]
            best_idx = int(np.argmax(w6_arr))

            results[mode_name] = {
                "converged_count": len(converged_pts),
                "candidate_count": len(candidate_pts),
                "controllable_volume_liters": round(len(converged_pts) * (grid_step ** 3) * 1000.0, 2),
                "controllable_bbox_torso_m": {
                    "x": [round(float(arr[:, 0].min()), 3), round(float(arr[:, 0].max()), 3)],
                    "y": [round(float(arr[:, 1].min()), 3), round(float(arr[:, 1].max()), 3)],
                    "z": [round(float(arr[:, 2].min()), 3), round(float(arr[:, 2].max()), 3)],
                },
                "sweet_spot_bbox_torso_m": {
                    "x": [round(float(sweet_pts[:, 0].min()), 3), round(float(sweet_pts[:, 0].max()), 3)],
                    "y": [round(float(sweet_pts[:, 1].min()), 3), round(float(sweet_pts[:, 1].max()), 3)],
                    "z": [round(float(sweet_pts[:, 2].min()), 3), round(float(sweet_pts[:, 2].max()), 3)],
                },
                "max_manipulability_point_m": converged_pts[best_idx],
                "mean_manipulability_trans": round(float(wv_arr.mean()), 5),
                "mean_manipulability_6d": round(float(w6_arr.mean()), 5),
                "points": converged_pts,
            }
        else:
            results[mode_name] = {
                "converged_count": 0,
                "candidate_count": len(candidate_pts),
                "controllable_volume_liters": 0.0,
                "controllable_bbox_torso_m": None,
                "sweet_spot_bbox_torso_m": None,
                "points": [],
            }

    return results


# ============================================================================
# 4. 報告列印、繪圖匯出 (選用) 與 3D 視覺化伺服器邊界演示
# ============================================================================
def print_workspace_report(
    reach_res: Dict[str, object],
    ik_res: Dict[str, Dict[str, object]],
    lengths: Dict[str, float],
) -> None:
    """在終端機輸出清晰結構化的末端可控範圍測定報告"""
    side_label = "左臂 (Left Arm, +Y側)" if reach_res["side"] == "left" else "右臂 (Right Arm, -Y側)"
    bbox = reach_res["bbox_torso_m"]  # type: ignore[assignment]
    bbox_sh = reach_res["bbox_shoulder_m"]  # type: ignore[assignment]

    print("\n" + "=" * 78)
    print(f" 【{side_label}】末端可控範圍測定報告")
    print(f"  連桿尺寸: W={lengths['W']}m, L1={lengths['L1']}m, L2={lengths['L2']}m, L3={lengths['L3']}m, J1偏角=±{lengths['J1_cant_deg']}°")
    print("=" * 78)

    print("\n1. 全關節空間可達位置範圍 (Reachable Position Workspace, N = 200,000 樣本)")
    print(f"   - 理論最大臂展半徑 (L1+L2+L3) : {reach_res['theoretical_max_reach_m']} m")
    print(f"   - 實測肩中心徑向距離範圍      : {reach_res['measured_radial_range_m'][0]} m ~ {reach_res['measured_radial_range_m'][1]} m")
    print(f"   - 實測可達工作空間總體積      : {reach_res['reachable_volume_liters']} 公升 (L)")
    print("   - 全局坐標系 {Torso} XYZ 包絡邊界:")
    print(f"       X (前後): [{bbox['x'][0]:+.4f}, {bbox['x'][1]:+.4f}] m  (跨度 {bbox['x'][1]-bbox['x'][0]:.3f} m)")
    print(f"       Y (左右): [{bbox['y'][0]:+.4f}, {bbox['y'][1]:+.4f}] m  (跨度 {bbox['y'][1]-bbox['y'][0]:.3f} m)")
    print(f"       Z (上下): [{bbox['z'][0]:+.4f}, {bbox['z'][1]:+.4f}] m  (跨度 {bbox['z'][1]-bbox['z'][0]:.3f} m)")
    print("   - 肩部局部坐標系 {Shoulder} XYZ 包絡邊界:")
    print(f"       X: [{bbox_sh['x'][0]:+.4f}, {bbox_sh['x'][1]:+.4f}] m | Y: [{bbox_sh['y'][0]:+.4f}, {bbox_sh['y'][1]:+.4f}] m | Z: [{bbox_sh['z'][0]:+.4f}, {bbox_sh['z'][1]:+.4f}] m")

    print("\n2. 六個極限方向邊界點 ({Torso} 坐標與對應關節角):")
    extremes: Dict[str, Dict[str, object]] = reach_res["extremes"]  # type: ignore[assignment]
    for label, item in extremes.items():
        xyz = item["xyz_torso_m"]
        q_deg = item["q_deg"]
        print(f"   - {label:<18}: XYZ = ({xyz[0]:+.3f}, {xyz[1]:+.3f}, {xyz[2]:+.3f}) m | q(deg) = {q_deg}")

    print("\n3. 不同高度 Z 切面水平可達包絡表 ({Torso}):")
    print("     Z 高度(m) |      X 範圍 (m)      |      Y 範圍 (m)      | 水平半徑 R_xy (m)")
    print("   " + "-" * 72)
    for sl in reach_res["z_slices"]:  # type: ignore[attr-defined]
        print(
            f"     {sl['z_m']:+7.2f}   | [{sl['x_range_m'][0]:+6.3f}, {sl['x_range_m'][1]:+6.3f}] | "
            f"[{sl['y_range_m'][0]:+6.3f}, {sl['y_range_m'][1]:+6.3f}] | {sl['r_xy_min_m']:.3f} ~ {sl['r_xy_max_m']:.3f}"
        )

    print("\n4. 不同作業姿態下的實際 IK 可控範圍與靈巧度分析 (3D 網格掃描):")
    mode_titles = {
        "position_only": "自由姿態位置控制 (Position-Only 3-DoF)",
        "forward_grasp": "水平前向作業姿態 (Forward Grasp: rx=0°, ry=-90°, rz=0°)",
        "downward_grasp": "垂直向下抓取姿態 (Downward Grasp: rx=0°, ry=0°, rz=0°)",
    }
    for m_key, m_title in mode_titles.items():
        info = ik_res[m_key]
        print(f"\n   [{m_title}]")
        print(f"     - 可控網格點數: {info['converged_count']} / {info['candidate_count']}  (有效可控體積 ≈ {info['controllable_volume_liters']} L)")
        if info["controllable_bbox_torso_m"]:
            cb = info["controllable_bbox_torso_m"]  # type: ignore[assignment]
            sb = info["sweet_spot_bbox_torso_m"]  # type: ignore[assignment]
            print(f"     - 完整可控 XYZ 範圍 : X[{cb['x'][0]:+.3f}, {cb['x'][1]:+.3f}], Y[{cb['y'][0]:+.3f}, {cb['y'][1]:+.3f}], Z[{cb['z'][0]:+.3f}, {cb['z'][1]:+.3f}] m")
            print(f"     - 黃金高靈巧作業區  : X[{sb['x'][0]:+.3f}, {sb['x'][1]:+.3f}], Y[{sb['y'][0]:+.3f}, {sb['y'][1]:+.3f}], Z[{sb['z'][0]:+.3f}, {sb['z'][1]:+.3f}] m")
            print(f"     - 最高靈巧度中心點  : {info['max_manipulability_point_m']} m (平均 6D 靈巧度: {info['mean_manipulability_6d']})")


def try_save_projection_plot(
    reach_left: Dict[str, object],
    ik_left: Dict[str, Dict[str, object]],
    filename: str = "workspace_projection.png",
) -> bool:
    """若環境已安裝 matplotlib，自動繪製 XY 俯視、XZ 側視、YZ 正視三視圖可控範圍投影"""
    try:
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except ImportError:
        return False

    pts_all: np.ndarray = reach_left["_raw_pts_torso"]  # type: ignore[assignment]
    # 下採樣 15,000 點繪製外輪廓背景
    sub = pts_all[:: max(1, len(pts_all) // 15000)]
    pts_fwd = np.asarray(ik_left["forward_grasp"]["points"], dtype=np.float64)
    pts_dwn = np.asarray(ik_left["downward_grasp"]["points"], dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=130)
    views = [
        (0, 1, "X (m) Forward", "Y (m) Left", "Top View (X-Y Plane)"),
        (0, 2, "X (m) Forward", "Z (m) Up", "Side View (X-Z Plane)"),
        (1, 2, "Y (m) Left", "Z (m) Up", "Front View (Y-Z Plane)"),
    ]

    for ax, (ix, iy, xlabel, ylabel, title) in zip(axes, views):
        ax.scatter(sub[:, ix], sub[:, iy], s=1.5, c="#94a3b8", alpha=0.22, label="Reachable (Any Ori)")
        if len(pts_dwn) > 0:
            ax.scatter(pts_dwn[:, ix], pts_dwn[:, iy], s=14, c="#38bdf8", alpha=0.65, label="Downward Grasp (0,0,0)")
        if len(pts_fwd) > 0:
            ax.scatter(pts_fwd[:, ix], pts_fwd[:, iy], s=18, c="#f59e0b", alpha=0.85, label="Forward Grasp (0,-90,0)")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_aspect("equal", adjustable="box")

    axes[0].legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close(fig)
    return True


def demo_extremes_on_server(
    reach_left: Dict[str, object],
    reach_right: Dict[str, object],
    server_url: str = "http://127.0.0.1:5000",
) -> None:
    """若 3D 視覺化伺服器正在運行，依序在畫面上演示左、右臂各方向極限邊界姿態"""
    try:
        check = requests.get(f"{server_url}/api/state", timeout=0.6)
        if check.status_code != 200:
            return
    except Exception:
        print("\n[提示] 未偵測到運行中的 3D 伺服器 (127.0.0.1:5000)，略過即時 3D 畫面邊界演示。")
        return

    print(f"\n[3D 畫面連動] 偵測到伺服器 {server_url}，開始依序演示各方向極限可達邊界...")
    ext_l: Dict[str, Dict[str, object]] = reach_left["extremes"]  # type: ignore[assignment]
    ext_r: Dict[str, Dict[str, object]] = reach_right["extremes"]  # type: ignore[assignment]

    demo_keys = [
        ("max_forward (+X)", "最大前伸 (+X)"),
        ("max_upward (+Z)", "最大上舉 (+Z)"),
        ("max_left (+Y)", "最大左展 (+Y)"),
        ("max_right (-Y)", "最大右展 (-Y)"),
        ("max_backward (-X)", "最大後伸 (-X)"),
        ("max_downward (-Z)", "最大下垂 (-Z)"),
    ]

    for key, desc in demo_keys:
        ql = ext_l[key]["q_rad"]
        qr = ext_r[key]["q_rad"]
        print(f"  -> 演示邊界: {desc} | 左臂 XYZ={ext_l[key]['xyz_torso_m']} | 右臂 XYZ={ext_r[key]['xyz_torso_m']}")
        requests.post(
            f"{server_url}/api/motors",
            json={
                "left_rad": ql,
                "right_rad": qr,
                "link_lengths": DEFAULT_LINK_LENGTHS,
            },
            timeout=1.0,
        )
        time.sleep(0.95)

    # 最後演示您程式中的目標點 (0.40, 0.20, 0.10)
    target_xyz = (0.40, 0.20, 0.10)
    target_rot = rpy_to_rot_matrix(0.0, -math.pi / 2.0, 0.0)
    q_sol, pos_err, ori_err, conv = solve_arm_ik(
        target_xyz=target_xyz,
        target_rot=target_rot,
        side="left",
        lengths=DEFAULT_LINK_LENGTHS,
        q_init=[0.0] * 7,
        frame="torso",
    )
    print(f"  -> 驗證指定作業點 {target_xyz} (rpy=0,-90°,0): 收斂={conv}, 位置誤差={pos_err*1000:.3f}mm, 姿態誤差={math.degrees(ori_err):.3f}°")
    requests.post(
        f"{server_url}/api/motors",
        json={"left_rad": q_sol, "right_rad": [0.0] * 7, "link_lengths": DEFAULT_LINK_LENGTHS},
        timeout=1.0,
    )


# ============================================================================
# 5. 主程式入口
# ============================================================================
if __name__ == "__main__":
    try:
        t_start = time.perf_counter()

        # 0. 數值一致性自我驗證 (Batch FK vs 單點 FK)
        q_test = np.array([[0.3, 0.5, -0.2, -0.8, 0.4, -0.3, 0.2]])
        pos_batch, _ = batch_forward_kinematics(q_test, "left", DEFAULT_LINK_LENGTHS, frame="torso")
        T_ref, _ = compute_arm_fk_and_jacobian(q_test[0].tolist(), "left", DEFAULT_LINK_LENGTHS, frame="torso")
        fk_diff = np.linalg.norm(pos_batch[0] - np.array([T_ref[0][3], T_ref[1][3], T_ref[2][3]]))
        assert fk_diff < 1e-12, f"向量化 FK 與單點 FK 不一致: {fk_diff}"

        # 1. 測定左臂與右臂的 3D 可達位置工作空間 (N = 200,000)
        reach_left = measure_reachable_workspace("left", DEFAULT_LINK_LENGTHS, num_samples=200_000)
        reach_right = measure_reachable_workspace("right", DEFAULT_LINK_LENGTHS, num_samples=200_000)

        # 2. 測定左臂與右臂在不同作業姿態下的實際 IK 可控範圍與靈巧度
        ik_left = measure_controllable_ik_workspace("left", DEFAULT_LINK_LENGTHS, grid_step=0.06)
        ik_right = measure_controllable_ik_workspace("right", DEFAULT_LINK_LENGTHS, grid_step=0.06)

        # 3. 列印完整測定報告
        print_workspace_report(reach_left, ik_left, DEFAULT_LINK_LENGTHS)
        print_workspace_report(reach_right, ik_right, DEFAULT_LINK_LENGTHS)

        # 4. 針對您範例中的目標點 (0.40, 0.20, 0.10) 進行詳細可控性診斷
        test_xyz = (0.40, 0.20, 0.10)
        test_rot = rpy_to_rot_matrix(0.0, -np.pi / 2.0, 0.0)
        q_sol, pos_err, ori_err, converged = solve_arm_ik(
            target_xyz=test_xyz,
            target_rot=test_rot,
            side="left",
            lengths=DEFAULT_LINK_LENGTHS,
            q_init=[0.0] * 7,
            frame="torso",
        )
        _, J_test = compute_arm_fk_and_jacobian(q_sol, "left", DEFAULT_LINK_LENGTHS, frame="torso")
        wv_test, w6d_test = compute_manipulability(J_test)
        print("\n" + "=" * 78)
        print(" 【指定作業點診斷】左臂目標 XYZ = (0.40, 0.20, 0.10), RPY = (0°, -90°, 0°)")
        print(f"   - 是否在可控範圍內 : {'是 (已收斂)' if converged else '否 (超出可達/姿態極限)'}")
        print(f"   - 位置誤差 / 姿態誤差: {pos_err * 1000.0:.4f} mm / {math.degrees(ori_err):.4f}°")
        print(f"   - 靈巧度指標 (w_v / w_6D): {wv_test:.5f} / {w6d_test:.5f}")
        print(f"   - 求解關節角 (deg)   : {[round(math.degrees(v), 2) for v in q_sol]}")
        print("=" * 78)

        # 5. 匯出 JSON 測定報告 (移除內部大型 numpy 陣列)
        export_data = {
            "link_lengths": DEFAULT_LINK_LENGTHS,
            "joint_limits_deg": JOINT_LIMITS_DEG,
            "left_arm": {
                "reachable": {k: v for k, v in reach_left.items() if not k.startswith("_")},
                "controllable_ik": ik_left,
            },
            "right_arm": {
                "reachable": {k: v for k, v in reach_right.items() if not k.startswith("_")},
                "controllable_ik": ik_right,
            },
        }
        with open("workspace_report.json", "w", encoding="utf-8") as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)

        plotted = try_save_projection_plot(reach_left, ik_left, filename="workspace_projection.png")
        elapsed = time.perf_counter() - t_start
        print(f"\n測定完成 (總耗時 {elapsed:.2f} 秒)！已匯出完整數據至 workspace_report.json" + (" 與 workspace_projection.png" if plotted else ""))

        # 6. 若 3D 視覺化伺服器有開啟，依序在畫面上演示各方向極限邊界
        demo_extremes_on_server(reach_left, reach_right, server_url="http://127.0.0.1:5000")

    except Exception as exc:
        print(f"測定過程發生錯誤: {exc}")