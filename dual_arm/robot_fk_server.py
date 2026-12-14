"""
雙臂 7-DoF 人形機器人正向運動學 Flask 伺服器
================================================================
功能說明:
1. 將左右臂 7 個關節的電機目標位置保存在伺服器全局變量中 (支援弧度 rad 與角度 deg)。
2. 內嵌完整的 Three.js 3D 視覺化前端介面 (GET /)，與後端全局變量雙向即時同步。
3. 提供 REST API 供外部控制程式讀寫電機位置與查詢正向運動學 (FK) 末端座標:
   - GET  /api/state  : 取得目前左右臂電機位置、連桿參數與末端 TCP 座標
   - POST /api/motors : 更新左右臂電機位置 (支援傳入 left_rad / left_deg / right_rad / right_deg)
   - POST /api/ik     : 設定單臂或雙臂末端 (x, y, z) 座標與 (rx, ry, rz) 姿態，自動求解 IK 並更新畫面
   - POST /api/reset  : 將左右臂全局電機位置歸零

啟動方式:
    pip install flask
    python robot_fk_server.py
    瀏覽器開啟: http://127.0.0.1:5000
"""

import math
import os
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=BASE_DIR)


@app.after_request
def add_cors_headers(response: Response) -> Response:
    """允許跨來源網頁 (如本地直接開啟的 workspace_visualizer.html) 呼叫 API"""
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


# ============================================================================
# 1. 全局電機目標位置狀態與實體關節限位定義
# ============================================================================
state_lock = threading.Lock()

# 左臂 7 個電機位置 [J1, J2, J3, J4, J5, J6, J7]
LEFT_ARM_MOTORS_RAD: List[float] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
LEFT_ARM_MOTORS_DEG: List[float] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

# 右臂 7 個電機位置 [J1, J2, J3, J4, J5, J6, J7]
RIGHT_ARM_MOTORS_RAD: List[float] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
RIGHT_ARM_MOTORS_DEG: List[float] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

# 機器人連桿尺寸與雙肩中心距 (單位: 公尺 m) 與 J1 安裝偏角 (單位: 度 deg)
ROBOT_LINK_LENGTHS: Dict[str, float] = {
    "W": 0.18,
    "L1": 0.20,
    "L2": 0.20,
    "L3": 0.16,
    "J1_cant_deg": 10.0,
}

# 狀態版本號與最後更新時間戳 (用於前端與外部客戶端同步偵測)
STATE_VERSION: int = 1
LAST_UPDATED_TS: float = time.time()
LAST_TRANSITION_SMOOTH: bool = False
LAST_TRANSITION_DURATION_MS: int = 650

# 左右臂物理關節活動範圍限位 (單位: 度 deg)
JOINT_LIMITS_DEG: Dict[str, List[Tuple[float, float]]] = {
    "left": [
        (-125.0, 45.0),   # J1 肩俯仰 (Y)
        (0.0, 145.0),     # J2 肩外展 (X, +Y側)
        (-85.0, 85.0),    # J3 臂自轉 (Z)
        (-130.0, 0.0),    # J4 肘俯仰 (Y)
        (-85.0, 85.0),    # J5 前臂轉 (Z)
        (-40.0, 40.0),    # J6 腕俯仰 (Y)
        (-45.0, 45.0),    # J7 腕側擺 (X)
    ],
    "right": [
        (-125.0, 45.0),   # J1 肩俯仰 (Y)
        (-145.0, 0.0),    # J2 肩外展 (X, -Y側)
        (-85.0, 85.0),    # J3 臂自轉 (Z)
        (-130.0, 0.0),    # J4 肘俯仰 (Y)
        (-85.0, 85.0),    # J5 前臂轉 (Z)
        (-40.0, 40.0),    # J6 腕俯仰 (Y)
        (-45.0, 45.0),    # J7 腕側擺 (X)
    ],
}


# ============================================================================
# 2. 限位檢查與純 Python 正向運動學 (FK) 輔助計算
# ============================================================================
def clamp_arm_rad(q_rad: Sequence[float], side: str) -> List[float]:
    """將 7 個關節弧度限制在指定手臂的合法活動範圍內"""
    if len(q_rad) != 7:
        raise ValueError(f"{side} 臂關節陣列長度必須為 7，目前為 {len(q_rad)}")
    limits = JOINT_LIMITS_DEG[side]
    clamped: List[float] = []
    for idx, val in enumerate(q_rad):
        min_rad = math.radians(limits[idx][0])
        max_rad = math.radians(limits[idx][1])
        clamped.append(max(min_rad, min(max_rad, float(val))))
    return clamped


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
    """從 3x3 旋轉矩陣提取固定軸 X-Y-Z (rx, ry, rz) 歐拉角 (弧度)，與前端 extractRPYDegrees 一致"""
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


def compute_arm_fk_and_jacobian(
    q_rad: Sequence[float],
    side: str,
    lengths: Dict[str, float],
    frame: str = "torso",
) -> Tuple[List[List[float]], List[List[float]]]:
    """
    計算單側 7-DoF 機械臂的 4x4 齊次變換矩陣 T_ee 與 6x7 幾何雅可比矩陣 J = [J_v; J_w]
    """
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

    # 依序記錄 7 個關節的空間旋轉軸與樞軸點 (用於組裝精確幾何雅可比)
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
        # 線速度項: w x (p_ee - p_i)
        J[0][i] = wy * rz_p - wz * ry_p
        J[1][i] = wz * rx_p - wx * rz_p
        J[2][i] = wx * ry_p - wy * rx_p
        # 角速度項: w
        J[3][i] = wx
        J[4][i] = wy
        J[5][i] = wz

    return T_ee, J


def compute_arm_fk_matrix(
    q_rad: Sequence[float], side: str, lengths: Dict[str, float]
) -> List[List[float]]:
    """計算單側 7-DoF 機械臂相對於雙肩中心 {Torso} 的 4x4 齊次變換矩陣 (含 J1 軸線偏角與 J2 垂直零位補償)"""
    T_ee, _ = compute_arm_fk_and_jacobian(q_rad, side, lengths, frame="torso")
    return T_ee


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
    """計算 SO(3) 旋轉誤差向量 e_w = log(R_target @ R_cur^T) (單位: 弧度)"""
    # R_err = R_target @ R_cur^T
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

    # 接近 180 度翻轉奇異點時從對角線提取旋轉軸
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
    target_rpy_rad: Optional[Sequence[float]],
    side: str,
    lengths: Dict[str, float],
    q_init: Sequence[float],
    frame: str = "torso",
    max_iters: int = 140,
) -> Dict[str, object]:
    """
    阻尼最小二乘法 (DLS) + 零空間姿態正則化 7-DoF 逆向運動學求解器:
      - target_xyz: 目標末端位置 [x, y, z] (m)
      - target_rpy_rad: 目標末端固定軸歐拉角 [rx, ry, rz] (rad)，若為 None 則僅求解位置 IK
      - side: 'left' 或 'right'
      - frame: 'torso' 或 'shoulder'
    """
    side_sign = 1.0 if side == "left" else -1.0
    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    solve_ori = target_rpy_rad is not None
    R_target = (
        rpy_to_rot_matrix(float(target_rpy_rad[0]), float(target_rpy_rad[1]), float(target_rpy_rad[2]))
        if solve_ori
        else None
    )

    # 自然舒適肘屈偏置姿態 (用於 7-DoF 冗餘零空間正則化，避免手肘奇異翻轉)
    q_comfort = clamp_arm_rad(
        [-0.35, side_sign * 0.25, 0.0, -0.65, 0.0, 0.0, 0.0],
        side,
    )

    # 候選初始種子：優先從目前關節角出發以保持動作連續性，若未收斂則自動嘗試多組先驗姿態
    seeds: List[List[float]] = [
        clamp_arm_rad(q_init, side),
        q_comfort[:],
        clamp_arm_rad([-1.1, side_sign * 0.35, 0.0, -1.05, 0.0, 0.0, 0.0], side),
        clamp_arm_rad([-1.5, side_sign * 0.85, 0.0, -0.85, 0.0, 0.0, 0.0], side),
        clamp_arm_rad([0.0, 0.0, 0.0, -0.35, 0.0, 0.0, 0.0], side),
    ]

    w_pos = 1.0
    w_ori = 0.28 if solve_ori else 0.0
    damping_sq = 0.015 ** 2
    null_gain = 0.06

    best_q = seeds[0][:]
    best_cost = float("inf")
    best_pos_err = float("inf")
    best_ori_err = float("inf")
    best_iters = 0

    for seed_idx, seed_q in enumerate(seeds):
        q = seed_q[:]
        iters_used = 0
        pos_err = float("inf")
        ori_err = 0.0

        for it in range(1, max_iters + 1):
            iters_used = it
            T_cur, J = compute_arm_fk_and_jacobian(q, side, lengths, frame=frame)
            ex = tx - T_cur[0][3]
            ey = ty - T_cur[1][3]
            ez = tz - T_cur[2][3]
            pos_err = math.sqrt(ex * ex + ey * ey + ez * ez)

            if solve_ori and R_target is not None:
                R_cur = [T_cur[0][:3], T_cur[1][:3], T_cur[2][:3]]
                ew = _orientation_error_vec(R_target, R_cur)
                ori_err = math.sqrt(ew[0] * ew[0] + ew[1] * ew[1] + ew[2] * ew[2])
            else:
                ew = [0.0, 0.0, 0.0]
                ori_err = 0.0

            if pos_err < 1e-5 and (not solve_ori or ori_err < 1e-4):
                break

            # 加權任務誤差向量 e_w (6x1) 與加權雅可比 J_w (6x7)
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

            # 構建 6x6 阻尼法方程 A = Jw * Jw^T + lambda^2 * I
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

            # 零空間姿態正則化: dq_null = (I - Jw^+ Jw) * g_post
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
            best_iters = iters_used

        # 若第一個種子 (目前姿態) 已精確收斂，無需再試其他種子
        if seed_idx == 0 and best_pos_err < 5e-4 and (not solve_ori or best_ori_err < 5e-3):
            break

    T_final, _ = compute_arm_fk_and_jacobian(best_q, side, lengths, frame=frame)
    R_final = [T_final[0][:3], T_final[1][:3], T_final[2][:3]]
    ach_rx, ach_ry, ach_rz = rot_matrix_to_rpy(R_final)
    converged = best_pos_err < 2e-3 and (not solve_ori or best_ori_err < 2e-2)

    return {
        "side": side,
        "frame": frame,
        "converged": converged,
        "iterations": best_iters,
        "pos_error_m": round(best_pos_err, 6),
        "ori_error_deg": round(math.degrees(best_ori_err), 3),
        "q_rad": best_q,
        "q_deg": [round(math.degrees(v), 3) for v in best_q],
        "achieved_xyz": [round(T_final[0][3], 5), round(T_final[1][3], 5), round(T_final[2][3], 5)],
        "achieved_rpy_deg": [
            round(math.degrees(ach_rx), 3),
            round(math.degrees(ach_ry), 3),
            round(math.degrees(ach_rz), 3),
        ],
    }


def build_state_snapshot() -> Dict[str, object]:
    """建立目前全局電機狀態與 FK 末端座標的 JSON 快照 (需在 state_lock 內呼叫)"""
    T_left = compute_arm_fk_matrix(LEFT_ARM_MOTORS_RAD, "left", ROBOT_LINK_LENGTHS)
    T_right = compute_arm_fk_matrix(RIGHT_ARM_MOTORS_RAD, "right", ROBOT_LINK_LENGTHS)
    rpy_l = rot_matrix_to_rpy([T_left[0][:3], T_left[1][:3], T_left[2][:3]])
    rpy_r = rot_matrix_to_rpy([T_right[0][:3], T_right[1][:3], T_right[2][:3]])
    return {
        "status": "ok",
        "version": STATE_VERSION,
        "updated_at": LAST_UPDATED_TS,
        "smooth_transition": LAST_TRANSITION_SMOOTH,
        "transition_duration_ms": LAST_TRANSITION_DURATION_MS,
        "left_rad": [round(v, 6) for v in LEFT_ARM_MOTORS_RAD],
        "left_deg": [round(v, 3) for v in LEFT_ARM_MOTORS_DEG],
        "right_rad": [round(v, 6) for v in RIGHT_ARM_MOTORS_RAD],
        "right_deg": [round(v, 3) for v in RIGHT_ARM_MOTORS_DEG],
        "link_lengths": dict(ROBOT_LINK_LENGTHS),
        "fk_torso": {
            "left_tcp": [round(T_left[0][3], 5), round(T_left[1][3], 5), round(T_left[2][3], 5)],
            "left_rpy_deg": [round(math.degrees(a), 3) for a in rpy_l],
            "left_rpy_rad": [round(a, 6) for a in rpy_l],
            "right_tcp": [round(T_right[0][3], 5), round(T_right[1][3], 5), round(T_right[2][3], 5)],
            "right_rpy_deg": [round(math.degrees(a), 3) for a in rpy_r],
            "right_rpy_rad": [round(a, 6) for a in rpy_r],
        },
    }


# ============================================================================
# 3. Flask HTTP 路由與 REST API 端點
# ============================================================================
def _parse_arm_ik_target(
    target_cfg: Dict[str, object],
    default_angle_unit: str,
) -> Tuple[List[float], Optional[List[float]]]:
    """解析單臂目標位姿配置，支援 x, y, z 與 rx, ry, rz (或 roll, pitch, yaw / pos, rpy)"""
    unit = str(target_cfg.get("angle_unit", default_angle_unit)).lower()
    if unit not in ("deg", "rad"):
        raise ValueError(f"無效的角度單位 angle_unit: {unit}，必須為 'deg' 或 'rad'")

    if "pos" in target_cfg and isinstance(target_cfg["pos"], (list, tuple)) and len(target_cfg["pos"]) == 3:
        xyz = [float(v) for v in target_cfg["pos"]]
    elif all(k in target_cfg and target_cfg[k] is not None for k in ("x", "y", "z")):
        xyz = [float(target_cfg["x"]), float(target_cfg["y"]), float(target_cfg["z"])]
    else:
        raise ValueError("必須提供末端目標坐標 x, y, z (或 pos: [x, y, z])")

    rpy_raw: Optional[List[float]] = None
    if "rpy" in target_cfg and isinstance(target_cfg["rpy"], (list, tuple)) and len(target_cfg["rpy"]) == 3:
        rpy_raw = [float(v) for v in target_cfg["rpy"]]
    elif any(k in target_cfg and target_cfg[k] is not None for k in ("rx", "ry", "rz", "roll", "pitch", "yaw")):
        rx_val = target_cfg.get("rx", target_cfg.get("roll", 0.0))
        ry_val = target_cfg.get("ry", target_cfg.get("pitch", 0.0))
        rz_val = target_cfg.get("rz", target_cfg.get("yaw", 0.0))
        rpy_raw = [float(rx_val), float(ry_val), float(rz_val)]

    if rpy_raw is None:
        return xyz, None

    rpy_rad = [math.radians(v) for v in rpy_raw] if unit == "deg" else rpy_raw
    return xyz, rpy_rad


@app.route("/api/ik", methods=["POST"])
@app.route("/api/pose", methods=["POST"])
def api_set_end_effector_pose() -> Tuple[Response, int]:
    """
    設置單臂或雙臂末端 (x, y, z) 坐標與 (rx, ry, rz) 姿態，求解 7-DoF 逆向運動學並更新全局電機狀態:
    支援兩種 JSON 傳參格式:
      1. 單臂格式:
         {
           "side": "left",           // "left" 或 "right"
           "x": 0.25, "y": 0.15, "z": -0.25,
           "rx": 0.0, "ry": -90.0, "rz": 0.0,
           "angle_unit": "deg",      // 選填: "deg" (預設) 或 "rad"
           "frame": "torso"          // 選填: "torso" (預設) 或 "shoulder"
         }
      2. 雙臂同時設定格式:
         {
           "left":  {"x": 0.25, "y": 0.15,  "z": -0.25, "rx": 0, "ry": -90, "rz": 0},
           "right": {"x": 0.25, "y": -0.15, "z": -0.25, "rx": 0, "ry": -90, "rz": 0},
           "angle_unit": "deg",
           "frame": "torso"
         }
    """
    global LEFT_ARM_MOTORS_RAD, LEFT_ARM_MOTORS_DEG
    global RIGHT_ARM_MOTORS_RAD, RIGHT_ARM_MOTORS_DEG
    global STATE_VERSION, LAST_UPDATED_TS
    global LAST_TRANSITION_SMOOTH, LAST_TRANSITION_DURATION_MS

    payload = request.get_json(silent=True) or {}
    try:
        default_unit = str(payload.get("angle_unit", "deg")).lower()
        default_frame = str(payload.get("frame", "torso")).lower()
        if default_frame not in ("torso", "shoulder"):
            raise ValueError(f"無效的參考坐標系 frame: {default_frame}，必須為 'torso' 或 'shoulder'")

        arm_targets: Dict[str, Tuple[List[float], Optional[List[float]], str]] = {}

        if "left" in payload and isinstance(payload["left"], dict):
            f_left = str(payload["left"].get("frame", default_frame)).lower()
            xyz_l, rpy_l = _parse_arm_ik_target(payload["left"], default_unit)
            arm_targets["left"] = (xyz_l, rpy_l, f_left)

        if "right" in payload and isinstance(payload["right"], dict):
            f_right = str(payload["right"].get("frame", default_frame)).lower()
            xyz_r, rpy_r = _parse_arm_ik_target(payload["right"], default_unit)
            arm_targets["right"] = (xyz_r, rpy_r, f_right)

        if not arm_targets:
            side = str(payload.get("side", "left")).lower()
            if side not in ("left", "right"):
                raise ValueError(f"無效的手臂側別 side: {side}，必須為 'left' 或 'right'")
            xyz_s, rpy_s = _parse_arm_ik_target(payload, default_unit)
            arm_targets[side] = (xyz_s, rpy_s, default_frame)

        ik_results: Dict[str, object] = {}

        with state_lock:
            for side, (xyz, rpy_rad, frame_mode) in arm_targets.items():
                if frame_mode not in ("torso", "shoulder"):
                    raise ValueError(f"無效的參考坐標系 frame: {frame_mode}")
                q_init = LEFT_ARM_MOTORS_RAD if side == "left" else RIGHT_ARM_MOTORS_RAD
                res = solve_arm_ik(
                    target_xyz=xyz,
                    target_rpy_rad=rpy_rad,
                    side=side,
                    lengths=ROBOT_LINK_LENGTHS,
                    q_init=q_init,
                    frame=frame_mode,
                )
                solved_q: List[float] = res["q_rad"]  # type: ignore[assignment]
                if side == "left":
                    LEFT_ARM_MOTORS_RAD[:] = solved_q
                    LEFT_ARM_MOTORS_DEG[:] = [math.degrees(v) for v in solved_q]
                else:
                    RIGHT_ARM_MOTORS_RAD[:] = solved_q
                    RIGHT_ARM_MOTORS_DEG[:] = [math.degrees(v) for v in solved_q]

                res_summary = dict(res)
                res_summary.pop("q_rad", None)
                ik_results[side] = res_summary

            LAST_TRANSITION_SMOOTH = bool(payload.get("smooth", True))
            LAST_TRANSITION_DURATION_MS = max(0, int(payload.get("duration_ms", 650)))
            STATE_VERSION += 1
            LAST_UPDATED_TS = time.time()
            snapshot = build_state_snapshot()
            snapshot["ik_result"] = ik_results
            return jsonify(snapshot), 200

    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/", methods=["GET"])
def index() -> str:
    """透過 render_template 回傳外部 3D 正向運動學視覺化網頁模板"""
    return render_template("humanoid_7dof_fk_3d.html")


@app.route("/workspace", methods=["GET"])
def workspace_page() -> str:
    """提供活動範圍 JSON 可視化分析器前端頁面"""
    return render_template("workspace_visualizer.html")


@app.route("/workspace_report.json", methods=["GET"])
def workspace_report_file() -> Tuple[Response, int]:
    """若同目錄存在 workspace_report.json，直接提供給前端分析器自動載入"""
    report_path = os.path.join(BASE_DIR, "workspace_report.json")
    if os.path.isfile(report_path):
        return send_from_directory(BASE_DIR, "workspace_report.json"), 200
    return jsonify({"status": "not_found", "message": "尚未產生 workspace_report.json"}), 404


@app.route("/api/state", methods=["GET"])
def api_get_state() -> Response:
    """讀取目前伺服器全局變量中的雙臂電機位置與 FK 末端座標"""
    with state_lock:
        return jsonify(build_state_snapshot())


@app.route("/api/motors", methods=["POST"])
def api_update_motors() -> Tuple[Response, int]:
    """
    更新伺服器全局變量中的雙臂電機位置:
    支援 JSON 欄位:
      - left_rad:  [float x 7] (左臂目標弧度)
      - left_deg:  [float x 7] (左臂目標角度，若同時提供則以 left_rad 優先)
      - right_rad: [float x 7] (右臂目標弧度)
      - right_deg: [float x 7] (右臂目標角度，若同時提供則以 right_rad 優先)
      - link_lengths: {"W": ..., "L1": ..., "L2": ..., "L3": ..., "J1_cant_deg": ...} (選填)
    """
    global LEFT_ARM_MOTORS_RAD, LEFT_ARM_MOTORS_DEG
    global RIGHT_ARM_MOTORS_RAD, RIGHT_ARM_MOTORS_DEG
    global STATE_VERSION, LAST_UPDATED_TS
    global LAST_TRANSITION_SMOOTH, LAST_TRANSITION_DURATION_MS

    payload = request.get_json(silent=True) or {}
    try:
        with state_lock:
            changed = False

            if "left_rad" in payload and payload["left_rad"] is not None:
                clamped_l = clamp_arm_rad(payload["left_rad"], "left")
                LEFT_ARM_MOTORS_RAD[:] = clamped_l
                LEFT_ARM_MOTORS_DEG[:] = [math.degrees(v) for v in clamped_l]
                changed = True
            elif "left_deg" in payload and payload["left_deg"] is not None:
                raw_rad_l = [math.radians(float(d)) for d in payload["left_deg"]]
                clamped_l = clamp_arm_rad(raw_rad_l, "left")
                LEFT_ARM_MOTORS_RAD[:] = clamped_l
                LEFT_ARM_MOTORS_DEG[:] = [math.degrees(v) for v in clamped_l]
                changed = True

            if "right_rad" in payload and payload["right_rad"] is not None:
                clamped_r = clamp_arm_rad(payload["right_rad"], "right")
                RIGHT_ARM_MOTORS_RAD[:] = clamped_r
                RIGHT_ARM_MOTORS_DEG[:] = [math.degrees(v) for v in clamped_r]
                changed = True
            elif "right_deg" in payload and payload["right_deg"] is not None:
                raw_rad_r = [math.radians(float(d)) for d in payload["right_deg"]]
                clamped_r = clamp_arm_rad(raw_rad_r, "right")
                RIGHT_ARM_MOTORS_RAD[:] = clamped_r
                RIGHT_ARM_MOTORS_DEG[:] = [math.degrees(v) for v in clamped_r]
                changed = True

            if "link_lengths" in payload and isinstance(payload["link_lengths"], dict):
                for key in ("W", "L1", "L2", "L3"):
                    if key in payload["link_lengths"]:
                        val = float(payload["link_lengths"][key])
                        if val >= 0.04 and ROBOT_LINK_LENGTHS[key] != val:
                            ROBOT_LINK_LENGTHS[key] = val
                            changed = True
                if "J1_cant_deg" in payload["link_lengths"]:
                    cant_val = float(payload["link_lengths"]["J1_cant_deg"])
                    if -45.0 <= cant_val <= 45.0 and ROBOT_LINK_LENGTHS["J1_cant_deg"] != cant_val:
                        ROBOT_LINK_LENGTHS["J1_cant_deg"] = cant_val
                        changed = True

            if changed:
                LAST_TRANSITION_SMOOTH = bool(payload.get("smooth", False))
                LAST_TRANSITION_DURATION_MS = max(0, int(payload.get("duration_ms", 0)))
                STATE_VERSION += 1
                LAST_UPDATED_TS = time.time()

            return jsonify(build_state_snapshot()), 200

    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/api/reset", methods=["POST"])
def api_reset_motors() -> Response:
    """將伺服器全局變量中的左右臂 14 個電機位置全部歸零"""
    global STATE_VERSION, LAST_UPDATED_TS
    global LAST_TRANSITION_SMOOTH, LAST_TRANSITION_DURATION_MS
    with state_lock:
        LEFT_ARM_MOTORS_RAD[:] = [0.0] * 7
        LEFT_ARM_MOTORS_DEG[:] = [0.0] * 7
        RIGHT_ARM_MOTORS_RAD[:] = [0.0] * 7
        RIGHT_ARM_MOTORS_DEG[:] = [0.0] * 7
        LAST_TRANSITION_SMOOTH = True
        LAST_TRANSITION_DURATION_MS = 550
        STATE_VERSION += 1
        LAST_UPDATED_TS = time.time()
        return jsonify(build_state_snapshot())


if __name__ == "__main__":
    print("=================================================================")
    print(" 雙臂 7-DoF 人形機器人正向運動學 Flask 伺服器已啟動")
    print(" 3D 視覺化控制台 : http://127.0.0.1:5000")
    print(" 全局電機狀態 API: GET  http://127.0.0.1:5000/api/state")
    print(" 更新電機目標 API: POST http://127.0.0.1:5000/api/motors")
    print(" 末端位姿 IK  API: POST http://127.0.0.1:5000/api/ik")
    print("=================================================================")
    app.run(host="0.0.0.0", port=5000, debug=False)
