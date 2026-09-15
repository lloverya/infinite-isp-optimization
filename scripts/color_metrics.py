"""色彩差异度量 —— 本项目的唯一权威口径。

背景（重要）
------------
本工程早期把 **sRGB 三通道欧氏距离（0-255 量纲）** 到处称作 "ΔE"。那不是 ΔE：
ΔE 按惯例指 CIELAB 空间的感知色差。两者量纲不可比，例如同一处偏差
    ΔE_RGB = 17  → 每通道 RMS ≈ 9.8 级（约 3.8% 满量程），对 3x3 CCM 属"标定成功"
    ΔE2000 = 17  → 远超 JND(=2)，属明显失真
为避免误读，本模块把所有口径显式命名：

    delta_e_rgb()    sRGB 欧氏距离，量纲 0-255。**旧口径**，保留是因为它是
                     端到端优化可微的损失函数（least_squares 的目标），不可替换。
    delta_e_76()     CIELAB CIE76 色差（Lab 空间欧氏距离）
    delta_e_2000()   CIEDE2000 色差，kL=kC=kH=1

汇报时用 delta_e_76/2000；优化时用 delta_e_rgb。

纯 numpy 实现，零第三方依赖。正确性由 verify_color_metrics.py 与 skimage
的 rgb2lab / deltaE_cie76 / deltaE_ciede2000 对拍保证（maxdiff < 1e-10）。
"""

import numpy as np

# ---------- sRGB 传递函数（与 joint_ccm_calibrate.py / calibrate_ccm_raw.py 同款）----------
# 这几个函数在多个脚本里重复定义过；本模块自带一份以保持自包含，
# 数学与那几处逐位一致（verify_color_metrics.py 会交叉校验）。

def srgb2linear(v):
    """sRGB 0-255 -> 线性 0-1（反 gamma）。"""
    v = np.asarray(v, dtype=np.float64) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def lin2srgb(v):
    """线性 0-1 -> sRGB 0-255（gamma 编码）。"""
    v = np.clip(np.asarray(v, dtype=np.float64), 0, 1)
    out = np.where(v <= 0.0031308, v * 12.92, 1.055 * (v ** (1 / 2.4)) - 0.055)
    return out * 255


# ---------- sRGB -> CIELAB (D65 白点, 2 度观察者) ----------

# sRGB (IEC 61966-2-1) 线性 RGB -> XYZ 矩阵
_M_RGB2XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)

# D65 白点
_WHITE_D65 = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)

# CIE 标准 f() 的分段点
_EPS = 216.0 / 24389.0      # (6/29)^3
_KAPPA = 24389.0 / 27.0     # (29/3)^3


def srgb_to_xyz(rgb_0_255):
    """sRGB 0-255 -> XYZ (D65)。输入形状 (..., 3)。"""
    lin = srgb2linear(rgb_0_255)
    return lin @ _M_RGB2XYZ.T


def xyz_to_lab(xyz):
    """XYZ (D65) -> CIELAB。输入形状 (..., 3)。"""
    xyz = np.asarray(xyz, dtype=np.float64)
    r = xyz / _WHITE_D65
    f = np.where(r > _EPS, np.cbrt(r), (_KAPPA * r + 16.0) / 116.0)
    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
    return np.stack([116.0 * fy - 16.0,
                     500.0 * (fx - fy),
                     200.0 * (fy - fz)], axis=-1)


def srgb_to_lab(rgb_0_255):
    """sRGB 0-255 -> CIELAB (D65, 2 度)。

    这是项目里"真 ΔE"的入口。输入形状 (..., 3)，返回 (..., 3)。

        >>> srgb_to_lab([115, 82, 68])          # X-Rite 深肤色
        array([  38.3,   12.7,   14.3])          # 量级参考
    """
    return xyz_to_lab(srgb_to_xyz(rgb_0_255))


# ---------- 三种色差口径 ----------

def delta_e_rgb(rgb1, rgb2):
    """sRGB 三通道欧氏距离，量纲 0-255。

    ⚠️ 这不是 ΔE（不是 CIELAB 感知色差），**不可与 ΔE2000 的 JND 阈值比较**。
    本工程历史上误称其为 ΔE；保留此函数是因为它是端到端优化（least_squares）
    的可微损失，不能替换成 Lab 口径。

    返回形状为广播后的前导维度（输入 (N,3) 时返回 (N,)）。
    """
    a = np.asarray(rgb1, dtype=np.float64)
    b = np.asarray(rgb2, dtype=np.float64)
    return np.linalg.norm(a - b, axis=-1)


def delta_e_76(lab1, lab2):
    """CIE76 色差：CIELAB 空间的欧氏距离。输入为 Lab 值（形状 (..., 3)）。"""
    a = np.asarray(lab1, dtype=np.float64)
    b = np.asarray(lab2, dtype=np.float64)
    return np.linalg.norm(a - b, axis=-1)


def delta_e_2000(lab1, lab2):
    """CIEDE2000 色差，kL=kC=kH=1。

    输入为 Lab 值（形状 (..., 3)）。向量化实现，支持 (N,3) 批量。
    与 skimage.color.deltaE_ciede2000 逐点一致（见 verify_color_metrics.py）。

    解读参考（本工程语境）：JND≈2，<5 属好，<10 可接受，>10 肉眼明显失真。
    注意 3x3 线性 CCM 受矩阵自由度限制，存在无法压到 JND 以下的下限。
    """
    a = np.asarray(lab1, dtype=np.float64)
    b = np.asarray(lab2, dtype=np.float64)

    L1, a1, b_1 = a[..., 0], a[..., 1], a[..., 2]
    L2, a2, b_2 = b[..., 0], b[..., 1], b[..., 2]

    C1 = np.hypot(a1, b_1)
    C2 = np.hypot(a2, b_2)
    C_bar = 0.5 * (C1 + C2)

    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b_1)
    C2p = np.hypot(a2p, b_2)

    h1p = np.degrees(np.arctan2(b_1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b_2, a2p)) % 360.0
    # 色度为零时色相无定义，置 0（后续 dhp/hbarp 分支会另行处理零色度）
    h1p = np.where(C1p == 0.0, 0.0, h1p)
    h2p = np.where(C2p == 0.0, 0.0, h2p)

    dLp = L2 - L1
    dCp = C2p - C1p

    dhp = h2p - h1p
    dhp = np.where(dhp > 180.0, dhp - 360.0, dhp)
    dhp = np.where(dhp < -180.0, dhp + 360.0, dhp)
    dhp = np.where(C1p * C2p == 0.0, 0.0, dhp)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp) / 2.0)

    Lp_bar = 0.5 * (L1 + L2)
    Cp_bar = 0.5 * (C1p + C2p)

    h_sum = h1p + h2p
    h_bar = np.where(np.abs(h1p - h2p) <= 180.0, 0.5 * h_sum,
                     np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0),
                              0.5 * (h_sum - 360.0)))
    h_bar = np.where(C1p * C2p == 0.0, h_sum, h_bar)

    T = (1.0
         - 0.17 * np.cos(np.radians(h_bar - 30.0))
         + 0.24 * np.cos(np.radians(2.0 * h_bar))
         + 0.32 * np.cos(np.radians(3.0 * h_bar + 6.0))
         - 0.20 * np.cos(np.radians(4.0 * h_bar - 63.0)))

    d_theta = 30.0 * np.exp(-(((h_bar - 275.0) / 25.0) ** 2))

    Cp_bar7 = Cp_bar ** 7
    R_C = 2.0 * np.sqrt(Cp_bar7 / (Cp_bar7 + 25.0 ** 7))

    dL50 = Lp_bar - 50.0
    S_L = 1.0 + (0.015 * dL50 ** 2) / np.sqrt(20.0 + dL50 ** 2)
    S_C = 1.0 + 0.045 * Cp_bar
    S_H = 1.0 + 0.015 * Cp_bar * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    tL = dLp / S_L
    tC = dCp / S_C
    tH = dHp / S_H

    return np.sqrt(tL ** 2 + tC ** 2 + tH ** 2 + R_T * tC * tH)


# ---------- 汇总 ----------

def de_stats(values):
    """返回 (mean, median, max)。空输入返回 (nan, nan, nan)。"""
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    return float(v.mean()), float(np.median(v)), float(v.max())


def all_metrics(obs_rgb, ref_rgb):
    """一次性给出三种口径，返回 dict。

    obs_rgb / ref_rgb: sRGB 0-255，形状 (N,3)。
    """
    obs_rgb = np.asarray(obs_rgb, dtype=np.float64)
    ref_rgb = np.asarray(ref_rgb, dtype=np.float64)
    lab_o = srgb_to_lab(obs_rgb)
    lab_r = srgb_to_lab(ref_rgb)
    return {
        "delta_e_rgb": delta_e_rgb(obs_rgb, ref_rgb),
        "delta_e_76": delta_e_76(lab_o, lab_r),
        "delta_e_2000": delta_e_2000(lab_o, lab_r),
    }


if __name__ == "__main__":
    # 自检：X-Rite 24 色块参考值走一遍三种口径（应与自身为 0）
    REF = np.array([
        [115, 82, 68], [194, 150, 130], [98, 122, 157], [87, 108, 67],
        [133, 128, 177], [103, 189, 170], [214, 126, 44], [80, 91, 166],
        [193, 90, 99], [94, 60, 108], [157, 188, 26], [224, 163, 46],
        [56, 61, 150], [70, 148, 73], [175, 54, 60], [231, 199, 31],
        [187, 86, 149], [8, 133, 161], [243, 243, 242], [200, 200, 200],
        [160, 160, 160], [122, 122, 121], [85, 85, 85], [52, 52, 52],
    ], dtype=np.float64)
    m = all_metrics(REF, REF)
    for k, v in m.items():
        print(f"  self-consistency {k:<14} max = {v.max():.6e}")
    print(f"  Lab(#{1}) = {np.round(srgb_to_lab(REF[0]), 2)}  (dark skin)")
    print(f"  Lab(#19) = {np.round(srgb_to_lab(REF[18]), 2)}  (white)")
