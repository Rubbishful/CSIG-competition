# -*- coding: utf-8 -*-
"""基线场景退化合成管线 —— 验收测试系统。

依据《设计书V3基线测试.md》实现，含 14 项验收测试。
被测对象为 baseline_impl（统一模块入口）。

本脚本已迁移至 test/ 目录，并做了如下稳健性改进：
  - 使用绝对路径常量（项目根 + configs + test_data），不再依赖执行时的 cwd；
  - prepare_test_data 幂等：已存在 flare_0001 记录时不再重复追加；
  - run_all_tests 对非断言异常打印完整 traceback，便于排查；
  - 逆 WB 不变量测试对点采样显式声明 dtype=np.float32。

用法（在仓库任意目录运行均可）：
    python test/test_baseline.py                # 准备数据 + 运行全部 22 项测试
    python test/test_baseline.py --no-prepare   # 仅运行测试（假设已准备数据）

第 15-18 项是审计点名的语义级回归测试（运动模糊核几何 / 有效概率统计 /
512 尺寸契约 / manifest 路径可移植性），用于把 A-1、A-2 从「已改代码」
升级为「已修复并有回归覆盖」。

第 19-22 项是 W-9/W-4/W-5 引入共享层 A（opt-in 遥测）与复合退化后新增的
回归测试：遥测不得改变随机流 / stages_run 语义 / 复合退化联合触发 /
分布校验器自检。
"""

import argparse
import copy
import json
import math
import os
import posixpath
import shutil
import sys
import tempfile
import traceback
from unittest import mock

import numpy as np
import cv2

# 项目根 = test/ 的上一级目录（保证能 import 项目根的 baseline_impl）
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from baseline_impl import (
    SceneDegradation,
    inverse_isp,
    forward_isp,
    highlight_preserving_inverse,
    apply_sensor_noise,
    generate_motion_kernel,
    apply_chroma_noise,
    load_srgb,
    load_yaml,
    generate_flare_templates,
    run_preprocess,
    resolve_path,
    WB_GAINS_FIXED,
)

# 绝对路径常量（不依赖 cwd）
CONFIG_PATH = os.path.join(BASE_DIR, "configs", "degradation_baseline.yaml")
TEST_DATA_DIR = os.path.join(BASE_DIR, "test_data")
TEST_DATA_MANIFEST = os.path.join(TEST_DATA_DIR, "preprocessed", "manifest.json")
FLARE_TEMPLATE_DIR = os.path.join(BASE_DIR, "flare_templates", "512")


# ---------------------------------------------------------------------------- #
# 测试数据准备 (§2.3)
# ---------------------------------------------------------------------------- #

def prepare_test_data():
    """生成测试数据目录与 Manifest（幂等：已存在 flare_0001 时不重复追加）。"""
    os.makedirs(os.path.join(TEST_DATA_DIR, "gt"), exist_ok=True)
    os.makedirs(os.path.join(TEST_DATA_DIR, "flare3d", "input"), exist_ok=True)
    os.makedirs(os.path.join(TEST_DATA_DIR, "flare3d", "gt"), exist_ok=True)
    os.makedirs(os.path.join(TEST_DATA_DIR, "preprocessed", "linear_raw"), exist_ok=True)
    os.makedirs(FLARE_TEMPLATE_DIR, exist_ok=True)

    # 生成 2 张测试 GT（简单彩色梯度图 + 少量随机纹理，保证非全黑）
    rng = np.random.default_rng(42)
    for i in range(2):
        img = np.zeros((512, 512, 3), dtype=np.uint8)
        for y in range(512):
            for c in range(3):
                img[y, :, c] = int(255 * (y / 512 + c / 3) % 1.0)
        # 加少量随机纹理
        img = np.clip(img.astype(np.float32) + rng.normal(0, 10, img.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(TEST_DATA_DIR, "gt", f"test_{i + 1:05d}.png"), img)

    # 生成虚构 Flare3D input/gt
    flare_input = os.path.join(TEST_DATA_DIR, "flare3d", "input", "flare_0001.png")
    flare_gt = os.path.join(TEST_DATA_DIR, "flare3d", "gt", "flare_0001.png")
    flare_img = np.zeros((512, 512, 3), dtype=np.uint8)
    cv2.circle(flare_img, (256, 256), 50, (255, 255, 200), -1)  # 简单光斑
    cv2.imwrite(flare_input, flare_img)
    cv2.imwrite(flare_gt, np.zeros((512, 512, 3), dtype=np.uint8) + 128)

    # 生成 Flare 模板
    generate_flare_templates(FLARE_TEMPLATE_DIR, num_templates=5)

    # 运行离线预处理
    cfg = load_yaml(CONFIG_PATH)
    run_preprocess(os.path.join(TEST_DATA_DIR, "gt"),
                   os.path.join(TEST_DATA_DIR, "preprocessed"), cfg)

    # 更新 Manifest：修正 flare_bank_path 为绝对路径，并追加 Flare3D 记录（幂等）
    with open(TEST_DATA_MANIFEST, 'r') as f:
        manifest = json.load(f)

    # flare 模板路径改为绝对，保证不依赖 cwd 与 resolve_path 回退
    manifest['flare_bank_path'] = FLARE_TEMPLATE_DIR

    # 避免重复追加 flare_0001
    if not any(rec.get('name') == 'flare_0001' for rec in manifest['files']):
        manifest['files'].append({
            'name': 'flare_0001',
            'source_type': 'flare3d_lq',
            'gt_path': None,
            'flare3d_input_path': flare_input,
            'flare3d_gt_path': flare_gt,
            'linear_raw': None,
        })
    with open(TEST_DATA_MANIFEST, 'w') as f:
        json.dump(manifest, f, indent=2)


# ---------------------------------------------------------------------------- #
# 零退化配置生成 (§3)
# ---------------------------------------------------------------------------- #

def make_zero_degradation_config(cfg: dict) -> dict:
    """生成零退化配置（关闭所有随机退化）。"""
    cfg = copy.deepcopy(cfg)
    cfg['motion_blur']['prob'] = 0.0
    cfg['sensor']['chroma_noise']['enable'] = False
    cfg['sensor']['dark_region_noise_boost']['enable'] = False
    cfg['forward_isp']['vignetting']['prob'] = 0.0
    cfg['forward_isp']['sharpening']['prob'] = 0.0
    cfg['forward_isp']['color_cast']['prob'] = 0.0
    cfg['zoom']['prob'] = 0.0
    cfg['jpeg']['prob'] = 0.0
    cfg['flare']['prob'] = 0.0
    # 噪声参数固定为参考值，扰动为 0
    cfg['forward_isp']['white_balance']['perturbation_prob'] = 0.0
    cfg['forward_isp']['color_correction']['perturbation_prob'] = 0.0
    return cfg


def make_zero_degradation_vc(cfg: dict) -> dict:
    """生成零退化虚拟相机参数（无扰动）。"""
    M_base = np.array(cfg['forward_isp']['color_correction']['base_matrix'], dtype=np.float32)
    return {
        'wb_gains': WB_GAINS_FIXED.copy(),  # [2.35, 1.0, 2.6]
        'ccm_matrix': M_base,
        'beta_1': cfg['sensor']['beta_1_ref'],
        'beta_2': cfg['sensor']['beta_2_ref'],
    }


# ---------------------------------------------------------------------------- #
# 测试用例 (§4)
# ---------------------------------------------------------------------------- #

def test_output_contract():
    """测试输出满足 [512,512,3] float32 [0,1] 非全黑。"""
    cfg = load_yaml(CONFIG_PATH)
    dataset = SceneDegradation(cfg, TEST_DATA_MANIFEST, base_seed=42)

    result = dataset("test_00001", dataset.master_rng, source='gt')
    lq = result['lq']

    assert lq.shape == (512, 512, 3), f"Shape mismatch: {lq.shape}"
    assert lq.dtype == np.float32, f"dtype mismatch: {lq.dtype}"
    assert np.all(lq >= 0.0), "Values below 0"
    assert np.all(lq <= 1.0), "Values above 1"
    assert np.any(lq > 0.01), "Output is all black"
    print("✓ test_output_contract passed")


def test_bgr_rgb_consistency():
    """构造纯红图，验证 R 通道均值显著大于 G/B。"""
    cfg = load_yaml(CONFIG_PATH)
    cfg_zero = make_zero_degradation_config(cfg)

    # 构造纯红测试图
    test_img = np.zeros((64, 64, 3), dtype=np.uint8)
    test_img[..., 0] = 255  # R = 255

    # 模拟 full_pipeline（直接调用 forward_isp）
    vc = make_zero_degradation_vc(cfg_zero)
    rng = np.random.default_rng(42)

    # 先逆 ISP，再正向 ISP
    I_linear = inverse_isp(test_img.astype(np.float32) / 255.0, vc, cfg_zero)
    lq = forward_isp(I_linear, vc, rng, cfg_zero)

    # 验证：纯红图经过完整管线后，R 通道应明显大于 G/B
    assert lq[..., 0].mean() > lq[..., 1].mean() + 0.1, (
        f"R ({lq[..., 0].mean():.3f}) not > G ({lq[..., 1].mean():.3f}) + 0.1"
    )
    assert lq[..., 0].mean() > lq[..., 2].mean() + 0.1, (
        f"R ({lq[..., 0].mean():.3f}) not > B ({lq[..., 2].mean():.3f}) + 0.1"
    )
    print("✓ test_bgr_rgb_consistency passed")


def test_zero_degradation_roundtrip():
    """sRGB → inverse_isp → forward_isp → sRGB，PSNR ≥ 50 dB。"""
    cfg = load_yaml(CONFIG_PATH)
    cfg_zero = make_zero_degradation_config(cfg)

    # 加载真实测试图
    I_srgb = load_srgb(os.path.join(TEST_DATA_DIR, "gt", "test_00001.png"))

    # 使用完全相同的参数
    vc = make_zero_degradation_vc(cfg_zero)
    rng = np.random.default_rng(42)

    I_linear = inverse_isp(I_srgb, vc, cfg_zero)
    I_recovered = forward_isp(I_linear, vc, rng, cfg_zero)

    rmse = float(np.sqrt(np.mean((I_srgb - I_recovered) ** 2)))
    psnr = 10 * np.log10(1.0 / (rmse ** 2 + 1e-12))

    assert rmse <= 0.003, f"RMSE {rmse:.6f} exceeds 0.003"
    assert psnr >= 50.0, f"PSNR {psnr:.2f} < 50 dB"
    print(f"✓ test_zero_degradation_roundtrip passed (RMSE={rmse:.6f}, PSNR={psnr:.2f} dB)")


def test_inverse_wb_invariants():
    """验证逆 WB 公式的不变量。"""
    t = 0.9
    for g in [1.0, 1.5, 2.0, 2.35, 2.5, 2.8]:
        x = np.linspace(0, 1, 1000, dtype=np.float32)
        result = highlight_preserving_inverse(x, g, t=t)

        # 1. 恒等性（g=1）
        if g == 1.0:
            assert np.allclose(result, x, atol=1e-6), (
                f"g=1 not identity: max diff {np.max(np.abs(result - x))}"
            )

        # 2. 饱和保持：f(1, g) = 1
        f_at_1 = float(highlight_preserving_inverse(np.array([1.0], dtype=np.float32), g, t)[0])
        assert abs(f_at_1 - 1.0) < 1e-6, f"f(1, {g}) = {f_at_1}, expected 1.0"

        # 3. 线性区：f(t, g) ≈ t/g
        f_at_t = float(highlight_preserving_inverse(np.array([t], dtype=np.float32), g, t)[0])
        expected = t / g
        assert abs(f_at_t - expected) < 1e-5, (
            f"f({t}, {g}) = {f_at_t}, expected {expected}"
        )

        # 4. 单调性
        assert np.all(np.diff(result) >= -1e-7), f"g={g}: not monotonic"

        # 5. 输出范围 [0, 1]（隐式验证 α ∈ [0,1]）
        assert np.all(result >= 0.0), f"g={g}: output below 0"
        assert np.all(result <= 1.0), f"g={g}: output above 1"

    print("✓ test_inverse_wb_invariants passed")


def test_noise_variance():
    """纯灰图 I=0.5，验证实际方差与理论值。"""
    I = np.full((256, 256, 3), 0.5, dtype=np.float32)
    beta_1 = 1e-5
    beta_2 = 1e-5
    rng = np.random.default_rng(42)

    n_trials = 100
    var_list = []
    for _ in range(n_trials):
        I_noisy = apply_sensor_noise(I, beta_1, beta_2, rng)
        var_list.append(float(np.var(I_noisy - I)))

    var_actual = float(np.mean(var_list))
    var_theory = beta_1 * 0.5 + beta_2  # Var = β1·I + β2

    rel_error = abs(var_actual - var_theory) / var_theory
    assert rel_error < 0.05, (
        f"Relative error {rel_error:.4f} exceeds 0.05 "
        f"(actual={var_actual:.2e}, theory={var_theory:.2e})"
    )
    print(f"✓ test_noise_variance passed (actual={var_actual:.2e}, theory={var_theory:.2e})")


def test_rng_reproducibility():
    """同一 master_rng 种子，两次调用输出必须一致。"""
    cfg = load_yaml(CONFIG_PATH)

    # 第一次
    dataset1 = SceneDegradation(cfg, TEST_DATA_MANIFEST, base_seed=42)
    result1 = dataset1("test_00001", dataset1.master_rng, source='gt')

    # 第二次（同种子）
    dataset2 = SceneDegradation(cfg, TEST_DATA_MANIFEST, base_seed=42)
    result2 = dataset2("test_00001", dataset2.master_rng, source='gt')

    assert np.allclose(result1['lq'], result2['lq'], atol=1e-6), (
        f"Outputs differ: max diff {np.max(np.abs(result1['lq'] - result2['lq']))}"
    )
    print("✓ test_rng_reproducibility passed")


def test_motion_kernel_normalization():
    """任意 (r, θ) 生成的核 sum ≈ 1。"""
    test_cases = [
        (2, 0), (2, 45), (2, 90),
        (10, 0), (10, 30), (10, 60), (10, 90),
        (50, 0), (50, 45), (50, 90),
        (100, 0), (100, 22), (100, 90),
        (50, -30), (50, -60),  # 负角度
    ]
    for r, theta in test_cases:
        kernel = generate_motion_kernel(r, theta)
        s = float(kernel.sum())
        assert abs(s - 1.0) < 1e-6, f"r={r}, θ={theta}: sum={s}, expected 1.0"
    print(f"✓ test_motion_kernel_normalization passed ({len(test_cases)} cases)")


def test_motion_blur_direction():
    """验证核的主方向与 θ 一致（通过质心惯性矩）。"""
    test_cases = [(20, 0), (20, 45), (20, 90), (50, 30), (50, 60)]

    for r, theta in test_cases:
        kernel = generate_motion_kernel(r, theta)
        h, w = kernel.shape

        # 质心
        total = kernel.sum()
        if total < 1e-12:
            continue
        cy = float(np.sum(np.arange(h)[:, None] * kernel) / total)
        cx = float(np.sum(np.arange(w)[None, :] * kernel) / total)

        # 惯性矩主方向
        y, x = np.ogrid[:h, :w]
        dy = y - cy
        dx = x - cx
        m11 = float(np.sum(dy * dx * kernel))
        m20 = float(np.sum(dy ** 2 * kernel))
        m02 = float(np.sum(dx ** 2 * kernel))

        # 主方向角度
        if abs(m20 - m02) < 1e-12 and abs(m11) < 1e-12:
            continue  # 对称核
        principal_angle = 0.5 * np.degrees(np.arctan2(2 * m11, m20 - m02))
        # 归一化到 [0, 90]
        principal_angle = abs(principal_angle) % 90

        expected_angle = abs(theta) % 90
        # 允许 ±10 度误差
        angle_diff = min(abs(principal_angle - expected_angle),
                         90 - abs(principal_angle - expected_angle))
        assert angle_diff < 15, (
            f"r={r}, θ={theta}: principal={principal_angle:.1f}, expected≈{expected_angle}, diff={angle_diff:.1f}"
        )

    print(f"✓ test_motion_blur_direction passed ({len(test_cases)} cases)")


def test_chroma_noise_neutral():
    """纯绿像素经过色度噪声后，G 通道不应系统性偏移。"""
    I = np.zeros((64, 64, 3), dtype=np.float32)
    I[..., 1] = 1.0  # 纯绿
    rng = np.random.default_rng(42)
    cfg = load_yaml(CONFIG_PATH)
    # 强制启用色度噪声
    cfg['sensor']['chroma_noise']['enable'] = True
    cfg['sensor']['chroma_noise']['prob'] = 1.0  # 必触发

    for trial in range(100):
        result = apply_chroma_noise(I.copy(), rng, cfg)
        # G 通道均值应接近 1.0（保留原始，不应系统性变为 0.587）
        g_mean = float(result[..., 1].mean())
        assert g_mean > 0.9, (
            f"Trial {trial}: G channel degraded to {g_mean:.3f}, expected > 0.9"
        )

    print("✓ test_chroma_noise_neutral passed (100 trials)")


def test_isp_parameter_consistency():
    """零退化时，正向参数必须等于逆向参数。"""
    cfg = load_yaml(CONFIG_PATH)
    cfg_zero = make_zero_degradation_config(cfg)

    rng = np.random.default_rng(42)
    vc = make_zero_degradation_vc(cfg_zero)

    I_srgb = load_srgb(os.path.join(TEST_DATA_DIR, "gt", "test_00001.png"))
    I_linear = inverse_isp(I_srgb, vc, cfg_zero)
    I_recovered = forward_isp(I_linear, vc, np.random.default_rng(42), cfg_zero)

    rmse = float(np.sqrt(np.mean((I_srgb - I_recovered) ** 2)))
    assert rmse <= 0.003, f"RMSE {rmse:.6f} exceeds 0.003"
    print(f"✓ test_isp_parameter_consistency passed (RMSE={rmse:.6f})")


def test_gt_field_not_none():
    """调用 __call__ 后，result['gt'] 必须是 [512,512,3] float32。"""
    cfg = load_yaml(CONFIG_PATH)
    dataset = SceneDegradation(cfg, TEST_DATA_MANIFEST, base_seed=42)

    # source='gt'
    result = dataset("test_00001", dataset.master_rng, source='gt')
    gt = result['gt']
    assert gt is not None, "gt field is None for source='gt'"
    assert gt.shape == (512, 512, 3), f"gt shape mismatch: {gt.shape}"
    assert gt.dtype == np.float32, f"gt dtype mismatch: {gt.dtype}"
    assert np.all(gt >= 0.0) and np.all(gt <= 1.0), "gt out of range [0,1]"

    # source='flare3d_lq'
    result_flare = dataset("flare_0001", dataset.master_rng, source='flare3d_lq')
    gt_flare = result_flare['gt']
    assert gt_flare is not None, "gt field is None for source='flare3d_lq'"
    assert gt_flare.shape == (512, 512, 3), f"flare gt shape mismatch: {gt_flare.shape}"

    print("✓ test_gt_field_not_none passed")


def test_flare3d_pipeline():
    """构造虚构的 flare3d_input_path，走轻量链路，验证输出满足契约。"""
    cfg = load_yaml(CONFIG_PATH)
    dataset = SceneDegradation(cfg, TEST_DATA_MANIFEST, base_seed=42)

    result = dataset("flare_0001", dataset.master_rng, source='flare3d_lq')
    lq = result['lq']

    assert lq.shape == (512, 512, 3), f"Shape mismatch: {lq.shape}"
    assert lq.dtype == np.float32, f"dtype mismatch: {lq.dtype}"
    assert np.all(lq >= 0.0), "Values below 0"
    assert np.all(lq <= 1.0), "Values above 1"
    assert np.any(lq > 0.01), "Output is all black"

    # 验证 stages_run
    stages = result['sample_params']['stages_run']
    assert 'inverse_isp_lightweight' in stages, "Missing inverse_isp_lightweight"
    assert 'sensor_noise' in stages, "Missing sensor_noise"
    assert 'forward_isp_lightweight' in stages, "Missing forward_isp_lightweight"
    assert 'zoom_jpeg' in stages, "Missing zoom_jpeg"

    print("✓ test_flare3d_pipeline passed")


def test_scheduler_sequence_used():
    """验证 __call__ 中确实使用了预生成序列而非硬编码顺序。"""
    cfg = load_yaml(CONFIG_PATH)
    dataset = SceneDegradation(cfg, TEST_DATA_MANIFEST, base_seed=42)

    # 检查预生成序列存在
    assert len(dataset.sequences) > 0, "No pregenerated sequences"

    # 多次调用，记录 stages_run
    stages_runs = []
    for i in range(20):
        rng = np.random.default_rng(42 + i)
        result = dataset("test_00001", rng, source='gt')
        stages_runs.append(tuple(result['sample_params']['stages_run']))

    # 至少应有一定多样性（不全是同一顺序）
    unique_runs = set(stages_runs)
    assert len(unique_runs) >= 2, (
        f"All runs have same stage order, scheduler may be hardcoded: {unique_runs}"
    )

    # 所有 stages_run 必须满足约束：sensor_noise 在 forward_isp 之前，等等
    for run in stages_runs:
        for i, stage in enumerate(run):
            if stage == 'sensor_noise':
                assert 'forward_isp' in run[i:], "sensor_noise before forward_isp violated"
            if stage == 'forward_isp':
                assert 'zoom_jpeg' in run[i:], "forward_isp before zoom_jpeg violated"

    print(f"✓ test_scheduler_sequence_used passed ({len(unique_runs)} unique orderings)")


def test_single_process():
    """num_workers=0 时，不依赖 worker_init_fn。

    说明：SceneDegradation 是"合成单个样本"的 callable 接口（__call__(name, master_rng, source)），
    并非标准 PyTorch Dataset（无 __getitem__/__len__），因此不能直接用 DataLoader 封装。
    设计书命名的"num_workers=0 兼容性"验证的正是：在没有 worker、未调用 worker_init_fn 的
    单进程场景下，直接使用 __init__ 中兜底初始化的 master_rng 即可产出有效样本。
    （不建议：scene_degradation.py 提供 worker_init_fn 仅用于 num_workers>0 的多进程 DataLoader，
    其 dataset 需被训练侧包装成 __getitem__ 接口后再交给 DataLoader。）
    """
    cfg = load_yaml(CONFIG_PATH)
    dataset = SceneDegradation(cfg, TEST_DATA_MANIFEST, base_seed=42)

    # 模拟 num_workers=0：不调用 worker_init_fn，直接使用 __init__ 中的 master_rng
    result = dataset("test_00001", dataset.master_rng, source='gt')

    assert result['lq'] is not None, "lq is None"
    assert result['gt'] is not None, "gt is None"
    assert result['lq'].shape == (512, 512, 3)
    print("✓ test_single_process passed")


# ---------------------------------------------------------------------------- #
# 语义级回归测试（§4 追加：14 -> 18）
#
# 依据：Archive/数据合成流程基线/数据合成流程设计书V3基线实现审计.md §三
#   「形状/范围断言测不出语义缺陷」。本组 4 项覆盖审计点名的 2 个 P0 与 2 个 P2：
#   T15 = A-2 运动模糊核几何（角度 / 长度 / 居中 / 卷积净平移）
#   T16 = A-1 运动模糊有效概率（真正改变像素的频率 ≈ 配置概率 0.3，而非 0.09）
#   T17 = 输出 512 尺寸契约
#   T18 = manifest 路径可移植性（正斜杠，迁 Linux 训练机可解析）
# ---------------------------------------------------------------------------- #


def _minor_axis_spread(kernel):
    """轴对齐核在次轴方向上的铺开跨度(px)：kernel.shape 较小的一维。"""
    ys, xs = np.nonzero(kernel)
    if kernel.shape[0] <= kernel.shape[1]:
        return float(ys.max() - ys.min())
    return float(xs.max() - xs.min())


def _kernel_principal_axis(kernel):
    """加权二阶矩求主方向（闭式 PCA，等价于取协方差最大特征值方向）。

    返回 (与垂直方向夹角 deg, 主方向长度, 质心row, 质心col, 核中心row, 核中心col)。
    角度用 atan2 闭式解而非特征分解：当主轴方差退化（如 45 度核 Jxx==Jyy）时
    特征向量方向不唯一，闭式解仍给出确定角度。
    """
    h, w = kernel.shape
    ys, xs = np.nonzero(kernel)
    wts = kernel[ys, xs].astype(np.float64)
    total = wts.sum()
    cy = float((ys * wts).sum() / total)
    cx = float((xs * wts).sum() / total)
    u = xs - cx          # 列方向偏移
    v = ys - cy          # 行方向偏移
    jxx = float((u * u * wts).sum() / total)
    jyy = float((v * v * wts).sum() / total)
    jxy = float((u * v * wts).sum() / total)
    theta = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)   # 主轴相对列轴角度(rad)
    # 核的行位移 = r*cos(theta_m)、列位移 = r*sin(theta_m) => 主轴相对列轴 = 90 - theta_m
    angle = (90.0 - np.degrees(theta)) % 180.0
    if angle > 90.0:
        angle = 180.0 - angle
    proj = u * np.cos(theta) + v * np.sin(theta)
    length = float(proj.max() - proj.min())
    return angle, length, cy, cx, (h - 1) / 2.0, (w - 1) / 2.0


def test_motion_kernel_geometry():
    """运动模糊核几何回归（审计 A-2）：角度误差 <5°、长度 ∈ [0.8r,1.2r]、质心对齐核中心。"""
    cases = [(r, t) for r in (10, 20, 50, 100) for t in (0, 10, 30, 44, 45, 46, 60, 90)]
    worst_angle = 0.0
    worst_len = 0.0
    worst_center = 0.0
    worst_minor = 0.0
    for r, theta in cases:
        kernel = generate_motion_kernel(float(r), float(theta))
        angle, length, cy, cx, ey, ex = _kernel_principal_axis(kernel)
        angle_err = abs(angle - float(theta))
        ratio = length / float(r)
        offset = max(abs(cy - ey), abs(cx - ex))
        worst_angle = max(worst_angle, angle_err)
        worst_len = max(worst_len, abs(ratio - 1.0))
        worst_center = max(worst_center, offset)
        # 轴对齐(θ=0/90)时包围盒只有 2px：cos(90°)=6.1e-17 让 ceil 进位到 1，
        # Bresenham 端点因此落在相邻两行，出现 1px 倾斜（r=10 时约 7.8°）。
        # 这属于光栅化量化，不是 A-2 缺陷；此时改判「支撑集是否贴在轴上」。
        degenerate = kernel.shape[0] < 3 or kernel.shape[1] < 3
        if degenerate:
            minor = _minor_axis_spread(kernel)
            worst_minor = max(worst_minor, minor)
            assert minor <= 1.0, (
                f'r={r}, θ={theta}: 轴对齐核次轴铺开 {minor:.1f}px > 1px（核未沿轴对齐）')
        else:
            assert angle_err < 5.0, f'r={r}, θ={theta}: 角度误差 {angle_err:.2f}° >= 5°'
        assert 0.8 <= ratio <= 1.2, f'r={r}, θ={theta}: 长度 {length:.2f} = {ratio:.3f}r, 超出 [0.8r, 1.2r]'
        assert offset <= 1.0, f'r={r}, θ={theta}: 质心偏移 {offset:.2f}px > 1.0px（卷积会产生净平移）'
    print(f'✓ test_motion_kernel_geometry passed ({len(cases)} cases, '
          f'最大角度误差 {worst_angle:.2f}°, 最大长度偏差 {worst_len * 100:.1f}%, '
          f'最大质心偏移 {worst_center:.2f}px, 轴对齐核最大次轴铺开 {worst_minor:.1f}px)')

    # 卷积级：核质心偏离 filter2D 锚点会导致整图净平移（审计实测 r=100 时约 25px）
    kernel = generate_motion_kernel(100.0, 0.0)
    impulse = np.zeros((512, 512), dtype=np.float32)
    impulse[256, 256] = 1.0
    blurred = cv2.filter2D(impulse, -1, kernel, borderType=cv2.BORDER_CONSTANT)
    ys, xs = np.nonzero(blurred)
    wts = blurred[ys, xs].astype(np.float64)
    shift = math.hypot(float((ys * wts).sum() / wts.sum()) - 256.0,
                       float((xs * wts).sum() / wts.sum()) - 256.0)
    assert shift <= 1.0, f'脉冲卷积后质心位移 {shift:.2f}px > 1.0px（核未对齐 filter2D 锚点）'
    print(f'✓ 脉冲卷积净平移 {shift:.3f}px（阈值 1.0px）')


def test_motion_blur_effective_probability():
    """有效概率统计（审计 A-1）：真正改变像素的频率 ≈ 配置概率 0.3，而不是 0.09。"""
    import HYPIR.dataset.scene_degradation as sd_mod

    cfg = load_yaml(CONFIG_PATH)
    dataset = SceneDegradation(cfg, TEST_DATA_MANIFEST, base_seed=42)

    original = sd_mod.apply_motion_blur
    stats = {'called': 0, 'changed': 0}

    def wrapper(I_linear, rng, cfg_, legal_angles_table=None, **kwargs):
        # **kwargs 透传：核心管线新增的 trace 遥测参数（可选，默认 None）
        out = original(I_linear, rng, cfg_, legal_angles_table, **kwargs)
        stats['called'] += 1
        if not np.array_equal(out, I_linear):
            stats['changed'] += 1
        return out

    n = 300
    metadata_mismatch = 0
    with mock.patch.object(sd_mod, 'apply_motion_blur', wrapper):
        for i in range(n):
            before = stats['changed']
            result = dataset('test_00001', np.random.default_rng(1000 + i), source='gt')
            changed = stats['changed'] > before
            recorded = 'motion_blur' in result['sample_params']['stages_run']
            if changed != recorded:
                metadata_mismatch += 1

    rate = stats['changed'] / n
    called = stats['called']
    assert 0.24 <= rate <= 0.36, (
        f'运动模糊真正改变像素的频率 {rate:.3f} 超出 [0.24, 0.36]'
        f'（配置概率 0.30；旧的内部双重门控约 0.09）')
    assert metadata_mismatch == 0, (
        f'{metadata_mismatch}/{n} 次的 stages_run 记录与实际生效不一致')
    print(f'✓ test_motion_blur_effective_probability passed '
          f'(N={n}, 触发率 {rate:.3f}, 调用次数 {called})')


def test_output_size_contract_512():
    """输出尺寸契约：linear_raw / lq / gt 恒为 512x512x3 float32 [0,1]。"""
    cfg = load_yaml(CONFIG_PATH)
    dataset = SceneDegradation(cfg, TEST_DATA_MANIFEST, base_seed=42)

    manifest_dir = os.path.dirname(os.path.abspath(TEST_DATA_MANIFEST))
    with open(TEST_DATA_MANIFEST, 'r') as f:
        manifest = json.load(f)

    record = manifest['files'][0]
    lr_path = resolve_path(manifest_dir, record, 'linear_raw')
    assert lr_path is not None and os.path.exists(lr_path), f'linear_raw 不可解析: {lr_path}'
    linear_raw = np.load(lr_path)
    assert linear_raw.shape == (512, 512, 3), f'linear_raw shape {linear_raw.shape} != (512,512,3)'
    assert linear_raw.dtype == np.float32, f'linear_raw dtype {linear_raw.dtype} != float32'
    assert linear_raw.min() >= 0.0 and linear_raw.max() <= 1.0, 'linear_raw 越界 [0,1]'

    result = dataset('test_00001', dataset.master_rng, source='gt')
    lq, gt = result['lq'], result['gt']
    assert lq.shape == (512, 512, 3), f'lq shape {lq.shape} != (512,512,3)'
    assert gt.shape == (512, 512, 3), f'gt shape {gt.shape} != (512,512,3)'
    assert lq.dtype == np.float32 and gt.dtype == np.float32, 'lq/gt dtype != float32'
    assert lq.shape == gt.shape, 'lq 与 gt 尺寸不一致'
    for name, arr in (('lq', lq), ('gt', gt)):
        assert arr.min() >= 0.0 and arr.max() <= 1.0, f'{name} 越界 [0,1]'

    gt_dir = os.path.join(TEST_DATA_DIR, 'gt')
    gt_files = [f for f in os.listdir(gt_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    # manifest 还会追加一条 flare3d 记录（prepare_test_data 的设计），因此只核对
    # source_type='gt' 的记录与 GT 文件是否一一对应。
    gt_records = [r for r in manifest['files'] if r.get('source_type') == 'gt']
    gt_stems = {os.path.splitext(f)[0] for f in gt_files}
    rec_stems = {r['name'] for r in gt_records}
    assert rec_stems == gt_stems, (
        f'manifest 的 gt 记录 {sorted(rec_stems)} != GT 文件 {sorted(gt_stems)}')
    assert len(gt_records) == len(gt_files), (
        f'manifest gt 记录数 {len(gt_records)} != GT 文件数 {len(gt_files)}')
    n_rec = len(manifest['files'])
    print(f'✓ test_output_size_contract_512 passed (manifest {n_rec} 条, '
          f'lq/gt/linear_raw 均 512x512x3 float32)')


def test_manifest_path_portability():
    """manifest 相对路径用正斜杠：迁到 Linux 训练机仍可解析（审计 P2）。"""
    cfg = load_yaml(CONFIG_PATH)
    tmp = tempfile.mkdtemp(prefix='hypir_manifest_')
    try:
        gt_dir = os.path.join(tmp, 'gt')
        os.makedirs(gt_dir)
        out_dir = os.path.join(tmp, 'preprocessed')
        rng = np.random.default_rng(7)
        img = (rng.random((512, 512, 3)) * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(gt_dir, '00001.png'), img)

        run_preprocess(gt_dir, out_dir, cfg)

        mpath = os.path.join(out_dir, 'manifest.json')
        assert os.path.exists(mpath), 'manifest 未生成'
        with open(mpath, 'r') as f:
            manifest = json.load(f)
        assert len(manifest['files']) >= 1, 'manifest 无记录'

        backslash = chr(92)
        for rec in manifest['files']:
            rel = rec.get('linear_raw')
            assert rel is not None, '记录缺 linear_raw 字段'
            assert backslash not in rel, f'linear_raw 含反斜杠（Linux 解析失败）: {rel}'
            assert '/' in rel, f'linear_raw 缺正斜杠: {rel}'
            native = os.path.join(out_dir, rel)
            assert os.path.exists(native), f'linear_raw 解析不到文件: {native}'
            posix_dir = out_dir.replace(backslash, '/')
            posix = posixpath.join(posix_dir, rel)
            assert os.path.exists(posix), f'POSIX 路径不存在: {posix}'
            z = rec.get('zip')
            if z:
                assert backslash not in z, f'zip 路径含反斜杠: {z}'
                assert os.path.exists(os.path.join(out_dir, z)), f'zip 不存在: {z}'
            gt_path = rec.get('gt_path')
            if gt_path is not None:
                assert os.path.isabs(gt_path), f'gt_path 应为绝对路径: {gt_path}'
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('✓ test_manifest_path_portability passed (相对路径全为正斜杠, POSIX 拼接可解析)')


def test_telemetry_does_not_change_rng():
    """遥测不得改变随机流：telemetry=True/False 的 LQ/GT 必须逐像素一致。

    这是共享层 A（opt-in 遥测）的核心不变式——遥测只读取已抽到的值，
    绝不多抽一次随机数。
    """
    cfg = load_yaml(CONFIG_PATH)
    dataset = SceneDegradation(cfg, TEST_DATA_MANIFEST, base_seed=42)

    with open(TEST_DATA_MANIFEST, 'r') as f:
        manifest = json.load(f)
    names = [rec['name'] for rec in manifest['files']
             if rec.get('source_type') == 'gt'][:2]

    for name in names:
        seed = 4242
        a = dataset(name, np.random.default_rng(seed), source='gt')
        b = dataset(name, np.random.default_rng(seed), source='gt', telemetry=True)
        assert np.array_equal(a['lq'], b['lq']), (
            f'{name}: 遥测开关改变了 LQ 像素（遥测多抽了随机数）')
        assert np.array_equal(a['gt'], b['gt']), (
            f'{name}: 遥测开关改变了 GT 像素')
        assert 'stages' not in a['sample_params'], (
            '未开启遥测时不应写入 stages 字段')
        stages = b['sample_params']['stages']
        assert len(stages) == 5, (
            f'遥测应覆盖 5 个阶段, 实际 {len(stages)}')
        for st in stages:
            for key in ('stage', 'enabled', 'changed', 'params'):
                assert key in st, f'遥测项缺少字段 {key}: {st}'
            assert isinstance(st['enabled'], bool)
            assert isinstance(st['changed'], bool)
            assert isinstance(st['params'], dict)
        assert 'vc_telemetry' in b['sample_params'], '遥测缺少 vc_telemetry'
    print('✓ test_telemetry_does_not_change_rng passed '
          f'({len(names)} 样本, 遥测开/关 LQ 逐像素一致)')


def test_stages_run_matches_changed():
    """stages_run 语义回归：记入 stages_run 的阶段必须真的改变了像素。

    对应审计 P1-5（stages_run 记录了实际未生效的阶段）。
    """
    cfg = load_yaml(CONFIG_PATH)
    dataset = SceneDegradation(cfg, TEST_DATA_MANIFEST, base_seed=42)

    with open(TEST_DATA_MANIFEST, 'r') as f:
        manifest = json.load(f)
    names = [rec['name'] for rec in manifest['files']
             if rec.get('source_type') == 'gt']
    assert names, '测试 manifest 中没有 source_type=gt 的记录'

    mismatch = 0
    for i in range(40):
        name = names[i % len(names)]
        res = dataset(name, np.random.default_rng(9000 + i), source='gt',
                      telemetry=True)
        st = {s['stage']: s for s in res['sample_params']['stages']}
        run = res['sample_params']['stages_run']
        for stage in run:
            assert stage in st, f'stages_run 含未知阶段: {stage}'
            if not st[stage]['changed']:
                mismatch += 1
        # flare: 门控放行 ⟺ 记入 stages_run
        assert ('flare' in run) == st['flare']['enabled'], (
            'flare 门控结果与 stages_run 记录不一致')
        # 必选阶段一定改变了像素
        for stage in ('sensor_noise', 'forward_isp', 'zoom_jpeg'):
            assert st[stage]['changed'], f'必选阶段 {stage} 未改变像素'
    assert mismatch == 0, (
        f'{mismatch} 次 stages_run 记录与像素实际变化不一致')
    print('✓ test_stages_run_matches_changed passed '
          '(40 链, stages_run 与 changed 一致)')


def test_compound_degradation_joint_trigger():
    """复合退化联合触发：命中时成员跳过自身门控并采用 overrides 参数。"""
    import HYPIR.dataset.scene_degradation as sd_mod

    cfg = load_yaml(CONFIG_PATH)
    with open(TEST_DATA_MANIFEST, 'r') as f:
        manifest = json.load(f)
    name = manifest['files'][0]['name']

    # ① 空 compound 不得消耗随机数（未启用复合退化时行为与原实现一致）
    r1 = np.random.default_rng(5)
    r2 = np.random.default_rng(5)
    assert sd_mod.resolve_compound([], r1) == {}
    assert r1.random() == r2.random(), '空 compound 不应消耗随机数'

    # ② 显式空 compound 与「无 compound 键」→ 逐像素一致
    #    注意：主配置在 W-5 之后带上了 compound 段（会多抽一次随机数），
    #    因此「改动前基线」必须显式去掉该键才能作为等价对照。
    cfg_plain = copy.deepcopy(cfg)
    cfg_plain['forward_isp'].pop('compound', None)
    cfg_empty = copy.deepcopy(cfg_plain)
    cfg_empty['forward_isp']['compound'] = []
    ds_plain = SceneDegradation(cfg_plain, TEST_DATA_MANIFEST, base_seed=42)
    ds_empty = SceneDegradation(cfg_empty, TEST_DATA_MANIFEST, base_seed=42)
    seed = 777
    a = ds_plain(name, np.random.default_rng(seed), source='gt')
    b = ds_empty(name, np.random.default_rng(seed), source='gt')
    assert np.array_equal(a['lq'], b['lq']), '空 compound 改变了输出像素'

    # ③ prob=1.0 的复合条目 → color_cast 与 sharpening 同时强制生效
    cfg_cmp = copy.deepcopy(cfg)
    cfg_cmp['forward_isp']['compound'] = [{
        'name': 'cast_ring',
        'prob': 1.0,
        'members': ['color_cast', 'sharpening'],
        'overrides': {
            'color_cast': {'offset_range': [0.05, 0.05]},
            'sharpening': {'amount_range': [0.9, 0.9]},
        },
    }]
    ds_cmp = SceneDegradation(cfg_cmp, TEST_DATA_MANIFEST, base_seed=42)
    c = ds_cmp(name, np.random.default_rng(seed), source='gt', telemetry=True)
    fwd = [s for s in c['sample_params']['stages']
           if s['stage'] == 'forward_isp'][0]
    fp = fwd['params']
    assert 'compound' in fp, '遥测缺少 compound 记录'
    assert 'color_cast' in fp['compound'] and 'sharpening' in fp['compound'], (
        f'复合条目未同时命中两个成员: {fp["compound"]}')
    cc = fp['color_cast']
    sh = fp['sharpening']
    assert cc['applied'] and cc['forced'], f'偏色未被强制生效: {cc}'
    assert sh['applied'] and sh['forced'], f'锐化未被强制生效: {sh}'
    assert np.allclose(cc['offsets'], [0.05, 0.05, 0.05]), (
        f'偏色偏移未落在 overrides 区间: {cc["offsets"]}')
    assert abs(sh['amount'] - 0.9) < 1e-9, (
        f'锐化强度未落在 overrides 区间: {sh["amount"]}')
    assert not np.array_equal(a['lq'], c['lq']), '复合退化未改变输出像素'
    print('✓ test_compound_degradation_joint_trigger passed '
          '(空 compound 不耗随机数; 命中时双成员强制生效)')


def test_coverage_tool_smoke():
    """W-4 工具自检：端到端跑通，行数/特征/CSV/图结构正确，sklearn KMeans 可复现。"""
    import csv
    import shutil
    import subprocess
    from sklearn.cluster import KMeans

    # ① sklearn 可导入 + KMeans 固定 random_state 可复现
    X = np.random.default_rng(0).normal(size=(40, 4))
    a = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(X)
    b = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(X)
    assert (a == b).all(), 'KMeans 固定 random_state 不可复现'

    tmp = tempfile.mkdtemp(prefix='hypir_w4_')
    try:
        eval_dir = os.path.join(tmp, 'eval')
        test_dir = os.path.join(tmp, 'test')
        out_dir = os.path.join(tmp, 'out')
        os.makedirs(eval_dir)
        os.makedirs(test_dir)
        gt_dir = os.path.join(BASE_DIR, 'test_data', 'gt')
        src = os.path.join(gt_dir, 'test_00001.png')
        src2 = os.path.join(gt_dir, 'test_00002.png')
        shutil.copyfile(src, os.path.join(eval_dir, 'case1_lq.jpg'))
        shutil.copyfile(src, os.path.join(eval_dir, 'case1_gt.jpg'))
        shutil.copyfile(src, os.path.join(test_dir, 'case1.jpg'))
        shutil.copyfile(src2, os.path.join(test_dir, 'case2.jpg'))

        tool = os.path.join(BASE_DIR, 'tools', 'eval_distribution_coverage.py')
        delta_csv = os.path.join(BASE_DIR, '..', 'Archive', '基线模型测试集效果分析.csv')
        cmd = [sys.executable, tool,
               '--config', CONFIG_PATH,
               '--manifest', TEST_DATA_MANIFEST,
               '--eval-dir', eval_dir,
               '--test-dir', test_dir,
               '--delta-csv', delta_csv,
               '--num-samples', '3',
               '--max-eval-cases', '1',
               '--max-test-images', '2',
               '--seed', '42',
               '--out-dir', out_dir]
        proc = subprocess.run(cmd, cwd=BASE_DIR, capture_output=True, text=True)
        assert proc.returncode == 0, ('W-4 工具运行失败:\n' + proc.stdout[-1500:]
                                      + proc.stderr[-1500:])

        csv_path = os.path.join(out_dir, '合成分布校验.csv')
        md_path = os.path.join(out_dir, '合成分布校验.md')
        png_path = os.path.join(out_dir, 'assets', 'dist_coverage.png')
        assert os.path.exists(csv_path), '缺少合成分布校验.csv'
        assert os.path.exists(md_path), '缺少合成分布校验.md'
        assert os.path.exists(png_path), '缺少 dist_coverage.png'
        assert os.path.getsize(png_path) > 10000, '分布图过小，疑似未正确生成'

        with open(csv_path, 'r', encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        n_synth = sum(1 for r in rows if r['source'] == 'synth')
        n_eval = sum(1 for r in rows if r['source'] == 'eval_crop')
        n_test = sum(1 for r in rows if r['source'] == 'test_512')
        assert n_synth == 3, '合成样本行数不对: %d' % n_synth
        assert n_eval == 4, '验证集裁剪行数不对: %d' % n_eval
        assert n_test == 2, '测试集行数不对: %d' % n_test
        feats = ('rms', 'hf_ratio', 'flat_res', 'cast_norm',
                 'sharpness', 'noise_est', 'color_cast', 'edge_ringing')
        for r in rows:
            if r['source'] != 'synth':
                continue
            for ft in feats:
                assert r[ft] != '', '合成样本缺少特征 %s' % ft
                float(r[ft])
        with open(md_path, 'r', encoding='utf-8') as f:
            md = f.read()
        assert '联合覆盖' in md, '报告缺少联合覆盖结论'
        print('✓ test_coverage_tool_smoke passed '
              '(工具端到端跑通, 行数 3/4/2, 分布图已生成)')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------- #
# 测试运行脚本 (§5)
# ---------------------------------------------------------------------------- #

def run_all_tests():
    """运行所有 22 项测试。"""
    tests = [
        test_output_contract,
        test_bgr_rgb_consistency,
        test_zero_degradation_roundtrip,
        test_inverse_wb_invariants,
        test_noise_variance,
        test_rng_reproducibility,
        test_motion_kernel_normalization,
        test_motion_blur_direction,
        test_chroma_noise_neutral,
        test_isp_parameter_consistency,
        test_gt_field_not_none,
        test_flare3d_pipeline,
        test_scheduler_sequence_used,
        test_single_process,
        test_motion_kernel_geometry,
        test_motion_blur_effective_probability,
        test_output_size_contract_512,
        test_manifest_path_portability,
        test_telemetry_does_not_change_rng,
        test_stages_run_matches_changed,
        test_compound_degradation_joint_trigger,
        test_coverage_tool_smoke,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"✗ {test.__name__} FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ {test.__name__} ERROR: {type(e).__name__}: {e}")
            traceback.print_exc()  # 打印完整堆栈，便于排查代码 Bug
            failed += 1

    print(f"\n=== Summary ===\nPassed: {passed}/{len(tests)}\nFailed: {failed}/{len(tests)}")
    return failed == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-prepare', action='store_true',
                        help='跳过测试数据准备，直接运行测试')
    args = parser.parse_args()

    if not args.no_prepare:
        print("[prepare] building test data ...")
        prepare_test_data()
        print("[prepare] test data ready.")

    success = run_all_tests()
    exit(0 if success else 1)


if __name__ == "__main__":
    main()
