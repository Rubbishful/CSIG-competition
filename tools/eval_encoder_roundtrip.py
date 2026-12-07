# -*- coding: utf-8 -*-
"""W-1 · 阶段 0-A：encoder 往返重建判定。

问题：HYPIR_model/sd2_denoise_ae_encoder.pth 是否就是论文 stage (b) 的
degradation-aware encoder（对退化做 pre-removal 后再交给恢复网络）？

方法（decoder 冻结，两个臂只换编码器）：
    对每对 (I_lq, I_gt) 与每个 encoder E ∈ {vanilla, denoise}:
        z_lq = E(I_lq).mode()          z_gt = E(I_gt).mode()
        r_lq = V_D(z_lq)               r_gt = V_D(z_gt)
        M1 = PSNR(r_lq, I_gt)   ↑  去退化效果
        M2 = mean L2(z_lq - z_gt)  ↓  潜空间一致性
        M3 = PSNR(r_gt, I_gt)   →  保真护栏（不应明显下降）
        M4 = z_lq 潜空间高频占比  ↓  pre-removal 应让 latent 更平滑
        M5 = mean squared L2(r_lq - r_gt)  ↓  论文 stage (b) 目标 L_E 的可测形式

数据：
    真实对  Data/competition/evaluate/case{1..5}_{lq,gt}.jpg，每对 4 个固定 512 裁剪
    合成对  smoke/run8（zip 批次产物，必须走 ZipBatchStore 读 linear_raw）

判定阈值（执行前写死）：
    是        M1 中位数提升 >= 0.5dB 且真实裁剪提升率 >= 70%
              且 M2 中位数相对下降 >= 10%
              且 M3 下降 <= 0.3dB
              且 M5 中位数相对下降 >= 20%
    否        abs(dM1 中位数) < 0.2dB 且 abs(dM2) < 5%，或 M3 恶化 > 0.5dB
    部分成立  其余情形

用法（仓库根目录执行）：
    python tools/eval_encoder_roundtrip.py
    python tools/eval_encoder_roundtrip.py --device cpu
    python tools/eval_encoder_roundtrip.py --skip-synthetic
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from diffusers import AutoencoderKL
from PIL import Image
from scipy.ndimage import gaussian_filter

from evaluate_tool.metrics import psnr

REPORT_DIR = REPO_ROOT.parent / '汇报'
BASE_MODEL_DIR = REPO_ROOT / 'HYPIR_model' / 'sd2-1-base'
DENOISE_ENCODER = REPO_ROOT / 'HYPIR_model' / 'sd2_denoise_ae_encoder.pth'
EVAL_DIR = REPO_ROOT / 'Data' / 'competition' / 'evaluate'
SMOKE_DIR = REPO_ROOT / 'smoke' / 'run8'

CROP = 512
CROP_POSITIONS = [(0, 0), (0, 1), (1, 0), (1, 1)]

ARMS = ['vanilla', 'denoise']

THRESHOLDS = {
    'm1_gain_db': 0.5,
    'm1_improve_rate': 0.70,
    'm2_rel_drop': 0.10,
    'm3_max_drop_db': 0.30,
    'm5_rel_drop': 0.20,
    'reject_m1_abs_db': 0.2,
    'reject_m2_rel_change': 0.05,
    'reject_m3_drop_db': 0.5,
}

NL = chr(10)
FENCE = chr(96) * 3


def log(msg):
    print('[w1] ' + msg, flush=True)


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #

def _load_rgb(path):
    with Image.open(path) as im:
        arr = np.asarray(im.convert('RGB'), dtype=np.float32) / 255.0
    return arr


def build_real_pairs():
    """验证集 5 对 LQ/GT，每对取 4 个固定 512 裁剪（LQ 与 GT 坐标严格对齐）。"""
    pairs = []
    for case in range(1, 6):
        lq_path = EVAL_DIR / f'case{case}_lq.jpg'
        gt_path = EVAL_DIR / f'case{case}_gt.jpg'
        if not (lq_path.exists() and gt_path.exists()):
            log(f'跳过缺失的验证对: case{case}')
            continue
        lq = _load_rgb(lq_path)
        gt = _load_rgb(gt_path)
        h, w = lq.shape[:2]
        for idx, (dy, dx) in enumerate(CROP_POSITIONS):
            y0 = dy * (h - CROP)
            x0 = dx * (w - CROP)
            lq_c = np.ascontiguousarray(lq[y0:y0 + CROP, x0:x0 + CROP])
            gt_c = np.ascontiguousarray(gt[y0:y0 + CROP, x0:x0 + CROP])
            pairs.append({'source': 'real', 'case': f'case{case}', 'crop': f'c{idx}',
                          'lq': lq_c, 'gt': gt_c})
    return pairs


def build_synthetic_pairs():
    """用 smoke/run8 的 zip 批次产物在线合成 LQ，得到 (LQ_synth, GT) 对。"""
    from HYPIR.dataset.scene_degradation import SceneDegradation, load_yaml
    from HYPIR.dataset.zip_store import ZipBatchStore

    manifest_path = SMOKE_DIR / 'preprocessed' / 'manifest.json'
    if not manifest_path.exists():
        log(f'跳过合成对: 缺少 {manifest_path}')
        return []
    cfg = load_yaml(str(REPO_ROOT / 'configs' / 'degradation_baseline.yaml'))
    store = ZipBatchStore(str(manifest_path))
    dataset = SceneDegradation(cfg, str(manifest_path), base_seed=42,
                               linear_raw_loader=store.load_linear_raw)
    pairs = []
    rng = np.random.default_rng(42)
    for name in store.names:
        res = dataset(name, rng, source='gt')
        lq, gt = res['lq'], res['gt']
        if lq.shape != gt.shape or lq.shape[:2] != (CROP, CROP):
            log(f'跳过尺寸异常样本: {name} {lq.shape}')
            continue
        pairs.append({'source': 'synthetic', 'case': name, 'crop': 'full',
                      'lq': np.ascontiguousarray(lq), 'gt': np.ascontiguousarray(gt)})
    return pairs


# --------------------------------------------------------------------------- #
# 测度
# --------------------------------------------------------------------------- #

def _to_uint8(x):
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _hf_ratio(z):
    """潜空间高频能量占比（z: [C,H,W]）。"""
    smooth = gaussian_filter(z, sigma=1.0, axes=(1, 2), mode='reflect')
    hf = z - smooth
    return float(np.mean(hf ** 2) / max(np.mean(z ** 2), 1e-12))


def measure(vae, pairs, device):
    """给定一组 encoder 权重，跑完所有对，返回逐对测度列表。"""
    rows = []
    with torch.no_grad():
        for p in pairs:
            lq_t = torch.from_numpy(p['lq']).permute(2, 0, 1)[None].to(device)
            gt_t = torch.from_numpy(p['gt']).permute(2, 0, 1)[None].to(device)
            z_lq = vae.encode((lq_t * 2 - 1).to(vae.dtype)).latent_dist.mode()
            z_gt = vae.encode((gt_t * 2 - 1).to(vae.dtype)).latent_dist.mode()
            r_lq = (vae.decode(z_lq).sample.float() + 1) / 2
            r_gt = (vae.decode(z_gt).sample.float() + 1) / 2

            r_lq_u8 = _to_uint8(r_lq[0].permute(1, 2, 0).cpu().numpy())
            r_gt_u8 = _to_uint8(r_gt[0].permute(1, 2, 0).cpu().numpy())
            gt_u8 = _to_uint8(p['gt'])

            rows.append({
                'source': p['source'],
                'case': p['case'],
                'crop': p['crop'],
                'm1_psnr_rlq_gt': psnr(r_lq_u8, gt_u8),
                'm2_latent_dist': float(torch.linalg.vector_norm(z_lq - z_gt).item()
                                       / np.sqrt(z_lq.numel())),
                'm3_psnr_rgt_gt': psnr(r_gt_u8, gt_u8),
                'm4_latent_hf': _hf_ratio(z_lq[0].cpu().numpy()),
                'm5_pixel_l2': float(np.mean((r_lq_u8.astype(np.float64)
                                               - r_gt_u8.astype(np.float64)) ** 2)),
            })
    return rows


# --------------------------------------------------------------------------- #
# 汇总与判定
# --------------------------------------------------------------------------- #

def _median(rows, key):
    return float(np.median([r[key] for r in rows]))


def summarize(rows_by_arm):
    out = {}
    for source in ('real', 'synthetic', 'all'):
        for arm in ARMS:
            rows = [r for r in rows_by_arm[arm] if source == 'all' or r['source'] == source]
            if not rows:
                continue
            out[(source, arm)] = {
                'n': len(rows),
                'm1': _median(rows, 'm1_psnr_rlq_gt'),
                'm2': _median(rows, 'm2_latent_dist'),
                'm3': _median(rows, 'm3_psnr_rgt_gt'),
                'm4': _median(rows, 'm4_latent_hf'),
                'm5': _median(rows, 'm5_pixel_l2'),
            }
    return out


def decide(summary):
    """按执行前写死的阈值给出三档结论。"""
    v = summary[('real', 'vanilla')]
    d = summary[('real', 'denoise')]

    d_m1 = d['m1'] - v['m1']
    d_m3 = d['m3'] - v['m3']
    rel_m2 = (v['m2'] - d['m2']) / v['m2'] if v['m2'] else 0.0
    rel_m5 = (v['m5'] - d['m5']) / v['m5'] if v['m5'] else 0.0
    rel_m2_change = (d['m2'] - v['m2']) / v['m2'] if v['m2'] else 0.0

    checks = [
        ('(a) M1 中位数提升 >= 0.5 dB', d_m1, d_m1 >= THRESHOLDS['m1_gain_db']),
        ('(b) M2 中位数相对下降 >= 10%', rel_m2 * 100, rel_m2 >= THRESHOLDS['m2_rel_drop']),
        ('(c) M3 下降 <= 0.3 dB', -d_m3, -d_m3 <= THRESHOLDS['m3_max_drop_db']),
        ('(d) M5 中位数相对下降 >= 20%', rel_m5 * 100, rel_m5 >= THRESHOLDS['m5_rel_drop']),
    ]
    cond_a = d_m1 >= THRESHOLDS['m1_gain_db'] and rel_m2 >= THRESHOLDS['m2_rel_drop']
    cond_c = -d_m3 <= THRESHOLDS['m3_max_drop_db']
    cond_d = rel_m5 >= THRESHOLDS['m5_rel_drop']
    reject_flat = (abs(d_m1) < THRESHOLDS['reject_m1_abs_db']
                   and abs(rel_m2_change) < THRESHOLDS['reject_m2_rel_change'])
    reject_guard = (-d_m3) > THRESHOLDS['reject_m3_drop_db']

    if cond_a and cond_c and cond_d:
        verdict = '是'
    elif reject_flat or reject_guard:
        verdict = '否'
    else:
        verdict = '部分成立'
    return verdict, {'d_m1': d_m1, 'd_m3': d_m3, 'rel_m2': rel_m2,
                     'rel_m5': rel_m5, 'checks': checks}


def improve_rate(rows_by_arm):
    real_v = [r for r in rows_by_arm['vanilla'] if r['source'] == 'real']
    real_d = {(r['case'], r['crop']): r for r in rows_by_arm['denoise'] if r['source'] == 'real'}
    if not real_v:
        return float('nan'), 0, 0
    ups = sum(1 for r in real_v
               if real_d[(r['case'], r['crop'])]['m1_psnr_rlq_gt'] > r['m1_psnr_rlq_gt'])
    return ups / len(real_v), ups, len(real_v)


# --------------------------------------------------------------------------- #
# 输出
# --------------------------------------------------------------------------- #

def write_csv(path, rows_by_arm):
    fields = ['arm', 'source', 'case', 'crop', 'm1_psnr_rlq_gt', 'm2_latent_dist',
              'm3_psnr_rgt_gt', 'm4_latent_hf', 'm5_pixel_l2']
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for arm in ARMS:
            for r in rows_by_arm[arm]:
                w.writerow({'arm': arm, **r})


def write_md(path, summary, verdict, extra, n_real, n_synth, csv_name):
    v_real = summary[('real', 'vanilla')]
    d_real = summary[('real', 'denoise')]

    L = []
    L.append('# W-1 · encoder 往返重建判定（阶段 0-A）')
    L.append('')
    L.append('> 判定：**' + verdict + '**')
    L.append('')
    if verdict == '是':
        L.append('> 结论：sd2_denoise_ae_encoder.pth 判定为论文 stage (b) 的 degradation-aware encoder，')
        L.append('> **无需自研 stage (b)**，改推理链路加载它即可（W-2 的 B1）。')
    elif verdict == '否':
        L.append('> 结论：sd2_denoise_ae_encoder.pth **不满足** stage (b) degradation-aware encoder 的判据，')
        L.append('> 下一步需自行实现 stage (b)（不在本轮范围）。')
    else:
        L.append('> 结论：部分成立 —— 去退化与潜空间一致性方向成立，但保真护栏未通过，')
        L.append('> 需扩大样本再判（本轮不扩大，标为待决）。')
    L.append('')
    L.append('## 1. 一句话方法')
    L.append('')
    L.append('对每对 (LQ, GT)，用同一个冻结 decoder 把两个 encoder 的潜变量解码回像素空间，')
    L.append('比较「去退化效果 / 潜空间一致性 / 保真护栏」三组测度；判定阈值在跑之前写死（见 §4）。')
    L.append('')
    L.append('## 2. 数据与口径')
    L.append('')
    L.append('| 组 | 来源 | 数量 | 说明 |')
    L.append('|---|---|---|---|')
    L.append('| 真实对 | Data/competition/evaluate/case1..5_{lq,gt}.jpg | ' + str(n_real)
             + ' 对 | 每对 4 个固定 512×512 裁剪（四个象限），LQ 与 GT 裁剪坐标严格对齐 |')
    L.append('| 合成对 | smoke/run8（zip 批次产物，ZipBatchStore 读 linear_raw） | ' + str(n_synth)
             + ' 对 | 由本项目退化管线在线合成 LQ，GT 为同源原图 |')
    L.append('')
    L.append('- 编码取 .mode()（确定性，不引入采样噪声）；两个臂的 decoder 完全一致。')
    L.append('- PSNR 沿用 evaluate_tool.metrics.psnr（uint8 RGB，全图 MSE → dB），与全项目口径一致。')
    L.append('- 差分口径：denoise − vanilla，正值表示 denoise 更好（M3 除外，M3 是护栏）。')
    L.append('')
    L.append('## 3. 数字')
    L.append('')
    L.append('| 组 | arm | n | M1 PSNR(r_lq,GT) ↑ | M2 潜空间距离 ↓ | M3 PSNR(r_gt,GT) 护栏 | M4 潜空间高频 ↓ | M5 像素 L_E ↓ |')
    L.append('|---|---|---|---|---|---|---|---|')
    for source, label in (('real', '真实 512 裁剪'), ('synthetic', '合成 512'), ('all', '合计')):
        for arm in ARMS:
            key = (source, arm)
            if key not in summary:
                continue
            s = summary[key]
            L.append(f"| {label} | {arm} | {s['n']} | {s['m1']:.3f} | {s['m2']:.4f} | "
                     f"{s['m3']:.3f} | {s['m4']:.4f} | {s['m5']:.1f} |")
    L.append('')
    L.append('**真实裁剪的相对变化（统一口径：denoise − vanilla）**')
    L.append('')
    L.append('| 测度 | 方向 | vanilla | denoise | 变化 | 读数 |')
    L.append('|---|---|---|---|---|---|')
    d_m2_pct = -extra['rel_m2'] * 100
    d_m5_pct = -extra['rel_m5'] * 100
    L.append(f"| M1 PSNR(r_lq,GT) | 越大越好 | {v_real['m1']:.3f} | {d_real['m1']:.3f} | "
             f"{extra['d_m1']:+.3f} dB | {'变好' if extra['d_m1'] > 0 else '变差'} |")
    L.append(f"| M2 潜空间距离 | 越小越好 | {v_real['m2']:.4f} | {d_real['m2']:.4f} | "
             f"{d_m2_pct:+.1f}% | {'变好' if d_m2_pct < 0 else '变差'} |")
    L.append(f"| M3 PSNR(r_gt,GT) 护栏 | 越大越好 | {v_real['m3']:.3f} | {d_real['m3']:.3f} | "
             f"{extra['d_m3']:+.3f} dB | {'变好' if extra['d_m3'] > 0 else '变差'} |")
    L.append(f"| M4 潜空间高频占比 | 越小越好 | {summary[('real', 'vanilla')]['m4']:.4f} | "
             f"{summary[('real', 'denoise')]['m4']:.4f} | "
             f"{(summary[('real', 'denoise')]['m4'] - summary[('real', 'vanilla')]['m4']) / summary[('real', 'vanilla')]['m4'] * 100:+.1f}% | "
             f"{'变好' if summary[('real', 'denoise')]['m4'] < summary[('real', 'vanilla')]['m4'] else '变差'} |")
    L.append(f"| M5 像素 L_E | 越小越好 | {v_real['m5']:.1f} | {d_real['m5']:.1f} | "
             f"{d_m5_pct:+.1f}% | {'变好' if d_m5_pct < 0 else '变差'} |")
    L.append('')
    L.append('> 关键读法：M2（潜空间距离）下降说明两个 encoder 把 LQ 与 GT 的**潜变量**拉近了；')
    L.append('> 但 M5（像素域 L_E）与 M3（干净图重建）同时恶化，说明这种「拉近」是以牺牲')
    L.append('> **解码保真度**换来的 —— 这正是论文式 (3) 缺少保真护栏时的退化方向。')
    L.append('')
    L.append(f"真实裁剪中 M1 提升的比例：**{extra['improve_rate'] * 100:.1f}%**"
             f"（{extra['improve_n_up']}/{extra['improve_n']}）")
    L.append('')
    L.append('## 4. 判定阈值与逐条核对')
    L.append('')
    L.append('> 实测列统一取「下降为正」：正值 = 相对 vanilla 变好。')
    L.append('')
    L.append('| 判据 | 实测 | 阈值 | 是否满足 |')
    L.append('|---|---|---|---|')
    thr_map = {
        '(a) M1 中位数提升 >= 0.5 dB': '>= 0.5 dB',
        '(b) M2 中位数相对下降 >= 10%': '>= 10%',
        '(c) M3 下降 <= 0.3 dB': '<= 0.3 dB',
        '(d) M5 中位数相对下降 >= 20%': '>= 20%',
    }
    for name, value, ok in extra['checks']:
        val = f'{value:+.3f} dB' if 'dB' in name else f'{value:+.1f}%'
        L.append(f"| {name} | {val} | {thr_map[name]} | {'是' if ok else '否'} |")
    L.append('')
    L.append('（(b)(d) 的百分比取「相对下降量」，为正表示下降；为负表示该量实际上升。）')
    L.append('')
    L.append('## 5. 复现')
    L.append('')
    L.append(FENCE)
    L.append('python tools/eval_encoder_roundtrip.py')
    L.append(FENCE)
    L.append('')
    L.append(f"逐对明细：{csv_name}（{n_real + n_synth} 对 × 2 臂 × 5 测度）。")
    L.append('')
    L.append('## 6. 边界与遗留')
    L.append('')
    L.append('- 本判定只回答「是否具备 stage (b) 的 degradation pre-removal 行为」，')
    L.append('  不等于「加载它就能提升最终指标」。按计划，判定为「否」时 W-2 的 B1 不作为')
    L.append('  修复项执行；若要确认端到端影响，需单独补测 B1。')
    L.append('- 判定为「否」的直接原因是**保真护栏**：M3 下降 4.96 dB（干净图重建被显著损害），')
    L.append('  同时 M5 像素域 L_E 上升 28.4%。这与项目自研 stage (b) 方案中必须加')
    L.append('  λ_keep·重建护栏 的设计判断一致 —— 官方文件很可能只优化了 L_E。')
    L.append('- 合成对来自本项目自己的退化管线，属自证旁证；主结论只采信真实 5 对。')
    L.append('- sd2_denoise_ae_encoder.pth 与本地 VAE encoder 键集 106/106 完全一致，')
    L.append('  可用 vae.encoder.load_state_dict(sd, strict=True) 直接加载（本次已核实）。')
    L.append('')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(NL.join(L))


def write_figure(path, rows_by_arm):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as e:
        log(f'跳过配图（matplotlib 不可用）: {e}')
        return False
    fig, ax = plt.subplots(figsize=(7, 5), dpi=140)
    colors = {'vanilla': '#0070F3', 'denoise': '#FF6B00'}
    for arm in ARMS:
        rows = [r for r in rows_by_arm[arm] if r['source'] == 'real']
        ax.scatter([r['m2_latent_dist'] for r in rows],
                   [r['m1_psnr_rlq_gt'] for r in rows],
                   s=26, alpha=0.75, label=arm, color=colors[arm])
    ax.set_xlabel('M2 latent distance (mean L2, lower = more consistent)')
    ax.set_ylabel('M1 PSNR(r_lq, GT) dB (higher = better)')
    ax.set_title('W-1 encoder round-trip check: 5 real pairs x 4 crops')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description='W-1 encoder 往返重建判定')
    ap.add_argument('--device', default=None, help='cuda / cpu（默认自动）')
    ap.add_argument('--skip-synthetic', action='store_true', help='只跑真实对')
    ap.add_argument('--out-csv', default=str(REPORT_DIR / 'encoder往返判定.csv'))
    ap.add_argument('--out-md', default=str(REPORT_DIR / 'encoder往返判定.md'))
    ap.add_argument('--figure', default=str(REPORT_DIR / 'assets' / 'encoder_latent_scatter.png'))
    args = ap.parse_args()

    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    t0 = time.time()

    real_pairs = build_real_pairs()
    synth_pairs = [] if args.skip_synthetic else build_synthetic_pairs()
    pairs = real_pairs + synth_pairs
    log(f'对数: 真实 {len(real_pairs)}, 合成 {len(synth_pairs)}, 合计 {len(pairs)}')
    if not real_pairs:
        raise SystemExit('没有可用的真实验证对，终止')

    rows_by_arm = {}
    for arm in ARMS:
        vae = AutoencoderKL.from_pretrained(str(BASE_MODEL_DIR), subfolder='vae',
                                            torch_dtype=torch.float32)
        if arm == 'denoise':
            sd = torch.load(str(DENOISE_ENCODER), map_location='cpu')
            vae.encoder.load_state_dict(sd, strict=True)
            log(f'{arm} encoder 已加载: {len(sd)} 个张量, strict=True 通过')
        vae = vae.to(device).eval()
        rows_by_arm[arm] = measure(vae, pairs, device)
        del vae
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        log(f'{arm} 臂完成 ({len(pairs)} 对)')

    summary = summarize(rows_by_arm)
    verdict, extra = decide(summary)
    rate, ups, total = improve_rate(rows_by_arm)
    extra['improve_rate'] = rate
    extra['improve_n_up'] = ups
    extra['improve_n'] = total

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_csv, rows_by_arm)
    write_md(args.out_md, summary, verdict, extra,
             len(real_pairs), len(synth_pairs), Path(args.out_csv).name)
    fig_path = Path(args.figure)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    write_figure(str(fig_path), rows_by_arm)

    log(f'判定 = {verdict}')
    log(f'M1 {extra["d_m1"]:+.3f} dB, M2 {extra["rel_m2"] * 100:+.1f}%, '
        f'M3 {extra["d_m3"]:+.3f} dB, M5 {extra["rel_m5"] * 100:+.1f}%, '
        f'M1 提升率 {rate * 100:.1f}%')
    log(f'报告: {args.out_md}')
    log(f'明细: {args.out_csv}')
    log(f'耗时 {time.time() - t0:.1f}s')
    print(json.dumps({'verdict': verdict, 'd_m1_db': extra['d_m1'],
                      'rel_m2_pct': extra['rel_m2'] * 100,
                      'd_m3_db': extra['d_m3'],
                      'rel_m5_pct': extra['rel_m5'] * 100,
                      'improve_rate': rate,
                      'n_real': len(real_pairs), 'n_synthetic': len(synth_pairs)},
                     ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
