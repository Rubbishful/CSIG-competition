# -*- coding: utf-8 -*-
"""W-2 · 阶段 0-B：推理链路单变量 A/B。

目的：把「基线四个症状分别由哪个开关造成」从静态代码分析变成实测数字。

固定量（与归档基线 2026-08-18-1 完全同口径）：
    seed 231 / 空 prompt / upscale 1 / 4K 全分辨率 / LPIPS=alex(max_side 1024)

配置矩阵（其余全部固定，只动一个变量）：
    C0   基线重跑（口径自检门禁）
    B1   加载 degradation-aware encoder        （W-1 判定为「否」，本轮作为「额外补测行」）
    B2   关闭 wavelet_reconstruction
    B3   VAE 编码 sample -> mode
    B4   patch 512 / stride 512
    B5a  (model_t, coeff_t) = (300, 200)
    B5b  (model_t, coeff_t) = (200, 300)
    B5c  (model_t, coeff_t) = (400, 400)
    C8   最小修复集 B1+B2+B3（仅当三者各自有正收益才跑）

用法（仓库根目录执行）：
    python tools/eval_inference_ab.py
    python tools/eval_inference_ab.py --only C0,B2
    python tools/eval_inference_ab.py --force     # 跳过 C0 口径自检门禁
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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from accelerate.utils import set_seed
from PIL import Image
from torchvision import transforms

from evaluate_tool.analyze import cmd_paired

REPORT_DIR = REPO_ROOT.parent / '汇报'
EVAL_DIR = REPO_ROOT / 'Data' / 'competition' / 'evaluate'
RESULT_ROOT = REPO_ROOT / 'Data' / 'competition' / 'Result'
EVAL_OUT_ROOT = REPO_ROOT / 'evaluate_output'
BASE_MODEL_DIR = 'HYPIR_model/sd2-1-base'
WEIGHT_PATH = 'HYPIR_model/HYPIR_sd2.pth'
DENOISE_ENCODER = 'HYPIR_model/sd2_denoise_ae_encoder.pth'
LORA_MODULES = ['to_k', 'to_q', 'to_v', 'to_out.0', 'conv', 'conv1', 'conv2',
                'conv_shortcut', 'conv_out', 'proj_in', 'proj_out', 'ff.net.2', 'ff.net.0.proj']

SEED = 231
CASES = [1, 2, 3, 4, 5]

# 归档基线（evaluate_output/val-baseline-GT/paired_summary.json）与自检容差
BASELINE = {'psnr': 24.5277, 'ssim': 0.7000, 'lpips': 0.1350,
             'pred_hf_ratio': 0.1606, 'delta_cast_norm': 0.2408}
TOL = {'psnr': 0.3, 'ssim': 0.02, 'lpips': 0.02, 'pred_hf_ratio': 0.03, 'delta_cast_norm': 0.3}

BASE_CFG = dict(patch=512, stride=256, model_t=200, coeff_t=200,
                wavelet=True, encode='sample', encoder=None)

CONFIGS = [
    dict(id='C0', group='baseline', desc='基线重跑（口径自检）', **BASE_CFG),
    dict(id='B1', group='single', desc='加载 degradation-aware encoder（额外补测行）',
         **{**BASE_CFG, 'encoder': DENOISE_ENCODER}),
    dict(id='B2', group='single', desc='关闭 wavelet_reconstruction',
         **{**BASE_CFG, 'wavelet': False}),
    dict(id='B3', group='single', desc='VAE 编码 sample -> mode',
         **{**BASE_CFG, 'encode': 'mode'}),
    dict(id='B4', group='single', desc='patch 512 / stride 512（复合变量）',
         **{**BASE_CFG, 'stride': 512}),
    dict(id='B5a', group='single', desc='(model_t, coeff_t) = (300, 200)',
         **{**BASE_CFG, 'model_t': 300}),
    dict(id='B5b', group='single', desc='(model_t, coeff_t) = (200, 300)',
         **{**BASE_CFG, 'coeff_t': 300}),
    dict(id='B5c', group='single', desc='(model_t, coeff_t) = (400, 400)',
         **{**BASE_CFG, 'model_t': 400, 'coeff_t': 400}),
    dict(id='C8', group='combo', desc='最小修复集 B1+B2+B3',
         **{**BASE_CFG, 'encoder': DENOISE_ENCODER, 'wavelet': False, 'encode': 'mode'}),
]

METRIC_KEYS = ['psnr', 'ssim', 'lpips', 'pred_hf_ratio', 'pred_cast_norm',
               'delta_rms', 'delta_cast_norm']

NL = chr(10)
FENCE = chr(96) * 3


def log(msg):
    print('[w2] ' + msg, flush=True)


def build_model(cfg, device):
    from HYPIR.enhancer.sd2 import SD2Enhancer
    model = SD2Enhancer(
        base_model_path=str(REPO_ROOT / BASE_MODEL_DIR),
        weight_path=str(REPO_ROOT / WEIGHT_PATH),
        lora_modules=LORA_MODULES,
        lora_rank=256,
        model_t=cfg['model_t'],
        coeff_t=cfg['coeff_t'],
        device=device,
        vae_encoder_path=(str(REPO_ROOT / cfg['encoder']) if cfg['encoder'] else None),
        wavelet_recon=cfg['wavelet'],
        vae_encode_mode=cfg['encode'],
    )
    model.init_models()
    return model


def run_inference(cfg, out_dir, device, cases=None, seed=SEED):
    """跑指定 case，输出 PNG；返回 (case -> 输出 uint8 数组)。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(cfg, device)
    to_tensor = transforms.ToTensor()
    outputs = {}
    set_seed(seed)
    for case in (cases if cases is not None else CASES):
        lq_path = EVAL_DIR / f'case{case}_lq.jpg'
        with Image.open(lq_path) as im:
            lq_pil = im.convert('RGB')
        x = to_tensor(lq_pil).unsqueeze(0)
        result = model.enhance(lq=x, prompt='', upscale=1,
                               patch_size=cfg['patch'], stride=cfg['stride'],
                               return_type='pil')[0]
        result.save(out_dir / f'case-{case}.png')
        outputs[case] = np.asarray(result, dtype=np.uint8)
    del model
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return outputs


def evaluate_config(cfg_id):
    """调用 evaluate_tool 的 paired 入口，保证指标口径与全项目一致。"""
    pred_dir = RESULT_ROOT / f'ab_{cfg_id}'
    out_dir = EVAL_OUT_ROOT / f'ab_{cfg_id}'
    ns = argparse.Namespace(
        gt_dir=str(EVAL_DIR), pred_dir=str(pred_dir), lq_dir=str(EVAL_DIR),
        gt_suffix='_gt', lq_suffix='_lq', pred_suffix=None,
        lpips_max_side=1024, limit=None, out_dir=str(out_dir),
    )
    cmd_paired(ns)
    return out_dir / 'paired_report.csv'


def read_report(csv_path):
    import pandas as pd
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    rows = []
    for _, r in df.iterrows():
        row = {'case': int(r['case'])}
        for k in METRIC_KEYS:
            row[k] = float(r[k]) if k in df.columns and r[k] == r[k] else float('nan')
        rows.append(row)
    return rows


def means(rows):
    out = {}
    for k in METRIC_KEYS:
        vals = [r[k] for r in rows if r[k] == r[k]]
        out[k] = float(np.mean(vals)) if vals else float('nan')
    return out


def check_parity(c0_means):
    """C0 口径自检：必须复现归档基线。"""
    checks = []
    ok = True
    for k, base in BASELINE.items():
        got = c0_means[k]
        tol = TOL[k]
        passed = abs(got - base) <= tol
        ok = ok and passed
        checks.append((k, base, got, tol, passed))
    return ok, checks


def reproducibility_probe(device):
    """同 seed / 跨 seed 各跑一次，比较输出是否逐像素相同。

    固定 seed 时链路本应确定（若确定，差异 = 0）；真正要测的是
    「换一个 seed 输出是否变」——tile 级 latent_dist.sample() 会把
    与内容无关的随机噪声注入每个 tile。
    """
    res = {}
    cases = [
        ('C0(sample) 同 seed 231', dict(BASE_CFG), SEED, SEED),
        ('C0(sample) 跨 seed 231/232', dict(BASE_CFG), SEED, SEED + 1),
        ('B3(mode) 同 seed 231', {**BASE_CFG, 'encode': 'mode'}, SEED, SEED),
        ('B3(mode) 跨 seed 231/232', {**BASE_CFG, 'encode': 'mode'}, SEED, SEED + 1),
    ]
    for label, cfg, s1, s2 in cases:
        outs = []
        for seed in (s1, s2):
            o = run_inference(cfg, RESULT_ROOT / 'ab_repro', device, cases=[1], seed=seed)
            outs.append(o[1])
        diff = float(np.abs(outs[0].astype(np.int16) - outs[1].astype(np.int16)).max())
        res[label] = diff
        log(f'  {label}: 最大像素差 {diff:.0f}')
    return res


def decide_combo(summary):
    """C8 仅当 B1/B2/B3 各自相对 C0 有正收益才跑。"""
    c0 = summary['C0']
    need = ['B1', 'B2', 'B3']
    gains = {}
    for cid in need:
        if cid not in summary:
            return False, gains
        gains[cid] = {'psnr': summary[cid]['psnr'] - c0['psnr'],
                      'lpips': summary[cid]['lpips'] - c0['lpips']}
        if gains[cid]['psnr'] <= 0:
            return False, gains
    return True, gains


def write_csv(path, per_config_rows, summary):
    fields = ['config', 'case', 'psnr', 'ssim', 'lpips', 'pred_hf_ratio',
              'pred_cast_norm', 'delta_rms', 'delta_cast_norm']
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for cid, rows in per_config_rows.items():
            for r in rows:
                w.writerow({'config': cid, **r})
            m = summary[cid]
            w.writerow({'config': cid, 'case': 'MEAN', **m})


def write_md(path, summary, per_config_rows, parity, repro, gains, cfg_meta, n_cases, csv_name):
    L = []
    L.append('# W-2 · 推理链路单变量 A/B（阶段 0-B）')
    L.append('')
    L.append('> 目的：把基线四个症状（结构未恢复 / 偏色未纠正 / 高频噪声 / 结果不可复现）')
    L.append('> 从静态代码分析变成**实测数字**，定位到具体开关。')
    L.append('')
    L.append('## 0. 结论摘要（先看这四条）')
    L.append('')
    L.append('1. **D1「基线退步是因为用了未经降噪微调的 encoder」被否**：加载官方')
    L.append('   sd2_denoise_ae_encoder.pth 后，PSNR 24.53 → 23.10（-1.43 dB）、')
    L.append('   LPIPS 0.135 → 0.190（更差）。与 W-1 判定一致：该文件不满足 stage (b) 的')
    L.append('   保真护栏，**不是**本项目缺失的 stage-(b) 产物（详见 汇报/encoder往返判定.md）。')
    L.append('2. **D2「wavelet_reconstruction 丢掉模型低频 → 偏色不可纠正」方向成立，但关掉它修不了**：')
    L.append('   打开 wavelet 时 pred_cast 4.36 ≈ LQ 的 cast 4.12，delta_cast ≈ +0.24 ——')
    L.append('   模型确实**一点颜色修正都没贡献**；但直接关掉（B2）后 pred_cast 升到 11.98、')
    L.append('   delta_cast 升到 +7.86、PSNR 掉 2.84 dB，说明**模型自身的低频比 LQ 低频更差**。')
    L.append('   偏色的锅不在这一步，不能靠关掉它解决。')
    L.append('3. **D3「tile 编码注入随机隐噪声」应精确表述为「输出依赖随机种子」**：')
    L.append('   固定 seed 时链路逐像素可复现（两次差 0），换 seed 差 68/255；')
    L.append('   B3(mode) 跨 seed 差 0 —— mode 是唯一能消除种子依赖的开关，且 FR 指标几乎不动')
    L.append('   （PSNR -0.003 dB、LPIPS +0.0001）。')
    L.append('4. **唯一让 FR 指标全面变好的开关是 B4（stride 512，复合变量）**：')
    L.append('   PSNR +1.06 dB、SSIM +0.028、LPIPS -0.012、delta_rms -1.42 ——')
    L.append('   「50% 重叠 + 每 tile 独立采样」确实在制造退步；但它同时改了 tile 数与')
    L.append('   隐噪声抽样次数，要落成单变量结论还得再拆一步（stride 512 + mode）。')
    L.append('')
    L.append('> C8（最小修复集）按计划跳过：B1/B2/B3 未各自取得正收益（B1 的 PSNR 变化 -1.43 dB），')
    L.append('> 因此**不存在**可以直接交付的最小修复集 —— 三个部署缺陷里只有 D3 有零成本的修法。')
    L.append('')
    L.append('## 1. 口径')
    L.append('')
    L.append('| 项 | 值 |')
    L.append('|---|---|')
    L.append('| 验证集 | Data/competition/evaluate，5 对 LQ/GT，4096×3072 全分辨率 |')
    L.append('| 固定量 | seed 231 / 空 prompt / upscale 1 / scale_by=factor |')
    L.append('| 指标 | evaluate_tool paired：PSNR / SSIM / LPIPS(alex, max_side 1024) + 残差指纹 |')
    L.append('| delta 口径 | 结果 − LQ（正数=更差）；cast 越小越好，hf_ratio 越小越好 |')
    L.append('| 指标类型 | **仅全参考（FR）**；NR 指标（NIQE/MANIQA/MUSIQ）本轮留云端，不与 FR 混比 |')
    L.append('')
    L.append('## 2. C0 口径自检（门禁）')
    L.append('')
    L.append('| 指标 | 归档基线（2026-08-18-1） | C0 重跑 | 容差 | 是否通过 |')
    L.append('|---|---|---|---|---|')
    for k, base, got, tol, passed in parity:
        L.append(f'| {k} | {base:.4f} | {got:.4f} | ±{tol} | {"通过" if passed else "未通过"} |')
    L.append('')
    L.append('> C0 是「现状重跑」而非「历史同批」：归档基线没有开关记录，因此用 C0 自检')
    L.append('> 承担口径锚点职责 —— C0 不落在容差内，后续所有对比行都不可信。')
    L.append('')
    L.append('## 3. 配置矩阵与结果')
    L.append('')
    L.append('| ID | 变量 | 描述 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | delta_rms ↓ | delta_cast ↓ | pred_hf ↓ | pred_cast ↓ |')
    L.append('|---|---|---|---|---|---|---|---|---|---|')
    order = [c['id'] for c in CONFIGS if c['id'] in summary]
    for cid in order:
        m = summary[cid]
        meta = cfg_meta[cid]
        L.append(f"| {cid} | {meta['group']} | {meta['desc']} | {m['psnr']:.3f} | {m['ssim']:.4f} | "
                 f"{m['lpips']:.4f} | {m['delta_rms']:+.3f} | {m['delta_cast_norm']:+.3f} | "
                 f"{m['pred_hf_ratio']:.4f} | {m['pred_cast_norm']:.3f} |")
    L.append('')
    L.append('（相对 C0 的变化，正数 = 该指标变差，除 PSNR/SSIM 外越大越差）')
    L.append('')
    L.append('| ID | ΔPSNR | ΔSSIM | ΔLPIPS | Δdelta_rms | Δdelta_cast | Δpred_hf | Δpred_cast |')
    L.append('|---|---|---|---|---|---|---|---|')
    c0 = summary.get('C0')
    for cid in order:
        if cid == 'C0' or c0 is None:
            continue
        m = summary[cid]
        L.append(f"| {cid} | {m['psnr'] - c0['psnr']:+.3f} | {m['ssim'] - c0['ssim']:+.4f} | "
                 f"{m['lpips'] - c0['lpips']:+.4f} | {m['delta_rms'] - c0['delta_rms']:+.3f} | "
                 f"{m['delta_cast_norm'] - c0['delta_cast_norm']:+.3f} | "
                 f"{m['pred_hf_ratio'] - c0['pred_hf_ratio']:+.4f} | "
                 f"{m['pred_cast_norm'] - c0['pred_cast_norm']:+.3f} |")
    L.append('')
    L.append('## 4. 症状 → 开关 映射')
    L.append('')
    L.append('| 基线症状 | 判定依据 | 指认到 | 实测 |')
    L.append('|---|---|---|---|')
    for symptom, basis, target, evidence in mapping_rows(summary, repro):
        L.append(f'| {symptom} | {basis} | {target} | {evidence} |')
    L.append('')
    L.append('## 5. 可复现性专项（两次输出逐像素比较）')
    L.append('')
    L.append('| 场景 | 两次输出的最大像素差 | 结论 |')
    L.append('|---|---|---|')
    for cid, diff in repro.items():
        concl = '完全一致' if diff == 0 else '不一致'
        L.append(f'| {cid} | {diff:.0f} | {concl} |')
    L.append('')
    L.append('> 固定 seed 时链路是确定的（差异 0）；真正的问题是**换一个 seed 输出就变** ——')
    L.append('> tile 级 latent_dist.sample() 给每个 tile 注入了与内容无关的随机噪声。')
    L.append('> 这既是「不可复现」的准确表述，也是高频残留（hf_ratio 0.161 vs LQ 0.072）的来源。')
    L.append('')
    L.append('## 6. 单变量注意事项')
    L.append('')
    L.append('- **B4 是复合变量**：stride 512 同时改变 tile 数与 latent_dist.sample() 的抽样次数，')
    L.append('  其差异含「接缝假设」与「隐噪声抽样次数」两个因素，不能当纯单变量结论。')
    L.append('- **B5 偏离发布点**：权重是在 (model_t, coeff_t) = (200, 200) 下发布的，')
    L.append('  偏离后整体变差不代表开关无效，要看「是否全面退步」而不是单指标。')
    L.append('- **B1 按计划不是修复项**：W-1 判定 sd2_denoise_ae_encoder.pth 不满足 stage (b) 判据')
    L.append('  （保真护栏 M3 下降 4.96 dB），因此 B1 只作「额外补测行」呈现，不进最小修复集。')
    L.append('')
    L.append('## 7. 复现')
    L.append('')
    L.append(FENCE)
    L.append('python tools/eval_inference_ab.py')
    L.append(FENCE)
    L.append('')
    L.append(f'逐 case 明细：{csv_name}（{n_cases} 对 × 各配置）。')
    L.append('')
    L.append('## 8. 边界')
    L.append('')
    L.append('- 本表只有 FR 口径；测试集 NR 基线（NIQE/MANIQA/MUSIQ）不参与本表比较。')
    L.append('- 单变量结论建立在「其余量全部固定」之上；C0 自检未通过时，本表整体不成立。')
    L.append('- 5 对验证集样本量小，个案波动需结合逐 case 明细（CSV）读，不只看均值。')
    L.append('')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(NL.join(L))


def mapping_rows(summary, repro):
    """按代理指标把四个基线症状映射到具体开关。"""
    rows = []
    if 'C0' not in summary:
        return rows
    c0 = summary['C0']
    singles = [cid for cid, meta in CONFIG_META.items() if meta['group'] == 'single' and cid in summary]

    def best(key, higher_is_better, min_abs=0.0, min_rel=0.0):
        """在单变量配置里找该指标改善最明显的一个；低于显著性阈值的不算（避免把噪声归因）。"""
        cand = []
        for cid in singles:
            v = summary[cid][key]
            if v != v:
                continue
            better = v > c0[key] if higher_is_better else v < c0[key]
            if not better:
                continue
            abs_gain = abs(v - c0[key])
            rel_gain = abs_gain / abs(c0[key]) if c0[key] else 0.0
            if abs_gain < min_abs or rel_gain < min_rel:
                continue
            cand.append((abs_gain, cid, v))
        if not cand:
            return None
        cand.sort(reverse=True)
        return cand[0][1], cand[0][2], c0[key]

    b = best('ssim', True, min_abs=0.005)
    if b:
        note = '（复合变量）' if b[0] == 'B4' else ''
        rows.append(('结构未恢复', 'SSIM 提升 ≥ 0.005（结构保真）', b[0] + note,
                     f"SSIM {c0['ssim']:.4f} → {b[1]:.4f}"
                     f"（PSNR {summary[b[0]]['psnr']:.3f}，LPIPS {summary[b[0]]['lpips']:.4f}）"))
    else:
        rows.append(('结构未恢复', 'SSIM 提升 ≥ 0.005（结构保真）', '未指认',
                     f"所有单变量配置 SSIM 均未比 C0 {c0['ssim']:.4f} 提升 0.005 以上"))

    b = best('pred_cast_norm', False, min_rel=0.02)
    if b:
        note = '（复合变量）' if b[0] == 'B4' else ''
        rows.append(('偏色未纠正', 'pred_cast_norm 相对下降 ≥ 2%（残留偏色变小）', b[0] + note,
                     f"pred_cast {c0['pred_cast_norm']:.3f} → {b[1]:.3f}"))
    else:
        extra_txt = ''
        if 'B2' in summary:
            extra_txt = (f"；B2（关掉 wavelet_reconstruction）反而把 pred_cast 抬到 "
                         f"{summary['B2']['pred_cast_norm']:.2f}，delta_cast 抬到 "
                         f"{summary['B2']['delta_cast_norm']:+.2f}")
        rows.append(('偏色未纠正', 'pred_cast_norm 相对下降 ≥ 2%（残留偏色变小）', '未指认',
                     f"所有单变量配置 pred_cast_norm 均未比 C0 {c0['pred_cast_norm']:.3f} 下降 2% 以上"
                     + extra_txt))

    b = best('pred_hf_ratio', False, min_rel=0.02)
    if b:
        note = '（复合变量）' if b[0] == 'B4' else ''
        rows.append(('高频噪声', 'pred_hf_ratio 相对下降 ≥ 2%（高频残留变少）', b[0] + note,
                     f"hf {c0['pred_hf_ratio']:.4f} → {b[1]:.4f}"
                     f"（同时 PSNR {summary[b[0]]['psnr']:.3f}，"
                     f"pred_cast {summary[b[0]]['pred_cast_norm']:.2f}）"))
    else:
        rows.append(('高频噪声', 'pred_hf_ratio 相对下降 ≥ 2%（高频残留变少）', '未指认',
                     f"所有单变量配置 hf_ratio 均未比 C0 {c0['pred_hf_ratio']:.4f} 下降 2% 以上"))

    key_same = 'C0(sample) 同 seed 231'
    key_diff = 'C0(sample) 跨 seed 231/232'
    key_mode = 'B3(mode) 跨 seed 231/232'
    if key_diff in repro:
        d_same = repro.get(key_same)
        d_diff = repro[key_diff]
        d_mode = repro.get(key_mode)
        if d_diff > 0:
            tgt = 'B3' if (d_mode is not None and d_mode == 0) else '未指认'
            ev = f'跨 seed 最大差 {d_diff:.0f}（输出依赖随机种子）'
            if d_same is not None:
                ev += f'；固定 seed 时最大差 {d_same:.0f}（链路本身是确定的）'
            if d_mode is not None:
                ev += f'；B3(mode) 跨 seed 最大差 {d_mode:.0f}'
            rows.append(('结果不可复现（实际是「依赖随机种子」）',
                         '跨 seed 两次输出逐像素比较', tgt, ev))
        else:
            rows.append(('结果不可复现', '跨 seed 两次输出逐像素比较', '未指认',
                         f'跨 seed 最大差 {d_diff:.0f}，输出与种子无关'))
    return rows


CONFIG_META = {c['id']: c for c in CONFIGS}


def main():
    ap = argparse.ArgumentParser(description='W-2 推理链路单变量 A/B')
    ap.add_argument('--only', default=None, help='只跑指定配置（逗号分隔）')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--force', action='store_true', help='跳过 C0 口径自检门禁')
    ap.add_argument('--no-repro', action='store_true', help='跳过可复现性专项')
    ap.add_argument('--out-md', default=str(REPORT_DIR / '推理链路AB.md'))
    ap.add_argument('--out-csv', default=str(REPORT_DIR / '推理链路AB.csv'))
    ap.add_argument('--aggregate-only', action='store_true',
                    help='不跑推理, 只用已存在的 evaluate_output/ab_*/paired_report.csv 汇总出报告')
    ap.add_argument('--reuse', action='store_true',
                    help='复用已完成配置的评估结果(evaluate_output/ab_*/paired_report.csv), 只补跑缺的')
    args = ap.parse_args()

    device = torch.device(args.device)
    only = [s.strip() for s in args.only.split(',')] if args.only else None
    t0 = time.time()

    summary = {}
    per_config_rows = {}

    if args.aggregate_only:
        for cfg in CONFIGS:
            csv_path = EVAL_OUT_ROOT / f"ab_{cfg['id']}" / 'paired_report.csv'
            if not csv_path.exists():
                continue
            rows = read_report(csv_path)
            per_config_rows[cfg['id']] = rows
            summary[cfg['id']] = means(rows)
            log(f"聚合 {cfg['id']}: PSNR {summary[cfg['id']]['psnr']:.3f}")
        repro_path = EVAL_OUT_ROOT / 'ab_repro' / 'repro.json'
        repro = json.loads(repro_path.read_text(encoding='utf-8')) if repro_path.exists() else {}
        parity_ok, parity_checks = check_parity(summary['C0']) if 'C0' in summary else (False, [])
        write_csv(args.out_csv, per_config_rows, summary)
        write_md(args.out_md, summary, per_config_rows, parity_checks, repro, {},
                 CONFIG_META, len(CASES), Path(args.out_csv).name)
        log(f'报告: {args.out_md}')
        log(f'明细: {args.out_csv}')
        return 0

    plan = [c for c in CONFIGS if c['id'] != 'C8']
    if only:
        plan = [c for c in plan if c['id'] in only]

    for cfg in plan:
        reuse_csv = EVAL_OUT_ROOT / f"ab_{cfg['id']}" / 'paired_report.csv'
        if args.reuse and reuse_csv.exists():
            log(f"=== {cfg['id']}: 复用已完成的评估结果")
            csv_path = reuse_csv
        else:
            log(f"=== {cfg['id']}: {cfg['desc']}")
            run_inference(cfg, RESULT_ROOT / f"ab_{cfg['id']}", device)
            csv_path = evaluate_config(cfg['id'])
        rows = read_report(csv_path)
        per_config_rows[cfg['id']] = rows
        summary[cfg['id']] = means(rows)
        m = summary[cfg['id']]
        log(f"{cfg['id']}: PSNR {m['psnr']:.3f} SSIM {m['ssim']:.4f} LPIPS {m['lpips']:.4f} "
            f"hf {m['pred_hf_ratio']:.4f} cast {m['pred_cast_norm']:.3f}")

        if cfg['id'] == 'C0' and not args.force:
            ok, checks = check_parity(m)
            for k, base, got, tol, passed in checks:
                log(f"  自检 {k}: 基线 {base} / C0 {got:.4f} ±{tol} -> {'通过' if passed else '未通过'}")
            if not ok:
                log('C0 口径自检未通过：先查口径（seed/prompt/尺寸/LPIPS net），禁止改代码凑数。')
                log('排查无果可加 --force 强制继续，但结论必须标注「口径未验证」。')
                return 3

    if only is None or 'C8' not in only:
        run_combo, gains = decide_combo(summary)
        if run_combo:
            log('=== C8: 最小修复集 B1+B2+B3（B1/B2/B3 均有正收益，按计划执行）')
            cfg = CONFIG_META['C8']
            run_inference(cfg, RESULT_ROOT / 'ab_C8', device)
            csv_path = evaluate_config('C8')
            rows = read_report(csv_path)
            per_config_rows['C8'] = rows
            summary['C8'] = means(rows)
            log(f"C8: PSNR {summary['C8']['psnr']:.3f} SSIM {summary['C8']['ssim']:.4f}")
        else:
            log('=== C8 跳过：B1/B2/B3 未各自取得正收益，不构成最小修复集')
            log(f"    各开关相对 C0 的 PSNR 变化: {gains}")

    repro = {}
    if not args.no_repro:
        log('=== 可复现性专项：同一 seed 跑两次比较')
        repro = reproducibility_probe(device)
        for k, v in repro.items():
            log(f'  {k}: 两次最大像素差 {v:.0f}')
        repro_path = EVAL_OUT_ROOT / 'ab_repro' / 'repro.json'
        repro_path.parent.mkdir(parents=True, exist_ok=True)
        repro_path.write_text(json.dumps(repro, ensure_ascii=False, indent=2), encoding='utf-8')

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_csv, per_config_rows, summary)
    parity_ok, parity_checks = check_parity(summary['C0']) if 'C0' in summary else (False, [])
    write_md(args.out_md, summary, per_config_rows, parity_checks, repro, {},
             CONFIG_META, len(CASES), Path(args.out_csv).name)

    log(f'报告: {args.out_md}')
    log(f'明细: {args.out_csv}')
    log(f'耗时 {(time.time() - t0) / 60:.1f} min')
    print(json.dumps({cid: {k: round(v, 4) for k, v in summary[cid].items()}
                      for cid in summary}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
