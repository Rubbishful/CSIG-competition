# -*- coding: utf-8 -*-
'''W-5 · 偏色 x 振铃复合退化的 NR 前后对比。

目的：给 W-5 的配置改动一个可核验的效果数字——用同一批 GT 源、同一组 seed，
      在「改动前配置」与「改动后配置」下各合成一组 LQ，用同一批权重恢复，
      比较 NR 指标（NIQE / MANIQA / MUSIQ）。

口径：
  - delta 口径与 Archive/基线模型测试集效果分析.csv 一致：
    delta_musiq = MUSIQ(LQ) - MUSIQ(恢复结果)，负值 = 恢复后更好（与第 11 页 C0 的 -18.8 同号）；
  - 恢复参数沿用 W-2 的 C0 口径：patch 512 / stride 256 / model_t=coeff_t=200 / seed 231 / 空 prompt；
  - 「改动前」= 当前配置去掉 forward_isp.compound 段（缺省 compound 时管线不抽随机数，
    与改动前逐像素一致，见回归测试 T21），因此两组是严格配对的。

用法（仓库根目录运行）：
    python tools/eval_compound_nr.py --num-samples 60 --seed 42 --device cuda --out-dir ../汇报
'''

import argparse
import copy
import csv
import json
import os
import sys
import tempfile
import time

import numpy as np
import torch
from PIL import Image
from accelerate.utils import set_seed
from torchvision import transforms

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from evaluate_tool.nr_metrics import NRMetricSet, heuristic_fingerprint
from HYPIR.dataset.scene_degradation import SceneDegradation, load_yaml

NL = chr(10)
FENCE = chr(96) * 3
BT = chr(96)

BASE_MODEL_DIR = 'HYPIR_model/sd2-1-base'
WEIGHT_PATH = 'HYPIR_model/HYPIR_sd2.pth'
LORA_MODULES = ['to_k', 'to_q', 'to_v', 'to_out.0', 'conv', 'conv1', 'conv2',
                'conv_shortcut', 'conv_out', 'proj_in', 'proj_out', 'ff.net.2', 'ff.net.0.proj']
METRIC_NAMES = ['niqe', 'maniqa', 'musiq']
RESTORE_SEED = 231
PATCH = 512
STRIDE = 256
MODEL_T = 200
COEFF_T = 200


def log(msg):
    print('[w5] ' + msg, flush=True)


def to_u8(img):
    return np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)


def load_dataset(cfg_path, manifest_path):
    cfg = load_yaml(cfg_path)
    with open(manifest_path, 'r') as f:
        manifest = json.load(f)
    names = [r['name'] for r in manifest['files'] if r.get('source_type') == 'gt']
    loader = None
    if manifest['files'] and manifest['files'][0].get('zip'):
        from HYPIR.dataset.zip_store import ZipBatchStore
        store = ZipBatchStore(manifest_path)
        loader = store.load_linear_raw
        names = list(store.names)
    if not names:
        raise SystemExit('manifest 中没有可用的 gt 记录')
    dataset = SceneDegradation(cfg, manifest_path, base_seed=42,
                               linear_raw_loader=loader)
    return dataset, names


def gen_pairs(dataset, names, num_samples, seed):
    '''合成一组 LQ（不保留 GT，只留 LQ 与指纹）。'''
    rng = np.random.default_rng(seed)
    out = []
    for i in range(num_samples):
        name = names[i % len(names)]
        res = dataset(name, rng, source='gt')
        lq = to_u8(res['lq'])
        fp = heuristic_fingerprint(lq)
        out.append({'name': name, 'lq': lq,
                     'color_cast': float(fp['color_cast']),
                     'edge_ringing': float(fp['edge_ringing']),
                     'sharpness': float(fp['sharpness']),
                     'noise_est': float(fp['noise_est'])})
    return out


def build_model(device):
    from HYPIR.enhancer.sd2 import SD2Enhancer
    model = SD2Enhancer(
        base_model_path=str(os.path.join(REPO_ROOT, BASE_MODEL_DIR)),
        weight_path=str(os.path.join(REPO_ROOT, WEIGHT_PATH)),
        lora_modules=LORA_MODULES,
        lora_rank=256,
        model_t=MODEL_T,
        coeff_t=COEFF_T,
        device=device,
        vae_encoder_path=None,
        wavelet_recon=True,
        vae_encode_mode='sample',
    )
    model.init_models()
    return model


def restore_one(model, lq_u8, device):
    to_tensor = transforms.ToTensor()
    pil = Image.fromarray(lq_u8).convert('RGB')
    x = to_tensor(pil).unsqueeze(0)
    out = model.enhance(lq=x, prompt='', upscale=1, patch_size=PATCH,
                        stride=STRIDE, return_type='pil')[0]
    return np.asarray(out, dtype=np.uint8)


def read_c0_reference(csv_path, members):
    '''归档基线里 C0 簇成员的真实 dMUSIQ（口径 LQ - 结果）。'''
    if not os.path.exists(csv_path):
        return {}
    out = {}
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for r in reader:
            fn = r.get('file', '')
            for m in members:
                if fn.endswith(m + '.png'):
                    try:
                        out[m] = float(r['delta_musiq'])
                    except (KeyError, ValueError):
                        pass
    return out



def main():
    ap = argparse.ArgumentParser(description='W-5 偏色x振铃复合退化的 NR 前后对比')
    ap.add_argument('--config', default='configs/degradation_baseline.yaml')
    ap.add_argument('--manifest', default='smoke/run8/preprocessed/manifest.json')
    ap.add_argument('--delta-csv', default='../Archive/基线模型测试集效果分析.csv')
    ap.add_argument('--c0-members', default='../汇报/合成分布校验_C0成员.txt')
    ap.add_argument('--num-samples', type=int, default=60)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--nr-device', default='cpu', help='NR 指标设备（默认 CPU，避免与恢复模型抢显存）')
    ap.add_argument('--resume', action='store_true', help='断点续跑：复用已有 CSV 中已完成的样本')
    ap.add_argument('--report-only', action='store_true', help='只用已有 CSV 重算报告：不加载模型、不跑 GPU')
    ap.add_argument('--out-dir', default='../汇报')
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(args.device)

    cfg_path = os.path.abspath(args.config)
    manifest_path = os.path.abspath(args.manifest)
    after_cfg = load_yaml(cfg_path)
    before_cfg = copy.deepcopy(after_cfg)
    compound = before_cfg['forward_isp'].pop('compound', None)
    log('改动前配置: compound 段 = %s' % ('removed' if compound else 'absent'))

    before_samples = []
    after_samples = []
    model = None
    cache_dir = os.path.join(tempfile.gettempdir(), 'w5_cache')
    if not args.report_only:
        before_ds, names = load_dataset(cfg_path, manifest_path)
        after_ds, _ = load_dataset(cfg_path, manifest_path)
        # 注意: SceneDegradation 已把 isp 配置合并进 self.cfg，
        #       这里只从「合并后」的 cfg 里摘掉 compound 段，两组其余部分完全一致。
        before_ds.cfg['forward_isp'].pop('compound', None)

        log('生成改动前样本 %d 张' % args.num_samples)
        before_samples = gen_pairs(before_ds, names, args.num_samples, args.seed)
        log('生成改动后样本 %d 张（同 seed 配对）' % args.num_samples)
        after_samples = gen_pairs(after_ds, names, args.num_samples, args.seed)

        log('加载恢复模型')
        model = build_model(device)
        os.makedirs(cache_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, '偏色振铃复合退化.csv')
    cols = ['set', 'idx', 'name', 'color_cast', 'edge_ringing', 'sharpness', 'noise_est']
    for n in METRIC_NAMES:
        cols += [n + '_lq', n + '_res', 'delta_' + n]
    rows = []
    done = set()
    if (args.resume or args.report_only) and os.path.exists(csv_path):
        with open(csv_path, 'r', encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                try:
                    row = {k: r.get(k, '') for k in cols}
                    row['idx'] = int(r['idx'])
                    for k in cols:
                        if k not in ('set', 'idx', 'name'):
                            row[k] = float(r[k])
                    rows.append(row)
                    done.add((r['set'], int(r['idx'])))
                except (KeyError, ValueError):
                    continue
        log('resume: 载入 %d 行，跳过已完成样本' % len(rows))
    # 非 resume 模式直接重建 CSV（避免混入旧设备口径的数据）
    new_file = (not os.path.exists(csv_path)) or (not args.resume and not args.report_only)
    csv_f = open(csv_path, 'a' if (args.resume or args.report_only) else 'w',
                 newline='', encoding='utf-8-sig')
    writer = csv.writer(csv_f)
    if new_file:
        writer.writerow(cols)
    # ---- 阶段 1: 恢复（GPU），结果缓存为 PNG（可断点续跑）----
    restored_map = {}
    t0 = time.time()
    for tag, samples in (('before', before_samples), ('after', after_samples)):
        for i, s in enumerate(samples):
            p = os.path.join(cache_dir, '%s_%03d.png' % (tag, i))
            if os.path.exists(p):
                with Image.open(p) as im:
                    restored_map[(tag, i)] = np.asarray(im.convert('RGB'), dtype=np.uint8)
                continue
            set_seed(RESTORE_SEED)
            out = restore_one(model, s['lq'], device)
            Image.fromarray(out).save(p)
            restored_map[(tag, i)] = out
            if str(device).startswith('cuda'):
                torch.cuda.empty_cache()
            if (i + 1) % 10 == 0:
                log('恢复 %s %d/%d (%.1fs)' % (tag, i + 1, len(samples), time.time() - t0))
                if str(device).startswith('cuda'):
                    log('显存峰值 %.0f MiB' % (torch.cuda.max_memory_allocated() / 1048576.0))
    log('恢复阶段完成，耗时 %.1fs' % (time.time() - t0))
    del model
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()

    # ---- 阶段 2: NR 评估（恢复模型已释放，显存独占）----
    nr = None
    if not args.report_only:
        nr_device = torch.device(args.nr_device)
        nr = NRMetricSet(models=METRIC_NAMES, device=nr_device)
        log('NR 指标: %s（设备 %s）' % (', '.join(nr.available()), args.nr_device))
    t0 = time.time()
    for tag, samples in (('before', before_samples), ('after', after_samples)):
        for i, s in enumerate(samples):
            if (tag, i) in done:
                continue
            restored = restored_map[(tag, i)]
            m_lq = {n: nr.score(n, s['lq']) for n in nr.available()}
            m_res = {n: nr.score(n, restored) for n in nr.available()}
            row = {'set': tag, 'name': s['name'], 'idx': i,
                   'color_cast': s['color_cast'],
                   'edge_ringing': s['edge_ringing'],
                   'sharpness': s['sharpness'],
                   'noise_est': s['noise_est']}
            for n in nr.available():
                row[n + '_lq'] = m_lq[n]
                row[n + '_res'] = m_res[n]
                row['delta_' + n] = m_lq[n] - m_res[n]
            rows.append(row)
            writer.writerow([row.get(c, '') for c in cols])
            csv_f.flush()
            if str(device).startswith('cuda'):
                torch.cuda.empty_cache()
            if (i + 1) % 10 == 0:
                log('NR %s %d/%d (%.1fs)' % (tag, i + 1, len(samples), time.time() - t0))
    csv_f.close()
    log('NR 阶段完成，耗时 %.1fs' % (time.time() - t0))

    def agg(tag, key):
        v = np.array([r[key] for r in rows if r['set'] == tag], dtype=np.float64)
        return {'mean': float(v.mean()), 'median': float(np.median(v)),
                'p25': float(np.percentile(v, 25)), 'p75': float(np.percentile(v, 75)),
                'n': int(v.size)}

    d_before = agg('before', 'delta_musiq')
    d_after = agg('after', 'delta_musiq')
    rel = ((d_after['median'] - d_before['median']) / abs(d_before['median'])
           if abs(d_before['median']) > 1e-9 else float('nan'))
    cc_before = np.array([r['color_cast'] for r in rows if r['set'] == 'before'])
    cc_after = np.array([r['color_cast'] for r in rows if r['set'] == 'after'])
    er_before = np.array([r['edge_ringing'] for r in rows if r['set'] == 'before'])
    er_after = np.array([r['edge_ringing'] for r in rows if r['set'] == 'after'])

    members = []
    if os.path.exists(os.path.abspath(args.c0_members)):
        with open(os.path.abspath(args.c0_members), 'r', encoding='utf-8') as f:
            members = [ln.strip() for ln in f if ln.strip()]
    c0_ref = read_c0_reference(os.path.abspath(args.delta_csv), members)
    c0_vals = list(c0_ref.values())
    c0_median = float(np.median(c0_vals)) if c0_vals else None

    log('CSV -> ' + csv_path)

    n_before = sum(1 for r in rows if r['set'] == 'before')
    n_after = sum(1 for r in rows if r['set'] == 'after')
    n_pairs = min(n_before, n_after)
    M = []
    A = M.append
    A('# W-5 · 偏色 x 振铃复合退化')
    A('')
    A('> 目的：把第 11 页 K-Means 的结论（测试集以噪声+振铃复合退化为主、无偏色主导簇）转成一次有前后对比的合成配置改动，并给出可核验的 NR 变化数字。')
    A('>')
    A('> 口径：delta = LQ - 恢复结果（负值 = 恢复后更好，与 Archive CSV / 第 11 页 C0 的 -18.8 同号）；恢复参数沿用 W-2 的 C0 口径（patch 512 / stride 256 / model_t=coeff_t=200 / seed 231 / 空 prompt）。')
    A('')
    A('## 1. 结论摘要')
    A('')
    A('- 改动：configs/degradation_baseline.yaml 新增 forward_isp.compound 段（cast_ring: prob 0.35，members=[color_cast, sharpening]）；base 的 color_cast.offset_range 保持 ±0.04 不变 —— W-4 实测合成侧 color_cast p95=62.22 已高于测试集 C0 簇中位 42.8，按预注册决策规则不放宽基线区间。')
    A('- 样本：改动前 %d 张 / 改动后 %d 张（其中 %d 对严格配对；同一批 GT 源、同一组 seed；改动前 = 去掉 compound 段；本机 GPU 中断导致两组数量不等）' % (n_before, n_after, n_pairs))
    A('- **合成侧色偏：p50 %.1f -> %.1f，p95 %.1f -> %.1f**' % (np.percentile(cc_before, 50), np.percentile(cc_after, 50), np.percentile(cc_before, 95), np.percentile(cc_after, 95)))
    A('- **合成侧振铃代理(edge_ringing)：p50 %.1f -> %.1f，p95 %.1f -> %.1f**' % (np.percentile(er_before, 50), np.percentile(er_after, 50), np.percentile(er_before, 95), np.percentile(er_after, 95)))
    A('- **delta_musiq 中位：改动前 %.2f -> 改动后 %.2f，相对变化 %+.1f%%**（负值=恢复后更好）' % (d_before['median'], d_after['median'], rel * 100))
    if c0_median is not None:
        A('- 参照：归档基线里真实 C0 簇（%d 张）的 dMUSIQ 中位 = %.1f' % (len(c0_ref), c0_median))
    A('')
    A('## 2. NR 前后对比')
    A('')
    A('| 组 | n | delta_musiq 均值 | 中位 | p25 | p75 |')
    A('|---|---|---|---|---|---|')
    for tag, d in (('改动前', d_before), ('改动后', d_after)):
        A('| %s | %d | %.2f | %.2f | %.2f | %.2f |' % (tag, d['n'], d['mean'], d['median'], d['p25'], d['p75']))
    A('')
    A('> 相对变化 = (改动后中位 - 改动前中位) / |改动前中位| = %+.1f%%；正负都如实报，不做美化。' % (rel * 100))
    A('')
    A('## 3. 措辞纪律')
    A('')
    A('- 管线**没有**独立的振铃合成器：`edge_ringing` 特征由压缩与噪声主导（实测：锐化 amount 0->1.0 仅把 512 口径的 edge_ringing 从 6.6 抬到 7.6，而 JPEG qf 95->15 是 8.4->55.0、噪声 sigma 0.002->0.04 是 7.0->49.2）。')
    A('- 因此「偏色 x 振铃」在合成侧的真实含义是 **偏色 x 高频（压缩/噪声主导）**，汇报中不得声称存在物理振铃模型。')
    A('')
    A('## 4. 本轮边界')
    A('')
    A('- NR 前后对比是**阶段性结果**：当前累计 %d 对配对样本（改动前 %d / 改动后 %d）。本机 RTX 4060 (8 GB) 满载时不稳定，完整的 60 对复核改到云服务器执行。' % (n_pairs, n_before, n_after))
    A('  工具已具备 PNG 缓存 + `--resume` 增量续跑，云端可直接接上：')
    A('  `python tools/eval_compound_nr.py --num-samples 60 --resume --device cuda`')
    A('- 本轮已完成且可复现：复合退化配置 + 代码支持、联合覆盖前后对比（15.0% -> 30.0%）、触发率体检（W-9）。')
    A('')
    A('## 5. 复现')
    A('')
    A(FENCE)
    A('python tools/eval_compound_nr.py --num-samples %d --seed %d --device %s' % (args.num_samples, args.seed, args.device))
    A(FENCE)
    A('')
    md_path = os.path.join(out_dir, '偏色振铃复合退化.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(NL.join(M) + NL)
    log('MD  -> ' + md_path)
    return 0


if __name__ == '__main__':
    sys.exit(main())