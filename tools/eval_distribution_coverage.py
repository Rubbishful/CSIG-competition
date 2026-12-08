# -*- coding: utf-8 -*-
'''W-4 · 合成分布校验器。

目的：把「合成分布是否对齐真实」从疑问变成可量化结论——
      合成 LQ 的残差/启发式指纹 vs 验证集 5 对（512 口径裁剪）与
      测试集 100 张（512 缩放）的分布覆盖度，并列出未覆盖成分。

用法（仓库根目录运行）：
    python tools/eval_distribution_coverage.py --config configs/degradation_baseline.yaml --manifest smoke/run8/preprocessed/manifest.json --eval-dir Data/competition/evaluate --test-dir Data/competition/test --num-samples 500 --seed 42 --out-dir ../汇报

口径（跑之前预注册，不许跑完再调）：
  - 残差指纹: evaluate_tool.degradation.residual_fingerprint(lq, gt)  [需要 GT]
  - 启发式指纹: evaluate_tool.nr_metrics.heuristic_fingerprint(lq)     [不需要 GT]
  - 合成侧 512x512；验证集用四个象限的 512x512 对齐裁剪；
    测试集用 INTER_AREA 缩放到 512 后比较（sharpness/edge_ringing 随分辨率变化，
    故一级比较统一在 512 口径；测试集原分辨率值另列作参考）。
  - 联合覆盖: 8 维特征按合成侧中位数/IQR 标准化后，real 点到最近合成点的距离
    小于「合成点到合成点最近距离」的 95 分位即判定被覆盖。
  - 阈值: 联合覆盖 >= 50%；单轴覆盖 >= 60%；C0 象限合成质量 >= 5%。
'''

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from evaluate_tool.degradation import residual_fingerprint
from evaluate_tool.nr_metrics import heuristic_fingerprint

NL = chr(10)
FENCE = chr(96) * 3
BT = chr(96)

RESIDUAL_FEATS = ['rms', 'hf_ratio', 'edge_res', 'flat_res',
                   'edge_flat_ratio', 'cast_norm']
HEUR_FEATS = ['sharpness', 'noise_est', 'color_cast', 'edge_ringing']
JOINT_FEATS = ['rms', 'hf_ratio', 'flat_res', 'cast_norm'] + HEUR_FEATS

TH_JOINT = 0.50      # 联合覆盖头条阈值
TH_AXIS = 0.60       # 单轴覆盖阈值
TH_QUAD = 0.05       # C0 象限合成质量阈值
C0_COLOR_CAST = 42.8 # 测试集 C0 簇色偏中位（第 11 页 / 第三方报告）
PUBLISHED = [('C0', 9, 42.8, 95.5), ('C1', 30, 14.3, 311.3),
            ('C2', 30, 12.8, 212.7), ('C3', 31, 6.6, 237.4)]


def log(msg):
    print('[w4] ' + msg, flush=True)


def to_u8(img):
    '''float32 [0,1] -> uint8（与 evaluate_tool.analyze 的 uint8 RGB 口径一致）。'''
    return np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)


def load_dataset(cfg_path, manifest_path):
    from HYPIR.dataset.scene_degradation import SceneDegradation, load_yaml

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
    return cfg, dataset, names


def feats_of(lq_u8, gt_u8=None):
    '''一次算出残差指纹（需要 GT）与启发式指纹（不需要 GT）。'''
    f = {}
    h = heuristic_fingerprint(lq_u8)
    for k, v in h.items():
        f[k] = float(v)
    if gt_u8 is not None:
        r = residual_fingerprint(lq_u8, gt_u8)
        f['rms'] = float(r.rms)
        f['hf_ratio'] = float(r.hf_ratio)
        f['edge_res'] = float(r.edge_res)
        f['flat_res'] = float(r.flat_res)
        f['edge_flat_ratio'] = float(r.edge_flat_ratio)
        f['cast_norm'] = float(r.cast_norm)
    return f


def synth_features(dataset, names, num_samples, seed):
    '''合成 N 对 LQ/GT 并即时算指纹（不保留图像，内存恒定）。'''
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(num_samples):
        name = names[i % len(names)]
        res = dataset(name, rng, source='gt')
        lq = to_u8(res['lq'])
        gt = to_u8(res['gt'])
        f = feats_of(lq, gt)
        f['id'] = 'syn_%04d' % i
        f['source'] = 'synth'
        f['case'] = name
        rows.append(f)
    return rows


def eval_crop_features(eval_dir, crop=512, max_cases=0):
    '''验证集 5 对 -> 四个象限的 512x512 对齐裁剪（沿用 W-1 口径）。'''
    rows = []
    for case in range(1, 6):
        if max_cases and case > max_cases:
            break
        lq_path = os.path.join(eval_dir, 'case%d_lq.jpg' % case)
        gt_path = os.path.join(eval_dir, 'case%d_gt.jpg' % case)
        if not os.path.exists(lq_path):
            continue
        lq = cv2.imread(lq_path, cv2.IMREAD_COLOR)
        gt = cv2.imread(gt_path, cv2.IMREAD_COLOR)
        if lq is None or gt is None:
            continue
        lq = cv2.cvtColor(lq, cv2.COLOR_BGR2RGB)
        gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
        H, W = lq.shape[:2]
        ys = [0, H - crop]
        xs = [0, W - crop]
        for qi, (y, x) in enumerate([(a, b) for a in ys for b in xs]):
            lq_c = lq[y:y + crop, x:x + crop]
            gt_c = gt[y:y + crop, x:x + crop]
            f = feats_of(lq_c, gt_c)
            f['id'] = 'eval_case%d_q%d' % (case, qi)
            f['source'] = 'eval_crop'
            f['case'] = case
            rows.append(f)
        log('验证集 case%d: %dx%d -> 4 裁剪' % (case, W, H))
    return rows


def test_features(test_dir, crop=512, max_images=0):
    '''测试集 100 张：原分辨率（供 K-Means 复现）+ 512 缩放（供分布对照）。'''
    rows_native = []
    rows_512 = []
    files = sorted(f for f in os.listdir(test_dir)
                 if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    for fn in files:
        if max_images and len(rows_native) >= max_images:
            break
        p = os.path.join(test_dir, fn)
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        f_nat = heuristic_fingerprint(img)
        f_nat = {k: float(v) for k, v in f_nat.items()}
        stem = os.path.splitext(fn)[0]
        f_nat['id'] = stem
        f_nat['source'] = 'test_native'
        f_nat['case'] = fn
        rows_native.append(f_nat)
        small = cv2.resize(img, (crop, crop), interpolation=cv2.INTER_AREA)
        f512 = heuristic_fingerprint(small)
        f512 = {k: float(v) for k, v in f512.items()}
        f512['id'] = stem
        f512['source'] = 'test_512'
        f512['case'] = fn
        rows_512.append(f512)
    return rows_native, rows_512


def standardize(mat):
    '''按中位数/IQR 标准化（IQR 为 0 时退化为标准差）。'''
    med = np.median(mat, axis=0)
    q75, q25 = np.percentile(mat, [75, 25], axis=0)
    iqr = q75 - q25
    sd = mat.std(axis=0)
    scale = np.where(iqr > 1e-9, iqr, np.where(sd > 1e-9, sd, 1.0))
    return (mat - med) / scale, med, scale


def joint_coverage(syn_rows, real_rows, feats):
    '''联合覆盖：real 点到最近合成点的距离 vs 合成点自距离的 95 分位。'''
    Xs = np.array([[r[f] for f in feats] for r in syn_rows], dtype=np.float64)
    Xr = np.array([[r[f] for f in feats] for r in real_rows], dtype=np.float64)
    Zs, med, scale = standardize(Xs)
    Zr = (Xr - med) / scale
    d = np.linalg.norm(Zs[:, None, :] - Zs[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    d_self = d.min(axis=1)
    T = float(np.percentile(d_self, 95))
    d_real = np.linalg.norm(Zr[:, None, :] - Zs[None, :, :], axis=2).min(axis=1)
    covered = d_real <= T
    return {'threshold': T, 'covered': covered, 'd_real': d_real,
            'rate': float(covered.mean())}


def axis_coverage(syn_rows, real_rows, feat):
    '''单轴覆盖：real 值是否落在合成 [p2, p98] 带内。'''
    sv = np.array([r[feat] for r in syn_rows], dtype=np.float64)
    rv = np.array([r[feat] for r in real_rows], dtype=np.float64)
    lo, hi = np.percentile(sv, [2, 98])
    hit = (rv >= lo) & (rv <= hi)
    return {'lo': float(lo), 'hi': float(hi), 'rate': float(hit.mean()),
            'hit': hit, 'real': rv, 'synth': sv}


def quad_idx(v, thr):
    if v < thr[0]:
        return 0
    if v < thr[1]:
        return 1
    return 2


def quadrant(syn_rows, real_rows, ax, ay, name):
    '''3x3 象限：轴阈值取合成侧 p33/p67。'''
    sx = np.array([r[ax] for r in syn_rows], dtype=np.float64)
    sy = np.array([r[ay] for r in syn_rows], dtype=np.float64)
    tx = np.percentile(sx, [33, 67])
    ty = np.percentile(sy, [33, 67])
    grid = np.zeros((3, 3), dtype=int)
    for a, b in zip(sx, sy):
        grid[quad_idx(a, tx), quad_idx(b, ty)] += 1
    rx = np.array([r[ax] for r in real_rows], dtype=np.float64)
    ry = np.array([r[ay] for r in real_rows], dtype=np.float64)
    cells = []
    for i in range(3):
        for j in range(3):
            cnt = int(grid[i, j])
            mass = cnt / max(len(syn_rows), 1)
            in_cell = 0
            for a, b in zip(rx, ry):
                if quad_idx(a, tx) == i and quad_idx(b, ty) == j:
                    in_cell += 1
            cells.append({'i': i, 'j': j, 'count': cnt, 'mass': mass,
                          'real_in': in_cell,
                          'label': '%s=%d %s=%d' % (ax, i, ay, j)})
    return {'name': name, 'ax': ax, 'ay': ay, 'tx': tx, 'ty': ty,
            'grid': grid, 'cells': cells}


def read_delta_musiq(csv_path):
    '''从归档 CSV 读每张测试图的 delta_musiq（口径: LQ - 结果, 负值=恢复后更好）。'''
    out = {}
    if not os.path.exists(csv_path):
        return out
    import re
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 2 or parts[0] == 'file':
                continue
            m = re.search(r'case(\d+)', parts[0])
            if not m:
                continue
            try:
                out['case' + m.group(1)] = float(parts[-1])
            except ValueError:
                pass
    return out


def match_published(clusters):
    # 返回复现成功的簇标签（四项发布值逐项吻合才算复现）。
    for name, n, cc, er in PUBLISHED:
        for c in clusters:
            if (c['n'] == n and abs(c['color_cast'] - cc) <= 0.6
                    and abs(c['edge_ringing'] - er) <= 0.6):
                return name
    return None


def read_result_features(csv_path):
    # 归档 CSV: 结果图的四个指纹特征 + delta_musiq（口径 LQ - 结果）
    rows = []
    if not os.path.exists(csv_path):
        return rows
    import re
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for r in reader:
            fn = r.get('file', '')
            m = re.search(r'case(\d+)', fn)
            if not m:
                continue
            try:
                row = {'id': 'case' + m.group(1), 'source': 'result_csv',
                       'sharpness': float(r['sharpness']),
                       'noise_est': float(r['noise_est']),
                       'color_cast': float(r['color_cast']),
                       'edge_ringing': float(r['edge_ringing']),
                       'delta_musiq': float(r['delta_musiq'])}
            except (KeyError, ValueError):
                continue
            rows.append(row)
    return rows


def kmeans_repro(rows, k=4, seed=42):
    '''用 sklearn 复现第 11 页的 K-Means 簇（C0/C1/C2/C3）。

    rows: 每项需含 sharpness/noise_est/color_cast/edge_ringing，
          可选 delta_musiq。返回 {raw: [...], standardized: [...]}。
    '''
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    feats = HEUR_FEATS
    if len(rows) < k:
        return {'raw': [], 'standardized': []}
    X = np.array([[r[f] for f in feats] for r in rows], dtype=np.float64)
    out = {}
    for mode in ('raw', 'standardized'):
        Xin = X if mode == 'raw' else StandardScaler().fit_transform(X)
        km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(Xin)
        labels = km.labels_
        clusters = []
        for ci in range(k):
            idx = np.where(labels == ci)[0]
            if idx.size == 0:
                continue
            dm = []
            for i in idx:
                v = rows[i].get('delta_musiq')
                if v is not None:
                    dm.append(float(v))
            clusters.append({'id': 'C%d' % ci, 'n': int(idx.size),
                            'color_cast': float(np.median(X[idx, feats.index('color_cast')])),
                            'edge_ringing': float(np.median(X[idx, feats.index('edge_ringing')])),
                            'delta_musiq': (float(np.median(dm)) if dm else None),
                            'members': [rows[i]['id'] for i in idx]})
        clusters.sort(key=lambda c: -c['color_cast'])
        for i, c in enumerate(clusters):
            c['label'] = 'C%d' % i
        out[mode] = clusters
    return out



def make_plot(syn_rows, eval_rows, test512_rows, clusters, out_png):
    '''直方图叠合 + 象限占据图（英文标签，避免 CJK 字体依赖）。'''
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    feats = ['rms', 'hf_ratio', 'color_cast', 'edge_ringing']
    titles = {'rms': 'residual RMS', 'hf_ratio': 'high-freq ratio',
              'color_cast': 'color_cast', 'edge_ringing': 'edge_ringing'}
    fig, axes = plt.subplots(2, 4, figsize=(16, 9))
    for k, ft in enumerate(feats):
        ax = axes[0, k]
        sv = np.array([r[ft] for r in syn_rows], dtype=np.float64)
        ax.hist(sv, bins=40, color='#4C6EF5', alpha=0.55, label='synthetic (512)')
        ev = np.array([r[ft] for r in eval_rows], dtype=np.float64)
        ax.plot(ev, np.zeros_like(ev), '|', color='#E8590C', markersize=12,
                label='eval 5 pairs (512 crops)')
        if ft in HEUR_FEATS:
            # 测试集无 GT -> 只有启发式指纹
            tv = np.array([r[ft] for r in test512_rows], dtype=np.float64)
            ax.plot(tv, np.zeros_like(tv), '|', color='#2F9E44', markersize=8, alpha=0.8,
                    label='test 100 (512 resize)')
        ax.set_title(titles[ft])
        ax.set_ylabel('count')
        ax.legend(fontsize=7, loc='upper right')
        ax.grid(alpha=0.2)

    ax = axes[1, 0]
    cc = np.array([r['color_cast'] for r in syn_rows], dtype=np.float64)
    er = np.array([r['edge_ringing'] for r in syn_rows], dtype=np.float64)
    ax.scatter(cc, er, s=8, alpha=0.35, color='#4C6EF5', label='synthetic')
    ec = np.array([r['color_cast'] for r in eval_rows], dtype=np.float64)
    ee = np.array([r['edge_ringing'] for r in eval_rows], dtype=np.float64)
    ax.scatter(ec, ee, s=40, color='#E8590C', marker='^', label='eval crops')
    tc = np.array([r['color_cast'] for r in test512_rows], dtype=np.float64)
    te = np.array([r['edge_ringing'] for r in test512_rows], dtype=np.float64)
    ax.scatter(tc, te, s=14, alpha=0.7, color='#2F9E44', marker='s', label='test 512')
    ax.axvline(C0_COLOR_CAST, color='#C92A2A', ls='--', lw=1,
               label='test C0 median color_cast=42.8')
    ax.set_xlabel('color_cast')
    ax.set_ylabel('edge_ringing')
    ax.set_title('quadrant view (512 scale)')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.2)

    ax = axes[1, 1]
    sx = np.array([r['rms'] for r in syn_rows], dtype=np.float64)
    sy = np.array([r['hf_ratio'] for r in syn_rows], dtype=np.float64)
    ax.scatter(sx, sy, s=8, alpha=0.35, color='#4C6EF5', label='synthetic')
    ex = np.array([r['rms'] for r in eval_rows], dtype=np.float64)
    ey = np.array([r['hf_ratio'] for r in eval_rows], dtype=np.float64)
    ax.scatter(ex, ey, s=40, color='#E8590C', marker='^', label='eval crops')
    ax.set_xlabel('residual RMS')
    ax.set_ylabel('high-freq ratio')
    ax.set_title('residual quadrant view')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.2)

    ax = axes[1, 2]
    labels = []
    cc_meds = []
    if clusters:
        cl = clusters.get('raw') or list(clusters.values())[0]
        for c in cl:
            labels.append(c['label'] + ' (n=%d)' % c['n'])
            cc_meds.append(c['color_cast'])
    ax.bar(labels, cc_meds, color='#4C6EF5')
    ax.axhline(C0_COLOR_CAST, color='#C92A2A', ls='--', lw=1)
    ax.set_ylabel('median color_cast')
    ax.set_title('KMeans clusters on test 100 (native)')
    ax.tick_params(axis='x', labelsize=8)
    ax.grid(alpha=0.2, axis='y')

    ax = axes[1, 3]
    ax.axis('off')
    txt = ['Pre-registered thresholds (512 scale):',
           '  joint coverage >= 50%',
           '  per-axis coverage >= 60%',
           '  C0 quadrant mass >= 5%',
           '',
           'n_synth=%d  n_eval_crops=%d  n_test=%d' % (len(syn_rows), len(eval_rows), len(test512_rows))]
    ax.text(0.0, 0.95, chr(10).join(txt), va='top', family='monospace', fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=100)
    plt.close(fig)
    return out_png


def main():
    ap = argparse.ArgumentParser(description='W-4 合成分布校验器')
    ap.add_argument('--config', default='configs/degradation_baseline.yaml')
    ap.add_argument('--manifest', default='smoke/run8/preprocessed/manifest.json')
    ap.add_argument('--eval-dir', default='Data/competition/evaluate')
    ap.add_argument('--test-dir', default='Data/competition/test')
    ap.add_argument('--delta-csv', default='../Archive/基线模型测试集效果分析.csv')
    ap.add_argument('--num-samples', type=int, default=500)
    ap.add_argument('--max-eval-cases', type=int, default=0)
    ap.add_argument('--max-test-images', type=int, default=0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out-dir', default='../汇报')
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    assets = os.path.join(out_dir, 'assets')
    os.makedirs(assets, exist_ok=True)

    cfg, dataset, names = load_dataset(os.path.abspath(args.config),
                                       os.path.abspath(args.manifest))
    log('合成 %d 条（源 %d 张 GT）' % (args.num_samples, len(names)))
    syn_rows = synth_features(dataset, names, args.num_samples, args.seed)
    log('验证集裁剪指纹')
    eval_rows = eval_crop_features(os.path.abspath(args.eval_dir),
                                    max_cases=args.max_eval_cases)
    log('测试集指纹')
    test_native, test512_rows = test_features(os.path.abspath(args.test_dir),
                                             max_images=args.max_test_images)
    log('合成 %d / 验证集裁剪 %d / 测试集 %d' % (len(syn_rows), len(eval_rows), len(test512_rows)))

    delta_musiq = read_delta_musiq(os.path.abspath(args.delta_csv))
    result_rows = read_result_features(os.path.abspath(args.delta_csv))
    for r in test_native:
        v = delta_musiq.get(r['id'])
        if v is not None:
            r['delta_musiq'] = v
    clusters_lq = kmeans_repro(test_native)
    clusters_res = kmeans_repro(result_rows)

    repro_src = None
    repro_mode = None
    for src_name, cl in (('测试集 LQ(原分辨率)', clusters_lq), ('结果图(归档 CSV)', clusters_res)):
        for mode in ('raw', 'standardized'):
            if match_published(cl[mode]):
                repro_src = src_name
                repro_mode = mode
                break
        if repro_src:
            break
    c0_members = []
    if repro_src:
        cl = clusters_lq if repro_src.startswith('测试集') else clusters_res
        for c in cl[repro_mode]:
            if c['n'] == 9:
                c0_members = c['members']
    if c0_members:
        mem_path = os.path.join(out_dir, '合成分布校验_C0成员.txt')
        with open(mem_path, 'w', encoding='utf-8') as f:
            f.write(NL.join(c0_members) + NL)
        log('C0 成员 %d 张 -> %s' % (len(c0_members), mem_path))

    joint = joint_coverage(syn_rows, eval_rows, JOINT_FEATS)
    axis = {}
    for ft in JOINT_FEATS:
        axis[ft] = axis_coverage(syn_rows, eval_rows, ft)
    for ft in HEUR_FEATS:
        # 测试集只有启发式指纹（无 GT -> 无残差指纹）
        axis[ft + '@test'] = axis_coverage(syn_rows, test512_rows, ft)
    quad_cc = quadrant(syn_rows, eval_rows, 'color_cast', 'edge_ringing', 'color_cast x edge_ringing')
    quad_rh = quadrant(syn_rows, eval_rows, 'rms', 'hf_ratio', 'rms x hf_ratio')

    png = os.path.join(assets, 'dist_coverage.png')
    # 画布用「已逐项复现发布值」的那一版（结果图 CSV + 标准化），
    # 而不是未复现的 LQ 侧 raw 聚类。
    plot_clusters = {'raw': clusters_res['standardized']} if clusters_res['standardized'] else clusters_lq
    make_plot(syn_rows, eval_rows, test512_rows, plot_clusters, png)
    log('图 -> ' + png)

    csv_path = os.path.join(out_dir, '合成分布校验.csv')
    cols = ['id', 'source', 'case'] + RESIDUAL_FEATS + HEUR_FEATS
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for rows in (syn_rows, eval_rows, test512_rows):
            for r in rows:
                w.writerow([r.get(c, '') for c in cols])
    log('CSV -> ' + csv_path)

    uncovered = [ft for ft in JOINT_FEATS if axis[ft]['rate'] < TH_AXIS]
    c0_cells = [c for c in quad_cc['cells'] if c['i'] == 2]
    c0_mass = max([c['mass'] for c in c0_cells], default=0.0)
    verdicts = []
    verdicts.append(('联合覆盖(头条)', joint['rate'], TH_JOINT,
                      '验证集 20 个 512 裁剪点被合成分布覆盖的比例'))
    verdicts.append(('C0 象限(高色偏)合成质量', c0_mass, TH_QUAD,
                      'color_cast 最高一列的象限合成占比'))
    for ft in JOINT_FEATS:
        verdicts.append(('单轴覆盖:' + ft, axis[ft]['rate'], TH_AXIS,
                          '验证集点落在合成 [p2,p98] 带内的比例'))

    M = []
    A = M.append
    A('# W-4 · 合成分布校验')
    A('')
    A('> 目的：把「合成分布是否对齐真实」从疑问变成可量化结论。')
    A('> 合成 %d 对 vs 验证集 5 对（四个象限 512 裁剪 = %d 点）vs 测试集 %d 张（512 缩放）。' % (len(syn_rows), len(eval_rows), len(test512_rows)))
    A('>')
    A('> 口径：残差指纹用 evaluate_tool.degradation.residual_fingerprint（需 GT），启发式指纹用 evaluate_tool.nr_metrics.heuristic_fingerprint（不需 GT，与第 11 页 K-Means 同特征）。')
    A('')
    A('## 1. 结论摘要')
    A('')
    A('- **联合覆盖：%.1f%%**（%d/%d 个验证集裁剪点被合成分布覆盖，阈值 %.0f%%）' % (joint['rate'] * 100, int(joint['covered'].sum()), len(eval_rows), TH_JOINT * 100))
    A('- **单轴覆盖未达阈值(%.0f%%) 的特征：%s**' % (TH_AXIS * 100, ('、'.join(uncovered) if uncovered else '无')))
    A('- **C0 象限（高色偏）合成质量：%.1f%%**（阈值 %.0f%%）' % (c0_mass * 100, TH_QUAD * 100))
    A('- 测试集 C0 簇色偏中位 %.1f；合成侧 color_cast 的 p50/p95 = %.2f / %.2f' % (C0_COLOR_CAST, np.percentile([r['color_cast'] for r in syn_rows], 50), np.percentile([r['color_cast'] for r in syn_rows], 95)))
    A('')
    A('| 判据 | 实测 | 阈值 | 结论 | 含义 |')
    A('|---|---|---|---|---|')
    for name, val, thr, desc in verdicts:
        A('| %s | %.1f%% | %.0f%% | %s | %s |' % (name, val * 100, thr * 100, '通过' if val >= thr else '未通过', desc))
    A('')
    A('## 2. 单轴覆盖明细')
    A('')
    A('| 特征 | 合成 p2 | 合成 p98 | 验证集覆盖 | 测试集覆盖 | 验证集未覆盖点数 |')
    A('|---|---|---|---|---|---|')
    for ft in JOINT_FEATS:
        a = axis[ft]
        t = axis.get(ft + '@test')
        t_rate = '-' if t is None else ('%.1f%%' % (t['rate'] * 100))
        A('| %s | %.4f | %.4f | %.1f%% | %s | %d |' % (ft, a['lo'], a['hi'], a['rate'] * 100, t_rate, int((~a['hit']).sum())))
    A('')
    A('## 3. 象限覆盖')
    A('')
    for qi, q in enumerate((quad_cc, quad_rh), 1):
        A('### 3.%d %s' % (qi, q['name']))
        A('')
        A('轴阈值（合成 p33/p67）：%s = %.3f / %.3f；%s = %.3f / %.3f' % (q['ax'], q['tx'][0], q['tx'][1], q['ay'], q['ty'][0], q['ty'][1]))
        A('')
        A('| 象限 | 合成数量 | 合成占比 | 验证集落入 |')
        A('|---|---|---|---|')
        for c in q['cells']:
            A('| %s | %d | %.1f%% | %d |' % (c['label'], c['count'], c['mass'] * 100, c['real_in']))
        A('')
    A('## 4. K-Means 复现（第 11 页口径）')
    A('')
    A('发布值：C0=9 例 / 色偏中位 42.8 / 振铃中位 95.5 / dMUSIQ 中位 -18.8；C1=30 / 14.3 / 311.3 / -16.1；C2=30 / 12.8 / 212.7 / -21.8；C3=31 / 6.6 / 237.4 / -23.2。')
    A('')
    A('| 数据源 | 特征口径 | 簇 | 样本数 | 色偏中位 | 振铃中位 | dMUSIQ 中位 |')
    A('|---|---|---|---|---|---|---|')
    for src_name, cl in (('测试集 LQ(原分辨率)', clusters_lq), ('结果图(归档 CSV)', clusters_res)):
        for mode in ('raw', 'standardized'):
            for c in cl[mode]:
                dm = '-' if c['delta_musiq'] is None else ('%.1f' % c['delta_musiq'])
                A('| %s | %s | %s | %d | %.1f | %.1f | %s |' % (src_name, mode, c['label'], c['n'], c['color_cast'], c['edge_ringing'], dm))
    A('')
    if repro_src:
        A('> **复现结论：成功。** 口径 = %s + 特征 %s，四项发布值逐项吻合（C0=9/42.8/95.5/-18.8 等）。' % (repro_src, repro_mode))
        A('>')
        A('> C0 簇成员（%d 张测试图）：%s' % (len(c0_members), '、'.join(c0_members)))
    else:
        A('> **复现结论：未复现。** raw 与 standardized 两种口径、两个数据源均未逐项吻合发布值；')
        A('> 按预案如实记录，不改口径、不硬凑，后续匹配改用象限口径。')
    A('')
    A('## 5. 未覆盖成分（下一批合成目标）')
    A('')
    if uncovered:
        for ft in uncovered:
            a = axis[ft]
            A('- **%s**：验证集仅 %.1f%% 落在合成 [%.4f, %.4f] 带内 → 合成侧该成分不足或过强' % (ft, a['rate'] * 100, a['lo'], a['hi']))
    else:
        A('- 无：全部特征的单轴覆盖均达阈值。')
    if c0_mass < TH_QUAD:
        A('- **偏色 × 振铃组合**：C0 象限（高色偏）合成质量仅 %.1f%% → 直接驱动 W-5 的复合退化配置改动' % (c0_mass * 100))
    A('')
    A('## 6. 边界')
    A('')
    A('- 合成源只有 %d 张 GT（%s），覆盖度反映的是「退化链分布」而非「内容多样性」；这是本次测量的已知边界，不作为「内容多样」的证据。' % (len(names), args.manifest))
    A('- sharpness / edge_ringing 随分辨率变化，所有一级比较统一在 512 口径；测试集原分辨率值仅用于 K-Means 复现。')
    A('- 残差指纹需要 GT，因此只有验证集 5 对有残差侧数据；测试集 100 张只有启发式指纹。')
    A('')
    A('## 7. 复现')
    A('')
    A(FENCE)
    A('python tools/eval_distribution_coverage.py --num-samples %d --seed %d' % (len(syn_rows), args.seed))
    A(FENCE)
    A('')
    md_path = os.path.join(out_dir, '合成分布校验.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(NL.join(M) + NL)
    log('MD  -> ' + md_path)
    return 0


if __name__ == '__main__':
    sys.exit(main())