# -*- coding: utf-8 -*-
"""W-9 · 合成参数触发率体检。

目的：正面回答审计「死配置 / 概率与意图不符」的批评——把「配置写了什么」
      变成「实际触发了多少」，并给出偏差清单与死配置清单。

用法（仓库根目录运行）：
    python tools/audit_trigger_rates.py --config configs/degradation_baseline.yaml --manifest smoke/run8/preprocessed/manifest.json --num-chains 2000 --seed 42 --out-dir ../汇报

口径：
  - 调度触发率 = 该阶段/子开关被门控放行并进入执行的比例；
  - 有效触发率 = 阶段前后像素真的发生变化的比例；
  - 偏差判定：实际值与配置意图相差 > 20 个百分点即列入偏差清单（预注册阈值）。

遥测来源：SceneDegradation(telemetry=True) 的 sample_params['stages']，
          每个阶段带 enabled / changed / params（实际采样到的参数）。
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

NL = chr(10)
FENCE = chr(96) * 3
Q = chr(34)
SQ = chr(39)
BT = chr(96)
DEV_THRESHOLD_PP = 20.0   # 预注册：偏差 > 20 个百分点列入偏差清单


def log(msg):
    print('[w9] ' + msg, flush=True)


def load_dataset(cfg_path, manifest_path):
    """按 manifest 形态（zip 批次 / 松散）构建 SceneDegradation。"""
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


def collect(dataset, names, num_chains, seed):
    """跑蒙特卡洛退化链，累积触发率 / 强度 / 组合统计。"""
    rng = np.random.default_rng(seed)

    stage_enabled = Counter()
    stage_changed = Counter()
    switch_applied = Counter()
    switch_reachable = Counter()
    joint = Counter()
    values = defaultdict(list)

    for i in range(num_chains):
        name = names[i % len(names)]
        res = dataset(name, rng, source='gt', telemetry=True)
        stages = {s['stage']: s for s in res['sample_params']['stages']}

        for st_name, s in stages.items():
            stage_enabled[st_name] += int(s['enabled'])
            stage_changed[st_name] += int(s['changed'])

        fp = stages['forward_isp']['params']
        sp = stages['sensor_noise']['params']
        zp = stages['zoom_jpeg']['params']
        mp = stages['motion_blur']['params']
        flp = stages['flare']['params']
        vct = res['sample_params'].get('vc_telemetry', {})

        applied = {}
        applied['motion_blur'] = stages['motion_blur']['enabled']
        applied['sensor_noise'] = True
        applied['forward_isp'] = True
        applied['zoom_jpeg'] = True
        applied['chroma_noise'] = bool(sp.get('chroma_noise', {}).get('applied'))
        applied['dark_region_boost'] = bool(sp.get('dark_region_boost', {}).get('applied'))
        applied['wb_perturbation'] = bool(vct.get('wb', {}).get('perturbed'))
        applied['ccm_perturbation'] = bool(vct.get('ccm', {}).get('perturbed'))
        applied['vignetting'] = bool(fp.get('vignetting', {}).get('applied'))
        applied['sharpening'] = bool(fp.get('sharpening', {}).get('applied'))
        applied['color_cast'] = bool(fp.get('color_cast', {}).get('applied'))
        applied['zoom'] = bool(zp.get('zoom', {}).get('applied'))
        applied['jpeg'] = bool(zp.get('jpeg', {}).get('applied'))
        applied['jpeg_double'] = bool(zp.get('jpeg', {}).get('double'))
        applied['flare_attempt'] = bool(flp.get('flare_gate', {}).get('passed_prob'))
        applied['flare_applied'] = bool(flp.get('flare_gate', {}).get('applied'))
        applied['compound_fired'] = bool(fp.get('compound'))
        applied['zoom_severe'] = bool(zp.get('zoom', {}).get('severe'))

        for key, hit in applied.items():
            switch_applied[key] += int(hit)
            switch_reachable[key] += 1

        mb = mp.get('motion_blur')
        if mb:
            values['motion_blur.r'].append(float(mb['r']))
            values['motion_blur.theta'].append(float(mb['theta']))
        values['beta_1'].append(float(vct.get('beta_1', 0.0)))
        values['beta_2'].append(float(vct.get('beta_2', 0.0)))
        cn = sp.get('chroma_noise', {})
        if cn.get('applied'):
            values['chroma_noise.sigma'].append(float(cn['sigma']))
        dr = sp.get('dark_region_boost', {})
        if dr.get('applied'):
            values['dark_region_boost.boost'].append(float(dr['boost']))
        vg = fp.get('vignetting', {})
        if vg.get('applied'):
            values['vignetting.strength'].append(float(vg['strength']))
        sh = fp.get('sharpening', {})
        if sh.get('applied'):
            values['sharpening.amount'].append(float(sh['amount']))
        cc = fp.get('color_cast', {})
        if cc.get('applied') and cc.get('offsets'):
            off = np.asarray(cc['offsets'], dtype=np.float64)
            values['color_cast.offset_l2'].append(float(np.linalg.norm(off)))
            values['color_cast.offset_max'].append(float(np.abs(off).max()))
        zm = zp.get('zoom', {})
        if zm.get('applied') and zm.get('scale') is not None:
            values['zoom.scale'].append(float(zm['scale']))
        jp = zp.get('jpeg', {})
        if jp.get('applied'):
            values['jpeg.qf1'].append(float(jp['qf1']))
            if jp.get('qf2') is not None:
                values['jpeg.qf2'].append(float(jp['qf2']))
        fg = flp.get('flare_gate', {})
        if fg.get('applied'):
            fi = flp.get('flare', {})
            if fi.get('intensity') is not None:
                values['flare.intensity'].append(float(fi['intensity']))

        joint_keys = [k for k in applied
                      if k not in ('sensor_noise', 'forward_isp', 'zoom_jpeg')]
        for a in range(len(joint_keys)):
            for b in range(a + 1, len(joint_keys)):
                ka, kb = joint_keys[a], joint_keys[b]
                joint[(ka, kb)] += int(applied[ka] and applied[kb])

    return {'stage_enabled': stage_enabled,
            'stage_changed': stage_changed,
            'switch_applied': switch_applied,
            'switch_reachable': switch_reachable,
            'joint': joint,
            'values': values,
            'n': num_chains}


def declared_intents(cfg):
    """从配置读取「意图」值（不硬编码，改配置即改表）。"""
    fi = cfg['forward_isp']
    d = {}
    d['motion_blur'] = (float(cfg['motion_blur']['prob']), 'motion_blur.prob')
    d['sensor_noise'] = (1.0, '必选阶段')
    d['forward_isp'] = (1.0, '必选阶段')
    d['zoom_jpeg'] = (1.0, '必选阶段')
    cn = cfg['sensor']['chroma_noise']
    cn_note = 'sensor.chroma_noise.prob' + ('' if cn['enable'] else ' (enable=False)')
    d['chroma_noise'] = (float(cn['prob']), cn_note)
    dr = cfg['sensor']['dark_region_noise_boost']
    dr_note = 'sensor.dark_region_noise_boost.prob' + ('' if dr['enable'] else ' (enable=False)')
    d['dark_region_boost'] = (float(dr['prob']), dr_note)
    d['wb_perturbation'] = (float(fi['white_balance']['perturbation_prob']), 'forward_isp.white_balance.perturbation_prob')
    d['ccm_perturbation'] = (float(fi['color_correction']['perturbation_prob']), 'forward_isp.color_correction.perturbation_prob')
    d['vignetting'] = (float(fi['vignetting']['prob']), 'forward_isp.vignetting.prob')
    d['sharpening'] = (float(fi['sharpening']['prob']), 'forward_isp.sharpening.prob')
    d['color_cast'] = (float(fi['color_cast']['prob']), 'forward_isp.color_cast.prob')
    d['zoom'] = (float(cfg['zoom']['prob']), 'zoom.prob')
    severe_note = 'zoom.severe_prob=%s (有模糊时) / severe_prob_when_no_blur=%s' % (cfg['zoom']['severe_prob'], cfg['zoom']['severe_prob_when_no_blur'])
    d['zoom_severe'] = (float(cfg['zoom']['severe_prob']), severe_note)
    d['jpeg'] = (float(cfg['jpeg']['prob']), 'jpeg.prob')
    d['jpeg_double'] = (float(cfg['jpeg']['double_prob']), 'jpeg.double_prob')
    d['flare_attempt'] = (float(cfg['flare']['prob']), 'flare.prob (尝试率)')
    gate = cfg['flare']['gate']
    if gate['type'] == 'highlight':
        gate_note = 'flare.prob x gate(highlight=%s / default=%s)' % (gate.get('highlight_prob'), gate.get('default_prob'))
    else:
        gate_note = 'flare.prob x gate.value=%s' % gate.get('value')
    d['flare_applied'] = (float(cfg['flare']['prob']), gate_note)
    compound = fi.get('compound') or []
    if compound:
        cprob = min(float(e.get('prob', 0.0)) for e in compound)
        d['compound_fired'] = (cprob, 'forward_isp.compound[].prob')
    return d


def scan_config_keys(cfg_path):
    """静态核验：配置里的每个叶子键在代码里有没有消费方。"""
    import yaml
    with open(cfg_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    sources = []
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in ('.venv', '__pycache__', '.git')]
        for fn in files:
            if fn.endswith('.py'):
                p = os.path.join(root, fn)
                try:
                    with open(p, 'r', encoding='utf-8') as f:
                        sources.append((os.path.relpath(p, REPO_ROOT), f.read()))
                except OSError:
                    pass

    def walk(d, prefix=''):
        for k, v in d.items():
            p = (prefix + '.' + str(k)) if prefix else str(k)
            if isinstance(v, dict):
                for item in walk(v, p):
                    yield item
            else:
                yield p, str(k), v

    rows = []
    for full, leaf, value in walk(cfg):
        q = re.escape(leaf)
        cls = '[' + SQ + Q + ']'
        access_re = re.compile(r'\[' + r'\s*' + cls + q + cls + r'\s*\]')
        getter_re = re.compile(r'get\(\s*' + cls + q + cls)
        def_re = re.compile(cls + q + cls + r'\s*:')
        consumers = []
        mentions = []
        for rel, text in sources:
            lines = text.split(NL)
            for i, line in enumerate(lines, 1):
                if leaf not in line:
                    continue
                mentions.append(rel + ':' + str(i))
                if def_re.search(line):
                    continue
                hit = access_re.search(line) or getter_re.search(line)
                if not hit:
                    # 跨行调用: 上一行以 get( 或 [ 结尾
                    prev = lines[i - 2].rstrip() if i >= 2 else ''
                    if prev.endswith('get(') or prev.endswith('['):
                        hit = True
                if hit:
                    consumers.append(rel + ':' + str(i))
        rows.append({'key': full,
                     'value': value if not isinstance(value, (list, dict)) else str(value),
                     'consumers': consumers,
                     'mentions': mentions,
                     'status': '有消费方' if consumers else ('仅出现未消费' if mentions else '全仓无引用')})
    return rows


def pct(x):
    return '-' if x is None else ('%.2f%%' % (x * 100))


def num(x, fmt='%.2f'):
    return '-' if x is None else (fmt % x)

def main():
    ap = argparse.ArgumentParser(description='W-9 合成参数触发率体检')
    ap.add_argument('--config', default='configs/degradation_baseline.yaml')
    ap.add_argument('--manifest', default='smoke/run8/preprocessed/manifest.json')
    ap.add_argument('--num-chains', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out-dir', default='../汇报')
    args = ap.parse_args()

    cfg_path = os.path.abspath(args.config)
    manifest_path = os.path.abspath(args.manifest)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    log('config=' + cfg_path)
    log('manifest=' + manifest_path)
    log('chains=%d seed=%d' % (args.num_chains, args.seed))

    cfg, dataset, names = load_dataset(cfg_path, manifest_path)
    log('样本源 %d 条: %s' % (len(names), ', '.join(names[:5])))
    n_seq = len(dataset.sequences)
    n_cfg = cfg['scheduler']['num_cached_sequences']
    log('调度器: num_cached_sequences=%d -> 实际唯一合法序列 %d 条' % (n_cfg, n_seq))

    stats = collect(dataset, names, args.num_chains, args.seed)
    n = stats['n']
    log('%d 条链跑完' % n)

    intent = declared_intents(cfg)
    stage_rows = []
    for stage in ('motion_blur', 'sensor_noise', 'forward_isp', 'zoom_jpeg', 'flare'):
        dec, note = intent.get(stage, (None, ''))
        if stage == 'flare':
            note = '两级门控: flare.prob 尝试 -> 高光门控 (生效率见 §3 flare_applied)'
        en = stats['stage_enabled'].get(stage, 0) / n
        ch = stats['stage_changed'].get(stage, 0) / n
        dev = (en - dec) * 100 if dec is not None else None
        stage_rows.append({'level': '阶段', 'item': stage, 'declared': dec,
                          'scheduled': en, 'effective': ch, 'dev': dev,
                          'note': note})

    switch_rows = []
    for key in ('chroma_noise', 'dark_region_boost', 'wb_perturbation',
                'ccm_perturbation', 'vignetting', 'sharpening', 'color_cast',
                'zoom', 'zoom_severe', 'jpeg', 'jpeg_double', 'flare_attempt',
                'flare_applied', 'compound_fired'):
        dec, note = intent.get(key, (None, ''))
        reach = stats['switch_reachable'].get(key, 0)
        rate = (stats['switch_applied'].get(key, 0) / reach) if reach else None
        dev = (rate - dec) * 100 if (dec is not None and rate is not None) else None
        switch_rows.append({'level': '子开关', 'item': key, 'declared': dec,
                            'scheduled': rate, 'effective': rate, 'dev': dev,
                            'note': note})

    value_rows = []
    for key in sorted(stats['values'].keys()):
        arr = np.asarray(stats['values'][key], dtype=np.float64)
        if arr.size == 0:
            continue
        stat = ('n=%d mean=%.6g p50=%.6g p5=%.6g p95=%.6g min=%.6g max=%.6g'
               % (arr.size, arr.mean(), np.percentile(arr, 50),
                  np.percentile(arr, 5), np.percentile(arr, 95),
                  arr.min(), arr.max()))
        value_rows.append({'item': key, 'note': stat})

    joint_rows = []
    for (ka, kb), c in sorted(stats['joint'].items(), key=lambda kv: -kv[1]):
        joint_rows.append({'item': ka + ' & ' + kb, 'rate': c / n, 'note': '%d/%d' % (c, n)})

    key_rows = scan_config_keys(cfg_path)

    deviations = []
    for r in stage_rows + switch_rows:
        if r['dev'] is None:
            continue
        if abs(r['dev']) > DEV_THRESHOLD_PP:
            deviations.append(r)

    dead_count = sum(1 for r in key_rows if r['status'] == '全仓无引用')

    csv_path = os.path.join(out_dir, '合成参数触发率体检.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['层级', '项目', '配置意图', '调度触发率', '有效触发率', '偏差(百分点)', '备注/消费方'])
        for r in stage_rows + switch_rows:
            w.writerow([r['level'], r['item'], num(r['declared'], '%.4f'),
                        pct(r['scheduled']), pct(r['effective']),
                        '-' if r['dev'] is None else ('%+.2f' % r['dev']), r['note']])
        for r in value_rows:
            w.writerow(['强度', r['item'], '', '', '', '', r['note']])
        for r in joint_rows:
            w.writerow(['组合', r['item'], '', pct(r['rate']), pct(r['rate']), '', r['note']])
        for r in key_rows:
            loc = '; '.join(r['consumers'][:4]) if r['consumers'] else r['status']
            w.writerow(['配置键', r['key'], str(r['value']), '', '', '', r['status'] + ': ' + loc])
    log('CSV -> ' + csv_path)

    M = []
    A = M.append
    A('# W-9 · 合成参数触发率体检')
    A('')
    A('> 目的：正面回应审计「死配置 / 概率与意图不符」的批评——把「配置写了什么」')
    A('> 变成「实际触发了多少」。')
    A('>')
    A('> 运行：%d 条蒙特卡洛退化链，seed=%d，纯 CPU；遥测来源：' % (n, args.seed))
    A('> ' + BT + 'SceneDegradation(telemetry=True)' + BT + ' 的 ' + BT + 'sample_params["stages"]' + BT + '。')
    A('')
    A('## 1. 结论摘要')
    A('')
    A('- 合成源 **%d** 条 GT（%s），退化链 %d 条；' % (len(names), args.manifest, n))
    A('- 调度器：' + BT + 'num_cached_sequences=%d' % n_cfg + BT + ' → 实际唯一合法序列 **%d** 条' % n_seq)
    A('  （约束链构成全序，随机拓扑排序为空转——审计 P2 已点名，此处给出实测数）')
    A('- 偏差 > %d 个百分点的项：**%d** 个（见 §5）' % (DEV_THRESHOLD_PP, len(deviations)))
    A('- 配置键 **%d** 个，其中全仓无引用（疑似死配置）**%d** 个（见 §6）' % (len(key_rows), dead_count))
    A('')
    A('## 2. 阶段级：声明 vs 调度 vs 有效')
    A('')
    A('| 阶段 | 配置意图 | 调度触发率 | 有效触发率(像素真变) | 偏差(pp) | 意图来源 |')
    A('|---|---|---|---|---|---|')
    for r in stage_rows:
        A('| %s | %s | %s | %s | %s | %s |' % (r['item'], num(r['declared']), pct(r['scheduled']), pct(r['effective']), '-' if r['dev'] is None else ('%+.1f' % r['dev']), r['note']))
    A('')
    A('## 3. 子开关级：声明 vs 实际')
    A('')
    A('| 子开关 | 配置意图 | 实际触发率 | 偏差(pp) | 意图来源 |')
    A('|---|---|---|---|---|')
    for r in switch_rows:
        A('| %s | %s | %s | %s | %s |' % (r['item'], num(r['declared']), pct(r['scheduled']), '-' if r['dev'] is None else ('%+.1f' % r['dev']), r['note']))
    A('')
    A('## 4. 强度分布（实际采样值）')
    A('')
    A('| 参数 | 统计 |')
    A('|---|---|')
    for r in value_rows:
        A('| %s | %s |' % (r['item'], r['note']))
    A('')
    A('## 5. 偏差清单（> %d 个百分点）' % DEV_THRESHOLD_PP)
    A('')
    if deviations:
        A('| 层级 | 项目 | 配置意图 | 实际 | 偏差(pp) | 修正建议 |')
        A('|---|---|---|---|---|---|')
        for r in deviations:
            actual = r['effective'] if r['effective'] is not None else r['scheduled']
            A('| %s | %s | %s | %s | %+.1f | %s |' % (r['level'], r['item'], num(r['declared']), pct(actual), r['dev'], r['note']))
    else:
        A('无偏差超过阈值的项。')
    A('')
    A('## 6. 死配置清单（逐键静态核验）')
    A('')
    A('| 配置键 | 值 | 状态 | 消费方 / 出现位置 |')
    A('|---|---|---|---|')
    for r in key_rows:
        loc = '; '.join(r['consumers'][:3]) if r['consumers'] else ('; '.join(r['mentions'][:3]) if r['mentions'] else '-')
        A('| %s | %s | %s | %s |' % (r['key'], str(r['value']), r['status'], loc))
    A('')
    A('## 7. 两两组合触发率（前 25）')
    A('')
    A('| 组合 | 同时触发率 | 计数 |')
    A('|---|---|---|')
    for r in joint_rows[:25]:
        A('| %s | %s | %s |' % (r['item'], pct(r['rate']), r['note']))
    A('')
    A('## 8. 复现')
    A('')
    A(FENCE)
    A('python tools/audit_trigger_rates.py --num-chains %d --seed %d' % (n, args.seed))
    A(FENCE)
    A('')
    md_path = os.path.join(out_dir, '合成参数触发率体检.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(NL.join(M) + NL)
    log('MD  -> ' + md_path)
    return 0


if __name__ == '__main__':
    sys.exit(main())