"""Validate paired replay and report results. Run from the worktree root."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.sparse.csgraph import connected_components, shortest_path


def verify(baseline, out):
    def manifest(folder):
        return json.loads((folder / "manifest.json").read_bytes())

    old = manifest(baseline)
    geom = json.loads((out / 'geometry.json').read_bytes())
    mapping = loadmat("anatomy/fs_cortex_20k_region_mapping.mat")
    graph = np.zeros((994,994), bool)
    for i, row in enumerate(mapping['nbs'][0]):
        graph[i,row.flatten().astype(int)-1] = True
    paths = shortest_path(graph, directed=False, unweighted=True)
    frames = []
    keys = ['n_sources','snr_db','model','labels']
    cols = ['auprc','map_precision','map_recall','map_symmetric_le_mm','active_regions','prevalence']
    for name in ['control','growth','attenuation']:
        path = out/name
        run = manifest(path)
        for key in ['inputs_sha256','checkpoint_sha256','snr_db','shuffled_seed']:
            assert old[key] == run[key], key
        assert len(run['clips']) == 12 and len(run['cases']) == 18
        for prev,clip,patch in zip(old['clips'],run['clips'],geom['patches']):
            assert all(clip[k]==v for k,v in prev.items() if k!='patch')
            if name != 'control':
                q = clip['patch']
                assert q == patch['patch'] and q[0] == clip['center']
                assert connected_components(graph[np.ix_(q,q)], directed=False,return_labels=False)==1
                assert paths[q[0],q].max()==patch['max_hops']
        for prev,case in zip(old['cases'],run['cases']):
            assert all(case[k]==prev[k] for k in ['sample_id','noise_seed','clip_indices'])
            q = [v for i in case['clip_indices'] for v in run['clips'][i]['patch']]
            assert sorted(q)==case['true_regions'] and len(q)==len(set(q))
        d = pd.read_csv(path/'per_case.csv')
        assert len(d)==576 and d.eeg_sha256.nunique()==72
        assert d.groupby(['sample_id','snr_db']).eeg_sha256.nunique().eq(1).all()
        assert d.groupby('eeg_sha256').size().eq(8).all()
        assert abs(d.realized_snr_db-d.snr_db).max()<.001
        assert np.isfinite(d[cols]).all().all()
        if name=='control':
            pd.testing.assert_frame_equal(d,pd.read_csv(baseline/'per_case.csv'),check_exact=True)
        summary = pd.read_csv(path/'summary.csv').set_index(keys).sort_index()
        assert np.allclose(summary[cols],d.groupby(keys)[cols].mean())
        frames.append(d.assign(variant=name))
    scores=pd.concat(frames)
    table=scores.groupby(['n_sources','variant','model','labels'],sort=False)[cols].mean()
    table.to_csv(out/'comparison.csv')
    print(table.xs('actual',level='labels').round(4).to_string())
    for n in [1,2]:
        actual=scores.query("labels=='actual' and n_sources==@n")
        means=actual.groupby(['sample_id','variant','model']).auprc.mean().unstack(['variant','model'])
        for variant in ['control','growth','attenuation']:
            diff=means[variant,'ViTESI 6L']-means[variant,'Original DeepSIF']
            interval=np.quantile(np.random.default_rng(42).choice(diff,(10000,len(diff))).mean(1),[.025,.975])
            print(n, variant, '6L minus DeepSIF AP', round(diff.mean(),4), interval.round(4))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    verify(args.baseline,args.out)
