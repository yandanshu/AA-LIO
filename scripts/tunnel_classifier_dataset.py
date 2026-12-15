#!/usr/bin/env python3
"""Interval-sampled raw LiDAR range images, labelled by manual CSV profiles."""
import argparse
import csv
import json
import math
import shutil
from pathlib import Path
from collections import Counter
import numpy as np
import rosbag
import ros_numpy
import yaml

H,W=32,256
LO,HI=-np.pi/6,np.pi/6
DEFAULT_OUT=Path('./data/tunnel_classification')
from tunnel_dataset_splits import VALIDATION_SEQUENCES, split_for


def sample_times(duration,interval):
    for i in range(int(math.floor(duration/interval))+1): yield i*interval

def label_at(t,intervals,margin):
    if margin and any(abs(t-a)<margin or abs(t-b)<margin for a,b in intervals):return None
    return int(any(a<=t<b for a,b in intervals))

def load_profiles(path):
    result={}
    with Path(path).open(newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=['sequence','start(s)','end(s)']:raise ValueError(f'Invalid CSV header: {path}')
        for row in reader:
            a,b=float(row['start(s)']),float(row['end(s)'])
            if not (math.isfinite(a) and math.isfinite(b) and 0<=a<b):raise ValueError(f'Invalid interval: {row}')
            result.setdefault(row['sequence'].lower(),[]).append((a,b))
    for seq,spans in result.items():
        spans.sort()
        if any(a<prev_b for (_,prev_b),(a,_) in zip(spans,spans[1:])):raise ValueError(f'Overlapping intervals: {seq}')
    return result

def entries(data_root,config):
    paths={'GEODE':data_root/'GEODE/sensor_data/Urban_tunnel', 'HK':data_root/'HK_MEMS/bag'}
    for dataset,base in paths.items():
        profiles=load_profiles(base/'tunnel_profile.txt')
        expected={'01','02','03'} if dataset=='GEODE' else {'at1','ct1','ct2','ct3','et1','et2','et3','et4','ht1','ht2','ht3','wt1','wt2','wt3'}
        if set(profiles)!=expected:raise ValueError(f'{dataset} profile sequences differ: missing={expected-set(profiles)}, extra={set(profiles)-expected}')
        sensor='alpha_raw' if dataset=='GEODE' else 'hk_mems_m1'
        sc=yaml.safe_load((config/'sensor_configs'/f'{sensor}.yaml').read_text())
        for seq,spans in sorted(profiles.items()):
            candidates=list((base/'raw').glob(f'Urban_Tunnel{seq}_normalized.bag' if dataset=='GEODE' else seq.upper()+'_*_compressed.bag'))
            if len(candidates)!=1:raise ValueError(f'{dataset}/{seq}: expected one raw bag, found {candidates}')
            yield dict(name=f'{dataset}_{seq}',path=candidates[0],intervals=spans,sensor=sc,split=split_for(f'{dataset}_{seq}'))
def project(msg,min_range,max_range):
    cloud=ros_numpy.point_cloud2.pointcloud2_to_array(msg)
    xyz=np.stack((cloud['x'],cloud['y'],cloud['z']),axis=-1).reshape(-1,3).astype(np.float64)
    xyz=xyz[np.isfinite(xyz).all(axis=1)]
    r=np.linalg.norm(xyz,axis=1)
    el=np.arctan2(xyz[:,2],np.hypot(xyz[:,0],xyz[:,1]))
    keep=(r>=min_range)&(r<=max_range)&(el>=LO)&(el<HI)
    xyz,r,el=xyz[keep],r[keep],el[keep]
    image=np.zeros((2,H,W),dtype=np.float32)
    if len(r)==0: return image
    col=np.minimum(W-1,((np.arctan2(xyz[:,1],xyz[:,0])+np.pi)*W/(2*np.pi)).astype(int))
    row=np.minimum(H-1,((HI-el)*H/(HI-LO)).astype(int))
    near=np.full(H*W,np.inf)
    np.minimum.at(near,row*W+col,r)
    valid=np.isfinite(near)
    image[0].flat[valid]=np.log1p(near[valid])/np.log1p(max_range)
    image[1].flat[valid]=1.0
    return image

def collect(args):
    if not math.isfinite(args.interval_s) or args.interval_s<=0:raise ValueError('interval-s must be positive and finite')
    if not math.isfinite(args.margin_s) or args.margin_s<0:raise ValueError('margin-s must be nonnegative and finite')
    out=args.output_dir
    if (out/'manifest.csv').exists() or (out/'train').exists() or (out/'val').exists():raise FileExistsError(f'Dataset already exists: {out}')
    config=args.workspace/'src/COIN-BIEVR_tunnel/config'
    source_entries=list(entries(args.data_root,config))
    plans=[]
    for e in source_entries:
        with rosbag.Bag(str(e['path'])) as bag:
            origin=bag.get_start_time();duration=bag.get_end_time()-origin
            if e['sensor']['topics']['pointcloud'] not in bag.get_type_and_topic_info().topics:raise ValueError(f"Missing pointcloud topic: {e['name']}")
        if any(b>duration+0.5 for a,b in e['intervals']):raise ValueError(f"Profile exceeds bag duration: {e['name']}")
        targets=[t for t in sample_times(duration,args.interval_s) if label_at(t,e['intervals'],args.margin_s) is not None]
        counts=Counter(label_at(t,e['intervals'],args.margin_s) for t in targets)
        print(f"Plan {e['name']} {e['split']}: outside={counts[0]} inside={counts[1]}",flush=True)
        plans.append((e,origin,targets))
    (out/'configs').mkdir(parents=True,exist_ok=True)
    for dataset,base in [('GEODE',args.data_root/'GEODE/sensor_data/Urban_tunnel'),('HK',args.data_root/'HK_MEMS/bag')]:
        shutil.copyfile(base/'tunnel_profile.txt',out/'configs'/f'{dataset}_tunnel_profile.txt')
    projection=dict(shape=[2,H,W],channels=['log_normalized_range','occupancy'],elevation_deg=[-30,30],pixel_reduction='nearest_range',time_origin='bag record start',interval_s=args.interval_s,margin_s=args.margin_s,bag_variant='raw',validation_sequences=sorted(VALIDATION_SEQUENCES))
    (out/'configs/sampling.json').write_text(json.dumps(projection,indent=2)+'\n')
    for e in source_entries:
        (out/'configs'/f"{e['name']}_sensor.yaml").write_text(yaml.safe_dump(e['sensor'],sort_keys=False))
    counts=Counter();bag_stats=[];missing=0;boundary_skipped=0
    with (out/'manifest.csv').open('w',newline='') as f, (out/'missing.csv').open('w',newline='') as mf:
        writer=csv.writer(f);writer.writerow(('bag','split','label','target_s','actual_s','file'))
        miss=csv.writer(mf);miss.writerow(('bag','target_s','actual_s','reason'))
        for e,origin,targets in plans:
            cursor=0;saved=Counter();sc=e['sensor'];rmin=sc['lidar']['min_range_m'];rmax=sc['lidar']['max_range_m']
            if not targets:continue
            with rosbag.Bag(str(e['path'])) as bag:
                for _,raw,stamp in bag.read_messages(topics=[sc['topics']['pointcloud']],raw=True):
                    relative=stamp.to_sec()-origin
                    while cursor<len(targets) and relative-targets[cursor]>.5:
                        miss.writerow((e['name'],targets[cursor],relative,'no_scan_within_0.5s'));missing+=1;cursor+=1
                    if cursor==len(targets):break
                    target=targets[cursor]
                    if relative<target:continue
                    cursor+=1
                    label=label_at(relative,e['intervals'],args.margin_s)
                    if label is None:
                        miss.writerow((e['name'],target,relative,'boundary_margin'));boundary_skipped+=1;continue
                    msg=raw[-1]();msg.deserialize(raw[1])
                    dest=out/e['split']/f"{e['name']}_t{round(target*1e6):012d}.npz";dest.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(dest,image=project(msg,rmin,rmax),label=np.uint8(label))
                    writer.writerow((e['name'],e['split'],label,target,relative,str(dest.relative_to(out))))
                    saved[label]+=1;counts[(e['split'],label)]+=1
                for target in targets[cursor:]:miss.writerow((e['name'],target,'','no_scan_at_end'));missing+=1
            f.flush();mf.flush()
            item=dict(bag=e['name'],path=str(e['path']),bag_start_time_s=origin,split=e['split'],outside=saved[0],inside=saved[1]);bag_stats.append(item)
            print(f"Saved {e['name']}: outside={saved[0]} inside={saved[1]}",flush=True)
    summary=dict(total=sum(counts.values()),split_counts={split:{'outside':counts[(split,0)],'inside':counts[(split,1)]} for split in ['train','val']},bags=bag_stats,missing=missing,boundary_skipped=boundary_skipped,**projection)
    (out/'dataset_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if any(counts[(s,l)]==0 for s in ['train','val'] for l in [0,1]):raise ValueError('Both classes must occur in train and validation; reduce interval-s')
    print(f"Saved {summary['total']} samples to {out}",flush=True)
    return summary

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--interval-s',type=float,required=True)
    p.add_argument('--margin-s',type=float,default=3.0)
    p.add_argument('--output-dir',type=Path,default=DEFAULT_OUT)
    p.add_argument('--data-root',type=Path,default=Path('./data'))
    collect(p.parse_args())
if __name__=='__main__':main()
