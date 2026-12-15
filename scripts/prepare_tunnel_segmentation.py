#!/usr/bin/env python3
"""COCO annotations on 1024x512 previews -> native 256x128 semantic masks."""
import argparse,csv,json,re,shutil
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image,ImageDraw
import yaml
from tunnel_dataset_splits import VALIDATION_SEQUENCES,ALL_SEQUENCES,split_for

H,W,SCALE=128,256,4
DEFAULT_ROOT=Path('./data/tunnel_segmentation')
STEM=re.compile(r'^(?P<bag>.+)_t\d+$')

def read_channels(path):
    with Image.open(path) as im:
        if im.n_frames!=3:raise ValueError(f'{path}: expected 3 TIFF pages')
        pages=[]
        for c in range(3):im.seek(c);pages.append(np.array(im))
    image=np.stack(pages)
    if image.shape!=(3,H,W) or image.dtype!=np.uint8:raise ValueError(f'{path}: expected uint8 [3,128,256]')
    if not np.isin(image[0],[0,255]).all():raise ValueError(f'{path}: occupancy must be 0/255')
    return image

def make_mask(channels,annotations):
    polygon=np.zeros((H*SCALE,W*SCALE),dtype=bool)
    canvas=Image.new('1',(W*SCALE,H*SCALE),0);draw=ImageDraw.Draw(canvas)
    for a in annotations:
        segments=a.get('segmentation')
        if isinstance(segments,dict):
            from pycocotools import mask as coco_mask
            rle=segments
            if isinstance(rle.get('counts'),list):rle=coco_mask.frPyObjects(rle,H*SCALE,W*SCALE)
            decoded=coco_mask.decode(rle)
            if decoded.ndim==3:decoded=decoded.any(axis=2)
            if decoded.shape!=(H*SCALE,W*SCALE):raise ValueError('Invalid RLE shape')
            polygon|=decoded.astype(bool)
        elif isinstance(segments,list):
            if not segments:
                try:
                    bbox=np.asarray(a.get('bbox'),dtype=np.float64)
                except (TypeError,ValueError):
                    raise ValueError(f"Invalid bbox for empty segmentation: {a.get('id')}")
                if bbox.shape!=(4,) or not np.isfinite(bbox).all():
                    raise ValueError(f"Invalid bbox for empty segmentation: {a.get('id')}")
                x,y,width,height=bbox
                if width<=0 or height<=0 or x<0 or y<0 or x+width>W*SCALE or y+height>H*SCALE:
                    raise ValueError(f"BBox outside preview dimensions: {a.get('id')}")
                # COCO rectangle-only annotations have a bbox but no polygon mask.
                # Convert the box to a four-corner polygon for the same rasterization path.
                box_polygon=[[x,y,x+width,y,x+width,y+height,x,y+height]]
            else:
                box_polygon=segments
            for vertices in box_polygon:
                v=np.asarray(vertices,dtype=float)
                if v.ndim!=1 or v.size<6 or v.size%2 or not np.isfinite(v).all():raise ValueError(f"Invalid polygon: {a.get('id')}")
                xy=v.reshape(-1,2)
                if (xy<0).any() or (xy[:,0]>W*SCALE).any() or (xy[:,1]>H*SCALE).any():raise ValueError('Polygon outside preview dimensions')
                draw.polygon([tuple(p) for p in xy],fill=1)
        else:raise ValueError('Annotation has no valid segmentation; export COCO polygons or RLE')
    polygon|=np.asarray(canvas,dtype=bool)
    small=polygon.reshape(H,SCALE,W,SCALE).any(axis=(1,3))
    occupied=channels[0]==255
    result=np.full((H,W),255,dtype=np.uint8);result[occupied]=0;result[occupied&small]=1
    return result

def load_annotations(root):
    files=sorted((root/'annotations').rglob('*.json'))
    records={};categories=set()
    for p in files:
        data=json.loads(p.read_text())
        if not isinstance(data.get('images'),list) or not isinstance(data.get('annotations'),list):raise ValueError(f'{p}: not a COCO instance annotation JSON')
        images={i['id']:i for i in data['images']}
        if len(images)!=len(data['images']):raise ValueError(f'{p}: duplicate image IDs')
        category_ids={c['id'] for c in data.get('categories',[])};categories.update(c['name'] for c in data.get('categories',[]))
        annotations=defaultdict(list);seen_ids=set()
        for a in data['annotations']:
            if a['id'] in seen_ids:raise ValueError(f'{p}: duplicate annotation ID')
            seen_ids.add(a['id'])
            if a['image_id'] not in images:raise ValueError(f'{p}: unknown image_id')
            if a['category_id'] not in category_ids:raise ValueError(f'{p}: unknown category_id')
            annotations[a['image_id']].append(a)
        for iid,image in images.items():
            name=Path(image['file_name'].replace('\\','/')).name
            if (image['width'],image['height'])!=(W*SCALE,H*SCALE) or not name.endswith('_1024x512.png'):raise ValueError(f'{p}: {name} must be a 1024x512 annotation preview')
            stem=name[:-len('_1024x512.png')]
            if stem in records:raise ValueError(f'Duplicate annotation image across JSON exports: {stem}')
            records[stem]=(name,annotations[iid]) # Explicit image record with no objects is a valid negative sample.
    return records,files,sorted(categories)

def prepare(root,run):
    root=root.resolve();run=run.resolve()
    records,files,categories=load_annotations(root)
    image_paths={p.stem:p for p in (root/'images').glob('*.tiff')}
    extra=set(records)-set(image_paths)
    if extra:raise ValueError(f'{len(extra)} annotation records have no corresponding TIFF')
    if not image_paths:raise ValueError('No TIFF images')
    # Missing annotation records mean no object, exactly like an empty annotation list.
    for stem in image_paths:
        records.setdefault(stem,(stem+'_1024x512.png',[]))
    for folder in ['masks','masks_vis','configs/annotations']:(run/folder).mkdir(parents=True,exist_ok=True)
    for p in files:
        dest=run/'configs/annotations'/p.relative_to(root/'annotations');dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    stats={};rows=[];split_paths={'train':[],'val':[]}
    for stem,(preview_name,annotations) in sorted(records.items()):
        match=STEM.fullmatch(stem)
        if not match or match['bag'] not in ALL_SEQUENCES:raise ValueError('Unknown sample bag: '+stem)
        bag=match['bag'];split=split_for(bag);channels=read_channels(image_paths[stem])
        occupied=channels[0]==255
        # C++ preview is RGB=(intensity, y, occupancy), with empty cells black.
        expected=channels[[1,2,0]].transpose(1,2,0)*occupied[...,None]
        expected=np.repeat(np.repeat(expected,SCALE,axis=0),SCALE,axis=1)
        with Image.open(root/'annotations/images_for_anno'/preview_name) as im:preview=np.array(im.convert('RGB'))
        if not np.array_equal(preview,expected):raise ValueError('Preview/TIFF mismatch: '+stem)
        mask=make_mask(channels,annotations);positive=int((mask==1).sum());negative=int((mask==0).sum());ignored=int((mask==255).sum())
        if positive+negative==0:raise ValueError('No occupied cells: '+stem)
        mask_path=run/'masks'/f'{stem}.png';Image.fromarray(mask).save(mask_path)
        Image.fromarray(np.where(mask==255,127,mask*255).astype(np.uint8)).save(run/'masks_vis'/f'{stem}.png')
        image_path=image_paths[stem].resolve();split_paths[split].append(str(image_path))
        rows.append(dict(bag=bag,split=split,image=str(image_path),mask=str(mask_path),target_pixels=positive,background_pixels=negative,ignored_pixels=ignored))
        item=stats.setdefault(bag,dict(bag=bag,split=split,samples=0,target_pixels=0,background_pixels=0,ignored_pixels=0))
        for key,val in [('samples',1),('target_pixels',positive),('background_pixels',negative),('ignored_pixels',ignored)]:item[key]+=val
    counts={}
    for split in ['train','val']:
        subset=[r for r in rows if r['split']==split]
        counts[split]=dict(samples=len(subset),target_pixels=sum(r['target_pixels'] for r in subset),background_pixels=sum(r['background_pixels'] for r in subset))
        if not counts[split]['samples'] or not counts[split]['target_pixels'] or not counts[split]['background_pixels']:raise ValueError(f'{split} must have samples and both target/background occupied pixels')
        (run/f'{split}.txt').write_text('\n'.join(split_paths[split])+'\n')
    with (run/'manifest.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    data=dict(path=str(root),train=str(run/'train.txt'),val=str(run/'val.txt'),masks_dir=str(run/'masks'),channels=3,names={0:'target'})
    (run/'tunnel_semantic.yaml').write_text(yaml.safe_dump(data,sort_keys=False))
    summary=dict(total=len(rows),split_counts=counts,bags=list(stats.values()),validation_sequences=sorted(VALIDATION_SEQUENCES),categories_merged_as_target=categories,input_shape=[3,H,W],channels=['occupancy','intensity','y'],mask_labels={'background':0,'target':1,'ignore_unoccupied':255},annotation_jsons=[str(p) for p in files])
    (run/'dataset_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for bag in summary['bags']:print(f"{bag['bag']} {bag['split']}: samples={bag['samples']} target_pixels={bag['target_pixels']}",flush=True)
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=DEFAULT_ROOT);p.add_argument('--run-dir',type=Path,required=True);args=p.parse_args();prepare(args.root,args.run_dir)
if __name__=='__main__':main()
