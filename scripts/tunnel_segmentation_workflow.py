#!/usr/bin/env python3
"""One command: COCO masks, whole-bag split, YOLO training, ONNX check and deployment."""
import argparse,hashlib,importlib,json,os,re,shutil,sys,tempfile,time
from pathlib import Path
from datetime import datetime,timezone,timedelta
from tunnel_classifier_workflow import run_stage
from prepare_tunnel_segmentation import DEFAULT_ROOT
import yaml

def update_model_path(params,model,run):
    text=params.read_text();lines=text.splitlines(keepends=True)
    in_tunnel=False;in_semantic=False;updated=False
    for index,line in enumerate(lines):
        stripped=line.strip()
        indent=len(line)-len(line.lstrip(' '))
        if stripped and not stripped.startswith('#') and indent==0:
            in_tunnel=(stripped.split(':',1)[0]=='tunnel')
            in_semantic=False
            continue
        if not in_tunnel or not stripped or stripped.startswith('#'):
            continue
        if indent==2:
            in_semantic=(stripped.split(':',1)[0]=='semantic')
            continue
        if in_semantic and indent==4 and stripped.startswith('model_path:'):
            match=re.match(r'^(?P<prefix>\s*model_path:\s*)(?P<value>.*?)(?P<comment>\s+#.*)?(?P<newline>\r?\n)?$',line)
            if match is None or updated:
                raise ValueError('Expected exactly one tunnel.semantic.model_path')
            lines[index]=(match.group('prefix')+json.dumps(str(model))+
                          (match.group('comment') or '')+(match.group('newline') or ''))
            updated=True
    if not updated:raise ValueError('Missing tunnel.semantic.model_path')
    new=''.join(lines)
    config=yaml.safe_load(new)
    try:
        updated_path=config['tunnel']['semantic']['model_path']
    except (TypeError,KeyError) as exc:
        raise ValueError('Updated YAML is missing tunnel.semantic.model_path') from exc
    if updated_path!=str(model):raise ValueError('Updated YAML path verification failed')
    shutil.copy2(params,run/'configs/params_before_model_update.yaml')
    fd,name=tempfile.mkstemp(prefix='.semantic_params_',suffix='.yaml',dir=str(params.parent))
    try:
        with os.fdopen(fd,'w') as f:f.write(new);f.flush();os.fsync(f.fileno())
        shutil.copymode(params,name);os.replace(name,params)
    finally:
        if os.path.exists(name):os.unlink(name)
    (run/'configs/params_after_model_update.yaml').write_text(new)

def write_report(run,report):
    lines=['# Cross-Section Segmentation Training Report','',f"Status: {report['status']}",f"Started: {report['started_at']}",f"Finished: {report['finished_at']}",f"Duration: {report['duration_s']:.1f} s",'Input: occupancy, reflectivity, vertical coordinate, float32 [1,3,128,256].','']
    data=report.get('dataset')
    if data:
        lines+=['## Dataset Split','', 'Validation bags: '+', '.join(data['validation_sequences']), 'All foreground classes merged into target; unoccupied pixels ignored.','', '| Split | Samples | Target Pixels | Background Pixels |','|---|---:|---:|---:|']
        for name,v in data['split_counts'].items():lines.append(f"| {name} | {v['samples']} | {v['target_pixels']} | {v['background_pixels']} |")
        lines+=['','| Bag | Split | Samples | Target Pixels |','|---|---|---:|---:|']
        for v in data['bags']:lines.append(f"| {v['bag']} | {v['split']} | {v['samples']} | {v['target_pixels']} |")
    train=report.get('training')
    if train:
        lines+=['','## Training','',f"Model: {train['model']}; device: {train['device']}; best epoch: {train['best_epoch']}; epochs: {train['epochs_completed']}/{train['max_epochs']}; batch: {train['batch']}",f"Selection criterion: {train['best_criterion']}; training time: {train['duration_s']:.1f} s.",f"Loss: {train['loss']}.",'Preserves native grid resolution and channel order without RGB conversion or image augmentation.']
    metrics=report.get('metrics')
    if metrics:
        lines+=['','## Best Model Validation Results','', 'Evaluated on occupied pixels only; positive = dynamic target (logit > 0).','']
        for key,title in [('target_iou','Target IoU'),('background_iou','Background IoU'),('mean_iou','mIoU'),('accuracy','Pixel accuracy'),('precision','Precision'),('recall','Recall'),('f1','F1')]:lines.append(f"- {title}: {metrics[key]:.6f}")
        lines+=['','| GT / Pred | Background | Target |','|---|---:|---:|',f"| Background | {metrics['tn']} | {metrics['fp']} |",f"| Target | {metrics['fn']} | {metrics['tp']} |"]
    check=report.get('onnx_validation')
    if check:lines+=['','## ONNX Validation','',f"Passed: {check['passed']}; samples: {check['samples']}; PyTorch/ONNX agreement: {check['class_agreement']:.9%}; mismatched pixels: {check['mismatched_pixels']}.",'Output: uint8 [1,128,256]; input images, output output0; opset 17.']
    lines+=['',f"Model path: {run/'weights/best.onnx'}",f"Config updated: {report['params_updated']}; other parameters unchanged."]
    if report.get('error'):lines+=['',f"Failed stage: {report['stage']}",f"Error: {report['error']}"]
    if report.get('sha256'):lines.append('ONNX SHA256: '+report['sha256'])
    text='\n'.join(lines)+'\n';(run/'report.md').write_text(text);(run/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('\n'+text,flush=True);print('Report: '+str(run/'report.md'),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workspace',type=Path,default=Path(__file__).resolve().parent.parent)
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--epochs',type=int,default=200);p.add_argument('--batch',type=int,default=4);p.add_argument('--patience',type=int,default=30);p.add_argument('--lr',type=float,default=.001);p.add_argument('--device',default='auto')
    a=p.parse_args()
    if a.epochs<1 or a.batch<1 or a.patience<1 or not 0<a.lr<float('inf'):p.error('Invalid training arguments')
    for name in ['numpy','PIL','torch','onnx','ultralytics']:importlib.import_module(name)
    if not shutil.which('g++'):raise RuntimeError('g++ required for ONNX Runtime validation')
    deps=a.workspace/'.deps/onnxruntime-linux-x64-1.19.2'
    if not (deps/'include/onnxruntime_cxx_api.h').is_file() or not (deps/'lib/libonnxruntime.so').is_file():raise FileNotFoundError(deps)
    params=a.workspace/'src/coin_bievr_tunnel/config/params.yaml'
    if not params.is_file():raise FileNotFoundError(params)
    run=a.root.resolve()/'runs'/datetime.now(timezone(timedelta(hours=8))).strftime('seg_%Y%m%d_%H%M%S_%f')
    (run/'logs').mkdir(parents=True);(run/'configs').mkdir()
    shutil.copy2(params,run/'configs/params_at_start.yaml')
    start=time.monotonic();report=dict(status='failed',params_updated=False,stage='prepare',started_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),root=str(a.root.resolve()),run_dir=str(run));code=1
    try:
        scripts=a.workspace/'scripts'
        run_stage('prepare',[sys.executable,str(scripts/'prepare_tunnel_segmentation.py'),'--root',str(a.root),'--run-dir',str(run)],run)
        report['stage']='training_export_validation'
        run_stage('training',[sys.executable,str(scripts/'train_tunnel_segmentation.py'),'--workspace',str(a.workspace),'--run-dir',str(run),'--epochs',str(a.epochs),'--batch',str(a.batch),'--patience',str(a.patience),'--lr',str(a.lr),'--device',a.device],run)
        check=json.loads((run/'onnx_validation.json').read_text())
        if check.get('passed') is not True:raise ValueError('ONNX validation failed')
        report['stage']='update_params';model=run/'weights/best.onnx'
        update_model_path(params,model,run)
        report.update(status='success',params_updated=True,stage='complete',sha256=hashlib.sha256(model.read_bytes()).hexdigest());code=0
    except (Exception,KeyboardInterrupt) as error:report['error']=str(error) or 'Interrupted by user'
    finally:
        for key,file in [('dataset','dataset_summary.json'),('training','training_summary.json'),('metrics','metrics.json'),('onnx_validation','onnx_validation.json')]:
            if (run/file).is_file():report[key]=json.loads((run/file).read_text())
        report.update(finished_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),duration_s=time.monotonic()-start);write_report(run,report)
    return code
if __name__=='__main__':raise SystemExit(main())
