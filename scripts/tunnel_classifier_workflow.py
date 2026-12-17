#!/usr/bin/env python3
"""Collect, train, validate and deploy the classifier; emit a final report."""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import yaml

DEFAULT_OUT=Path('./data/tunnel_classification')

def update_model_path(params,model,out):
    text=params.read_text()
    match=re.search(r'^tunnel_classifier:\s*(?:#[^\n]*)?\n(?P<body>(?:[ \t]+[^\n]*\n|\n)*)',text,re.M)
    if not match:raise ValueError('Missing tunnel_classifier section')
    body=match.group('body')
    updated,count=re.subn(r'^(  model_path:)[^\n]*',lambda m:m.group(1)+' '+json.dumps(str(model)),body,flags=re.M)
    if count!=1:raise ValueError('Expected exactly one classifier model_path')
    new=text[:match.start('body')]+updated+text[match.end('body'):]
    if yaml.safe_load(new)['tunnel_classifier']['model_path']!=str(model):raise ValueError('Model path edit verification failed')
    shutil.copy2(params,out/'configs/params_before_model_update.yaml')
    fd,name=tempfile.mkstemp(prefix='.classifier_params_',suffix='.yaml',dir=str(params.parent))
    try:
        with os.fdopen(fd,'w') as f:f.write(new);f.flush();os.fsync(f.fileno())
        shutil.copymode(params,name);os.replace(name,params)
    finally:
        if os.path.exists(name):os.unlink(name)
    (out/'configs/params_after_model_update.yaml').write_text(new)

def run_stage(name,command,out):
    print(f'\n=== {name} ===',flush=True)
    with (out/'logs'/f'{name}.log').open('w') as log:
        process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        try:
            for line in process.stdout:
                print(line,end='',flush=True);log.write(line)
            code=process.wait()
        except BaseException:
            process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            raise
        if code:raise RuntimeError(f'{name} failed (exit {code}); see {out}/logs/{name}.log')

def write_report(out,report):
    lines=['# Tunnel Classifier Training Report','',f"Status: {report['status']}",f"Started: {report['started_at']}",f"Finished: {report['finished_at']}",f"Duration: {report['duration_s']:.1f} s",f"Sampling interval: {report['interval_s']} s; boundary margin: +/-{report['margin_s']} s",'']
    dataset=report.get('dataset')
    if dataset:
        lines+=['## Dataset','',f"Total samples: {dataset['total']}; missing: {dataset['missing']}; skipped near boundary: {dataset['boundary_skipped']}",'','| Split | Outside | Inside |','|---|---:|---:|']
        for split,c in dataset['split_counts'].items():lines.append(f"| {split} | {c['outside']} | {c['inside']} |")
        lines+=['','| Sequence | Split | Outside | Inside |','|---|---|---:|---:|']
        for b in dataset['bags']:lines.append(f"| {b['bag']} | {b['split']} | {b['outside']} | {b['inside']} |")
    training=report.get('training')
    if training:
        lines+=['','## Training','',f"Device: {training['device']}; best epoch: {training['best_epoch']}; epochs: {training['epochs_completed']}/{training['max_epochs']}; batch: {training['batch']}",f"Training time: {training['duration_s']:.1f} s; class balance: inverse-frequency weighted sampling."]
    metrics=report.get('metrics')
    if metrics:
        lines+=['','## Validation Results (threshold 0.5, positive = inside tunnel)','']
        for key,title in [('loss','BCE loss'),('accuracy','Accuracy'),('balanced_accuracy','Balanced accuracy'),('precision','Precision'),('recall','Recall'),('f1','F1'),('specificity','Specificity')]:lines.append(f"- {title}: {metrics[key]:.6f}")
        lines+=['','Confusion matrix (rows = ground truth, cols = prediction):','', '| | Pred Outside | Pred Inside |','|---|---:|---:|',f"| GT Outside | {metrics['tn']} | {metrics['fp']} |",f"| GT Inside | {metrics['fn']} | {metrics['tp']} |"]
    validation=report.get('onnx_validation')
    if validation:lines+=['','## ONNX Validation','',f"Passed: {validation['passed']}; samples: {validation['samples']}; max abs diff: {validation['max_absolute_error']:.9g}",'Input: float32 [1,2,32,256]; output: float32 [1,1]; opset 17.']
    lines+=['',f"Model: {out/'best.onnx'}",f"Config updated: {report.get('params_updated',False)}"]
    if report.get('error'):lines+=['',f"Failed stage: {report['stage']}",f"Error: {report['error']}"]
    if report.get('model_sha256'):lines.append('Model SHA256: '+report['model_sha256'])
    text='\n'.join(lines)+'\n';(out/'report.md').write_text(text);(out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('\n'+text,flush=True);print(f"Report: {out/'report.md'}",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workspace',type=Path,default=Path(__file__).resolve().parent.parent)
    p.add_argument('--interval-s',type=float)
    p.add_argument('--margin-s',type=float,default=3)
    p.add_argument('--output-dir',type=Path,default=DEFAULT_OUT)
    p.add_argument('--data-root',type=Path,default=Path('./data'))
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--device',default='auto')
    args=p.parse_args()
    if args.interval_s is None:
        try:args.interval_s=float(input('Sampling interval n (seconds, default 3): ').strip() or '3')
        except (ValueError,EOFError):p.error('Please enter a valid positive number of seconds')
    if not math.isfinite(args.interval_s) or args.interval_s<=0:p.error('interval-s must be positive and finite')
    if not math.isfinite(args.margin_s) or args.margin_s<0:p.error('margin-s must be nonnegative and finite')
    if args.epochs<1 or args.batch<1:p.error('epochs and batch must be positive')
    for module in ['rosbag','ros_numpy','numpy','torch','onnx','yaml']:importlib.import_module(module)
    if not shutil.which('g++'):raise RuntimeError('g++ is required for ONNX Runtime verification')
    deps=args.workspace/'.deps/onnxruntime-linux-x64-1.19.2'
    if not (deps/'lib/libonnxruntime.so').is_file() or not (deps/'include/onnxruntime_cxx_api.h').is_file():raise FileNotFoundError(f'Missing ONNX Runtime: {deps}')
    params=args.workspace/'src/COIN-BIEVR_tunnel/config/params.yaml'
    if not params.is_file():raise FileNotFoundError(params)
    out=args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError(f'Output directory is not empty: {out}')
    (out/'logs').mkdir(parents=True,exist_ok=True);(out/'configs').mkdir(exist_ok=True)
    shutil.copy2(params,out/'configs/params_at_start.yaml')
    start=time.monotonic();report=dict(status='failed',started_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),interval_s=args.interval_s,margin_s=args.margin_s,params_updated=False,stage='collection')
    result=1
    try:
        scripts=args.workspace/'scripts'
        run_stage('collection',[sys.executable,str(scripts/'tunnel_classifier_dataset.py'),'--workspace',str(args.workspace),'--interval-s',str(args.interval_s),'--margin-s',str(args.margin_s),'--output-dir',str(out),'--data-root',str(args.data_root)],out)
        report['stage']='training_export_validation'
        run_stage('training',[sys.executable,str(scripts/'train_tunnel_classifier.py'),'--workspace',str(args.workspace),'--dataset-dir',str(out),'--epochs',str(args.epochs),'--batch',str(args.batch),'--device',args.device],out)
        validation=json.loads((out/'onnx_validation.json').read_text())
        if validation.get('passed') is not True:raise ValueError('ONNX verification did not pass')
        report['stage']='update_params'
        update_model_path(params,out/'best.onnx',out)
        report.update(status='success',params_updated=True,model_sha256=hashlib.sha256((out/'best.onnx').read_bytes()).hexdigest(),stage='complete');result=0
    except (Exception,KeyboardInterrupt) as error:
        report['error']=str(error) or 'Interrupted by user'
    finally:
        for name,file in [('dataset','dataset_summary.json'),('training','training_summary.json'),('metrics','metrics.json'),('onnx_validation','onnx_validation.json')]:
            if (out/file).is_file():report[name]=json.loads((out/file).read_text())
        report.update(finished_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),duration_s=time.monotonic()-start)
        write_report(out,report)
    return result
if __name__=='__main__':raise SystemExit(main())
