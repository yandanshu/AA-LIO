#!/usr/bin/env python3
"""Train a small independent tunnel classifier and export a fixed-shape ONNX model."""
import argparse
import csv
import json
import subprocess
import time
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import yaml


class Samples(Dataset):
    def __init__(self, paths, augment=False, r_max=150.0):
        self.paths = paths
        self.augment = augment
        self.r_max = r_max
        self.log_rmax = float(np.log(1.0 + r_max))

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        with np.load(self.paths[idx]) as item:
            image = item['image'].astype(np.float32).copy()
            label = float(item['label'])
        if image.shape != (2, 32, 256) or not np.isfinite(image).all():
            raise ValueError(f'Invalid image: {self.paths[idx]}')
        if self.augment:
            # Physically-grounded azimuth circular shift + range-scale augmentation
            shift = random.randint(0, image.shape[2] - 1)
            image = np.roll(image, shift, axis=2)
            if random.random() < 0.8:
                scale = random.uniform(0.65, 1.85)
                occ = image[1] > 0.5
                r = np.expm1(image[0][occ] * self.log_rmax)
                r_scaled = np.clip(r * scale, 0.0, self.r_max)
                image[0][occ] = np.log1p(r_scaled) / self.log_rmax
        return torch.from_numpy(image), torch.tensor([label], dtype=torch.float32)


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]; channels=2
        for width in (16,32,48,64):
            layers.extend((nn.Conv2d(channels,width,3,stride=2,padding=1,bias=False),
                           nn.BatchNorm2d(width),nn.ReLU(inplace=True)))
            channels=width
        self.features=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,1))
    def forward(self,x): return torch.sigmoid(self.head(self.features(x)))


@torch.no_grad()
def evaluate(model,loader,device):
    model.eval(); probs=[]; truth=[]
    for x,y in loader:
        probs.extend(model(x.to(device)).cpu().flatten().tolist())
        truth.extend(y.flatten().tolist())
    p=np.asarray(probs); y=np.asarray(truth)
    pred=p>=0.5
    tp=int(np.count_nonzero(pred & (y==1))); fp=int(np.count_nonzero(pred & (y==0)))
    fn=int(np.count_nonzero(~pred & (y==1))); tn=int(np.count_nonzero(~pred & (y==0)))
    loss=float(-np.mean(y*np.log(np.clip(p,1e-7,1))+(1-y)*np.log(np.clip(1-p,1e-7,1))))
    return dict(loss=loss,accuracy=(tp+tn)/len(y),precision=tp/max(1,tp+fp),
                recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn),
                specificity=tn/max(1,tn+fp),balanced_accuracy=.5*(tp/max(1,tp+fn)+tn/max(1,tn+fp)),
                tp=tp,fp=fp,fn=fn,tn=tn)


def validate_export(model,loader,root,workspace):
    import onnx
    path=root/'best.onnx'
    torch.onnx.export(model,torch.zeros(1,2,32,256),str(path),input_names=['images'],output_names=['probability'],opset_version=17,dynamic_axes=None)
    onnx.checker.check_model(onnx.load(str(path)))
    deps=workspace/'.deps/onnxruntime-linux-x64-1.19.2'
    tools=root/'validation';tools.mkdir(exist_ok=True)
    binary=tools/'validate_classifier'
    subprocess.run(['g++','-std=c++17','-O2','-I'+str(deps/'include'),str(Path(__file__).with_name('validate_tunnel_classifier.cpp')),'-L'+str(deps/'lib'),'-Wl,-rpath,'+str(deps/'lib'),'-lonnxruntime','-o',str(binary)],check=True)
    expected=[]
    with (tools/'inputs.f32').open('wb') as f:
        with torch.no_grad():
            for x,_ in loader:
                x.numpy().astype('<f4').tofile(f);expected.extend(model(x).flatten().tolist())
    subprocess.run([str(binary),str(path),str(tools/'inputs.f32'),str(tools/'outputs.f32')],check=True)
    actual=np.fromfile(tools/'outputs.f32',dtype='<f4');expected=np.asarray(expected)
    if actual.shape!=expected.shape or not np.isfinite(actual).all():raise ValueError('Invalid ONNX prediction count or values')
    error=float(np.max(np.abs(actual-expected)))
    if not np.allclose(actual,expected,atol=1e-5,rtol=1e-4):raise ValueError(f'ONNX differs from PyTorch: max error={error}')
    if not np.array_equal(actual>=.5,expected>=.5):raise ValueError('ONNX changes validation classifications at threshold 0.5')
    (tools/'inputs.f32').unlink();(tools/'outputs.f32').unlink()
    result=dict(passed=True,samples=len(actual),max_absolute_error=error,input_shape=[1,2,32,256],output_shape=[1,1],dtype='float32',opset=17)
    (root/'onnx_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=60)
    parser.add_argument('--batch',type=int,default=32)
    parser.add_argument('--device',default='auto')
    parser.add_argument('--dataset-dir',type=Path,default=None)
    parser.add_argument('--export-only',action='store_true')
    args=parser.parse_args()
    if args.epochs<1 or args.batch<1:parser.error('epochs and batch must be positive')
    if args.dataset_dir is not None:
        root = args.dataset_dir
    else:
        cfg = yaml.safe_load((args.workspace/'src/coin_bievr_tunnel/config/params.yaml').read_text())['tunnel_classifier']
        root = Path(cfg['dataset_dir'])
    with (root/'manifest.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    train_rows=[r for r in rows if r['split']=='train'];val_rows=[r for r in rows if r['split']=='val']
    train=[root/r['file'] for r in train_rows];val=[root/r['file'] for r in val_rows]
    if not train or not val:raise ValueError('Training and validation must be nonempty')
    if {r['bag'] for r in train_rows}&{r['bag'] for r in val_rows}:raise ValueError('A sequence appears in both splits')
    counts=np.bincount([int(r['label']) for r in train_rows],minlength=2)
    if len(counts)!=2 or (counts==0).any():raise ValueError('Training requires both classes')
    torch.manual_seed(1);np.random.seed(1);random.seed(1)
    torch.set_num_threads(4)
    device=torch.device('cuda:0' if args.device=='auto' and torch.cuda.is_available() else 'cpu' if args.device=='auto' else args.device)
    print(f'Training device: {device}; train={len(train)} val={len(val)}; class-balanced sampling',flush=True)
    model=Classifier().to(device)
    weights=[1.0/counts[int(r['label'])] for r in train_rows]
    loader=DataLoader(Samples(train,augment=True),batch_size=args.batch,sampler=WeightedRandomSampler(weights,len(train),replacement=True),num_workers=0)
    val_loader=DataLoader(Samples(val,augment=False),batch_size=args.batch,num_workers=0)
    best=float('inf');stale=0;best_epoch=0;completed=0;start=time.monotonic()
    if not args.export_only:
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
        with (root/'training_history.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['epoch','train_loss','val_loss','accuracy','precision','recall','f1'])
            for epoch in range(args.epochs):
                model.train();total=0.0
                for x,y in loader:
                    x,y=x.to(device),y.to(device);p=model(x)
                    loss=nn.functional.binary_cross_entropy(p,y)
                    optimizer.zero_grad();loss.backward();optimizer.step();total+=float(loss)*len(x)
                metrics=evaluate(model,val_loader,device);completed=epoch+1
                writer.writerow([completed,total/len(train)]+[metrics[k] for k in ['loss','accuracy','precision','recall','f1']]);f.flush()
                print(f"epoch {completed:03d} train_loss={total/len(train):.4f} val_loss={metrics['loss']:.4f} val_acc={metrics['accuracy']:.3f} F1={metrics['f1']:.3f}",flush=True)
                if metrics['loss']<best-1e-4:
                    best=metrics['loss'];stale=0;best_epoch=completed
                    torch.save(model.cpu().state_dict(),root/'best.pt');model.to(device)
                else:
                    stale+=1
                    if stale>=12:break
        summary=dict(best_epoch=best_epoch,epochs_completed=completed,max_epochs=args.epochs,batch=args.batch,device=str(device),seed=1,train_samples=len(train),val_samples=len(val),balancing='weighted random sampler, inverse class counts',duration_s=time.monotonic()-start)
        (root/'training_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    model.cpu().load_state_dict(torch.load(root/'best.pt',map_location='cpu'));model.eval()
    metrics=evaluate(model,val_loader,'cpu');(root/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    validation=validate_export(model,val_loader,root,args.workspace)
    print(f"Best model: {root/'best.onnx'}; validation: {metrics}; ONNX check: {validation}",flush=True)
if __name__=='__main__':main()
