#!/usr/bin/env python3
"""Train the local YOLO26n-sem architecture at its native physical grid size."""
import argparse,copy,csv,json,random,subprocess,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader,Dataset
from prepare_tunnel_segmentation import read_channels,H,W

class Samples(Dataset):
    def __init__(self,rows):self.rows=rows
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        r=self.rows[index];image=read_channels(r['image']).astype(np.float32)/255
        with Image.open(r['mask']) as im:mask=np.array(im,dtype=np.uint8)
        if mask.shape!=(H,W) or not np.isin(mask,[0,1,255]).all():raise ValueError('Invalid mask: '+r['mask'])
        return torch.from_numpy(image),torch.from_numpy(mask.astype(np.int64))

def logits_at_native(model,x):
    p=model(x)
    if isinstance(p,tuple):p=p[0]
    return nn.functional.interpolate(p,size=(H,W),mode='bilinear',align_corners=False)

def metric_counts(tp,fp,fn,tn):
    iou_target=tp/max(1,tp+fp+fn);iou_background=tn/max(1,tn+fp+fn)
    return dict(tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),target_iou=iou_target,background_iou=iou_background,mean_iou=(iou_target+iou_background)/2,accuracy=(tp+tn)/max(1,tp+fp+fn+tn),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn))

@torch.no_grad()
def evaluate(model,loader,device):
    model.eval();tp=fp=fn=tn=0
    for x,y in loader:
        p=logits_at_native(model,x.to(device)).squeeze(1).cpu()>0
        valid=y!=255;truth=y==1
        tp+=int((p&truth&valid).sum());fp+=int((p&~truth&valid).sum());fn+=int((~p&truth&valid).sum());tn+=int((~p&~truth&valid).sum())
    return metric_counts(tp,fp,fn,tn)

def export_validate(model,loader,run,workspace):
    import onnx
    export_model=copy.deepcopy(model).cpu().eval();head=export_model.model[-1];head.export=True;head.format='onnx'
    path=run/'weights/best.onnx'
    torch.onnx.export(export_model,torch.zeros(1,3,H,W),str(path),input_names=['images'],output_names=['output0'],opset_version=17,dynamic_axes=None)
    onnx.checker.check_model(onnx.load(str(path)))
    tools=run/'validation';tools.mkdir(exist_ok=True)
    deps=workspace/'.deps/onnxruntime-linux-x64-1.19.2';binary=tools/'validate_segmentation'
    subprocess.run(['g++','-std=c++17','-O2','-I'+str(deps/'include'),str(Path(__file__).with_name('validate_tunnel_segmentation.cpp')),'-L'+str(deps/'lib'),'-Wl,-rpath,'+str(deps/'lib'),'-lonnxruntime','-o',str(binary)],check=True)
    expected=[];truth=[]
    with (tools/'input.f32').open('wb') as stream,torch.no_grad():
        for x,y in loader:
            x.numpy().astype('<f4').tofile(stream);expected.append((logits_at_native(model,x).squeeze(1)>0).numpy().astype(np.uint8));truth.append(y.numpy())
    expected=np.concatenate(expected);truth=np.concatenate(truth)
    subprocess.run([str(binary),str(path),str(tools/'input.f32'),str(tools/'output.u8')],check=True)
    actual=np.fromfile(tools/'output.u8',dtype=np.uint8)
    if actual.size!=expected.size:raise ValueError('Wrong ONNX output count')
    actual=actual.reshape(expected.shape);mismatches=int(np.count_nonzero(actual!=expected));agreement=1-mismatches/expected.size
    if agreement<.99999:raise ValueError(f'ONNX/PyTorch class-map agreement too low: {agreement:.9f}')
    valid=truth!=255;positive=truth==1;prediction=actual==1
    metrics=metric_counts(int((prediction&positive&valid).sum()),int((prediction&~positive&valid).sum()),int((~prediction&positive&valid).sum()),int((~prediction&~positive&valid).sum()))
    result=dict(passed=True,samples=len(actual),class_agreement=agreement,mismatched_pixels=mismatches,required_agreement=.99999,input_shape=[1,3,H,W],output_shape=[1,H,W],input_dtype='float32',output_dtype='uint8',input_name='images',output_name='output0',opset=17,onnx_metrics=metrics)
    (run/'onnx_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    (tools/'input.f32').unlink();(tools/'output.u8').unlink()
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=200);p.add_argument('--batch',type=int,default=4);p.add_argument('--patience',type=int,default=30);p.add_argument('--lr',type=float,default=.001);p.add_argument('--device',default='auto');p.add_argument('--export-only',action='store_true');a=p.parse_args()
    if a.epochs<1 or a.batch<1 or a.patience<1 or not np.isfinite(a.lr) or a.lr<=0:p.error('Invalid training parameters')
    run=a.run_dir.resolve()
    with (run/'manifest.csv').open() as f:rows=list(csv.DictReader(f))
    training=[r for r in rows if r['split']=='train'];validation=[r for r in rows if r['split']=='val']
    if not training or not validation or {r['bag'] for r in training}&{r['bag'] for r in validation}:raise ValueError('Invalid whole-bag split')
    loader=DataLoader(Samples(training),batch_size=a.batch,shuffle=True,num_workers=0);val_loader=DataLoader(Samples(validation),batch_size=a.batch,num_workers=0)
    torch.set_num_threads(4);torch.manual_seed(1);np.random.seed(1);random.seed(1)
    device=torch.device('cuda:0' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device)
    (run/'weights').mkdir(exist_ok=True);best_path=run/'weights/best.pt';start=time.monotonic()
    if a.export_only:
        model=torch.load(best_path,map_location='cpu')['model'].float().eval()
    else:
        from ultralytics.nn.tasks import SemanticSegmentationModel
        model=SemanticSegmentationModel('yolo26n-sem.yaml',ch=3,nc=1,verbose=False)
        model.args=dict(task='semantic',data=str(run/'tunnel_semantic.yaml'),imgsz=256);model.names={0:'target'};model.to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
        best=-1.;best_epoch=0;stale=0;completed=0
        print(f'Device={device}; YOLO26n-sem; native [3,128,256]; no RGB conversion, resize or image augmentation; epochs={a.epochs} batch={a.batch}',flush=True)
        with (run/'training_history.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['epoch','train_loss','target_iou','mean_iou','precision','recall','f1'])
            for epoch in range(a.epochs):
                model.train();total=0
                for x,y in loader:
                    x=x.to(device);y=y.to(device)
                    # Use Ultralytics' original BCE + Dice + auxiliary semantic loss.
                    loss,_=model.loss({'img':x,'semantic_mask':y});loss=loss/x.shape[0]
                    optimizer.zero_grad();loss.backward();optimizer.step();total+=float(loss)*len(x)
                metrics=evaluate(model,val_loader,device);completed=epoch+1
                writer.writerow([completed,total/len(training)]+[metrics[k] for k in ['target_iou','mean_iou','precision','recall','f1']]);f.flush()
                print(f"epoch {completed:03d} loss={total/len(training):.5f} target_IoU={metrics['target_iou']:.5f} mIoU={metrics['mean_iou']:.5f} F1={metrics['f1']:.5f}",flush=True)
                if metrics['target_iou']>best+1e-6:
                    best=metrics['target_iou'];best_epoch=completed;stale=0
                    saved=copy.deepcopy(model).cpu().eval()
                    torch.save(dict(model=saved,train_args=model.args,best_epoch=best_epoch),best_path)
                else:
                    stale+=1
                    if stale>=a.patience:break
        summary=dict(model='YOLO26n-sem',best_epoch=best_epoch,epochs_completed=completed,max_epochs=a.epochs,batch=a.batch,patience=a.patience,learning_rate=a.lr,optimizer='AdamW',weight_decay=1e-4,seed=1,device=str(device),duration_s=time.monotonic()-start,best_criterion='target IoU',loss='Ultralytics original binary semantic BCE + Dice + auxiliary BCE',input_shape=[3,H,W],channels=['occupancy','intensity','y'],augmentations='none; preserve native physical grid and coordinate channel')
        (run/'training_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        model=torch.load(best_path,map_location='cpu')['model'].float().eval()
    metrics=evaluate(model,val_loader,'cpu');(run/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    result=export_validate(model,val_loader,run,a.workspace)
    print('Validation:',metrics,flush=True);print('ONNX validation:',result,flush=True)
if __name__=='__main__':main()
