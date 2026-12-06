import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.transforms import Compose, ToTensor, Normalize
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from src.common import ROOT, config
from src.preprocessing import preprocess
from src.augmentation import augment
from src import googlenet, resnet

class Extractor:
    def __init__(self,cfg):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.g = googlenet.build().to(self.device)
        self.r = resnet.build(cfg['resnet']).to(self.device)
        self.transform = Compose([ToTensor(), Normalize([.485,.456,.406],[.229,.224,.225])])
    @torch.inference_mode()
    def batch(self,x):
        x=x.to(self.device)
        return torch.cat((self.g(x),self.r(x)),dim=1).cpu().numpy()

class FundusDataset(Dataset):
    def __init__(self,df,cfg,transform,training):
        self.cfg,self.transform=cfg,transform
        self.items=[(row.path,int(row.label),0) for row in df.itertuples()]
        if training:
            counts=df.label.value_counts(); target=counts.max()
            rng=np.random.default_rng(cfg['seed'])
            for label,count in counts.items():
                paths=df.loc[df.label==label,'path'].tolist()
                extra=min(target-count,count*cfg['augment_per_image'])
                self.items.extend((str(p),int(label),i+1) for i,p in enumerate(rng.choice(paths,size=extra,replace=True)))
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        path,label,rep=self.items[i]
        with Image.open(ROOT/path) as im: rgb=np.array(im.convert('RGB'))
        rgb=preprocess(rgb,self.cfg['image_size'],self.cfg['kernel_size'],self.cfg['preprocessing'])
        if rep: rgb=augment(rgb,np.random.default_rng(self.cfg['seed']+i))
        return self.transform(rgb),label

def main():
    cfg=config(); ext=Extractor(cfg); print('Device:',ext.device)
    out=ROOT/'features'; out.mkdir(exist_ok=True)
    for split in ('train','val','test'):
        df=pd.read_csv(ROOT/f'data/splits/{split}.csv')
        loader=DataLoader(FundusDataset(df,cfg,ext.transform,split=='train'),batch_size=cfg['batch_size'],shuffle=False,num_workers=0)
        xs,ys=[],[]
        for x,y in tqdm(loader,desc=split): xs.append(ext.batch(x)); ys.append(y.numpy())
        X,y=np.concatenate(xs),np.concatenate(ys)
        np.savez_compressed(out/f'{split}.npz',X=X,y=y)
        print(split,X.shape)
    import json
    (out/'config.json').write_text(json.dumps(cfg))
if __name__=='__main__': main()
