"""Pack every round-3 crop of the five types into 288 px uint8 arrays (shorter side resized, centre square)."""
import pandas as pd,numpy as np,sys
from PIL import Image
from concurrent.futures import ProcessPoolExecutor as P
D='/gscratch/makelab/jfroehli/sidewalk-validator-ai/retrain-2026-10/';W='/gscratch/scrubbed/jfroehli/overnight_1223/validator-gen/pack/'
def f(p):
    im=Image.open(p).convert('RGB');w,h=im.size;s=288/min(w,h)
    im=im.resize((round(w*s),round(h*s)),Image.BICUBIC);w,h=im.size;l=(w-288)//2;t=(h-288)//2
    return np.asarray(im.crop((l,t,l+288,t+288))),(w,h)
if __name__=='__main__':
    t=sys.argv[1];s=pd.read_csv(D+t+'/split.csv',low_memory=False)
    a=np.lib.format.open_memmap(W+t+'.npy',mode='w+',dtype=np.uint8,shape=(len(s),288,288,3));nsq=0
    with P(16) as ex:
        for i,(x,wh) in enumerate(ex.map(f,[D+t+'/'+p for p in s.crop_path],chunksize=32)): a[i]=x;nsq+=wh[0]!=wh[1]
    a.flush();s[['label_uid']].to_csv(W+t+'.uids.csv',index=False);print(t,len(s),'non-square',nsq)
