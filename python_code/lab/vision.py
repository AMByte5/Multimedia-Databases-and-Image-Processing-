import math
import cv2
import numpy as np

def descriptor(rgb):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    # Hue is undefined near gray; collapse it so weak noise on white backgrounds
    # does not create a different color cluster.
    hsv[hsv[...,1]<48,0]=0
    hist=cv2.calcHist([hsv],[0,1,2],None,[8,4,4],[0,180,0,256,0,256]).flatten()
    hist=hist/(hist.sum()+1e-12)
    gray=cv2.GaussianBlur(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32),(5,5),1)
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
    angle=(np.arctan2(gy,gx)+np.pi)%(2*np.pi)
    edges=np.histogram(angle,bins=16,range=(0,2*np.pi),weights=np.hypot(gx,gy))[0]
    edges=edges/(edges.sum()+1e-12)
    return np.concatenate((hist*.8,edges*.2)).astype(float).tolist()

def distance(a,b):
    # Hellinger/Bhattacharyya distance on the normalized combined histogram.
    a=np.asarray(a);b=np.asarray(b)
    return float(np.sqrt(max(0.,1.-float(np.sqrt(a*b).sum()))))

def hf_energy(rgb):
    x=rgb.astype(np.float32)/255
    return float(np.mean(np.abs(x-cv2.GaussianBlur(x,(3,3),.7))))

def quality(a,b):
    if a.shape!=b.shape:raise ValueError('Image quality comparison requires identical dimensions.')
    x=a.astype(np.float64);y=b.astype(np.float64)
    mse=float(np.mean((x-y)**2))
    psnr=None if mse==0 else 10*math.log10(255**2/mse)
    blur=lambda z:cv2.GaussianBlur(z,(11,11),1.5)
    ux,uy=blur(x),blur(y)
    vx=np.maximum(blur(x*x)-ux*ux,0);vy=np.maximum(blur(y*y)-uy*uy,0)
    cov=blur(x*y)-ux*uy
    s=((2*ux*uy+(0.01*255)**2)*(2*cov+(0.03*255)**2))/((ux*ux+uy*uy+(0.01*255)**2)*(vx+vy+(0.03*255)**2))
    if min(x.shape[:2])>10:s=s[5:-5,5:-5]
    return dict(psnr_db=psnr,psnr_infinite=mse==0,ssim=float(np.mean(s)),
                max_rgb_change=int(np.abs(x-y).max()),mse=mse)

PIPELINES={
    'gaussian_0.6':dict(kind='gaussian',kernel=3,sigma=.6),
    'gaussian_1':dict(kind='gaussian',kernel=5,sigma=1.),
    'gaussian_2':dict(kind='gaussian',kernel=9,sigma=2.),
    'median_3':dict(kind='median',kernel=3),
    'median_5':dict(kind='median',kernel=5),
    'jpeg_75':dict(kind='jpeg',quality=75),
    'contour':dict(kind='contour',kernel=9,sigma=2.),
}

def pipeline(rgb,name):
    if name not in PIPELINES:raise ValueError('Unknown pipeline.')
    cfg=PIPELINES[name];ops=[];artifacts={}
    if cfg['kind']=='gaussian':
        out=cv2.GaussianBlur(rgb,(cfg['kernel'],cfg['kernel']),cfg['sigma'])
        ops.append(dict(operation='GaussianBlur',kernel=cfg['kernel'],sigma=cfg['sigma']))
    elif cfg['kind']=='median':
        out=cv2.medianBlur(rgb,cfg['kernel']);ops.append(dict(operation='MedianBlur',kernel=cfg['kernel']))
    elif cfg['kind']=='jpeg':
        ok,data=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,75])
        if not ok:raise ValueError('JPEG encoding failed.')
        out=cv2.cvtColor(cv2.imdecode(data,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        ops.append(dict(operation='JPEG recompression',quality=75))
    else:
        smooth=cv2.GaussianBlur(rgb,(9,9),2)
        gray=cv2.cvtColor(smooth,cv2.COLOR_RGB2GRAY)
        gx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
        sobel=cv2.normalize(cv2.magnitude(gx,gy),None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
        lap=cv2.convertScaleAbs(cv2.Laplacian(gray,cv2.CV_32F,ksize=3))
        combined=cv2.max(sobel,lap)
        threshold=float(np.percentile(combined,80))
        mask=(combined>max(8,threshold)).astype(np.uint8)*255
        kernel=np.ones((3,3),np.uint8)
        opened=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
        closed=cv2.morphologyEx(opened,cv2.MORPH_CLOSE,kernel)
        # Only a small detail term at reconstructed contours, after denoising.
        detail=rgb.astype(float)-cv2.GaussianBlur(rgb,(5,5),1).astype(float)
        out=np.clip(smooth.astype(float)+.10*detail*(closed[...,None]/255),0,255).round().astype(np.uint8)
        artifacts=dict(sobel=sobel,laplacian=lap,opened=opened,closed=closed)
        ops=[dict(operation='GaussianBlur',kernel=9,sigma=2),dict(operation='Sobel',kernel=3,axes='x,y',combination='gradient magnitude'),
             dict(operation='Laplacian',kernel=3),dict(operation='Threshold',percentile=80,actual=max(8,threshold)),
             dict(operation='Morphological opening',kernel=3),dict(operation='Morphological closing',kernel=3),
             dict(operation='Contour-guided detail fusion',weight=.10)]
    return out,ops,artifacts
