# Bit-faithful numpy copy of cnn_int.cl + main_cnn_int.cpp (requant, ReLU, pool, FC1 reorder)
import math, numpy as np, tensorflow as tf
W='weights/cnn_int/'
Wc=np.fromfile(W+'conv0_W.bin',np.int8).astype(np.int64).reshape(16,3,3)
bc=np.fromfile(W+'conv0_b.bin',np.int32).astype(np.int64)
W1=np.fromfile(W+'fc1_W.bin',np.int8).astype(np.int64).reshape(16,13,13,16)   # [o][h][w][c] (NHWC)
W1=W1.transpose(0,3,1,2).reshape(16,2704)                                     # host reorder to NCHW
b1=np.fromfile(W+'fc1_b.bin',np.int32).astype(np.int64)
W2=np.fromfile(W+'fc2_W.bin',np.int8).astype(np.int64).reshape(10,16)
b2=np.fromfile(W+'fc2_b.bin',np.int32).astype(np.int64)
X=np.fromfile('data/t10k-images.idx3-ubyte',np.uint8,offset=16).reshape(-1,28,28)
Y=np.fromfile('data/t10k-labels.idx1-ubyte',np.uint8,offset=8)
def qm(M):
    n,e=math.frexp(M); q=int(round(n*2**31))
    if q==2**31: q//=2; e+=1
    s=31-e; return (q<<(-s),0) if s<0 else (q,s)
def rq(acc,m,s,zp): p=acc*m; return zp+(((p+(1<<(s-1)))>>s) if s>0 else p)
X0S,X0Z=np.float32(0.003921569),-128; Y0S,Y0Z=np.float32(0.006223819),-128
W1S=np.float32(0.005849662); W2S=np.float32(0.008457888); B2S=np.float32(0.000536439)
Y2S,Y2Z=np.float32(0.170450300),19; X2S=np.float32(B2S/W2S); X2Z=-128
it=tf.lite.Interpreter(model_path='saved_model/mnist_cnn_int8_ptq/model_int8.tflite'); it.allocate_tensors()
conv_scales=[t for t in it.get_tensor_details() if t['name']=='sequential/conv2d/Conv2D'][0]['quantization_parameters']['scales']
xq=np.clip(np.round(X.astype(np.float32)/np.float32(255)/X0S)+X0Z,-128,127).astype(np.int64)-X0Z  # N,28,28
patch=np.stack([xq[:,r:r+26,c:c+26] for r in range(3) for c in range(3)],-1)              # N,26,26,9
acc=np.einsum('nhwk,ok->nohw',patch,Wc.reshape(16,9))+bc[None,:,None,None]                # N,16,26,26
M1=qm(float(Y0S)*float(W1S)/float(X2S)); M2=qm(float(X2S)*float(W2S)/float(Y2S))
for name,scales in [('one scale for all channels (as the OpenCL host)',[conv_scales[0]]*16),('per-channel scales (as TFLite)',conv_scales)]:
    y=np.empty_like(acc)
    for o in range(16):
        m,s=qm(float(X0S)*float(np.float32(scales[o]))/float(Y0S)); y[:,o]=rq(acc[:,o],m,s,Y0Z)
    y=np.maximum(y,Y0Z); y=y.reshape(-1,16,13,2,13,2).max(axis=(3,5)); y=np.clip(y,-128,127)
    a=(y.reshape(-1,2704)-Y0Z)@W1.T+b1; a=np.clip(np.maximum(rq(a,*M1,X2Z),X2Z),-128,127)
    l=(a-X2Z)@W2.T+b2; l=np.clip(rq(l,*M2,Y2Z),-128,127)
    print(f'{name}: {np.mean(np.argmax(l,1)==Y)*100:.2f}%')
