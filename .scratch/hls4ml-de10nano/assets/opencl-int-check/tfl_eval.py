import sys, numpy as np, tensorflow as tf
X=np.fromfile('data/t10k-images.idx3-ubyte',np.uint8,offset=16).reshape(-1,28,28).astype(np.float32)/255
Y=np.fromfile('data/t10k-labels.idx1-ubyte',np.uint8,offset=8)
for path in sys.argv[1:]:
    it=tf.lite.Interpreter(model_path=path); it.allocate_tensors()
    i=it.get_input_details()[0]; o=it.get_output_details()[0]
    s,z=i['quantization']
    for mode in ['round','truncate (notebook)']:
        ok=0
        for n in range(len(X)):
            x=X[n].reshape(i['shape'])/s+z
            x=np.round(x) if mode=='round' else x
            it.set_tensor(i['index'],np.clip(x,-128,127).astype(np.int8)); it.invoke()
            ok+=int(np.argmax(it.get_tensor(o['index']))==Y[n])
        print(f'{path}: {mode}: {ok/100:.2f}%  (input scale {s:.6f}, zp {z})')
