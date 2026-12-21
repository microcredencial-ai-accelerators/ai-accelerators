"""PROTOTYPE, throwaway: FC with chosen widths. Usage (repo root):
  python fc.py <outdir> <weight_bits> <relu_bits> <rf1,rf2,rf3> <input: byte|16> [emu]
byte: pixel p enters as an unsigned byte read as p/256. 16: fixed<16,6> of p/255."""
import sys, time
sys.path.insert(0, "src/hls4ml")
import fixes
from baseline import *

out, wb, ab, rfs, inp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
x, y = load_test_set()
_, model = load_without_softmax("mnist_fc")
a = model.predict(x, batch_size=1000, verbose=0)
if inp == "byte":
    x = x * (255 / 256)
cfg = hls4ml.utils.config_from_keras_model(model, granularity="name", backend="oneAPI",
                                           default_precision="fixed<16,6>")
L = cfg["LayerName"]
cfg["Model"]["Strategy"] = "Resource"
ip = "ufixed<8,0>" if inp == "byte" else "fixed<16,6>"
for k in L:
    if "input" in k or k.startswith("flatten"):
        L[k]["Precision"] = {"result": ip}
for k, wi, rf in zip(("dense_6", "dense_7", "dense_8"), (1, 2, 1), map(int, rfs.split(","))):
    L[k]["Precision"].update(weight=f"fixed<{wb},{wi},RND,SAT>", bias=f"fixed<{wb},{wi},RND,SAT>")
    L[k]["ReuseFactor"] = rf
for k in L:
    if k.startswith("dense_8"):
        L[k]["Precision"]["result"] = "fixed<16,7>"
L["re_lu_4"]["Precision"]["result"] = f"ufixed<{ab},4,RND,SAT>"
L["re_lu_5"]["Precision"]["result"] = f"ufixed<{ab},5,RND,SAT>"
np.save("%s.x.npy" % out, x[:5]); np.save("%s.y.npy" % out, a[:5])
h = hls4ml.converters.convert_from_keras_model(
    model, hls_config=cfg, backend="oneAPI", io_type="io_stream", output_dir=out, part=PART,
    clock_period=20, input_data_tb="%s.x.npy" % out, output_data_tb="%s.y.npy" % out)

fixes.write(h)
if "emu" in sys.argv:
    fixes.compile(h); t = time.time()
    b = h.predict(np.ascontiguousarray(x)).reshape(a.shape)
    print(f"RESULT w{wb} a{ab} {inp}: {100*(b.argmax(1)==y).mean():.2f}%  same digit as float "
          f"{(a.argmax(1)==b.argmax(1)).sum()}/10000  float on this input {100*(model.predict(x,batch_size=1000,verbose=0).argmax(1)==y).mean():.2f}%  {time.time()-t:.0f}s")
