#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include "quant_params_fc_int.h"

// -------- Utils --------
template<typename T>
std::vector<T> read_bin(const std::string& path){
    std::ifstream f(path, std::ios::binary);
    if(!f) throw std::runtime_error("Cannot open: " + path);

    f.seekg(0,std::ios::end);
    size_t nbytes = size_t(f.tellg());
    f.seekg(0,std::ios::beg);

    std::vector<T> v(nbytes/sizeof(T));
    f.read(reinterpret_cast<char*>(v.data()), nbytes);
    return v;
}

// -------- Same as OpenCL kernel --------
inline int requantize_int32(int acc, int mult, int shift, int zp_out){
    long prod = (long)acc * (long)mult;
    long rq = (shift > 0) ? ((prod + (1L<<(shift-1))) >> shift) : prod;
    return zp_out + (int)rq;
}

inline int clamp_int(int v){
    if(v < -128) return -128;
    if(v > 127) return 127;
    return v;
}

// ---- SAME multiplier computation ----
static inline void QuantizeMultiplier(double M, int32_t& mult, int32_t& shift) {
    if (M <= 0.0) { mult = 0; shift = 0; return; }
    int exp;
    double norm = std::frexp(M, &exp);
    long long q31 = (long long)std::llround(norm*(1ll<<31));
    if(q31 == (1ll<<31)){ q31 >>=1; exp++; }
    mult = (int32_t)q31;
    shift = 31 - exp;
    if(shift < 0){ mult <<= (-shift); shift = 0; }
}

// -------- FORWARD (IDENTICAL TO KERNEL) --------
void fc_forward_int8(
    const int8_t* x,
    int8_t* y,
    const std::vector<int8_t>& W0,
    const std::vector<int32_t>& b0,
    const std::vector<int8_t>& W1,
    const std::vector<int32_t>& b1,
    const std::vector<int8_t>& W2,
    const std::vector<int32_t>& b2,
    int in_dim, int out_dim,

    int w0_zp, int M0_mult, int M0_shift, int x0_zp, int y0_zp,
    int w1_zp, int M1_mult, int M1_shift, int x1_zp, int y1_zp,
    int w2_zp, int M2_mult, int M2_shift, int x2_zp, int y2_zp
){
    int8_t a1[64];
    int8_t a2[32];

    // L0
    for(int o=0;o<64;++o){
        int acc = b0[o];
        for(int i=0;i<in_dim;++i){
            int xqi = int(x[i]) - x0_zp;
            int wqi = int(W0[o*in_dim+i]) - w0_zp;
            acc += xqi*wqi;
        }
        int yq = requantize_int32(acc,M0_mult,M0_shift,y0_zp);
        if(yq < y0_zp) yq = y0_zp;
        a1[o] = (int8_t)clamp_int(yq);
    }

    // L1
    for(int o=0;o<32;++o){
        int acc = b1[o];
        for(int i=0;i<64;++i){
            int xqi = int(a1[i]) - x1_zp;
            int wqi = int(W1[o*64+i]) - w1_zp;
            acc += xqi*wqi;
        }
        int yq = requantize_int32(acc,M1_mult,M1_shift,y1_zp);
        if(yq < y1_zp) yq = y1_zp;
        a2[o] = (int8_t)clamp_int(yq);
    }

    // L2
    for(int o=0;o<out_dim;++o){
        int acc = b2[o];
        for(int i=0;i<32;++i){
            int xqi = int(a2[i]) - x2_zp;
            int wqi = int(W2[o*32+i]) - w2_zp;
            acc += xqi*wqi;
        }
        int yq = requantize_int32(acc,M2_mult,M2_shift,y2_zp);
        y[o] = (int8_t)clamp_int(yq);
    }
}

// -------- MAIN --------
int main(int argc,char** argv){

    std::string imgs = (argc>1?argv[1]:"opencl/data/test_images_u8.bin");
    std::string labs = (argc>2?argv[2]:"opencl/data/test_labels.bin");
    std::string wdir = (argc>3?argv[3]:"weights/fc_int8");

    int in_dim=784, out_dim=10;

    auto W0 = read_bin<int8_t>(wdir+"/fc0_W.bin");
    auto b0 = read_bin<int32_t>(wdir+"/fc0_b.bin");
    auto W1 = read_bin<int8_t>(wdir+"/fc1_W.bin");
    auto b1 = read_bin<int32_t>(wdir+"/fc1_b.bin");
    auto W2 = read_bin<int8_t>(wdir+"/fc2_W.bin");
    auto b2 = read_bin<int32_t>(wdir+"/fc2_b.bin");

    auto Xraw = read_bin<uint8_t>(imgs);
    auto Lall = read_bin<uint8_t>(labs);

    int N = Lall.size();

    // ---- PARAMS (IDENTICAL) ----
    double M0_f = SEQUENTIAL_2_FLATTEN_2_RESHAPE_SCALE *
                  SEQUENTIAL_2_DENSE_6_MATMUL_SCALE /
                  SEQUENTIAL_2_DENSE_6_MATMUL_SEQUENTIAL_2_RE_LU_4_RELU_SEQUENTIAL_2_DENSE_6_BIASADD_SCALE;

    double M1_f = SEQUENTIAL_2_DENSE_6_MATMUL_SEQUENTIAL_2_RE_LU_4_RELU_SEQUENTIAL_2_DENSE_6_BIASADD_SCALE *
                  SEQUENTIAL_2_DENSE_7_MATMUL_SCALE /
                  SEQUENTIAL_2_DENSE_7_MATMUL_SEQUENTIAL_2_RE_LU_5_RELU_SEQUENTIAL_2_DENSE_7_BIASADD_SCALE;

    double M2_f = SEQUENTIAL_2_DENSE_7_MATMUL_SEQUENTIAL_2_RE_LU_5_RELU_SEQUENTIAL_2_DENSE_7_BIASADD_SCALE *
                  SEQUENTIAL_2_DENSE_8_MATMUL_SCALE /
                  SEQUENTIAL_2_DENSE_8_MATMUL_SEQUENTIAL_2_DENSE_8_BIASADD_SCALE;

    int32_t M0_mult,M1_mult,M2_mult;
    int32_t M0_shift,M1_shift,M2_shift;
    QuantizeMultiplier(M0_f,M0_mult,M0_shift);
    QuantizeMultiplier(M1_f,M1_mult,M1_shift);
    QuantizeMultiplier(M2_f,M2_mult,M2_shift);

    std::vector<int8_t> x_q(in_dim), y_q(out_dim);

    int correct=0;

    for(int n=0;n<N;++n){

        // 🔥 IMPORTANTE: cuantizar EXACTO host
        for(int i=0;i<in_dim;++i){
            float xf = float(Xraw[n*in_dim+i]) / 255.0f;

            int q = int(std::round(xf /
                SEQUENTIAL_2_FLATTEN_2_RESHAPE_SCALE))
                + SEQUENTIAL_2_FLATTEN_2_RESHAPE_ZERO_POINT;

            if(q < -128) q=-128;
            if(q > 127) q=127;

            x_q[i] = (int8_t)q;
        }

        fc_forward_int8(
            x_q.data(), y_q.data(),
            W0,b0,W1,b1,W2,b2,
            in_dim,out_dim,
            SEQUENTIAL_2_DENSE_6_MATMUL_ZERO_POINT,
            M0_mult,M0_shift,
            SEQUENTIAL_2_FLATTEN_2_RESHAPE_ZERO_POINT,
            SEQUENTIAL_2_DENSE_6_MATMUL_SEQUENTIAL_2_RE_LU_4_RELU_SEQUENTIAL_2_DENSE_6_BIASADD_ZERO_POINT,

            SEQUENTIAL_2_DENSE_7_MATMUL_ZERO_POINT,
            M1_mult,M1_shift,
            SEQUENTIAL_2_DENSE_6_MATMUL_SEQUENTIAL_2_RE_LU_4_RELU_SEQUENTIAL_2_DENSE_6_BIASADD_ZERO_POINT,
            SEQUENTIAL_2_DENSE_7_MATMUL_SEQUENTIAL_2_RE_LU_5_RELU_SEQUENTIAL_2_DENSE_7_BIASADD_ZERO_POINT,

            SEQUENTIAL_2_DENSE_8_MATMUL_ZERO_POINT,
            M2_mult,M2_shift,
            SEQUENTIAL_2_DENSE_7_MATMUL_SEQUENTIAL_2_RE_LU_5_RELU_SEQUENTIAL_2_DENSE_7_BIASADD_ZERO_POINT,
            SEQUENTIAL_2_DENSE_8_MATMUL_SEQUENTIAL_2_DENSE_8_BIASADD_ZERO_POINT
        );

        int pred = std::max_element(y_q.begin(),y_q.end()) - y_q.begin();
        if(pred == Lall[n]) correct++;
    }

    std::cout<<"Accuracy: "<<(100.0*correct/N)<<"%\n";
}