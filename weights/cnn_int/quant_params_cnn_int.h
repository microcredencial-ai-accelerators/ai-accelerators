#ifndef QUANT_PARAMS_H_
#define QUANT_PARAMS_H_

// Auto-generated quantization parameters

// Tensor: serving_default_conv2d_input:0
static const float serving_default_conv2d_input_0_scale = 0.003921569f;
static const int   serving_default_conv2d_input_0_zp    = -128;

// Tensor: sequential/flatten/Const
static const float sequential_flatten_Const_scale = 1.000000000f;
static const int   sequential_flatten_Const_zp    = 0;

// Tensor: sequential/dense_1/BiasAdd/ReadVariableOp
static const float sequential_dense_1_BiasAdd_ReadVariableOp_scale = 0.000536439f;
static const int   sequential_dense_1_BiasAdd_ReadVariableOp_zp    = 0;

// Tensor: sequential/dense_1/MatMul
static const float sequential_dense_1_MatMul_scale = 0.008457888f;
static const int   sequential_dense_1_MatMul_zp    = 0;

// Tensor: sequential/dense/BiasAdd/ReadVariableOp
static const float sequential_dense_BiasAdd_ReadVariableOp_scale = 0.000036407f;
static const int   sequential_dense_BiasAdd_ReadVariableOp_zp    = 0;

// Tensor: sequential/dense/MatMul
static const float sequential_dense_MatMul_scale = 0.005849662f;
static const int   sequential_dense_MatMul_zp    = 0;

// Tensor: sequential/conv2d/BiasAdd/ReadVariableOp
static const float sequential_conv2d_BiasAdd_ReadVariableOp_scale = 0.000006750f;
static const int   sequential_conv2d_BiasAdd_ReadVariableOp_zp    = 0;
#define sequential_conv2d_BiasAdd_ReadVariableOp_nscales 16
static const float sequential_conv2d_BiasAdd_ReadVariableOp_scales[16] = { 0.000006750f, 0.000019987f, 0.000015186f, 0.000030529f, 0.000032006f, 0.000005261f, 0.000028779f, 0.000017304f, 0.000024255f, 0.000023093f, 0.000012276f, 0.000017959f, 0.000010562f, 0.000009565f, 0.000031125f, 0.000010747f };

// Tensor: sequential/conv2d/Conv2D
static const float sequential_conv2d_Conv2D_scale = 0.001721204f;
static const int   sequential_conv2d_Conv2D_zp    = 0;
#define sequential_conv2d_Conv2D_nscales 16
static const float sequential_conv2d_Conv2D_scales[16] = { 0.001721204f, 0.005096810f, 0.003872386f, 0.007784848f, 0.008161511f, 0.001341574f, 0.007338647f, 0.004412458f, 0.006184921f, 0.005888727f, 0.003130428f, 0.004579626f, 0.002693253f, 0.002438992f, 0.007936888f, 0.002740436f };

// Tensor: sequential/max_pooling2d/MaxPool
static const float sequential_max_pooling2d_MaxPool_scale = 0.006223819f;
static const int   sequential_max_pooling2d_MaxPool_zp    = -128;

// Tensor: sequential/flatten/Reshape
static const float sequential_flatten_Reshape_scale = 0.006223819f;
static const int   sequential_flatten_Reshape_zp    = -128;

// Tensor: sequential/dense_1/MatMul;sequential/dense_1/BiasAdd
static const float sequential_dense_1_MatMul_sequential_dense_1_BiasAdd_scale = 0.170450300f;
static const int   sequential_dense_1_MatMul_sequential_dense_1_BiasAdd_zp    = 19;

// Tensor: StatefulPartitionedCall:0
static const float StatefulPartitionedCall_0_scale = 0.003906250f;
static const int   StatefulPartitionedCall_0_zp    = -128;

#endif // QUANT_PARAMS_H_
