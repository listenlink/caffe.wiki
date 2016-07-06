# Caffe's OpenCL backend for Intel
This repo contains an OpenCL backend for Caffe from Intel. Besides seamless integration of OpenCL support to original Caffe framework, this backend also provides the following major features:

*  Implementation of three types of convolution engines in the forward pass
 *  GEMM (default matrix multiplication approach)
 *  Spatial domain (best time performer)
 *  Frequency domain
*  Runtime auto-tuner in spatial domain convolution to generate best kernels according to HW config
*  Switch among OpenCL, CPU and CUDA implementations (Now only support build time switching)
*  It is tested on Intel, AMD and NVidia, with support to OpenCL 1.1 and up

The active branch is opencl which we keep it synced with the BVLC caffe's opencl branch. We already integrated most important spatial domain/fft domain convolution implementations into it and you are encouraging to use this branch.

# Dependencies
* OpenCL runtime and driver, please see _Usage_ section for details
* OpenCL BLAS. which is at https://github.com/clMathLibraries/clBLAS
* ISAAC which is at https://github.com/ptillet/isaac; please use commit 6ac5e1.... The latest version has regressions currently.
* (optional) OpenCL FFT to run frequency domain convolution https://github.com/clMathLibraries/clFFT
* Viennacl latest git master version which is at: https://github.com/viennacl/viennacl-dev

# How to build


    # cmake -DUSE_GREENTEA=ON -DUSE_INTEL_SPATIAL=ON -DUSE_ISAAC=ON path_to_caffe_source
    # make -jn
    # make -jn runtest

# Usage

To enable opencl backend you need to build it as below:
 
For 4th or 5th generation Intel Cores and Intel® Xeon® v3, or Intel® Xeon® v4 processor. We recommend the driver at the following link: https://software.intel.com/en-us/articles/opencl-drivers#latest_linux_driver. For 3th generation cores and atom, we recommend Beignet: https://www.freedesktop.org/wiki/Software/Beignet/.

The spatial domain convolution kernel supports all OpenCL platforms now. This convolution kernel
applies auto-tuner mechanism to tune a best kernel for current parameters then store the
result to the subdirectory ".spatialkernels". Thus at the first run, it will take relatively
long time to perform the auto-tuning process. At the second run, it will get the result from the
cache subdirectory directly.

The spatial domain convolution is enabled by default for Intel Gen Graphics paltform. For
other platforms, we need to modify net model specification as below:

Take AlexNet as an example, we edit file $CAFFE_ROOT/models/bvlc_alexnet/train_val.prototxt, and add the following line to make conv1 layer to be computed using spatial convolution..


     layer {
       name: "conv1"
       type: "Convolution"
       bottom: "data"
       top: "conv1"
       param {
         lr_mult: 1
         decay_mult: 1
       }
       param {
         lr_mult: 2
         decay_mult: 0
       }
       convolution_param {
         num_output: 96
         kernel_size: 11
         stride: 4
         engine: INTEL_SPATIAL      <-------------------------- this line!
         weight_filler {
           type: "gaussian"
           std: 0.01
         }
         bias_filler {
           type: "constant"
           value: 0
         }
       }
     }

# Performance Tuning
For batch size much larger than 1, we recommend to use ISAAC as the blas library.
For batch size equal to 1, we recommend to use default blas library. This may change soon as ISAAC is in active development now.

# Performance reference

In our test on Intel BDW Xeon CPU E3-12xx v4@3.40GHz, GT3e GPU @1.15GHz with 128MB eDRAM  (peak 0.88 TFlops), the following is the time performance using AlexNet as benchmark (you may get better performance with latest opencl sdk.):

*Classification*

     (ref) CPU+ATLAS: 8 img/sec
     (ref) CPU+OpenBLAS: 10 img/sec
     (ref) CPU+MKL: 65 img/sec
     OpenCL backend GEMM: 89 img/sec
     OpenCL backend spatial domain: 290 img/sec
     OpenCL backend frequency domain: 60 img/sec

*Training*

     (ref) CPU+ATLAS: 4 img/sec
     (ref) CPU+OpenBLAS: 5 img/sec
     (ref) CPU+MKL: 28 img/sec
     OpenCL backend GEMM: 28 img/sec
     OpenCL backend spatial domain: 54 img/sec
     OpenCL backend frequency domain: 19 img/sec