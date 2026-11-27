CUDA_HOME   = /Soft/cuda/13.3
NVCC        = $(CUDA_HOME)/bin/nvcc
ARCH       = -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89
NVCC_FLAGS  = -O3 -Wno-deprecated-gpu-targets -I$(CUDA_HOME)/include $(ARCH) --ptxas-options=-v -I$(CUDA_HOME)/sdk/CUDALibraries/common/inc
LD_FLAGS    = -Xlinker -rpath,$(CUDA_HOME)/lib64 -I$(CUDA_HOME)/sdk/CUDALibraries/common/lib

PROG_FLAGS  = -DNumElem=512

EXE01	        = kernel01.exe
EXE02	        = kernel02.exe
EXE03	        = kernel03.exe
EXE04	        = kernel04.exe

OBJ01	        = main01.o
OBJ02	        = main02.o
OBJ03	        = main03.o
OBJ04	        = main04.o
