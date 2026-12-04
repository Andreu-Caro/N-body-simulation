CUDA_HOME   = /Soft/cuda/13.3
NVCC        = $(CUDA_HOME)/bin/nvcc

ARCH       = -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89

NVCC_FLAGS  = -O3 -Wno-deprecated-gpu-targets -I$(CUDA_HOME)/include $(ARCH) --ptxas-options=-v -I$(CUDA_HOME)/sdk/CUDALibraries/common/inc
LD_FLAGS    = -lcudart -Xlinker -rpath,$(CUDA_HOME)/lib64 -I$(CUDA_HOME)/sdk/CUDALibraries/common/lib

EXE         = nbody.exe
OBJMan	    = nbody.o

default: $(EXE)

nbody.o: nbody.cu
	$(NVCC) -c -o $@ nbody.cu $(NVCC_FLAGS)

$(EXE): $(OBJ)
	$(NVCC) $(OBJ) -o $(EXE) $(LD_FLAGS)

nbody_sec: nbody.c
	gcc nbody.c -o nbody_sec -O2 -Wall -Wextra -lm

generar_video: generar_video.c
	gcc generar_video.c -o generar_video -O2 -Wall -Wextra

clean:
	rm -rf *.o $(EXE) frame_*.png submit-NBODY.*

