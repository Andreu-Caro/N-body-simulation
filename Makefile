CUDA_HOME   = /Soft/cuda/13.3
NVCC        = $(CUDA_HOME)/bin/nvcc

ARCH       = -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89

NVCC_FLAGS  = -O3 -Wno-deprecated-gpu-targets -I$(CUDA_HOME)/include $(ARCH) --ptxas-options=-v -I$(CUDA_HOME)/sdk/CUDALibraries/common/inc
LD_FLAGS    = -lcudart -Xlinker -rpath,$(CUDA_HOME)/lib64 -I$(CUDA_HOME)/sdk/CUDALibraries/common/lib

EXE1	    = nbody_rows.exe
EXE2        = nbody_cols.exe
EXE3        = nbody_elem.exe
EXE4        = nbody_streams.exe

OBJ1	    = nbody_rows.o
OBJ2        = nbody_cols.o
OBJ3        = nbody_elem.o
OBJ4        = nbody_streams.o

default: $(EXE1) $(EXE2) $(EXE3) $(EXE4)

nbody_rows.o: nbody_rows.cu
	$(NVCC) -c -o $@ nbody_rows.cu $(NVCC_FLAGS)

nbody_cols.o: nbody_cols.cu
	$(NVCC) -c -o $@ nbody_cols.cu $(NVCC_FLAGS)

nbody_elem.o: nbody_elem.cu
	$(NVCC) -c -o $@ nbody_elem.cu $(NVCC_FLAGS)

nbody_streams.o: nbody_streams.cu
	$(NVCC) -c -o $@ nbody_streams.cu $(NVCC_FLAGS)


$(EXE1): $(OBJ1)
	$(NVCC) $(OBJ1) -o $(EXE1) $(LD_FLAGS)

$(EXE2): $(OBJ2)
	$(NVCC) $(OBJ2) -o $(EXE2) $(LD_FLAGS)

$(EXE3): $(OBJ3)
	$(NVCC) $(OBJ3) -o $(EXE3) $(LD_FLAGS)

$(EXE4): $(OBJ4)
	$(NVCC) $(OBJ4) -o $(EXE4) $(LD_FLAGS)

nbody_sec: nbody.c
	gcc nbody.c -o nbody_sec -O2 -Wall -Wextra -lm

generar_video: generar_video.c
	gcc generar_video.c -o generar_video -O2 -Wall -Wextra

clean:
	rm -rf *.o $(EXE) frame_*.png submit-NBODY.*

