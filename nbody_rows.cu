#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <sys/times.h>
#include <sys/resource.h>
#include <cuda_runtime.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define SOFTENING 1e-9f
#define BLOCK_SIZE 256
#define IMG_W 800
#define IMG_H 800
#define PINNED 1

// Tolerancia del test (error mixto absoluto/relativo)
#ifndef TOL
#define TOL 1e-3f
#endif

#define FLOPS_PER_INTERACTION 20.0

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    exit(1); } } while (0)

typedef struct {
    float x, y, z, vx, vy, vz;
} Body;

float GetTime(void) {
    struct timeval tim;
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    tim = ru.ru_utime;
    return ((float)tim.tv_sec + (float)tim.tv_usec / 1000000.0f) * 1000.0f;
}

void InitBodies(Body *p, int N) {
  srand(42);
  for (int i = 0; i < N; i++) {
    p[i].x  = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
    p[i].y  = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
    p[i].z  = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
    p[i].vx = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
    p[i].vy = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
    p[i].vz = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
  }
}

void SaveImage(const Body *p, int N, int iter) {
    unsigned char *img = (unsigned char*)calloc(IMG_W * IMG_H * 3, 1);
    for (int i = 0; i < N; i++) {
        int px = (int)((p[i].x + 1.5f) / 3.0f * IMG_W);
        int py = (int)((p[i].y + 1.5f) / 3.0f * IMG_H);
        if (px >= 0 && px < IMG_W && py >= 0 && py < IMG_H) {
            int idx = (py * IMG_W + px) * 3;
            img[idx] = 255; img[idx + 1] = 255; img[idx + 2] = 255;
        }
    }
    char name[64];
    sprintf(name, "rows_iter_%03d.png", iter);
    stbi_write_png(name, IMG_W, IMG_H, 3, img, IMG_W * 3);
    free(img);
}

// Filas
__global__ void ForceRows(Body *p, int N, float tstep) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float Fx = 0.0f, Fy = 0.0f, Fz = 0.0f;
        float xi = p[i].x, yi = p[i].y, zi = p[i].z;

        for (int j = 0; j < N; ++j) {
            float dx = p[j].x - xi;
            float dy = p[j].y - yi;
            float dz = p[j].z - zi;

            float invDist = 1.0f / sqrtf(dx*dx + dy*dy + dz*dz + SOFTENING);
            float invDist3 = invDist * invDist * invDist;
            Fx += dx * invDist3;
            Fy += dy * invDist3;
            Fz += dz * invDist3;
        }
        p[i].vx += tstep * Fx;
        p[i].vy += tstep * Fy;
        p[i].vz += tstep * Fz;
    }
}

__global__ void UpdatePositions(Body *p, int N, float tstep) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        p[i].x += p[i].vx * tstep;
        p[i].y += p[i].vy * tstep;
        p[i].z += p[i].vz * tstep;
    }
}


void InitBodies(Body *p, int N);
void SaveImage(const Body *p, int N, int iter);
int TestNBody(int N, int maxIt, float tstep, Body *init, Body *res);

int main(int argc, char** argv) {
    int N = 4096;
    int maxIt = 10;
    int genImg = 0;
    float tstep = 0.01f;
    size_t numBytes;
    int nBlocks, nThreads;

    float TiempoTotal, TiempoKernel;
    cudaEvent_t E0, E1, E2, E3;
    Body *h_p, *h_r;
    Body *d_p;

    char test;

    if (argc == 2) {
        N = atoi(argv[1]);
    } else if (argc > 2) {
        N = atoi(argv[1]);
        maxIt = atoi(argv[2]);
    } else if (argc > 3) {
        N = atoi(argv[1]);
        maxIt = atoi(argv[2]);
        genImg = atoi(argv[3]);
    } else if (argc > 4) {
        N = atoi(argv[1]);
        maxIt = atoi(argv[2]);
        genImg = atoi(argv[3]);
        test = *argv[4];
    }
    else {
         printf("Usage: ./exe N maxIt test [genImg]\n"); exit(0);
    }

    nThreads = BLOCK_SIZE;
    nBlocks = (N + nThreads - 1) / nThreads;
    numBytes = (size_t)N * sizeof(Body);


    //Obtener Memoria en el host
    cudaEventCreate(&E0);
    cudaEventCreate(&E1);
    cudaEventCreate(&E2);
    cudaEventCreate(&E3);

    if(PINNED) {
        // Obtiene Memoria [pinned] en el host
        cudaMallocHost((void**)&h_p, numBytes);
        cudaMallocHost((void**)&h_r, numBytes);
    } else {
        // Obtener Memoria en el host
        h_p = (Body*) malloc(numBytes);
        h_r = (Body*) malloc(numBytes);
    }

    ///NBody
    InitBodies(h_p, N);
    
    cudaEventRecord(E0, 0);
    cudaEventSynchronize(E0);

    // Obtener Memoria en el device
    cudaMalloc((void**)&d_p, numBytes);

    // Copiar datos desde el host en el device
    cudaMemcpy(d_p, h_p, numBytes, cudaMemcpyHostToDevice);

    cudaEventRecord(E1, 0);
    cudaEventSynchronize(E1);
    for (int it = 0; it < maxIt; ++it) {
        ForceRows<<<nBlocks, nThreads>>>(d_p, N, tstep);
        UpdatePositions<<<nBlocks, nThreads>>>(d_p, N, tstep);
    }
    cudaEventRecord(E2, 0);
    cudaEventSynchronize(E2);
    //cudaGetLastError();

    // Obtener el resultado desde el host
    cudaMemcpy(h_r, d_p, numBytes, cudaMemcpyDeviceToHost);

    // Liberar Memoria del device
    cudaFree(d_p);

    cudaEventRecord(E3, 0);
    cudaEventSynchronize(E3);

    cudaEventElapsedTime(&TiempoTotal,  E0, E3);
    cudaEventElapsedTime(&TiempoKernel, E1, E2);

    double flops = FLOPS_PER_INTERACTION * (double)N * (double)N * (double)maxIt;

    printf("\nKERNEL POR FILAS\n");
    printf("N: %d | Iter: %d\n", N, maxIt);
    printf("nThreads: %d\n", nThreads);
    printf("nBlocks: %d\n", nBlocks);
    if (PINNED) printf("Usando Pinned Memory\n");
            else printf("NO usa Pinned Memory\n");
    printf("Tiempo Global: %4.6f milseg\n", TiempoTotal);
    printf("Tiempo Kernel: %4.6f milseg\n", TiempoKernel);
    printf("Rendimiento Global: %4.2f GFLOPS\n", flops / (1000000.0 * TiempoTotal));
    printf("Rendimiento Kernel: %4.2f GFLOPS\n", flops / (1000000.0 * TiempoKernel));
    
    cudaEventDestroy(E0);
    cudaEventDestroy(E1);
    cudaEventDestroy(E2);
    cudaEventDestroy(E3);


    if (test == 'N')
        printf ("NO TEST\n");
    else  if (TestNBody(N, maxIt, tstep, h_p, h_r))
        printf ("TEST PASS\n");
    else
        printf ("TEST FAIL\n");

    if (PINNED) {
        cudaFreeHost(h_p); cudaFreeHost(h_r);
    }
    else {
        free(h_p); free(h_r);
    }

    return 0;
}

int error(float a, float b) {
  if (isnan(a) || isnan(b)) return 1;
  return fabsf(a - b) > TOL * (1.0f + fabsf(b));
}

void ForceCPU(Body *p, int N, float tstep) {
  for (int i = 0; i < N; ++i) {
    float Fx = 0.0f, Fy = 0.0f, Fz = 0.0f;
    for (int j = 0; j < N; ++j) {
      float dx = p[j].x - p[i].x;
      float dy = p[j].y - p[i].y;
      float dz = p[j].z - p[i].z;
      float invDist  = 1.0f / sqrtf(dx*dx + dy*dy + dz*dz + SOFTENING);
      float invDist3 = invDist * invDist * invDist;
      Fx += dx * invDist3; Fy += dy * invDist3; Fz += dz * invDist3;
    }
    p[i].vx += tstep * Fx; p[i].vy += tstep * Fy; p[i].vz += tstep * Fz;
  }
}

int TestNBody(int N, int maxIt, float tstep, Body *init, Body *res) {
  Body *ref = (Body*)malloc((size_t)N * sizeof(Body));
  if (!ref) { printf("Error de memoria en el test\n"); return 0; }
  memcpy(ref, init, (size_t)N * sizeof(Body));

  for (int it = 0; it < maxIt; ++it) {
    ForceCPU(ref, N, tstep);
    for (int i = 0; i < N; i++) {
      ref[i].x += ref[i].vx * tstep;
      ref[i].y += ref[i].vy * tstep;
      ref[i].z += ref[i].vz * tstep;
    }
  }

  for (int i = 0; i < N; i++) {
    if (error(ref[i].x, res[i].x) || error(ref[i].y, res[i].y) || error(ref[i].z, res[i].z)) {
      printf("%d: CPU (%f, %f, %f) - GPU (%f, %f, %f)\n", i,
             ref[i].x, ref[i].y, ref[i].z, res[i].x, res[i].y, res[i].z);
      free(ref);
      return 0;
    }
  }

  free(ref);
  return 1;
}