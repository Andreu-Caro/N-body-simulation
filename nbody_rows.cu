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

void randomizeBodies(Body *p, int N) {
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

void saveImage(const Body *p, int N, int iter) {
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

void ForceCPU(Body *p, int N, float tstep) {
    for (int i = 0; i < N; ++i) {
        float Fx = 0.0f, Fy = 0.0f, Fz = 0.0f;
        for (int j = 0; j < N; ++j) {
            float dx = p[j].x - p[i].x;
            float dy = p[j].y - p[i].y;
            float dz = p[j].z - p[i].z;
            float invDist = 1.0f / sqrtf(dx*dx + dy*dy + dz*dz + SOFTENING);
            float invDist3 = invDist * invDist * invDist;
            Fx += dx * invDist3; Fy += dy * invDist3; Fz += dz * invDist3;
        }
        p[i].vx += tstep * Fx; p[i].vy += tstep * Fy; p[i].vz += tstep * Fz;
    }
}

int main(int argc, char** argv) {
    int N = 4096;
    int maxIt = 10;
    int genImg = 0;
    cudaEvent_t start, stop;

    Body *h_p, *h_cpu;
    Body *d_p;


    if (argc == 2) {
        N = atoi(argv[1]);
    } else if (argc > 2) {
        N = atoi(argv[1]);
        maxIt = atoi(argv[2]);
        if (argc > 3) genImg = atoi(argv[3]);
    }

    float tstep = 0.01f;
    size_t numBytes = N * sizeof(Body);

    
    cudaMallocHost((void**)&h_p, numBytes);
    h_cpu = (Body*)malloc(numBytes);

    randomizeBodies(h_p, N);
    memcpy(h_cpu, h_p, numBytes);

   
    cudaMalloc((void**)&d_p, numBytes);
    cudaMemcpy(d_p, h_p, numBytes, cudaMemcpyHostToDevice);

    int nThreads = BLOCK_SIZE;
    int nBlocks = (N + nThreads - 1) / nThreads;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start, 0);
    for (int it = 0; it < maxIt; ++it) {
        ForceRows<<<nBlocks, nThreads>>>(d_p, N, tstep);
        UpdatePositions<<<nBlocks, nThreads>>>(d_p, N, tstep);
    }
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float elapsedTime;
    cudaEventElapsedTime(&elapsedTime, start, stop);
    cudaMemcpy(h_p, d_p, numBytes, cudaMemcpyDeviceToHost);

    if (genImg) saveImage(h_p, N, maxIt);

    // Validación CPU
    float t1 = GetTime();
    for (int it = 0; it < maxIt; ++it) {
        ForceCPU(h_cpu, N, tstep);
        for (int i = 0; i < N; i++) {
            h_cpu[i].x += h_cpu[i].vx * tstep;
            h_cpu[i].y += h_cpu[i].vy * tstep;
            h_cpu[i].z += h_cpu[i].vz * tstep;
        }
    }
    float seqTime = GetTime() - t1;

    float maxErr = 0.0f;
    for (int i = 0; i < N; i++) {
        float diff = fabsf(h_cpu[i].x - h_p[i].x);
        if (diff > maxErr) maxErr = diff;
    }

    printf("\nKERNEL POR FILAS\n");
    printf("N: %d | Iter: %d | nBlocks: %d | nThreads: %d\n", N, maxIt, nBlocks, nThreads);
    printf("Tiempo GPU: %4.6f ms | Tiempo CPU: %4.6f ms | Speedup: x%2.2f\n", elapsedTime, seqTime, seqTime / elapsedTime);
    printf("%s (Max Error: %e)\n", (maxErr < 1e-3f) ? "TEST PASS" : "TEST FAIL", maxErr);

    cudaFree(d_p);
    cudaFreeHost(h_p);
    free(h_cpu);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
}