#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <cuda_runtime.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#ifndef SOFTENING
#define SOFTENING 1e-2f
#endif

#ifndef VEL_SCALE
#define VEL_SCALE 0.1f
#endif

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 1024
#endif

#ifndef TOL
#define TOL 1e-3f
#endif

#ifndef NREP
#define NREP 12
#endif

#ifndef NULT
#define NULT 4
#endif

#ifndef NUM_GPUS
#define NUM_GPUS 4
#endif

#define OUTPUT_FILE "posiciones.bin"

#define FLOPS_PER_INTERACTION 20.0

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    exit(1); } } while (0)

typedef struct {
    float x, y, z, vx, vy, vz;
} Body;

__global__ void ForceRows(Body *d_mine, const Body *d_all, int chunk, int N, float tstep) {
    __shared__ float sh_x[BLOCK_SIZE];
    __shared__ float sh_y[BLOCK_SIZE];
    __shared__ float sh_z[BLOCK_SIZE];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float invN = 1.0f / (float)N;

    float Fx = 0.0f, Fy = 0.0f, Fz = 0.0f;
    float xi = 0.0f, yi = 0.0f, zi = 0.0f;

    if (i < chunk) {
        xi = d_mine[i].x;
        yi = d_mine[i].y;
        zi = d_mine[i].z;
    }

    for (int tile = 0; tile < N; tile += BLOCK_SIZE) {
        int j = tile + threadIdx.x;
        if (j < N) {
            sh_x[threadIdx.x] = d_all[j].x;
            sh_y[threadIdx.x] = d_all[j].y;
            sh_z[threadIdx.x] = d_all[j].z;
        }
        __syncthreads();

        int tileSize = (N - tile < BLOCK_SIZE) ? (N - tile) : BLOCK_SIZE;
        if (i < chunk) {
            for (int k = 0; k < tileSize; ++k) {
                float dx = sh_x[k] - xi;
                float dy = sh_y[k] - yi;
                float dz = sh_z[k] - zi;

                float invDist = 1.0f / sqrtf(dx*dx + dy*dy + dz*dz + SOFTENING);
                float invDist3 = invDist * invDist * invDist;
                Fx += dx * invDist3;
                Fy += dy * invDist3;
                Fz += dz * invDist3;
            }
        }
        __syncthreads();
    }

    if (i < chunk) {
        d_mine[i].vx += tstep * invN * Fx;
        d_mine[i].vy += tstep * invN * Fy;
        d_mine[i].vz += tstep * invN * Fz;
    }
}

__global__ void UpdatePositions(Body *d_mine, int chunk, float tstep) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < chunk) {
        d_mine[i].x += d_mine[i].vx * tstep;
        d_mine[i].y += d_mine[i].vy * tstep;
        d_mine[i].z += d_mine[i].vz * tstep;
    }
}

double WallTime(void);
void InitBodies(Body *p, int N);
void SavePositions(FILE *fp, const Body *p, int N, float *buf);
void SaveFrames(int N, int maxIt, float tstep, Body *h_init, int nBlocks, int nThreads);
int TestNBody(int N, int maxIt, float tstep, Body *init, Body *res);

int main(int argc, char** argv) {
    int N = 16384;
    int maxIt = 10;
    int guardarPosiciones = 0;
    char test = 'S';
    float tstep = 0.01f;
    
    if (argc >= 2) N = atoi(argv[1]);
    if (argc >= 3) maxIt = atoi(argv[2]);
    if (argc >= 4) guardarPosiciones = atoi(argv[3]);
    if (argc >= 5) test = *argv[4];

    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count < NUM_GPUS) { printf("No hay suficientes GPUs\n"); exit(0); }

    int chunk = N / NUM_GPUS;
    int nThreads = BLOCK_SIZE;
    int nBlocks = (chunk + nThreads - 1) / nThreads;

    size_t numBytesAll   = (size_t)N * sizeof(Body);
    size_t numBytesChunk = (size_t)chunk * sizeof(Body);

    double w1 = WallTime();
    for (int g = 0; g < NUM_GPUS; ++g) {
        cudaSetDevice(g);
        cudaFree(0);
    }
    double w2 = WallTime();
    double TiempoContexto = w2 - w1;

    Body *h_init, *h_all;
    CUDA_CHECK(cudaMallocHost((void**)&h_init, numBytesAll));
    CUDA_CHECK(cudaMallocHost((void**)&h_all,  numBytesAll));
    InitBodies(h_init, N);

    Body *d_mine0, *d_mine1, *d_mine2, *d_mine3;
    Body *d_all0,  *d_all1,  *d_all2,  *d_all3;

    cudaEvent_t E0, E1, E2, E3;
    cudaEvent_t X0, X1, X2, X3;

    cudaSetDevice(0);
    cudaMalloc((void**)&d_mine0, numBytesChunk);
    cudaMalloc((void**)&d_all0,  numBytesAll);
    cudaEventCreate(&E0);
    cudaEventCreate(&E1);
    cudaEventCreate(&E2);
    cudaEventCreate(&E3);
    cudaEventCreate(&X0);

    cudaSetDevice(1);
    cudaMalloc((void**)&d_mine1, numBytesChunk);
    cudaMalloc((void**)&d_all1,  numBytesAll);
    cudaEventCreate(&X1);

    cudaSetDevice(2);
    cudaMalloc((void**)&d_mine2, numBytesChunk);
    cudaMalloc((void**)&d_all2,  numBytesAll);
    cudaEventCreate(&X2);

    cudaSetDevice(3);
    cudaMalloc((void**)&d_mine3, numBytesChunk);
    cudaMalloc((void**)&d_all3,  numBytesAll);
    cudaEventCreate(&X3);

    float tHtD = 0.0f, tKer = 0.0f, tDtH = 0.0f;
    double tGlob = 0.0, tLanz = 0.0;

    for (int r = 0; r < NREP; ++r) {
        memcpy(h_all, h_init, numBytesAll);
        float eHtD = 0.0f, eKer = 0.0f, eDtH = 0.0f;
        double eLanz = 0.0;

        double gStart = WallTime();

        cudaSetDevice(0);
        cudaEventRecord(E0, 0);
        cudaMemcpyAsync(d_mine0, h_all + 0 * chunk, numBytesChunk, cudaMemcpyHostToDevice);
        cudaEventRecord(E1, 0);

        cudaSetDevice(1);
        cudaMemcpyAsync(d_mine1, h_all + 1 * chunk, numBytesChunk, cudaMemcpyHostToDevice);
        cudaSetDevice(2);
        cudaMemcpyAsync(d_mine2, h_all + 2 * chunk, numBytesChunk, cudaMemcpyHostToDevice);
        cudaSetDevice(3);
        cudaMemcpyAsync(d_mine3, h_all + 3 * chunk, numBytesChunk, cudaMemcpyHostToDevice);

        for (int it = 0; it < maxIt; ++it) {
            double lStart = WallTime();

            //GPU 0
            cudaSetDevice(0);
            cudaMemcpyAsync(d_all0, h_all, numBytesAll, cudaMemcpyHostToDevice);
            cudaEventRecord(E1, 0);
            ForceRows<<<nBlocks, nThreads>>>(d_mine0, d_all0, chunk, N, tstep);
            UpdatePositions<<<nBlocks, nThreads>>>(d_mine0, chunk, tstep);
            cudaEventRecord(E2, 0);
            cudaMemcpyAsync(h_all + 0 * chunk, d_mine0, numBytesChunk, cudaMemcpyDeviceToHost);
            cudaEventRecord(X0, 0);

            //GPU 1
            cudaSetDevice(1);
            cudaMemcpyAsync(d_all1, h_all, numBytesAll, cudaMemcpyHostToDevice);
            ForceRows<<<nBlocks, nThreads>>>(d_mine1, d_all1, chunk, N, tstep);
            UpdatePositions<<<nBlocks, nThreads>>>(d_mine1, chunk, tstep);
            cudaMemcpyAsync(h_all + 1 * chunk, d_mine1, numBytesChunk, cudaMemcpyDeviceToHost);
            cudaEventRecord(X1, 0);

            //GPU 2
            cudaSetDevice(2);
            cudaMemcpyAsync(d_all2, h_all, numBytesAll, cudaMemcpyHostToDevice);
            ForceRows<<<nBlocks, nThreads>>>(d_mine2, d_all2, chunk, N, tstep);
            UpdatePositions<<<nBlocks, nThreads>>>(d_mine2, chunk, tstep);
            cudaMemcpyAsync(h_all + 2 * chunk, d_mine2, numBytesChunk, cudaMemcpyDeviceToHost);
            cudaEventRecord(X2, 0);

            //GPU 3
            cudaSetDevice(3);
            cudaMemcpyAsync(d_all3, h_all, numBytesAll, cudaMemcpyHostToDevice);
            ForceRows<<<nBlocks, nThreads>>>(d_mine3, d_all3, chunk, N, tstep);
            UpdatePositions<<<nBlocks, nThreads>>>(d_mine3, chunk, tstep);
            cudaMemcpyAsync(h_all + 3 * chunk, d_mine3, numBytesChunk, cudaMemcpyDeviceToHost);
            cudaEventRecord(X3, 0);

            double lEnd = WallTime();
            eLanz += (lEnd - lStart) * 1000.0;

            cudaSetDevice(0);
            cudaEventSynchronize(X0);
            cudaEventSynchronize(X1);
            cudaEventSynchronize(X2);
            cudaEventSynchronize(X3);

            float kTmp = 0.0f;
            cudaEventElapsedTime(&kTmp, E1, E2);
            eKer += kTmp;
        }
        cudaSetDevice(0);
        cudaEventRecord(E3, 0);
        cudaEventSynchronize(E3);
        double gEnd = WallTime();

        double eGlob = gEnd - gStart;
        cudaEventElapsedTime(&eHtD, E0, E1);
        cudaEventElapsedTime(&eDtH, E2, E3);

        #ifdef VERBOSE
        printf("Rep %2d: HtD %8.4f | Kernel %8.4f | DtH %8.4f | Global %8.4f ms | Lanzar %8.1f us\n",
               r + 1, eHtD, eKer, eDtH, eGlob, eLanz);
        #endif

        if (r >= NREP - NULT) {
            tHtD  += eHtD;
            tKer  += eKer;
            tDtH  += eDtH;
            tGlob += eGlob;
            tLanz += eLanz;
        }
    }

    tHtD  /= NULT;
    tKer  /= NULT;
    tDtH  /= NULT;
    tGlob /= NULT;
    tLanz /= NULT;

    cudaSetDevice(0); cudaFree(d_mine0); cudaFree(d_all0);
    cudaSetDevice(1); cudaFree(d_mine1); cudaFree(d_all1);
    cudaSetDevice(2); cudaFree(d_mine2); cudaFree(d_all2);
    cudaSetDevice(3); cudaFree(d_mine3); cudaFree(d_all3);

    double flops = FLOPS_PER_INTERACTION * (double)N * (double)N * (double)maxIt;

    printf("\nKERNEL MultiGPU (4 GPUs) - N-BODY SHARED MEMORY\n");
    printf("N: %d (chunk/GPU: %d) | Iter: %d\n", N, chunk, maxIt);
    printf("nThreads: %d | nBlocks por GPU: %d\n", nThreads, nBlocks);
    printf("Usando Pinned Memory\n");
    printf("Primera llamada a CUDA: %4.3f milseg\n", TiempoContexto);
    printf("Medias de las %d ultimas de %d repeticiones:\n", NULT, NREP);
    printf("Tiempo HtD (GPU 0): %4.6f milseg\n", tHtD);
    printf("Tiempo Kernel (GPU 0, suma %d it): %4.6f milseg\n", maxIt, tKer);
    printf("Tiempo DtH (GPU 0): %4.6f milseg\n", tDtH);
    printf("Tiempo Global (WallTime 4 GPUs): %4.6f milseg\n", tGlob);
    printf("Tiempo Lanzado (CPU, %d iter x 4 GPUs): %4.1f us\n", maxIt, tLanz);
    printf("Rendimiento Global: %4.2f GFLOPS\n", flops / (1000000.0 * tGlob));
    printf("Rendimiento Kernel (estimado 4 GPUs): %4.2f GFLOPS\n", flops / (1000000.0 * tKer));

    cudaSetDevice(0);
    cudaEventDestroy(E0); cudaEventDestroy(E1); cudaEventDestroy(E2); cudaEventDestroy(E3);
    cudaEventDestroy(X0);
    cudaSetDevice(1); cudaEventDestroy(X1);
    cudaSetDevice(2); cudaEventDestroy(X2);
    cudaSetDevice(3); cudaEventDestroy(X3);
    if (guardarPosiciones) SaveFrames(N, maxIt, tstep, h_init, nBlocks, nThreads);

    if (test == 'N' || test == 'n') printf("NO TEST\n");
    else if (TestNBody(N, maxIt, tstep, h_init, h_all)) printf("TEST PASS\n");
    else printf("TEST FAIL\n");

    cudaFreeHost(h_init);
    cudaFreeHost(h_all);

    return 0;
}

double WallTime(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

void InitBodies(Body *p, int N) {
    for (int i = 0; i < N; i++) {
        p[i].x  = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
        p[i].y  = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
        p[i].z  = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
        p[i].vx = (2.0f * (rand() / (float)RAND_MAX) - 1.0f) * VEL_SCALE;
        p[i].vy = (2.0f * (rand() / (float)RAND_MAX) - 1.0f) * VEL_SCALE;
        p[i].vz = (2.0f * (rand() / (float)RAND_MAX) - 1.0f) * VEL_SCALE;
    }
}
void SavePositions(FILE *fp, const Body *p, int N, float *buf) {
  for (int i = 0; i < N; i++) {
    buf[3 * i]     = p[i].x;
    buf[3 * i + 1] = p[i].y;
    buf[3 * i + 2] = p[i].z;
  }
  fwrite(buf, sizeof(float), (size_t)N * 3, fp);
}

void SaveFrames(int N, int maxIt, float tstep, Body *h_init, int nBlocks, int nThreads) {
    int chunk = N / NUM_GPUS;
    size_t numBytesAll   = (size_t)N * sizeof(Body);
    size_t numBytesChunk = (size_t)chunk * sizeof(Body);

    // Memoria pinned en el host para copias asincronas
    Body *h_tmp = NULL;
    CUDA_CHECK(cudaMallocHost((void**)&h_tmp, numBytesAll));
    memcpy(h_tmp, h_init, numBytesAll);

    float *posBuf = (float*)malloc((size_t)N * 3 * sizeof(float));
    FILE *fp = fopen(OUTPUT_FILE, "wb");
    if (!h_tmp || !posBuf || !fp) {
        fprintf(stderr, "Error al preparar la salida %s\n", OUTPUT_FILE);
        if (fp) fclose(fp);
        if (h_tmp) cudaFreeHost(h_tmp);
        free(posBuf);
        return;
    }

    int header[2] = { N, maxIt };
    fwrite(header, sizeof(int), 2, fp);

    Body *d_mine0, *d_mine1, *d_mine2, *d_mine3;
    Body *d_all0,  *d_all1,  *d_all2,  *d_all3;
    cudaEvent_t X0, X1, X2, X3;

    cudaSetDevice(0);
    cudaMalloc((void**)&d_mine0, numBytesChunk);
    cudaMalloc((void**)&d_all0,  numBytesAll);
    cudaEventCreate(&X0);

    cudaSetDevice(1);
    cudaMalloc((void**)&d_mine1, numBytesChunk);
    cudaMalloc((void**)&d_all1,  numBytesAll);
    cudaEventCreate(&X1);

    cudaSetDevice(2);
    cudaMalloc((void**)&d_mine2, numBytesChunk);
    cudaMalloc((void**)&d_all2,  numBytesAll);
    cudaEventCreate(&X2);

    cudaSetDevice(3);
    cudaMalloc((void**)&d_mine3, numBytesChunk);
    cudaMalloc((void**)&d_all3,  numBytesAll);
    cudaEventCreate(&X3);

    cudaSetDevice(0); cudaMemcpyAsync(d_mine0, h_tmp + 0 * chunk, numBytesChunk, cudaMemcpyHostToDevice);
    cudaSetDevice(1); cudaMemcpyAsync(d_mine1, h_tmp + 1 * chunk, numBytesChunk, cudaMemcpyHostToDevice);
    cudaSetDevice(2); cudaMemcpyAsync(d_mine2, h_tmp + 2 * chunk, numBytesChunk, cudaMemcpyHostToDevice);
    cudaSetDevice(3); cudaMemcpyAsync(d_mine3, h_tmp + 3 * chunk, numBytesChunk, cudaMemcpyHostToDevice);

    for (int it = 0; it < maxIt; ++it) {
        // GPU 0
        cudaSetDevice(0);
        cudaMemcpyAsync(d_all0, h_tmp, numBytesAll, cudaMemcpyHostToDevice);
        ForceRows<<<nBlocks, nThreads>>>(d_mine0, d_all0, chunk, N, tstep);
        UpdatePositions<<<nBlocks, nThreads>>>(d_mine0, chunk, tstep);
        cudaMemcpyAsync(h_tmp + 0 * chunk, d_mine0, numBytesChunk, cudaMemcpyDeviceToHost);
        cudaEventRecord(X0, 0);

        // GPU 1
        cudaSetDevice(1);
        cudaMemcpyAsync(d_all1, h_tmp, numBytesAll, cudaMemcpyHostToDevice);
        ForceRows<<<nBlocks, nThreads>>>(d_mine1, d_all1, chunk, N, tstep);
        UpdatePositions<<<nBlocks, nThreads>>>(d_mine1, chunk, tstep);
        cudaMemcpyAsync(h_tmp + 1 * chunk, d_mine1, numBytesChunk, cudaMemcpyDeviceToHost);
        cudaEventRecord(X1, 0);

        // GPU 2
        cudaSetDevice(2);
        cudaMemcpyAsync(d_all2, h_tmp, numBytesAll, cudaMemcpyHostToDevice);
        ForceRows<<<nBlocks, nThreads>>>(d_mine2, d_all2, chunk, N, tstep);
        UpdatePositions<<<nBlocks, nThreads>>>(d_mine2, chunk, tstep);
        cudaMemcpyAsync(h_tmp + 2 * chunk, d_mine2, numBytesChunk, cudaMemcpyDeviceToHost);
        cudaEventRecord(X2, 0);

        // GPU 3
        cudaSetDevice(3);
        cudaMemcpyAsync(d_all3, h_tmp, numBytesAll, cudaMemcpyHostToDevice);
        ForceRows<<<nBlocks, nThreads>>>(d_mine3, d_all3, chunk, N, tstep);
        UpdatePositions<<<nBlocks, nThreads>>>(d_mine3, chunk, tstep);
        cudaMemcpyAsync(h_tmp + 3 * chunk, d_mine3, numBytesChunk, cudaMemcpyDeviceToHost);
        cudaEventRecord(X3, 0);

        cudaSetDevice(0);
        cudaEventSynchronize(X0);
        cudaEventSynchronize(X1);
        cudaEventSynchronize(X2);
        cudaEventSynchronize(X3);

        SavePositions(fp, h_tmp, N, posBuf);
    }

    // Liberar memoria y eventos en las 4 GPUs
    cudaSetDevice(0); cudaFree(d_mine0); cudaFree(d_all0); cudaEventDestroy(X0);
    cudaSetDevice(1); cudaFree(d_mine1); cudaFree(d_all1); cudaEventDestroy(X1);
    cudaSetDevice(2); cudaFree(d_mine2); cudaFree(d_all2); cudaEventDestroy(X2);
    cudaSetDevice(3); cudaFree(d_mine3); cudaFree(d_all3); cudaEventDestroy(X3);

    fclose(fp);
    cudaFreeHost(h_tmp);
    free(posBuf);
}

int error(float a, float b) {
    if (isnan(a) || isnan(b)) return 1;
    return fabsf(a - b) > TOL * (1.0f + fabsf(b));
}

void ForceCPU(Body *p, int N, float tstep) {
    float invN = 1.0f / (float)N;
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
        p[i].vx += tstep * invN * Fx;
        p[i].vy += tstep * invN * Fy;
        p[i].vz += tstep * invN * Fz;
    }
}

int TestNBody(int N, int maxIt, float tstep, Body *init, Body *res) {
    Body *ref = (Body*)malloc((size_t)N * sizeof(Body));
    if (!ref) return 0;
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