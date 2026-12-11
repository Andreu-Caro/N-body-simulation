#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <sys/times.h>
#include <sys/resource.h>
#include <cuda_runtime.h>

#ifndef SOFTENING
#define SOFTENING 1e-2f
#endif

#ifndef VEL_SCALE
#define VEL_SCALE 0.1f
#endif

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 1024
#endif

#if (BLOCK_SIZE & (BLOCK_SIZE - 1)) != 0
#error "BLOCK_SIZE debe ser potencia de 2"
#endif

#ifndef TILE_I
#define TILE_I 32
#endif

#ifndef PINNED
#define PINNED 0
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

#define OUTPUT_FILE "posiciones_cols.bin"
#define FLOPS_PER_INTERACTION 20.0

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    exit(1); } } while (0)

typedef struct {
    float x, y, z, vx, vy, vz;
} Body;

// Columnas (Shared Memory + Reducción en árbol por bloque + Reducción Global: 0 atomicAdd) ---
__global__ void ForceCols(const Body *p, float *d_pfx, float *d_pfy, float *d_pfz, int N) {
    __shared__ float sh_x[TILE_I];
    __shared__ float sh_y[TILE_I];
    __shared__ float sh_z[TILE_I];
    __shared__ float sh_out_x[TILE_I];
    __shared__ float sh_out_y[TILE_I];
    __shared__ float sh_out_z[TILE_I];
    __shared__ float sh_fx[BLOCK_SIZE];
    __shared__ float sh_fy[BLOCK_SIZE];
    __shared__ float sh_fz[BLOCK_SIZE];

    int tid = threadIdx.x;
    int j = blockIdx.x * blockDim.x + tid;

    float xj = 0.0f, yj = 0.0f, zj = 0.0f;
    if (j < N) {
        xj = p[j].x;
        yj = p[j].y;
        zj = p[j].z;
    }

    size_t blockOffset = (size_t)blockIdx.x * (size_t)N;

    for (int tile = 0; tile < N; tile += TILE_I) {
        if (tid < TILE_I) {
            int i = tile + tid;
            if (i < N) {
                sh_x[tid] = p[i].x;
                sh_y[tid] = p[i].y;
                sh_z[tid] = p[i].z;
            }
        }
        __syncthreads();

        int tileSize = (N - tile < TILE_I) ? (N - tile) : TILE_I;

        for (int k = 0; k < tileSize; ++k) {
            float fx = 0.0f, fy = 0.0f, fz = 0.0f;
            if (j < N) {
                float dx = xj - sh_x[k];
                float dy = yj - sh_y[k];
                float dz = zj - sh_z[k];

                float invDist = 1.0f / sqrtf(dx*dx + dy*dy + dz*dz + SOFTENING);
                float invDist3 = invDist * invDist * invDist;

                fx = dx * invDist3;
                fy = dy * invDist3;
                fz = dz * invDist3;
            }

            sh_fx[tid] = fx;
            sh_fy[tid] = fy;
            sh_fz[tid] = fz;
            __syncthreads();

            // Reducción paralela en árbol en shared memory (0 atomicAdd)
            for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    sh_fx[tid] += sh_fx[tid + stride];
                    sh_fy[tid] += sh_fy[tid + stride];
                    sh_fz[tid] += sh_fz[tid + stride];
                }
                __syncthreads();
            }

            if (tid == 0) {
                sh_out_x[k] = sh_fx[0];
                sh_out_y[k] = sh_fy[0];
                sh_out_z[k] = sh_fz[0];
            }
            __syncthreads();
        }

        // Escritura coalescida del tile en el buffer global del bloque (0 atomicAdd globales)
        if (tid < tileSize) {
            size_t outIdx = blockOffset + (size_t)(tile + tid);
            d_pfx[outIdx] = sh_out_x[tid];
            d_pfy[outIdx] = sh_out_y[tid];
            d_pfz[outIdx] = sh_out_z[tid];
        }
        __syncthreads();
    }
}

__global__ void ReduceForces(Body *p, const float *d_pfx, const float *d_pfy, const float *d_pfz,
                             int N, int nBlocks, float tstep) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float Fx = 0.0f, Fy = 0.0f, Fz = 0.0f;
        for (int b = 0; b < nBlocks; ++b) {
            size_t idx = (size_t)b * (size_t)N + (size_t)i;
            Fx += d_pfx[idx];
            Fy += d_pfy[idx];
            Fz += d_pfz[idx];
        }
        float scale = tstep / (float)N;
        p[i].vx += scale * Fx;
        p[i].vy += scale * Fy;
        p[i].vz += scale * Fz;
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

double WallTime(void);
void InitBodies(Body *p, int N);
void SavePositions(FILE *fp, const Body *p, int N, float *buf);
void SaveFrames(int N, int maxIt, float tstep, Body *h_init, int nBlocks, int nThreads);
int TestNBody(int N, int maxIt, float tstep, Body *init, Body *res);

int main(int argc, char** argv) {
    int N = 4096;
    int maxIt = 10;
    int guardarPosiciones = 0;
    float tstep = 0.01f;
    size_t numBytes;
    int nBlocks, nThreads;

    cudaEvent_t E0, E1, E2, E3;
    Body *h_p, *h_r;
    Body *d_p;
    float *d_pfx, *d_pfy, *d_pfz;
    size_t partialBytes;

    float eHtD, eKer, eDtH, eGlob;
    float tHtD = 0.0f, tKer = 0.0f, tDtH = 0.0f, tGlob = 0.0f;
    double tLanz = 0.0;
    double w1, w2, TiempoContexto;

    char test = 'S';

    if (argc >= 2) N = atoi(argv[1]);
    if (argc >= 3) maxIt = atoi(argv[2]);
    if (argc >= 4) guardarPosiciones = atoi(argv[3]);
    if (argc >= 5) test = *argv[4];

    nThreads = BLOCK_SIZE;
    nBlocks = (N + nThreads - 1) / nThreads;
    numBytes = (size_t)N * sizeof(Body);

    w1 = WallTime();
    CUDA_CHECK(cudaFree(0));
    w2 = WallTime();
    TiempoContexto = w2 - w1;

    cudaEventCreate(&E0);
    cudaEventCreate(&E1);
    cudaEventCreate(&E2);
    cudaEventCreate(&E3);

    if (PINNED) {
        CUDA_CHECK(cudaMallocHost((void**)&h_p, numBytes));
        CUDA_CHECK(cudaMallocHost((void**)&h_r, numBytes));
    } else {
        h_p = (Body*)malloc(numBytes);
        h_r = (Body*)malloc(numBytes);
    }

    InitBodies(h_p, N);
    partialBytes = (size_t)nBlocks * (size_t)N * sizeof(float);
    CUDA_CHECK(cudaMalloc((void**)&d_p, numBytes));
    CUDA_CHECK(cudaMalloc((void**)&d_pfx, partialBytes));
    CUDA_CHECK(cudaMalloc((void**)&d_pfy, partialBytes));
    CUDA_CHECK(cudaMalloc((void**)&d_pfz, partialBytes));

    for (int r = 0; r < NREP; ++r) {
        cudaEventRecord(E0, 0);
        CUDA_CHECK(cudaMemcpy(d_p, h_p, numBytes, cudaMemcpyHostToDevice));

        cudaEventRecord(E1, 0);
        w1 = WallTime();
        for (int it = 0; it < maxIt; ++it) {
            ForceCols<<<nBlocks, nThreads>>>(d_p, d_pfx, d_pfy, d_pfz, N);
            ReduceForces<<<nBlocks, nThreads>>>(d_p, d_pfx, d_pfy, d_pfz, N, nBlocks, tstep);
            UpdatePositions<<<nBlocks, nThreads>>>(d_p, N, tstep);
        }
        w2 = WallTime();
        cudaEventRecord(E2, 0);

        CUDA_CHECK(cudaMemcpy(h_r, d_p, numBytes, cudaMemcpyDeviceToHost));

        cudaEventRecord(E3, 0);
        cudaEventSynchronize(E3);
        cudaEventElapsedTime(&eHtD,  E0, E1);
        cudaEventElapsedTime(&eKer,  E1, E2);
        cudaEventElapsedTime(&eDtH,  E2, E3);
        cudaEventElapsedTime(&eGlob, E0, E3);

        if (r >= NREP - NULT) {
            tHtD  += eHtD;
            tKer  += eKer;
            tDtH  += eDtH;
            tGlob += eGlob;
            tLanz += (w2 - w1) * 1000.0;
        }
    }
    CUDA_CHECK(cudaFree(d_p));
    CUDA_CHECK(cudaFree(d_pfx));
    CUDA_CHECK(cudaFree(d_pfy));
    CUDA_CHECK(cudaFree(d_pfz));

    tHtD /= NULT; tKer /= NULT; tDtH /= NULT; tGlob /= NULT; tLanz /= NULT;
    double flops = FLOPS_PER_INTERACTION * (double)N * (double)N * (double)maxIt;

    printf("\nKERNEL POR COLUMNAS (SHARED MEMORY + 0 ATOMICS)\n");
    printf("N: %d | Iter: %d\n", N, maxIt);
    printf("nThreads: %d\n", nThreads);
    printf("nBlocks: %d\n", nBlocks);
    if (PINNED) printf("Usando Pinned Memory\n");
    else        printf("NO usa Pinned Memory\n");
    printf("Primera llamada a CUDA: %4.3f milseg\n", TiempoContexto);
    printf("Medias de las %d ultimas de %d repeticiones:\n", NULT, NREP);
    printf("Tiempo HtD: %4.6f milseg\n", tHtD);
    printf("Tiempo Kernel: %4.6f milseg\n", tKer);
    printf("Tiempo DtH: %4.6f milseg\n", tDtH);
    printf("Tiempo Global (HtD + kernel + DtH): %4.6f milseg\n", tGlob);
    printf("Tiempo Lanzado (CPU, %d lanzamientos): %4.1f us\n", 3 * maxIt, tLanz);
    printf("Rendimiento Global: %4.2f GFLOPS\n", flops / (1000000.0 * tGlob));
    printf("Rendimiento Kernel: %4.2f GFLOPS\n", flops / (1000000.0 * tKer));

    cudaEventDestroy(E0); cudaEventDestroy(E1); cudaEventDestroy(E2); cudaEventDestroy(E3);

    if (guardarPosiciones) SaveFrames(N, maxIt, tstep, h_p, nBlocks, nThreads);

    if (test == 'N' || test == 'n') printf("NO TEST\n");
    else if (TestNBody(N, maxIt, tstep, h_p, h_r)) printf("TEST PASS\n");
    else printf("TEST FAIL\n");

    if (PINNED) { cudaFreeHost(h_p); cudaFreeHost(h_r); }
    else        { free(h_p); free(h_r); }

    return 0;
}

double WallTime(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

void InitBodies(Body *p, int N) {
    srand(42);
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
    size_t numBytes = (size_t)N * sizeof(Body);
    size_t partialBytes = (size_t)nBlocks * (size_t)N * sizeof(float);
    Body *d_p;
    float *d_pfx, *d_pfy, *d_pfz;
    Body *h_tmp = (Body*)malloc(numBytes);
    float *posBuf = (float*)malloc((size_t)N * 3 * sizeof(float));
    FILE *fp = fopen(OUTPUT_FILE, "wb");
    if (!h_tmp || !posBuf || !fp) {
        if (fp) fclose(fp);
        free(h_tmp); free(posBuf);
        return;
    }
    int header[2] = { N, maxIt };
    fwrite(header, sizeof(int), 2, fp);

    CUDA_CHECK(cudaMalloc((void**)&d_p, numBytes));
    CUDA_CHECK(cudaMalloc((void**)&d_pfx, partialBytes));
    CUDA_CHECK(cudaMalloc((void**)&d_pfy, partialBytes));
    CUDA_CHECK(cudaMalloc((void**)&d_pfz, partialBytes));
    CUDA_CHECK(cudaMemcpy(d_p, h_init, numBytes, cudaMemcpyHostToDevice));

    for (int it = 0; it < maxIt; ++it) {
        ForceCols<<<nBlocks, nThreads>>>(d_p, d_pfx, d_pfy, d_pfz, N);
        ReduceForces<<<nBlocks, nThreads>>>(d_p, d_pfx, d_pfy, d_pfz, N, nBlocks, tstep);
        UpdatePositions<<<nBlocks, nThreads>>>(d_p, N, tstep);
        CUDA_CHECK(cudaMemcpy(h_tmp, d_p, numBytes, cudaMemcpyDeviceToHost));
        SavePositions(fp, h_tmp, N, posBuf);
    }
    CUDA_CHECK(cudaFree(d_p));
    CUDA_CHECK(cudaFree(d_pfx));
    CUDA_CHECK(cudaFree(d_pfy));
    CUDA_CHECK(cudaFree(d_pfz));
    fclose(fp);
    free(h_tmp);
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