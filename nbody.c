#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

// Para prevenir acceleraciones muy grandes en distancias cortas
#define SOFTENING 1e-9f

typedef struct {
    float x, y, z, vx, vy, vz;
} Body;

void randomizeBodies(Body *p, int N) {
    for (int i = 0; i < N; i++) {
        p[i].x = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
        p[i].y = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
        p[i].z = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
        p[i].vx = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
        p[i].vy = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
        p[i].vz = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
    }
}

void Force(Body *p, int N, float tstep) {
    for (int i = 0; i < N; ++i) {
        float Fx = 0.0f; float Fy = 0.0f; float Fz = 0.0f;
        // Para cada partícula
        for (int j = 0; j < N; ++j) {
            float dx = p[j].x - p[i].x;
            float dy = p[j].y - p[i].y;
            float dz = p[j].z - p[i].z;

            // 1 / (|rj-ri|^2 + SOFTENING)^(3/2)
            float invDist = 1.0f / sqrtf(dx*dx + dy*dy + dz*dz + SOFTENING);
            float invDist3 = invDist*invDist*invDist;

            Fx += dx*invDist3;
            Fy += dy*invDist3;
            Fz += dz*invDist3;
        }
        // Actualizar velocidades
        p[i].vx += tstep*Fx;
        p[i].vy += tstep*Fy;
        p[i].vz += tstep*Fz;
    }
}

int main(int argc, char** argv) {
    int N = 4096;
    int maxIt = 10;
    if (argc == 2) {
        N = atoi(argv[1]);
    } else if (argc > 2) {
        maxIt = atoi(argv[2]);
    }
    // Tiempo de cada paso
    float tstep = 0.01f;

    Body *p = (Body*)malloc(N*sizeof(Body));
    randomizeBodies(p, N);

    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (int it = 0; it < maxIt; ++it) {
        Force(p, N, tstep);

        for (int i = 0; i < N; i++) {
            p[i].x += p[i].vx*tstep;
            p[i].y += p[i].vy*tstep;
            p[i].z += p[i].vz*tstep;
        }

        // Codigo imagen
    }
    clock_gettime(CLOCK_MONOTONIC, &end);
    double texec = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;

    printf("Tiempo total: %.9f segons\n", texec);

    // Liberar memoria
    free(p);
}