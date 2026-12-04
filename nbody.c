#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

// Para prevenir acceleraciones muy grandes en distancias cortas
#define SOFTENING 1e-2f

#define VEL_SCALE 0.1f

// Archivo binario de salida con las posiciones por frame
#define OUTPUT_FILE "posiciones.bin"

typedef struct {
    float x, y, z, vx, vy, vz;
} Body;

void randomizeBodies(Body *p, int N) {
    for (int i = 0; i < N; i++) {
        p[i].x = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
        p[i].y = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
        p[i].z = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
        p[i].vx = (2.0f * (rand() / (float)RAND_MAX) - 1.0f) * VEL_SCALE;
        p[i].vy = (2.0f * (rand() / (float)RAND_MAX) - 1.0f) * VEL_SCALE;
        p[i].vz = (2.0f * (rand() / (float)RAND_MAX) - 1.0f) * VEL_SCALE;
    }
}

void Force(Body *p, int N, float tstep) {
    float invN = 1.0f / (float)N;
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
        // Actualizar velocidades (masa normalizada a 1/N)
        p[i].vx += tstep * invN * Fx;
        p[i].vy += tstep * invN * Fy;
        p[i].vz += tstep * invN * Fz;
    }
}

void savePositions(FILE *fp, const Body *p, int N, float *buf) {
    for (int i = 0; i < N; i++) {
        buf[3 * i]     = p[i].x;
        buf[3 * i + 1] = p[i].y;
        buf[3 * i + 2] = p[i].z;
    }
    fwrite(buf, sizeof(float), (size_t)N * 3, fp);
}

int main(int argc, char** argv) {
    int N = 4096;
    int maxIt = 10;
    int guardarPosiciones = 1;
    if (argc >= 2) {
        N = atoi(argv[1]);
    }
    if (argc >= 3) {
        maxIt = atoi(argv[2]);
    }
    if (argc >= 4) {
        guardarPosiciones = atoi(argv[3]);
    }
    if (N <= 0 || maxIt <= 0) {
        fprintf(stderr, "Uso: %s [N] [iteraciones] [guardar_posiciones 0|1]\n", argv[0]);
        return 1;
    }
    printf("Primer paso\n");

    // Tiempo de cada paso
    float tstep = 0.01f;

    Body *p = (Body*)malloc(N*sizeof(Body));
    float *posBuf = NULL;
    FILE *fp = NULL;
    if (guardarPosiciones) {
        fp = fopen(OUTPUT_FILE, "wb");
        if (!fp) {
            fprintf(stderr, "Error al abrir %s para escritura\n", OUTPUT_FILE);
            free(p);
            return 1;
        }
        posBuf = (float*)malloc((size_t)N * 3 * sizeof(float));
        // Cabecera binaria: N (int) y maxIt (int)
        int header[2] = { N, maxIt };
        fwrite(header, sizeof(int), 2, fp);
    }
    printf("Segundo paso\n");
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

        // Guardar posiciones del frame
        if (fp) {
            savePositions(fp, p, N, posBuf);
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &end);
    double texec = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;

    printf("Tiempo total: %.9f segons\n", texec);

    // Liberar memoria y cerrar archivo
    if (fp) {
        fclose(fp);
    }
    free(posBuf);
    free(p);
    return 0;
}