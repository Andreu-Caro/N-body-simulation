#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// Para prevenir acceleraciones muy grandes en distancias cortas
#define SOFTENING 1e-9f

#define VEL_SCALE 0.1f

// Resolución de las imágenes PNG de salida
#define IMG_W 800
#define IMG_H 800

#define VIEW_RANGE 1.5f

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

void generateImage(const Body *p, int N, int iter, unsigned char *img) {
    // Lienzo (fondo negro: R=0, G=0, B=0)
    memset(img, 0, (size_t)IMG_W * IMG_H * 3);

    // Proyeccion de las coordenadas (x, y) de cada cuerpo a píxeles
    for (int i = 0; i < N; i++) {
        // Mapeamos el rango [-1.5, 1.5] al tamaño de la imagen [0, IMG_W-1]
        int px = (int)((p[i].x + VIEW_RANGE) / (2.0f * VIEW_RANGE) * IMG_W);
        int py = (int)((p[i].y + VIEW_RANGE) / (2.0f * VIEW_RANGE) * IMG_H);

        if (px >= 0 && px < IMG_W && py >= 0 && py < IMG_H) {
            int idx = (py * IMG_W + px) * 3;
            img[idx]     = 255; // R
            img[idx + 1] = 255; // G
            img[idx + 2] = 255; // B
        }
    }

    //Guardar el frame como PNG
    char filename[64];
    sprintf(filename, "frame_%04d.png", iter);
    if (!stbi_write_png(filename, IMG_W, IMG_H, 3, img, IMG_W * 3)) {
        fprintf(stderr, "Error al escribir %s\n", filename);
    }
}

int main(int argc, char** argv) {
    int N = 4096;
    int maxIt = 10;
    int guardarImagenes = 1;
    if (argc == 2) {
        N = atoi(argv[1]);
    } else if (argc > 2) {
        N = atoi(argv[1]);
        maxIt = atoi(argv[2]);
    } else if (argc > 3) {
        N = atoi(argv[1]);
        maxIt = atoi(argv[2]);
        guardarImagenes = atoi(argv[3]);
    }
    if (N <= 0 || maxIt <= 0) {
        fprintf(stderr, "Uso: %s [N] [iteraciones] [guardar_imagenes 0|1]\n", argv[0]);
        return 1;
    }
    printf("Primer paso");

    // Tiempo de cada paso
    float tstep = 0.01f;

    Body *p = (Body*)malloc(N*sizeof(Body));
    unsigned char *img = guardarImagenes ? (unsigned char*)malloc(IMG_W * IMG_H * 3) : NULL;
      printf("Segundo paso");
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
        if (guardarImagenes) {
            generateImage(p, N, it, img);
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &end);
    double texec = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;

    printf("Tiempo total: %.9f segons\n", texec);

    // Liberar memoria
    free(p);
    free(img);
}