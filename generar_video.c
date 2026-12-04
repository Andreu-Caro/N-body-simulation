#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Resolución del video
#define IMG_W 800
#define IMG_H 800

#define VIEW_RANGE 1.5f

static void renderFrame(const float *pos, int N, unsigned char *img) {
    // Lienzo (fondo negro: R=0, G=0, B=0)
    memset(img, 0, (size_t)IMG_W * IMG_H * 3);

    // Proyección de las coordenadas (x, y) de cada cuerpo a píxeles
    for (int i = 0; i < N; i++) {
        float x = pos[3 * i];
        float y = pos[3 * i + 1];

        int px = (int)((x + VIEW_RANGE) / (2.0f * VIEW_RANGE) * IMG_W);
        int py = (int)((y + VIEW_RANGE) / (2.0f * VIEW_RANGE) * IMG_H);

        if (px >= 0 && px < IMG_W && py >= 0 && py < IMG_H) {
            int idx = (py * IMG_W + px) * 3;
            img[idx]     = 255; // R
            img[idx + 1] = 255; // G
            img[idx + 2] = 255; // B
        }
    }
}

int main(int argc, char **argv) {
    const char *inputFile  = (argc >= 2) ? argv[1] : "posiciones.bin";
    const char *outputFile = (argc >= 3) ? argv[2] : "simulacion.mp4";
    int fps                = (argc >= 4) ? atoi(argv[3]) : 30;

    if (fps <= 0) {
        fprintf(stderr, "Uso: %s [posiciones.bin] [simulacion.mp4] [fps]\n", argv[0]);
        return 1;
    }

    FILE *fp = fopen(inputFile, "rb");
    if (!fp) {
        fprintf(stderr, "Error al abrir %s para lectura\n", inputFile);
        return 1;
    }

    int header[2];
    if (fread(header, sizeof(int), 2, fp) != 2) {
        fprintf(stderr, "Error al leer la cabecera de %s\n", inputFile);
        fclose(fp);
        return 1;
    }

    int N = header[0];
    int frames = header[1];
    if (N <= 0 || frames <= 0) {
        fprintf(stderr, "Cabecera inválida en %s (N=%d, frames=%d)\n", inputFile, N, frames);
        fclose(fp);
        return 1;
    }

    printf("Leyendo %s: %d partículas, %d frames\n", inputFile, N, frames);

    size_t frameBytes = (size_t)IMG_W * IMG_H * 3;
    float *pos = (float *)malloc((size_t)N * 3 * sizeof(float));
    unsigned char *img = (unsigned char *)malloc(frameBytes);
    if (!pos || !img) {
        fprintf(stderr, "Error al reservar memoria\n");
        free(pos);
        free(img);
        fclose(fp);
        return 1;
    }

    // Abrir pipe directo a ffmpeg recibiendo frames RGB24 por stdin
    char cmd[512];
    snprintf(cmd, sizeof(cmd),
             "ffmpeg -y -f rawvideo -vcodec rawvideo -pix_fmt rgb24 -s %dx%d -r %d -i - "
             "-c:v libx264 -pix_fmt yuv420p \"%s\"",
             IMG_W, IMG_H, fps, outputFile);

    printf("Generando video: %s\n", cmd);
    FILE *ffmpeg = popen(cmd, "w");
    if (!ffmpeg) {
        fprintf(stderr, "Error al abrir el pipe hacia ffmpeg\n");
        free(pos);
        free(img);
        fclose(fp);
        return 1;
    }

    int ok = 1;
    for (int it = 0; it < frames; it++) {
        size_t leidos = fread(pos, sizeof(float), (size_t)N * 3, fp);
        if (leidos != (size_t)N * 3) {
            fprintf(stderr, "Aviso: fin de archivo inesperado en el frame %d\n", it);
            break;
        }
        renderFrame(pos, N, img);
        if (fwrite(img, 1, frameBytes, ffmpeg) != frameBytes) {
            fprintf(stderr, "Error al enviar el frame %d a ffmpeg\n", it);
            ok = 0;
            break;
        }
    }

    int ret = pclose(ffmpeg);
    fclose(fp);
    free(pos);
    free(img);

    if (!ok || ret != 0) {
        fprintf(stderr, "Error al generar el video con ffmpeg (código %d)\n", ret);
        return 1;
    }

    printf("Video generado correctamente en %s\n", outputFile);
    return 0;
}
