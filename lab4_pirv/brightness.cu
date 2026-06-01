#include <iostream>
#include <chrono>
#include <cstdlib>
#include <cuda_runtime.h>
#include "brightness.h"

using namespace std;

#define WIDTH 1024
#define HEIGHT 1024
#define DELTA 50
#define BLOCK_X 16
#define BLOCK_Y 16

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            cerr << "CUDA error: " << cudaGetErrorString(err) << endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

__global__ void increaseBrightnessCUDA(unsigned char* input, unsigned char* output,
                                       int width, int height, int delta)
{
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;

    if (x < width && y < height)
    {
        int idx = y * width + x;
        int val = (int)input[idx] + delta;
        output[idx] = (val > 255) ? 255 : (unsigned char)val;
    }
}

void increaseBrightnessCPU(unsigned char* input, unsigned char* output,
                           int width, int height, int delta)
{
    for (int y = 0; y < height; y++)
    {
        for (int x = 0; x < width; x++)
        {
            int idx = y * width + x;
            int val = (int)input[idx] + delta;
            output[idx] = (val > 255) ? 255 : (unsigned char)val;
        }
    }
}

void runBrightness()
{
    cout << "=== Задача 2: Увеличение яркости изображения ===" << endl;
    cout << "Размер изображения: " << WIDTH << "x" << HEIGHT << endl;
    cout << "Увеличение яркости на: " << DELTA << endl << endl;

    size_t bytes = WIDTH * HEIGHT * sizeof(unsigned char);

    unsigned char* h_input = new unsigned char[WIDTH * HEIGHT];
    unsigned char* h_output_cpu = new unsigned char[WIDTH * HEIGHT];
    unsigned char* h_output_gpu = new unsigned char[WIDTH * HEIGHT];

    srand(42);
    for (int i = 0; i < WIDTH * HEIGHT; i++)
    {
        h_input[i] = rand() % 256;
    }

    unsigned char* d_input = nullptr;
    unsigned char* d_output = nullptr;

    CUDA_CHECK(cudaMalloc((void**)&d_input, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_output, bytes));

    CUDA_CHECK(cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice));

    dim3 threadsPerBlock(BLOCK_X, BLOCK_Y);
    dim3 blocksPerGrid((WIDTH + BLOCK_X - 1) / BLOCK_X,
                       (HEIGHT + BLOCK_Y - 1) / BLOCK_Y);

    cout << "Конфигурация запуска (2D):" << endl;
    cout << "  Блоки в сетке: " << blocksPerGrid.x << "x" << blocksPerGrid.y
         << " = " << blocksPerGrid.x * blocksPerGrid.y << endl;
    cout << "  Потоки в блоке: " << threadsPerBlock.x << "x" << threadsPerBlock.y
         << " = " << threadsPerBlock.x * threadsPerBlock.y << endl;
    cout << "  Всего потоков: " << blocksPerGrid.x * blocksPerGrid.y
         * threadsPerBlock.x * threadsPerBlock.y << endl << endl;

    auto cpu_start = chrono::high_resolution_clock::now();
    increaseBrightnessCPU(h_input, h_output_cpu, WIDTH, HEIGHT, DELTA);
    auto cpu_end = chrono::high_resolution_clock::now();
    double cpu_time = chrono::duration<double, milli>(cpu_end - cpu_start).count();

    increaseBrightnessCUDA<<<blocksPerGrid, threadsPerBlock>>>(d_input, d_output, WIDTH, HEIGHT, DELTA);

    cudaError_t kernel_err = cudaGetLastError();
    if (kernel_err != cudaSuccess)
    {
        cerr << "Ошибка ядра: " << cudaGetErrorString(kernel_err) << endl;
        cudaFree(d_input); cudaFree(d_output);
        delete[] h_input; delete[] h_output_cpu; delete[] h_output_gpu;
        return;
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    increaseBrightnessCUDA<<<blocksPerGrid, threadsPerBlock>>>(d_input, d_output, WIDTH, HEIGHT, DELTA);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float gpu_time = 0;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_time, start, stop));

    CUDA_CHECK(cudaMemcpy(h_output_gpu, d_output, bytes, cudaMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < WIDTH * HEIGHT; i++)
    {
        if (h_output_cpu[i] != h_output_gpu[i])
        {
            errors++;
        }
    }

    cout << "Результаты:" << endl;
    cout << "  CPU время: " << cpu_time << " мс" << endl;
    cout << "  GPU время: " << gpu_time << " мс" << endl;
    if (gpu_time > 0)
        cout << "  Ускорение: " << cpu_time / gpu_time << "x" << endl;
    else
        cout << "  Ускорение: GPU слишком быстр для точного замера" << endl;
    cout << "  Расхождений: " << errors << endl;
    cout << "  Примеры пикселей:" << endl;
    cout << "    [0,0]: " << (int)h_input[0] << " -> " << (int)h_output_gpu[0] << endl;
    cout << "    [512,512]: " << (int)h_input[512*WIDTH+512] << " -> "
         << (int)h_output_gpu[512*WIDTH+512] << endl;

    cudaFree(d_input);
    cudaFree(d_output);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    delete[] h_input;
    delete[] h_output_cpu;
    delete[] h_output_gpu;
}