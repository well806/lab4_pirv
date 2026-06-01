#include <iostream>
#include <chrono>
#include <cmath>
#include <cuda_runtime.h>
#include "vector_add.h"

using namespace std;

#define N 1000000
#define THREADS_PER_BLOCK 256

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            cerr << "CUDA error: " << cudaGetErrorString(err) << endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

__global__ void vectorAddCUDA(const float* A, const float* B, float* C, int size)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < size)
    {
        C[idx] = A[idx] + B[idx];
    }
}

void vectorAddCPU(const float* A, const float* B, float* C, int size)
{
    for (int i = 0; i < size; i++)
    {
        C[i] = A[i] + B[i];
    }
}

void runVectorAdd()
{
    cout << "=== Задача 1: Параллельное сложение векторов ===" << endl;
    cout << "Размер вектора: " << N << " элементов" << endl << endl;

    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0)
    {
        cerr << "CUDA-устройство не найдено!" << endl;
        return;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    cout << "Видеокарта: " << prop.name << endl;
    cout << "Compute Capability: " << prop.major << "." << prop.minor << endl << endl;

    size_t bytes = N * sizeof(float);

    float* h_A = new float[N];
    float* h_B = new float[N];
    float* h_C_cpu = new float[N];
    float* h_C_gpu = new float[N];

    for (int i = 0; i < N; i++)
    {
        h_A[i] = sinf(i) * sinf(i);
        h_B[i] = cosf(i) * cosf(i);
    }

    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;

    CUDA_CHECK(cudaMalloc((void**)&d_A, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_B, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_C, bytes));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    int blocksPerGrid = (N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    cout << "Конфигурация запуска:" << endl;
    cout << "  Блоков в сетке: " << blocksPerGrid << endl;
    cout << "  Потоков в блоке: " << THREADS_PER_BLOCK << endl;
    cout << "  Всего потоков: " << blocksPerGrid * THREADS_PER_BLOCK << endl << endl;

    auto cpu_start = chrono::high_resolution_clock::now();
    vectorAddCPU(h_A, h_B, h_C_cpu, N);
    auto cpu_end = chrono::high_resolution_clock::now();
    double cpu_time = chrono::duration<double, milli>(cpu_end - cpu_start).count();

    vectorAddCUDA<<<blocksPerGrid, THREADS_PER_BLOCK>>>(d_A, d_B, d_C, N);

    cudaError_t kernel_err = cudaGetLastError();
    if (kernel_err != cudaSuccess)
    {
        cerr << "Ошибка ядра: " << cudaGetErrorString(kernel_err) << endl;
        cerr << "Попробуйте перекомпилировать с -arch=sm_" 
             << prop.major << prop.minor << endl;
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
        delete[] h_A; delete[] h_B; delete[] h_C_cpu; delete[] h_C_gpu;
        return;
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    vectorAddCUDA<<<blocksPerGrid, THREADS_PER_BLOCK>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float gpu_time = 0;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_time, start, stop));

    CUDA_CHECK(cudaMemcpy(h_C_gpu, d_C, bytes, cudaMemcpyDeviceToHost));

    double max_error = 0.0;
    for (int i = 0; i < N; i++)
    {
        double err = fabs(h_C_cpu[i] - h_C_gpu[i]);
        if (err > max_error) max_error = err;
    }

    cout << "Результаты:" << endl;
    cout << "  CPU время: " << cpu_time << " мс" << endl;
    cout << "  GPU время: " << gpu_time << " мс" << endl;
    if (gpu_time > 0)
        cout << "  Ускорение: " << cpu_time / gpu_time << "x" << endl;
    else
        cout << "  Ускорение: GPU слишком быстр для точного замера" << endl;
    cout << "  Макс. ошибка: " << max_error << endl;
    cout << "  Проверка (sin^2 + cos^2 = 1):" << endl;
    cout << "    C[0]=" << h_C_gpu[0] 
         << ", C[100]=" << h_C_gpu[100] 
         << ", C[" << N-1 << "]=" << h_C_gpu[N-1] << endl;

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    delete[] h_A;
    delete[] h_B;
    delete[] h_C_cpu;
    delete[] h_C_gpu;
}