#include <iostream>
#include <clocale>
#include "vector_add.h"
#include "brightness.h"

using namespace std;

int main()
{
    setlocale(LC_ALL, "RU");

    int choice;
    cout << "=== Лабораторная работа №4: CUDA ===" << endl;
    cout << "1. Параллельное сложение векторов (1D)" << endl;
    cout << "2. Увеличение яркости изображения (2D)" << endl;
    cout << "Выбор: ";
    cin >> choice;

    if (choice == 1)
        runVectorAdd();
    else if (choice == 2)
        runBrightness();
    else
        cout << "Неверный выбор" << endl;

    return 0;
}
