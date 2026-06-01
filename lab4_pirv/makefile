NVCC = nvcc
FLAGS = -std=c++17

all: lab4

lab4: main.o vector_add.o brightness.o
	$(NVCC) $(FLAGS) -o lab4 main.o vector_add.o brightness.o

main.o: main.cpp vector_add.h brightness.h
	$(NVCC) $(FLAGS) -c main.cpp -o main.o

vector_add.o: vector_add.cu vector_add.h
	$(NVCC) $(FLAGS) -c vector_add.cu -o vector_add.o

brightness.o: brightness.cu brightness.h
	$(NVCC) $(FLAGS) -c brightness.cu -o brightness.o

clean:
	rm -f *.o lab4