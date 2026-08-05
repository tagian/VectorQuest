# g++ (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0
CXX = g++ -fopenmp -O3 -march=native

TARGET = search

SRC = src/main.cpp src/data/parse.cpp src/runtime_helper.cpp

INCLUDES = -I include/data/ -I include/ -I include/algos/ -I src/algos/

all:
	$(CXX) -o $(TARGET) $(SRC) $(INCLUDES)

clean:
	rm -f $(TARGET)
