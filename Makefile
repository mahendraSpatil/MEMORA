# Memora - context-aware memory eviction
#
#   make            build bin/memora and bin/memora_tests
#   make test       build and run the validation suite
#   make demo       one configuration, table on stdout
#   make trace      one 16-node graph, every step printed (viva demo)
#   make web        website on the C++ engine (tools/serve.py)
#   make results    every sweep to results/*.csv
#   make figures    charts from the CSVs (needs python3 + matplotlib)
#   make clean

CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic -Iinclude
LDFLAGS  ?=
# -MMD -MP: track header dependencies, so editing a header (say, a struct in
# policies.hpp) rebuilds every object that includes it instead of linking
# objects compiled against the old layout.
DEPFLAGS := -MMD -MP

SRC      := $(filter-out src/main.cpp,$(wildcard src/*.cpp))
OBJ      := $(patsubst src/%.cpp,build/%.o,$(SRC))
MAIN_OBJ := build/main.o
TEST_OBJ := build/test_main.o

.PHONY: all test demo trace web results figures clean

all: bin/memora bin/memora_tests

build/%.o: src/%.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

build/test_main.o: tests/test_main.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

bin/memora: $(OBJ) $(MAIN_OBJ)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

bin/memora_tests: $(OBJ) $(TEST_OBJ)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

test: bin/memora_tests
	./bin/memora_tests

demo: bin/memora
	./bin/memora --demo

trace: bin/memora
	./bin/memora --trace

web: bin/memora
	python3 tools/serve.py

results: bin/memora
	./bin/memora --all

figures:
	python3 tools/plot.py

clean:
	rm -rf build bin

-include $(OBJ:.o=.d) $(MAIN_OBJ:.o=.d) $(TEST_OBJ:.o=.d)
