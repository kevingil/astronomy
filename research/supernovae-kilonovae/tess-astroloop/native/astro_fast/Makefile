CXX ?= clang++
CXXFLAGS_COMMON = -std=c++20 -fno-exceptions -Wall -Wextra -Wno-unused-parameter -Iinclude -Isrc
CXXFLAGS_REL = $(CXXFLAGS_COMMON) -O3 -mcpu=native
CXXFLAGS_DBG = $(CXXFLAGS_COMMON) -O1 -g -fsanitize=address,undefined

SRCS = src/stage1_features.cpp src/stage1_proposals.cpp src/stage2_cube.cpp src/shard_loader.cpp src/c_api.cpp
OBJS = $(SRCS:src/%.cpp=build/%.o)
LIB  = build/libastro_fast.dylib
TEST = build/test_native_unit

.PHONY: all debug test clean

LDFLAGS = -framework Accelerate

all: $(LIB)

build:
	@mkdir -p build

build/%.o: src/%.cpp include/astro_fast.h src/stats_simd.hpp src/linalg_small.hpp | build
	$(CXX) $(CXXFLAGS_REL) -fPIC -c $< -o $@

$(LIB): $(OBJS)
	$(CXX) $(CXXFLAGS_REL) -shared $^ $(LDFLAGS) -o $@

debug: | build
	$(CXX) $(CXXFLAGS_DBG) -fPIC -shared $(SRCS) $(LDFLAGS) -o $(LIB)

test: | build
	$(CXX) $(CXXFLAGS_REL) $(SRCS) tests/test_native_unit.cpp $(LDFLAGS) -o $(TEST)
	./$(TEST)

clean:
	rm -rf build .zig-cache zig-out
