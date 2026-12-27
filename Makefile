HIPCXX ?= hipcc
.PHONY: all configure clean
all: configure
	cmake --build build
configure:
	cmake -S . -B build -DCMAKE_CXX_COMPILER=$(HIPCXX) -DCMAKE_BUILD_TYPE=Release $(CMAKE_ARGS)
clean:
	cmake --build build --target clean
