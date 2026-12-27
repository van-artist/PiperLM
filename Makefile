CMAKE_ARGS ?=
.PHONY: all configure clean
all: configure
	cmake --build build
configure:
	cmake -S . -B build -DCMAKE_BUILD_TYPE=Release $(CMAKE_ARGS)
clean:
	cmake --build build --target clean
