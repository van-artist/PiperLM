SRC_DIR := ./src
BUILD_DIR := build

# 所有源文件
CPP_SRCS := $(shell find $(SRC_DIR) -name '*.cpp')

# 对应的目标 .o 文件路径
CPP_OBJS := $(patsubst $(SRC_DIR)/%.cpp, $(BUILD_DIR)/%.o, $(CPP_SRCS))

# 所有对象文件
OBJS := $(CPP_OBJS)

# 额外链接选项
ROCM_LIB_PATH := /public/software/compiler/rocm/dtk-25.04/hipblas/lib
LDFLAGS := -L$(ROCM_LIB_PATH)
LIBS := -lhipblas

# 最终目标 muduo
muduo: $(OBJS)
	hipcc $(OBJS) -O3 $(LDFLAGS) $(LIBS) -o $@

# 目标规则
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp
	@mkdir -p $(dir $@)
	hipcc -w -O3 -std=c++17 -I. -I$(SRC_DIR)/model -I$(SRC_DIR)/backend -I$(SRC_DIR)/infer -I$(SRC_DIR)/tokenizer -c $< -o $@

# 清理
clean:
	rm -rf $(BUILD_DIR) muduo
