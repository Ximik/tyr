# Objects depend on this Makefile, so editing it rebuilds them.
TYR_MAKEFILE := $(lastword $(MAKEFILE_LIST))
.DEFAULT_GOAL := all

# Detect Lean
ifndef LEAN_HOME
LEAN ?= lean
LEAN_HOME := $(shell $(LEAN) --print-prefix)
endif

LEAN_INCLUDE := $(LEAN_HOME)/include

# Detect LIBTORCH


# External dependencies root (wheels/ and git/, populated by deps/fetch.sh).
# Set TYR_EXTERNAL_DIR to share one fetched tree across multiple checkouts or
# downstream Lake packages.
ifneq ($(strip $(TYR_EXTERNAL_DIR)),)
EXTERNAL_DIR := $(TYR_EXTERNAL_DIR)
else
EXTERNAL_DIR := ../external
endif

# TORCH FLAGS
TORCHDIR=$(EXTERNAL_DIR)/wheels/torch
TORCH_INC_FLAGS=-isystem $(TORCHDIR)/include -isystem $(TORCHDIR)/include/torch/csrc/api/include -isystem $(TORCHDIR)/include/TH -isystem $(TORCHDIR)/include/THC
TORCH_LIBPATH=$(TORCHDIR)/lib
TORCH_CUDA_VENDOR_LIBPATH=$(EXTERNAL_DIR)/wheels/nvidia/cu13/lib
GLOO_DIR ?= $(EXTERNAL_DIR)/git/gloo
SOXR_DIR=$(EXTERNAL_DIR)/git/soxr
SOXR_BUILD_DIR=build/soxr
SOXR_INC_FLAGS=-I$(SOXR_DIR)/src -I$(SOXR_BUILD_DIR)
SOXR_LIBPATH=$(SOXR_BUILD_DIR)/src
SOXR_LIB=$(SOXR_LIBPATH)/libsoxr.a
SOXR_OBJ_DIR=$(SOXR_BUILD_DIR)/obj
SOXR_CONFIG=$(SOXR_BUILD_DIR)/soxr-config.h
SOXR_SRCS := soxr data-io dbesi0 filter fft4g64 cr cr32 fft4g32 cr64 vr32
SOXR_OBJS := $(addprefix $(SOXR_OBJ_DIR)/,$(addsuffix .o,$(SOXR_SRCS)))
SOXR_CFLAGS := -std=gnu89 -O3 -fPIC -I$(SOXR_DIR)/src -I$(SOXR_BUILD_DIR) -DSOXR_LIB

# ARROW/PARQUET FLAGS
# The Arrow and Parquet libraries of the pyarrow wheel fetched by deps/fetch.sh,
# linked by file name (they carry the version, e.g. libarrow.so.2500).
UNAME_S := $(shell uname -s)
ARROW_DIR := $(EXTERNAL_DIR)/wheels/pyarrow
ifeq ($(UNAME_S),Darwin)
ARROW_LIBS := $(wildcard $(ARROW_DIR)/libarrow.*.dylib $(ARROW_DIR)/libparquet.*.dylib)
else
ARROW_LIBS := $(wildcard $(ARROW_DIR)/libarrow.so.* $(ARROW_DIR)/libparquet.so.*)
endif
ARROW_INC_FLAGS := -isystem $(ARROW_DIR)/include
ARROW_LINK_FLAGS := $(ARROW_LIBS)


# HTTP (cpp-httplib over Mbed TLS), root certificates (certifi's cacert.pem),
# archives (miniz) and audio devices (miniaudio), all from deps/git.lock and
# compiled into libTyrC.
HTTPLIB_DIR := $(EXTERNAL_DIR)/git/cpp-httplib
MBEDTLS_DIR := $(EXTERNAL_DIR)/git/mbedtls
CERTIFI_DIR := $(EXTERNAL_DIR)/git/certifi
MINIZ_DIR := $(EXTERNAL_DIR)/git/miniz
MINIAUDIO_DIR := $(EXTERNAL_DIR)/git/miniaudio
MBEDTLS_CONFIG_FLAG := -DMBEDTLS_USER_CONFIG_FILE='"tyr_mbedtls_config.h"'
MBEDTLS_BUILD_DIR := build/mbedtls
MBEDTLS_LIB := $(MBEDTLS_BUILD_DIR)/libmbedtls.a
MBEDTLS_SRCS := $(notdir $(wildcard $(MBEDTLS_DIR)/library/*.c))
MBEDTLS_OBJS := $(addprefix $(MBEDTLS_BUILD_DIR)/obj/,$(MBEDTLS_SRCS:.c=.o))
MBEDTLS_CFLAGS := -std=c99 -O2 -fPIC -I$(MBEDTLS_DIR)/include -I$(MBEDTLS_DIR)/library -Iinclude $(MBEDTLS_CONFIG_FLAG)
MINIZ_BUILD_DIR := build/miniz
MINIZ_LIB := $(MINIZ_BUILD_DIR)/libminiz.a
MINIZ_SRCS := miniz miniz_tdef miniz_tinfl miniz_zip
MINIZ_OBJS := $(addprefix $(MINIZ_BUILD_DIR)/obj/,$(addsuffix .o,$(MINIZ_SRCS)))
MINIZ_DEFINES := -DMINIZ_NO_ZLIB_COMPATIBLE_NAMES -DMINIZ_NO_ARCHIVE_WRITING_APIS -DMINIZ_NO_TIME
MINIZ_CFLAGS := -std=gnu99 -O2 -fPIC -I$(MINIZ_DIR) -I$(MINIZ_BUILD_DIR) $(MINIZ_DEFINES)
MINIZ_EXPORT_H := $(MINIZ_BUILD_DIR)/miniz_export.h
MINIAUDIO_BUILD_DIR := build/miniaudio
MINIAUDIO_LIB := $(MINIAUDIO_BUILD_DIR)/libminiaudio.a
MINIAUDIO_OBJS := $(MINIAUDIO_BUILD_DIR)/obj/miniaudio.o
# Only the device API. On Linux miniaudio dlopens ALSA, PulseAudio or JACK at
# run time, so the build needs none of them. On macOS it links CoreAudio
# directly: its run-time loading of the frameworks fails notarization.
MINIAUDIO_DEFINES := -DMA_NO_DECODING -DMA_NO_ENCODING -DMA_NO_GENERATION \
	-DMA_NO_RESOURCE_MANAGER -DMA_NO_NODE_GRAPH -DMA_NO_ENGINE
ifeq ($(UNAME_S),Darwin)
MINIAUDIO_DEFINES += -DMA_NO_RUNTIME_LINKING
MINIAUDIO_LINK_FLAGS := -framework CoreFoundation -framework CoreAudio -framework AudioToolbox
else
MINIAUDIO_LINK_FLAGS := -ldl -lpthread -lm
endif
MINIAUDIO_CFLAGS := -std=gnu99 -O2 -fPIC -I$(MINIAUDIO_DIR) $(MINIAUDIO_DEFINES)
CA_BUNDLE_SRC := build/tyr_ca_bundle.cpp

# Image and video decoding: FFmpeg with its PNG decoder's zlib, from
# deps/git.lock and compiled into libTyrC. Only the decoders, demuxers and
# parsers listed here are built; --disable-autodetect keeps FFmpeg from
# picking up whatever libraries the build machine has.
ZLIB_DIR := $(EXTERNAL_DIR)/git/zlib
ZLIB_BUILD_DIR := build/zlib
ZLIB_LIB := $(ZLIB_BUILD_DIR)/libz.a
ZLIB_SRCS := adler32 compress crc32 deflate infback inffast inflate inftrees trees uncompr zutil
ZLIB_OBJS := $(addprefix $(ZLIB_BUILD_DIR)/obj/,$(addsuffix .o,$(ZLIB_SRCS)))
ZLIB_CFLAGS := -O2 -fPIC -I$(ZLIB_DIR)
FFMPEG_DIR := $(EXTERNAL_DIR)/git/ffmpeg
FFMPEG_BUILD_DIR := build/ffmpeg
FFMPEG_PREFIX := $(FFMPEG_BUILD_DIR)/install
FFMPEG_STAMP := $(FFMPEG_PREFIX)/built
FFMPEG_LIBS := $(addprefix $(FFMPEG_PREFIX)/lib/,libavformat.a libavcodec.a libswscale.a libavutil.a)
FFMPEG_CONFIGURE_FLAGS := --disable-everything --disable-autodetect --disable-programs \
	--disable-doc --disable-network --disable-debug --disable-avdevice --disable-avfilter \
	--disable-swresample --enable-static --disable-shared --enable-pic --enable-zlib \
	--enable-protocol=file \
	--enable-demuxer=mov,matroska,image2,image_png_pipe,image_jpeg_pipe \
	--enable-decoder=h264,hevc,vp9,png,mjpeg \
	--enable-parser=h264,hevc,vp9,png,mjpeg
FFMPEG_ARGS := $(FFMPEG_BUILD_DIR)/configure-args.txt



# Config

MKPATH := mkdir -p
RMPATH := rm -rf

AR := ar
CC := gcc
CXX := c++
# CUDA_HOME is passed by lakefile.lean from `lake -R -Kcuda=...`, which also
# checks it against the fetched libtorch. Unset or empty: CPU build.
ifneq ($(strip $(CUDA_HOME)),)
NVCC := $(CUDA_HOME)/bin/nvcc
HAS_NVCC := 1
CUDA_MAJOR_VERSION := $(shell $(NVCC) --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\)\..*/\1/p' | head -n1)
else
HAS_NVCC := 0
endif
CUDA_INC_FLAGS :=
HAS_CUDA_TOOLKIT := 0
CUDA_LIB_FLAGS :=
ifeq ($(HAS_NVCC),1)
ifneq ($(wildcard $(CUDA_HOME)/include/cuda_runtime.h),)
CUDA_INC_FLAGS += -I$(CUDA_HOME)/include
endif
ifneq ($(wildcard $(CUDA_HOME)/include/cuda_runtime_api.h),)
HAS_CUDA_TOOLKIT := 1
endif
CUBLASLT_LINK_FLAG := -lcublasLt
ifneq ($(wildcard $(TORCH_CUDA_VENDOR_LIBPATH)/libcublasLt.so*),)
CUDA_LIB_FLAGS += -L$(TORCH_CUDA_VENDOR_LIBPATH)
CUBLASLT_LINK_FLAG := -l:libcublasLt.so.13
endif
ifneq ($(wildcard $(CUDA_HOME)/lib64),)
CUDA_LIB_FLAGS += -L$(CUDA_HOME)/lib64
endif
ifneq ($(wildcard $(CUDA_HOME)/targets/aarch64-linux/lib),)
CUDA_LIB_FLAGS += -L$(CUDA_HOME)/targets/aarch64-linux/lib
endif
ifeq ($(HAS_CUDA_TOOLKIT),1)
CUDA_LIB_FLAGS += $(CUBLASLT_LINK_FLAG)
endif
endif
NCCL_ROOT ?= $(EXTERNAL_DIR)/wheels/nvidia/nccl
NCCL_INC_FLAGS :=
ifneq ($(wildcard $(NCCL_ROOT)/include/nccl.h),)
NCCL_INC_FLAGS += -I$(NCCL_ROOT)/include
endif
NCCL_LIB_FLAGS :=
ifneq ($(wildcard $(NCCL_ROOT)/lib),)
NCCL_LIB_FLAGS += -L$(NCCL_ROOT)/lib
endif
CXX_STD ?= c++20
CXX_STD_FLAG := --std=$(CXX_STD)
EXTRA_CXX_FLAGS := -fPIC -O3 -Wall -Wno-sign-compare \
		 -Wunused-parameter -Wno-missing-field-initializers -Wno-comment
NVCCFLAGS := -std=c++20 -O3 --use_fast_math --expt-extended-lambda --expt-relaxed-constexpr
NVCCFLAGS += -lineinfo -Xcompiler -fPIC
NVCCFLAGS += -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__
NVCCFLAGS += -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__

# Physical GPU target (controls generated SASS).
# Set by lakefile.lean from `-Kgpu`; H100 when building without CUDA.
GPU ?= H100

ifeq ($(GPU),H100)
GPU_ARCH := 90a
else ifeq ($(GPU),A100)
GPU_ARCH := 80a
else ifeq ($(GPU),B200)
GPU_ARCH := 100a
else ifeq ($(GPU),B300)
GPU_ARCH := 103a
else ifeq ($(GPU),GB10)
GPU_ARCH := 121
else
$(error Unsupported GPU: $(GPU). Use -Kgpu=H100, A100, B200, B300 or GB10)
endif
GPU_COMPUTE := compute_$(GPU_ARCH)
GPU_CODE := sm_$(GPU_ARCH)

NVCCFLAGS += -gencode arch=$(GPU_COMPUTE),code=$(GPU_CODE)

# The pinned torch wheels include Gloo's implementation but omit its public
# headers. deps/git.lock supplies the exact matching upstream header revision.
TORCH_INC_FLAGS += -isystem $(GLOO_DIR)

# Optional distributed backend toggles based on available LibTorch artifacts.
ifneq ($(wildcard $(TORCHDIR)/include/torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp),)
ifneq ($(wildcard $(TORCH_LIBPATH)/libtorch_cuda.*),)
ifneq ($(wildcard $(TORCH_LIBPATH)/libc10_cuda.*),)
ifneq ($(strip $(NCCL_INC_FLAGS)),)
EXTRA_CXX_FLAGS += -DUSE_C10D_NCCL
TORCH_CUDA_LINK_FLAGS := -ltorch_cuda -lc10_cuda
endif
endif
endif
endif

# Clang-only warning flag (unsupported by GCC).
ifneq ($(findstring clang,$(shell $(CXX) --version 2>/dev/null)),)
EXTRA_CXX_FLAGS += -Winconsistent-missing-override
endif

SRC_DIR := src
HDR_DIR := include
OUT_DIR := build
TOOLS_DIR := tools
BUILD_FLAGS := $(OUT_DIR)/build-flags.txt

SRCS := \
	tyr.cpp\
	tyr_gated_delta.cpp\
	tyr_distributed.cpp\
	tyr_polar.cpp\
	tyr_media_stub.cpp\
	tyr_parquet.cpp\
	tyr_http.cpp\
	tyr_archive.cpp\
	tyr_audio.cpp\
	tyr_media.cpp
MM_SRCS :=
ifeq ($(UNAME_S),Darwin)
MM_SRCS += apple_mps.mm
MM_SRCS += apple_vl_processor.mm
APPLE_FRAMEWORK_FLAGS := \
	-framework Foundation \
	-framework CoreFoundation \
	-framework Metal \
	-framework CoreGraphics \
	-framework ImageIO \
	-framework AVFoundation \
	-framework CoreMedia \
	-framework CoreVideo \
	-framework VideoToolbox \
	-framework Accelerate
else
APPLE_FRAMEWORK_FLAGS :=
endif
# tyr_laguna_moe.cu (fused NVFP4 MoE expert forward) is arch-portable CUDA and
# compiles for every selected GPU target.
ifeq ($(HAS_NVCC),1)
CU_SRCS := $(SRC_DIR)/tyr_laguna_moe.cu
else
CU_SRCS :=
endif
# Without NVCC, src/tyr_laguna_moe.cu is not compiled. Compile its non-CUDA
# stub branch (the #ifndef __CUDACC__ section of
# the same file) as plain C++ so the `lean_torch_laguna_moe_fp4_forward`
# extern symbol still resolves for Lean executables.
ifneq ($(HAS_NVCC),1)
LAGUNA_MOE_STUB_OBJ := $(OUT_DIR)/tyr_laguna_moe_stub.o
else
LAGUNA_MOE_STUB_OBJ :=
endif

LIB_NAME := TyrC
ifeq ($(UNAME_S),Darwin)
DYLIB := lib${LIB_NAME}.dylib
SHARED_FLAG := -dynamiclib
else
DYLIB := lib${LIB_NAME}.so
SHARED_FLAG := -shared
endif

CPP_OBJ_FILES := $(addprefix $(OUT_DIR)/,$(SRCS:.cpp=.o))
MM_OBJ_FILES := $(addprefix $(OUT_DIR)/,$(MM_SRCS:.mm=.o))
CU_OBJ_FILES := $(patsubst $(SRC_DIR)/%.cu,$(OUT_DIR)/%.o,$(CU_SRCS))
OBJ_FILES := $(CPP_OBJ_FILES) $(MM_OBJ_FILES) $(CU_OBJ_FILES) $(LAGUNA_MOE_STUB_OBJ) $(OUT_DIR)/tyr_ca_bundle.o
DEP_FILES := $(OBJ_FILES:.o=.d) $(SOXR_OBJS:.o=.d) $(MBEDTLS_OBJS:.o=.d) $(MINIZ_OBJS:.o=.d) $(MINIAUDIO_OBJS:.o=.d) \
	$(ZLIB_OBJS:.o=.d)

# Lean runtime library
LEAN_LIB := $(LEAN_HOME)/lib/lean

# Shared library link flags. libTyrC is linked into Lean executables and
# precompiled Lean modules, which already contain the Lean runtime, so it does
# not link libleanshared: its `lean_*` references resolve from the loading
# process. Linking it here with the system toolchain keeps the system glibc and
# libstdc++ behind this library, so Lake can link Lean code with its bundled
# clang.
ifeq ($(UNAME_S),Darwin)
DYLIB_LEAN_FLAGS := -undefined dynamic_lookup -install_name @rpath/$(DYLIB)
RPATH_ORIGIN := @loader_path
DYLIB_EXPORTS := map/libTyrC.exports
DYLIB_EXPORT_FLAGS := -Wl,-exported_symbols_list,$(DYLIB_EXPORTS)
else
DYLIB_LEAN_FLAGS := -Wl,-soname,$(DYLIB)
RPATH_ORIGIN := \$$ORIGIN
DYLIB_EXPORTS := map/libTyrC.map
DYLIB_EXPORT_FLAGS := -Wl,--version-script=$(DYLIB_EXPORTS)
endif
# Vendored libraries: relative to both cc/build (2 levels down) and
# .lake/build/lib (3 levels down, staged for downstream Lake packages) when
# using the in-tree external/ directory; absolute when TYR_EXTERNAL_DIR is set.
ifneq ($(strip $(TYR_EXTERNAL_DIR)),)
EXTERNAL_RPATH_DIR := $(abspath $(TYR_EXTERNAL_DIR))
DYLIB_RPATH_FLAGS := $(foreach dir,torch/lib pyarrow nvidia/cu13/lib,-Wl,-rpath,$(EXTERNAL_RPATH_DIR)/wheels/$(dir))
else
DYLIB_RPATH_FLAGS := \
	$(foreach dir,torch/lib pyarrow nvidia/cu13/lib,-Wl,-rpath,$(RPATH_ORIGIN)/../../external/wheels/$(dir)) \
	$(foreach dir,torch/lib pyarrow nvidia/cu13/lib,-Wl,-rpath,$(RPATH_ORIGIN)/../../../external/wheels/$(dir))
endif
DYLIB_LINK_FLAGS := $(DYLIB_LEAN_FLAGS) \
	$(FFMPEG_LIBS) $(ZLIB_LIB) -lm \
	-L$(TORCH_LIBPATH) -ltorch -ltorch_cpu -lc10 $(TORCH_CUDA_LINK_FLAGS) \
	$(ARROW_LINK_FLAGS) \
	-L$(SOXR_LIBPATH) -lsoxr \
	$(MBEDTLS_LIB) $(MINIZ_LIB) $(MINIAUDIO_LIB) $(MINIAUDIO_LINK_FLAGS) \
	$(CUDA_LIB_FLAGS) $(NCCL_LIB_FLAGS) \
	$(DYLIB_RPATH_FLAGS) \
	$(APPLE_FRAMEWORK_FLAGS)

# Build Rules

# Everything that changes compiled output, one `KEY=value` per line. Objects
# depend on this file, so a changed compiler, flag or GPU rebuilds
# them. It is rewritten only when its content changes (FORCE runs the recipe
# every time; an unchanged timestamp leaves dependents alone).
shell_quote = '$(subst ','"'"',$(1))'
BUILD_FLAGS_KEYS := CC CXX NVCC LEAN_HOME TORCHDIR SOXR_DIR GLOO_DIR ARROW_DIR \
	HTTPLIB_DIR MBEDTLS_DIR CERTIFI_DIR MINIZ_DIR MINIAUDIO_DIR \
	CXX_STD_FLAG EXTRA_CXX_FLAGS NVCCFLAGS SOXR_CFLAGS MBEDTLS_CFLAGS MINIZ_CFLAGS MINIAUDIO_CFLAGS \
	TORCH_INC_FLAGS CUDA_INC_FLAGS NCCL_INC_FLAGS ARROW_INC_FLAGS \
	GPU GPU_COMPUTE GPU_CODE HAS_NVCC HAS_CUDA_TOOLKIT \
	CUDA_HOME CUDA_MAJOR_VERSION OBJ_FILES DYLIB_LINK_FLAGS

.PHONY: check-deps FORCE
FORCE:

$(BUILD_FLAGS): FORCE
	@mkdir -p $(dir $@)
	@printf '%s\n' $(foreach key,$(BUILD_FLAGS_KEYS),$(call shell_quote,$(key)=$($(key)))) > $@.new
	@if cmp -s $@.new $@; then rm $@.new; else mv $@.new $@; fi

-include $(DEP_FILES)

check-deps:
	@for compiler in $(firstword $(CC)) $(firstword $(CXX)); do \
		if ! command -v "$$compiler" >/dev/null 2>&1; then \
			echo "Missing C/C++ compiler $$compiler. On Debian/Ubuntu: sudo apt install g++"; \
			exit 1; \
		fi; \
	done
	@if [ ! -f "$(SOXR_DIR)/CMakeLists.txt" ]; then \
		echo "Missing $(SOXR_DIR). Run: deps/fetch.sh"; \
		exit 1; \
	fi
	@if [ ! -f "$(TORCHDIR)/include/torch/csrc/api/include/torch/torch.h" ] || [ ! -d "$(TORCH_LIBPATH)" ]; then \
		echo "Missing LibTorch at $(TORCHDIR). Run: deps/fetch.sh"; \
		exit 1; \
	fi
	@if [ ! -f "$(GLOO_DIR)/gloo/algorithm.h" ]; then \
		echo "Missing Gloo headers at $(GLOO_DIR). Run: deps/fetch.sh"; \
		exit 1; \
	fi
	@for dep in $(HTTPLIB_DIR)/httplib.h $(MBEDTLS_DIR)/library/ssl_tls.c $(CERTIFI_DIR)/certifi/cacert.pem $(MINIZ_DIR)/miniz.c $(MINIAUDIO_DIR)/miniaudio.c $(ZLIB_DIR)/zlib.h $(FFMPEG_DIR)/configure; do \
		if [ ! -f "$$dep" ]; then echo "Missing $$dep. Run: deps/fetch.sh"; exit 1; fi; \
	done
	@if [ "$(words $(ARROW_LIBS))" != 2 ]; then \
		echo "Missing the Arrow and Parquet libraries in $(ARROW_DIR). Run: deps/fetch.sh"; \
		exit 1; \
	fi

all: dylib

dylib: check-deps soxr $(MBEDTLS_LIB) $(MINIZ_LIB) $(MINIAUDIO_LIB) $(ZLIB_LIB) $(FFMPEG_STAMP) $(OUT_DIR)/$(DYLIB)

soxr: check-deps $(SOXR_LIB)

$(SOXR_LIB): $(SOXR_OBJS) | check-deps
	@if [ ! -f "$(SOXR_DIR)/CMakeLists.txt" ]; then \
		echo "Missing $(SOXR_DIR). Run: deps/fetch.sh"; \
		exit 1; \
	fi
	$(MKPATH) $(SOXR_LIBPATH)
	$(RMPATH) $@
	$(AR) rcs $@ $(SOXR_OBJS)

$(SOXR_CONFIG): | check-deps
	$(MKPATH) $(SOXR_BUILD_DIR)
	@printf '%s\n' \
		'#if !defined soxr_config_included' \
		'#define soxr_config_included' \
		'#define AVCODEC_FOUND 0' \
		'#define AVUTIL_FOUND 0' \
		'#define WITH_PFFFT 0' \
		'#define HAVE_FENV_H 1' \
		'#define HAVE_STDBOOL_H 1' \
		'#define HAVE_STDINT_H 1' \
		'#define HAVE_LRINT 1' \
		'#define HAVE_BIGENDIAN 0' \
		'#define WITH_CR32 1' \
		'#define WITH_CR32S 0' \
		'#define WITH_CR64 1' \
		'#define WITH_CR64S 0' \
		'#define WITH_VR32 1' \
		'#define WITH_HI_PREC_CLOCK 1' \
		'#define WITH_FLOAT_STD_PREC_CLOCK 0' \
		'#define WITH_DEV_TRACE 0' \
		'#endif' > $@

$(SOXR_OBJ_DIR)/%.o: $(SOXR_DIR)/src/%.c $(SOXR_CONFIG) $(BUILD_FLAGS) $(TYR_MAKEFILE) | check-deps
	$(MKPATH) $(SOXR_OBJ_DIR)
	$(CC) -MMD -MP -MF $(@:.o=.d) -MT $@ -o $@ -c $< $(SOXR_CFLAGS)

$(MBEDTLS_LIB): $(MBEDTLS_OBJS)
	$(MKPATH) $(dir $@)
	$(RMPATH) $@
	$(AR) rcs $@ $(MBEDTLS_OBJS)

$(MBEDTLS_BUILD_DIR)/obj/%.o: $(MBEDTLS_DIR)/library/%.c $(BUILD_FLAGS) $(TYR_MAKEFILE) | check-deps
	$(MKPATH) $(dir $@)
	$(CC) -MMD -MP -MF $(@:.o=.d) -MT $@ -o $@ -c $< $(MBEDTLS_CFLAGS)

$(MINIZ_EXPORT_H): | check-deps
	$(MKPATH) $(MINIZ_BUILD_DIR)
	@printf '%s\n' '#pragma once' '#define MINIZ_EXPORT' > $@

$(MINIZ_LIB): $(MINIZ_OBJS)
	$(MKPATH) $(dir $@)
	$(RMPATH) $@
	$(AR) rcs $@ $(MINIZ_OBJS)

$(MINIZ_BUILD_DIR)/obj/%.o: $(MINIZ_DIR)/%.c $(MINIZ_EXPORT_H) $(BUILD_FLAGS) $(TYR_MAKEFILE) | check-deps
	$(MKPATH) $(dir $@)
	$(CC) -MMD -MP -MF $(@:.o=.d) -MT $@ -o $@ -c $< $(MINIZ_CFLAGS)

$(MINIAUDIO_LIB): $(MINIAUDIO_OBJS)
	$(MKPATH) $(dir $@)
	$(RMPATH) $@
	$(AR) rcs $@ $(MINIAUDIO_OBJS)

$(MINIAUDIO_BUILD_DIR)/obj/%.o: $(MINIAUDIO_DIR)/%.c $(BUILD_FLAGS) $(TYR_MAKEFILE) | check-deps
	$(MKPATH) $(dir $@)
	$(CC) -MMD -MP -MF $(@:.o=.d) -MT $@ -o $@ -c $< $(MINIAUDIO_CFLAGS)

$(ZLIB_LIB): $(ZLIB_OBJS)
	$(MKPATH) $(dir $@)
	$(RMPATH) $@
	$(AR) rcs $@ $(ZLIB_OBJS)

$(ZLIB_BUILD_DIR)/obj/%.o: $(ZLIB_DIR)/%.c $(FFMPEG_ARGS) | check-deps
	$(MKPATH) $(dir $@)
	$(CC) -MMD -MP -MF $(@:.o=.d) -MT $@ -o $@ -c $< $(ZLIB_CFLAGS)

# zlib and FFmpeg rebuild only when their sources, the C compiler or their
# flags change, not with the rest of the build flags. FFmpeg needs only zlib's
# headers to configure: libTyrC links zlib itself.
$(FFMPEG_ARGS): FORCE
	@mkdir -p $(dir $@)
	@printf '%s\n' $(call shell_quote,CC=$(CC)) $(call shell_quote,ZLIB_CFLAGS=$(ZLIB_CFLAGS)) $(foreach flag,$(FFMPEG_CONFIGURE_FLAGS),$(call shell_quote,$(flag))) > $@.new
	@if cmp -s $@.new $@; then rm $@.new; else mv $@.new $@; fi

$(FFMPEG_STAMP): $(FFMPEG_ARGS) $(FFMPEG_DIR)/configure | check-deps $(ZLIB_LIB)
	@if [ "$$(uname -m)" = x86_64 ] && ! command -v nasm >/dev/null 2>&1; then \
		echo "Missing nasm for FFmpeg's x86 assembly. On Debian/Ubuntu: sudo apt install nasm; on macOS: brew install nasm"; \
		exit 1; \
	fi
	$(RMPATH) $(FFMPEG_BUILD_DIR)/obj $(FFMPEG_PREFIX)
	$(MKPATH) $(FFMPEG_BUILD_DIR)/obj
	cd $(FFMPEG_BUILD_DIR)/obj && $(abspath $(FFMPEG_DIR))/configure --cc=$(call shell_quote,$(CC)) \
		--prefix=$(abspath $(FFMPEG_PREFIX)) $(FFMPEG_CONFIGURE_FLAGS) \
		--extra-cflags=-I$(abspath $(ZLIB_DIR)) --extra-ldflags=-L$(abspath $(ZLIB_BUILD_DIR)) \
		> configure.log 2>&1 || { tail -n 30 configure.log; exit 1; }
	$(MAKE) -C $(FFMPEG_BUILD_DIR)/obj install
	touch $@

# The root certificates as one C++ string. A raw string literal keeps the PEM
# text unchanged; the generator is the shell, so the build needs no other tool.
$(CA_BUNDLE_SRC): $(CERTIFI_DIR)/certifi/cacert.pem $(TYR_MAKEFILE) | check-deps $(OUT_DIR)
	@if grep -q ')PEM"' $<; then echo "$< contains the raw string delimiter"; exit 1; fi
	@{ printf '%s\n' '#include <cstddef>' 'namespace tyr {' 'extern const char kCaBundle[] = R"PEM('; \
		cat $<; \
		printf '%s\n' ')PEM";' 'extern const std::size_t kCaBundleSize = sizeof(kCaBundle) - 1;' '}'; } > $@.new
	@mv $@.new $@

$(OUT_DIR)/tyr_ca_bundle.o: $(CA_BUNDLE_SRC) $(BUILD_FLAGS)
	$(CXX) $(CXX_STD_FLAG) -o $@ -c $< -fPIC

$(OUT_DIR)/tyr_http.o: CPP_DEP_INC_FLAGS := -I$(HTTPLIB_DIR) -I$(MBEDTLS_DIR)/include $(MBEDTLS_CONFIG_FLAG)
$(OUT_DIR)/tyr_archive.o: CPP_DEP_INC_FLAGS := -I$(MINIZ_DIR) -I$(MINIZ_BUILD_DIR) $(MINIZ_DEFINES)
$(OUT_DIR)/tyr_archive.o: $(MINIZ_EXPORT_H)
$(OUT_DIR)/tyr_audio.o: CPP_DEP_INC_FLAGS := -I$(MINIAUDIO_DIR) $(MINIAUDIO_DEFINES)
$(OUT_DIR)/tyr_media.o: CPP_DEP_INC_FLAGS := -I$(FFMPEG_PREFIX)/include
$(OUT_DIR)/tyr_media.o: $(FFMPEG_STAMP)

$(OUT_DIR):
	$(MKPATH) $@

$(OUT_DIR)/$(DYLIB) : $(OBJ_FILES) $(SOXR_LIB) $(MBEDTLS_LIB) $(MINIZ_LIB) $(MINIAUDIO_LIB) $(ZLIB_LIB) $(FFMPEG_STAMP) $(DYLIB_EXPORTS) $(BUILD_FLAGS) $(TYR_MAKEFILE) | check-deps $(OUT_DIR)
	$(CXX) $(SHARED_FLAG) -o $@ $(OBJ_FILES) $(DYLIB_LINK_FLAGS) $(DYLIB_EXPORT_FLAGS)
	@$(TOOLS_DIR)/check_libstdcxx.sh $(CXX) $@

$(OUT_DIR)/%.o : $(SRC_DIR)/%.cpp $(BUILD_FLAGS) $(TYR_MAKEFILE) | check-deps $(OUT_DIR)
	@mkdir -p $(dir $@)
	$(CXX) $(CXX_STD_FLAG) -MMD -MP -MF $(@:.o=.d) -MT $@ -o $@ -c $< -I$(HDR_DIR) -I$(LEAN_INCLUDE) $(TORCH_INC_FLAGS) $(CUDA_INC_FLAGS) $(NCCL_INC_FLAGS) $(ARROW_INC_FLAGS) $(SOXR_INC_FLAGS) $(CPP_DEP_INC_FLAGS) $(EXTRA_CXX_FLAGS) -fPIC

$(OUT_DIR)/%.o : $(SRC_DIR)/%.mm $(BUILD_FLAGS) $(TYR_MAKEFILE) | check-deps $(OUT_DIR)
	@mkdir -p $(dir $@)
	$(CXX) -x objective-c++ $(CXX_STD_FLAG) -MMD -MP -MF $(@:.o=.d) -MT $@ -o $@ -c $< -I$(HDR_DIR) -I$(LEAN_INCLUDE) $(TORCH_INC_FLAGS) $(CUDA_INC_FLAGS) $(NCCL_INC_FLAGS) $(ARROW_INC_FLAGS) $(SOXR_INC_FLAGS) $(EXTRA_CXX_FLAGS) -fPIC -fobjc-arc

$(OUT_DIR)/%.o : $(SRC_DIR)/%.cu $(BUILD_FLAGS) $(TYR_MAKEFILE) | check-deps $(OUT_DIR)
	@mkdir -p $(dir $@)
	$(NVCC) -MMD -MP -MF $(@:.o=.d) -MT $@ -o $@ -c $< -I$(HDR_DIR) -I$(LEAN_INCLUDE) $(TORCH_INC_FLAGS) $(CUDA_INC_FLAGS) $(NVCCFLAGS)

# No-CUDA-toolkit builds: compile the stub branch of tyr_laguna_moe.cu as C++.
$(OUT_DIR)/tyr_laguna_moe_stub.o : $(SRC_DIR)/tyr_laguna_moe.cu $(BUILD_FLAGS) $(TYR_MAKEFILE) | check-deps $(OUT_DIR)
	$(CXX) $(CXX_STD_FLAG) -x c++ -MMD -MP -MF $(@:.o=.d) -MT $@ -o $@ -c $< -I$(LEAN_INCLUDE) $(EXTRA_CXX_FLAGS) -fPIC

clean:
	$(RMPATH) $(OUT_DIR)
	$(RMPATH) $(SOXR_BUILD_DIR)
	$(RMPATH) $(MBEDTLS_BUILD_DIR)
	$(RMPATH) $(MINIZ_BUILD_DIR)
	$(RMPATH) $(MINIAUDIO_BUILD_DIR)
	$(RMPATH) $(ZLIB_BUILD_DIR)
	$(RMPATH) $(FFMPEG_BUILD_DIR)
