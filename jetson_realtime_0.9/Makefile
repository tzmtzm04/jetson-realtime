MMAPI := /usr/src/jetson_multimedia_api
CLASS := $(MMAPI)/samples/common/classes
CUDA := /usr/local/cuda
NVLIB := /usr/lib/aarch64-linux-gnu/nvidia
TEGRA := /usr/lib/aarch64-linux-gnu/tegra

GST_CFLAGS := $(shell pkg-config --cflags gstreamer-1.0)
GST_LIBS := $(shell pkg-config --libs gstreamer-1.0)

CXXFLAGS := -std=c++11 -O2 -fPIC \
	-I native \
	-I $(MMAPI)/include \
	-I $(MMAPI)/include/libjpeg-8b \
	-I $(CUDA)/include \
	$(GST_CFLAGS)

LDFLAGS := -shared \
	-Wl,-rpath,$(NVLIB):$(TEGRA):$(CUDA)/lib64 \
	-L$(NVLIB) -L$(TEGRA) -L$(CUDA)/lib64 \
	-lpthread -lnvv4l2 -lEGL -lGLESv2 -lX11 \
	-lnvbufsurface -lnvbufsurftransform -lnvjpeg -lnvosd -ldrm \
	-lcuda -lcudart -ljpeg $(GST_LIBS)

OBJS := build/nvjpg_vic_eyes.o \
	build/NvJpegDecoder.o \
	build/NvElement.o \
	build/NvElementProfiler.o \
	build/NvLogging.o \
	build/NvBuffer.o \
	build/NvBufSurface.o

.PHONY: all clean

all: build/libnvjpg_vic_eyes.so build/libyuv422_rgb.so build/libnvmm_letterbox.so build/libnvmm_cpu.so

build/libnvjpg_vic_eyes.so: $(OBJS)
	g++ -o $@ $(OBJS) $(LDFLAGS)

build/nvjpg_vic_eyes.o: native/nvjpg_vic_eyes.cpp native/nvjpg_vic_eyes.h
	mkdir -p build
	g++ $(CXXFLAGS) -c native/nvjpg_vic_eyes.cpp -o $@

build/NvJpegDecoder.o: $(CLASS)/NvJpegDecoder.cpp
	mkdir -p build
	g++ $(CXXFLAGS) -c $< -o $@

build/NvElement.o: $(CLASS)/NvElement.cpp
	mkdir -p build
	g++ $(CXXFLAGS) -c $< -o $@

build/NvElementProfiler.o: $(CLASS)/NvElementProfiler.cpp
	mkdir -p build
	g++ $(CXXFLAGS) -c $< -o $@

build/NvLogging.o: $(CLASS)/NvLogging.cpp
	mkdir -p build
	g++ $(CXXFLAGS) -c $< -o $@

build/NvBuffer.o: $(CLASS)/NvBuffer.cpp
	mkdir -p build
	g++ $(CXXFLAGS) -c $< -o $@

build/NvBufSurface.o: $(CLASS)/NvBufSurface.cpp
	mkdir -p build
	g++ $(CXXFLAGS) -c $< -o $@

build/libyuv422_rgb.so: build/yuv422_rgb.o
	gcc -shared -o $@ build/yuv422_rgb.o -lpthread -lm

build/yuv422_rgb.o: native/yuv422_rgb.c native/nvmm_cpu_letterbox.h
	mkdir -p build
	gcc -fPIC -O3 -I native -c native/yuv422_rgb.c -o $@

build/libnvmm_cpu.so: build/nvmm_cpu_letterbox.o build/yuv422_rgb.o
	g++ -shared -o $@ build/nvmm_cpu_letterbox.o build/yuv422_rgb.o \
		-Wl,-rpath,$(NVLIB):$(TEGRA) \
		-L$(NVLIB) -L$(TEGRA) \
		-lpthread -lm -lnvbufsurface $(GST_LIBS)

build/nvmm_cpu_letterbox.o: native/nvmm_cpu_letterbox.cpp native/nvmm_cpu_letterbox.h
	mkdir -p build
	g++ -std=c++14 -O2 -fPIC \
		-I native -I $(MMAPI)/include $(GST_CFLAGS) \
		-c native/nvmm_cpu_letterbox.cpp -o $@

build/libnvmm_letterbox.so: build/nvmm_letterbox.o build/nvmm_letterbox_host.o
	g++ -shared -o $@ build/nvmm_letterbox.o build/nvmm_letterbox_host.o \
		-Wl,-rpath,$(NVLIB):$(TEGRA):$(CUDA)/lib64 \
		-L$(NVLIB) -L$(TEGRA) -L$(CUDA)/lib64 \
		-lcudart -lcuda -lnvbufsurface -lEGL $(GST_LIBS)

build/nvmm_letterbox.o: native/nvmm_letterbox.cu native/nvmm_letterbox.h
	mkdir -p build
	$(CUDA)/bin/nvcc -std=c++14 -O3 -arch=sm_87 -Xcompiler -fPIC \
		-I native -I $(CUDA)/include \
		-c native/nvmm_letterbox.cu -o $@

build/nvmm_letterbox_host.o: native/nvmm_letterbox_host.cpp native/nvmm_letterbox.h
	mkdir -p build
	g++ -std=c++14 -O2 -fPIC \
		-I native -I $(MMAPI)/include -I $(CUDA)/include $(GST_CFLAGS) \
		-c native/nvmm_letterbox_host.cpp -o $@

clean:
	rm -rf build
