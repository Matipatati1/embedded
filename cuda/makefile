NVCC     = nvcc
CFLAGS   = -O2 -arch=sm_87
LDFLAGS  = -ltiff -lm
TARGET   = main
SRCS     = jpeg.cu

all: $(TARGET)

$(TARGET): $(SRCS) jpeg.h
	$(NVCC) $(CFLAGS) $(SRCS) -o $(TARGET) $(LDFLAGS)

clean:
	rm -f $(TARGET)