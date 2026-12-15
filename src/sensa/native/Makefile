CC ?= gcc
CFLAGS ?= -O3 -Wall -Wextra -std=c11 -fPIC -D_POSIX_C_SOURCE=200809L
LDFLAGS ?= -shared -lm -ldl

TARGET := libsensa_native.so

.PHONY: all clean

all: $(TARGET)

$(TARGET): sensa_native.c sensa_native.h
	$(CC) $(CFLAGS) sensa_native.c -o $(TARGET) $(LDFLAGS)

clean:
	rm -f $(TARGET)
