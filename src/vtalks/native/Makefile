CC ?= gcc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Werror -fPIC -D_POSIX_C_SOURCE=200809L
LDFLAGS ?= -shared -lm
AUDIO_LIBS ?= -lpthread -ldl -lm

TARGET := libvtalks_dsp.so
AUDIO_TARGET := libvtalks_audio.so
TEST_BIN := test_vtalks_dsp
TEST_ASAN_BIN := test_vtalks_dsp_asan
TEST_AUDIO_BIN := test_vtalks_audio
TEST_AUDIO_BM_BIN := test_vtalks_audio_baremetal
TEST_AUDIO_ASAN_BIN := test_vtalks_audio_asan

.PHONY: all test asan win32 clean

ZIG ?= $(HOME)/.local/share/lila/toolchains/zig-linux-x86_64-0.13.0/zig

all: $(TARGET) $(AUDIO_TARGET)

win32: vtalks_audio.dll

vtalks_audio.dll: vtalks_audio.c vtalks_audio.h vtalks_dsp.c vtalks_dsp.h third_party/miniaudio.h
	$(ZIG) cc -target x86_64-windows-gnu -O3 -std=c11 -shared vtalks_audio.c vtalks_dsp.c -o vtalks_audio.dll -lole32 -lm

$(TARGET): vtalks_dsp.c vtalks_dsp.h
	$(CC) $(CFLAGS) vtalks_dsp.c -o $(TARGET) $(LDFLAGS)

$(AUDIO_TARGET): vtalks_audio.c vtalks_audio.h vtalks_dsp.c vtalks_dsp.h third_party/miniaudio.h
	$(CC) $(CFLAGS) vtalks_audio.c vtalks_dsp.c -o $(AUDIO_TARGET) -shared $(AUDIO_LIBS)

$(TEST_BIN): test_vtalks_dsp.c vtalks_dsp.c vtalks_dsp.h
	$(CC) -O3 -std=c11 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L test_vtalks_dsp.c vtalks_dsp.c -o $(TEST_BIN) -lm

$(TEST_ASAN_BIN): test_vtalks_dsp.c vtalks_dsp.c vtalks_dsp.h
	$(CC) -O1 -g -std=c11 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L -fsanitize=address,undefined test_vtalks_dsp.c vtalks_dsp.c -o $(TEST_ASAN_BIN) -lm

$(TEST_AUDIO_BIN): test_vtalks_audio.c vtalks_audio.c vtalks_audio.h vtalks_dsp.c vtalks_dsp.h third_party/miniaudio.h
	$(CC) -O3 -std=c11 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L test_vtalks_audio.c vtalks_audio.c vtalks_dsp.c -o $(TEST_AUDIO_BIN) $(AUDIO_LIBS)

$(TEST_AUDIO_BM_BIN): test_vtalks_audio.c vtalks_audio.c vtalks_audio.h vtalks_dsp.c vtalks_dsp.h
	$(CC) -O3 -std=c11 -Wall -Wextra -Werror -DVTALKS_AUDIO_BAREMETAL_HAL test_vtalks_audio.c vtalks_audio.c vtalks_dsp.c -o $(TEST_AUDIO_BM_BIN) -lm

$(TEST_AUDIO_ASAN_BIN): test_vtalks_audio.c vtalks_audio.c vtalks_audio.h vtalks_dsp.c vtalks_dsp.h
	$(CC) -O1 -g -std=c11 -Wall -Wextra -Werror -DVTALKS_AUDIO_BAREMETAL_HAL -fsanitize=address,undefined test_vtalks_audio.c vtalks_audio.c vtalks_dsp.c -o $(TEST_AUDIO_ASAN_BIN) -lm

test: $(TEST_BIN) $(TEST_AUDIO_BIN) $(TEST_AUDIO_BM_BIN)
	./$(TEST_BIN)
	./$(TEST_AUDIO_BIN)
	./$(TEST_AUDIO_BM_BIN)

asan: $(TEST_ASAN_BIN) $(TEST_AUDIO_ASAN_BIN)
	ASAN_OPTIONS=detect_leaks=1 ./$(TEST_ASAN_BIN)
	ASAN_OPTIONS=detect_leaks=1 ./$(TEST_AUDIO_ASAN_BIN)

clean:
	rm -f $(TARGET) $(AUDIO_TARGET) $(TEST_BIN) $(TEST_ASAN_BIN) $(TEST_AUDIO_BIN) $(TEST_AUDIO_BM_BIN) $(TEST_AUDIO_ASAN_BIN)
