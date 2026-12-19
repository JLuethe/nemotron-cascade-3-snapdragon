import ctypes as c
import random
import struct

random.seed(42)


def dot(path):
    f = c.CDLL(path).ggml_vec_dot_q5_0_q8_0
    f.restype = None
    f.argtypes = [
        c.c_int,
        c.POINTER(c.c_float),
        c.c_size_t,
        c.c_char_p,
        c.c_size_t,
        c.c_char_p,
        c.c_size_t,
        c.c_int,
    ]
    return f


c.CDLL("build/bin/libggml-cpu.so").ggml_cpu_init()
ref = dot("build/bin/libggml-cpu.so")
test = dot("results/speed/q5.so")
for n in (64, 128, 1024, 1856, 2688, 3712, 4096):
    for _ in range(128):

        def data(size):
            return b"".join(
                struct.pack("<e", random.uniform(-1, 1)) + random.randbytes(size)
                for _ in range(n // 32)
            )

        x, y = data(20), data(32)
        a, b = c.c_float(), c.c_float()
        ref(n, c.byref(a), 0, x, 0, y, 0, 1)
        test(n, c.byref(b), 0, x, 0, y, 0, 1)
        assert a.value == b.value, (n, a.value, b.value)
print("896 matching dot products")
