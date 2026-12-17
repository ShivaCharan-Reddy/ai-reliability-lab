"""Measure sparse device-to-host transfers. Requires 64-bit Windows and NVIDIA CUDA."""
import csv
import sys
import ctypes as ct
import random
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

P, Size = ct.c_void_p, ct.c_size_t
ROWS, WIDTH = 64, 16 * 1024
ROOT = Path(__file__).resolve().parent


class Copy2D(ct.Structure):
    _fields_ = [(side + name, typ) for side in ('src', 'dst')
                for name, typ in [('XInBytes', Size), ('Y', Size), ('MemoryType', ct.c_int),
                                  ('Host', P), ('Device', P), ('Array', P), ('Pitch', Size)]]
    _fields_ += [('WidthInBytes', Size), ('Height', Size)]


def check(status):
    if status:
        raise RuntimeError(f'CUDA driver error {status}')


def measure(cuda, stream, gap, rng, writer):
    pitch = WIDTH + gap
    size = pitch * (ROWS - 1) + WIDTH
    payload = [bytes([i + 1]) * WIDTH for i in range(ROWS)]
    source = (b'\xee' * gap).join(payload)
    expected = (b'\x00' * gap).join(payload)
    device, host = P(), P()
    with ExitStack() as cleanup:
        check(cuda.cuMemAlloc_v2(ct.byref(device), Size(size)))
        cleanup.callback(cuda.cuMemFree_v2, device)
        check(cuda.cuMemHostAlloc(ct.byref(host), Size(size), 0))
        cleanup.callback(cuda.cuMemFreeHost, host)
        check(cuda.cuMemcpyHtoD_v2(device, ct.c_char_p(source), Size(size)))
        check(cuda.cuCtxSynchronize())
        desc = Copy2D(srcMemoryType=2, srcDevice=device, srcPitch=pitch,
                      dstMemoryType=1, dstHost=host, dstPitch=pitch,
                      WidthInBytes=WIDTH, Height=ROWS)
        pairs = [(P(host.value + i*pitch), P(device.value + i*pitch)) for i in range(ROWS)]
        copy = cuda.cuMemcpyDtoHAsync_v2
        width, span = Size(WIDTH), Size(size)
        def rows():
            for dst, src in pairs:
                check(copy(dst, src, width, stream))

        methods = {'rows': rows,
                   '2d': lambda: check(cuda.cuMemcpy2DAsync_v2(ct.byref(desc), stream)),
                   'span': lambda: check(copy(host, device, span, stream))}
        order = list(methods)
        for iteration in range(-5, 40):
            rng.shuffle(order)
            for name in order:
                ct.memset(host, 0, size)
                start = perf_counter_ns()
                methods[name]()
                check(cuda.cuStreamSynchronize(stream))
                elapsed = (perf_counter_ns() - start) / 1000
                actual = ct.string_at(host, size)
                eligible = actual == expected
                if actual != (source if name == 'span' else expected):
                    raise ValueError(f'Incorrect buffer for {name} gap {gap}')
                if iteration >= 0:
                    writer.writerow([gap // 1024, iteration, name, elapsed, int(eligible),
                                     size if name == 'span' else ROWS * WIDTH])


def main():
    cuda = ct.WinDLL('nvcuda.dll')
    check(cuda.cuInit(0))
    context, stream = P(), P()
    with ExitStack() as cleanup:
        check(cuda.cuDevicePrimaryCtxRetain(ct.byref(context), 0))
        cleanup.callback(cuda.cuDevicePrimaryCtxRelease_v2, 0)
        check(cuda.cuCtxSetCurrent(context))
        check(cuda.cuStreamCreate(ct.byref(stream), 1))
        cleanup.callback(cuda.cuStreamDestroy_v2, stream)
        reverse = '--reverse' in sys.argv
        rng = random.Random(1217 if reverse else 1216)
        gaps = (0, 4, 16, 64, 256)
        with (ROOT / ('reverse.csv' if reverse else 'timings.csv')).open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['gap_kib','round','method','us','eligible','requested_bytes'])
            for gap in (reversed(gaps) if reverse else gaps):
                measure(cuda, stream, gap * 1024, rng, writer)


if __name__ == '__main__':
    main()

