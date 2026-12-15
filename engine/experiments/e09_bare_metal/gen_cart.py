import struct
from pathlib import Path


def crc64_ecma(data: bytes) -> int:
    crc = 0xFFFFFFFFFFFFFFFF
    poly = 0xC96C5795D7870F42
    for b in data:
        crc ^= b
        for _ in range(8):
            mask = -(crc & 1) & 0xFFFFFFFFFFFFFFFF
            crc = (crc >> 1) ^ (poly & mask)
    return crc ^ 0xFFFFFFFFFFFFFFFF


def f32_bytes(vals) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def main() -> None:
    fc0_w = [(((r * 7 + c * 3) % 11) - 5) * 0.1 for r in range(16) for c in range(8)]
    fc0_b = [0.05 * ((r % 4) - 1) for r in range(16)]
    fc1_w = [(((r * 5 + c * 2) % 9) - 4) * 0.125 for r in range(4) for c in range(16)]
    fc1_b = [0.1 * r for r in range(4)]

    tensors = [
        ("fc0.weight", 0, 8, 16, f32_bytes(fc0_w)),
        ("fc0.bias",   0, 16, 1, f32_bytes(fc0_b)),
        ("fc1.weight", 0, 16, 4, f32_bytes(fc1_w)),
        ("fc1.bias",   0, 4, 1,  f32_bytes(fc1_b)),
    ]

    n_tensors = len(tensors)
    data_offset_in_sec = 16 + n_tensors * 80
    weights_hdr = struct.pack("<IIQ", n_tensors, 0, data_offset_in_sec)
    entries = bytearray()
    blob = bytearray()
    for name, qtype, d0, d1, raw in tensors:
        nm = name.encode("ascii")[:39].ljust(40, b"\x00")
        off = len(blob)
        entries += nm + struct.pack("<IIQQQQ", qtype, 1, d0, d1, off, len(raw))
        blob += raw

    w_sec = weights_hdr + bytes(entries) + bytes(blob)
    w_crc = crc64_ecma(w_sec)

    sec_off = 96
    total_size = sec_off + len(w_sec)
    hdr = struct.pack("<IIIIIIQQ", 0x41534921, 2, 1, 0, 1, 0, total_size, 64) + (b"E09BM\x00" * 4)
    sec_entry = struct.pack("<IIQQQ", 0x02, 0, sec_off, len(w_sec), w_crc)
    cart = hdr + sec_entry + w_sec
    assert len(cart) == total_size

    out_path = Path(__file__).with_name("asi_embed_cart.h")
    with out_path.open("w", encoding="utf-8") as f:
        f.write("#ifndef E09_ASI_EMBED_CART_H\n#define E09_ASI_EMBED_CART_H\n\n#include <stdint.h>\n\n")
        f.write(f"#define E09_CART_SIZE {len(cart)}u\n")
        f.write(f"#define E09_CART_WEIGHTS_CRC64 0x{w_crc:016x}ULL\n\n")
        f.write("static const uint8_t e09_asi_cart[E09_CART_SIZE] = {\n")
        for i in range(0, len(cart), 16):
            chunk = ", ".join(f"0x{b:02x}" for b in cart[i:i + 16])
            f.write(f"    {chunk},\n")
        f.write("};\n\n#endif /* E09_ASI_EMBED_CART_H */\n")
    print(f"Generated {out_path.name}: {len(cart)} bytes, CRC64=0x{w_crc:016x}")


if __name__ == "__main__":
    main()
