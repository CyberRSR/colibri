/* Kimi K3.1 Pro. The native six tensors and the CUDA destination are
 * always 17 bytes/group. Only tile16 storage and the H2D source vary. */
#ifndef K38_FORMAT_H
#define K38_FORMAT_H
#define K38_COUNT 82432
#define K38_GROUPS (3584*3072/32)
#define K38_BYTES(bits) (3*K38_GROUPS*(128+(bits))/8)
#define K38_TILE(groups,bits) ((groups)*(256+2*(bits)))
#define K38_FOLDER "r38-scale24"
#define K38_PARENT "69883fed0bc7d68b455afae5b70085338c0f85c313086ca91de5167d2319fcf7"
#define K38_ROOT "e968e1b889b18ad6ecd3d584cf8fd3d07be24d5f4e3f538a5fa619532d25d9b8"
typedef struct {
    uint32_t layer, expert, tile_crc, packed_crc;
    uint64_t native_offset, offset;
    uint32_t length, bits;
} K38Record;
#endif
