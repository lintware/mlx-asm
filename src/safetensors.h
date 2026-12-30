#ifndef MLX_ASM_SAFETENSORS_H
#define MLX_ASM_SAFETENSORS_H

#include <stddef.h>
#include <stdint.h>

#define ST_MAX_SHARDS 32

typedef enum {
    ST_UNKNOWN = 0,
    ST_F32 = 1,
    ST_F16 = 2,
    ST_BF16 = 3,
    ST_U8 = 4,
    ST_I32 = 5,
    ST_F8_E4M3 = 6,
    ST_U32 = 7,
    ST_I8 = 8,
    ST_I64 = 9,
    ST_U16 = 10,
    ST_BOOL = 11
} st_dtype_t;

typedef struct {
    char *name;
    uint32_t shard;
    uint64_t offset;
    uint64_t nbytes;
    st_dtype_t dtype;
    uint32_t ndim;
    uint64_t shape[6];
} st_tensor_t;

typedef struct {
    char path[1024];
    int fd;
    void *base;
    size_t file_size;
    uint64_t data_offset;
} st_shard_t;

typedef struct {
    char dir[1024];
    st_shard_t shards[ST_MAX_SHARDS];
    uint32_t n_shards;
    st_tensor_t *tensors;
    uint32_t n_tensors;
    uint32_t cap_tensors;
    int32_t *ht_slots;
    uint32_t ht_mask;
} st_model_t;

int st_model_open(st_model_t *m, const char *dir_or_file);
int st_model_open_prefix(st_model_t *m, const char *dir, const char *prefix);
void st_model_close(st_model_t *m);
const st_tensor_t *st_find(const st_model_t *m, const char *name);
const uint8_t *st_tensor_ptr(const st_model_t *m, const st_tensor_t *t);

#endif
