#ifndef MLX_ASM_NGRAM_SAM_H
#define MLX_ASM_NGRAM_SAM_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int32_t len;
    int32_t link;
    int32_t orig_pos;
    int32_t end_pos0;
    int32_t end_pos1;
    int32_t end_pos2;
    int32_t occ_count;
    int32_t first_edge;
} nc_sam_state_t;

typedef struct {
    int32_t tok;
    int32_t to;
    int32_t next_in_state;
} nc_sam_edge_t;

typedef struct {
    int32_t state;
    int32_t tok;
    int32_t edge_idx;
} nc_sam_ht_slot_t;

typedef struct {
    int32_t        idx;
    nc_sam_state_t prev;
} nc_sam_undo_state_t;

typedef struct {
    int32_t idx;
    int32_t prev_to;
} nc_sam_undo_edge_t;

typedef struct {
    int32_t             *seq;
    size_t               seq_len;
    size_t               seq_cap;
    nc_sam_state_t      *states;
    int32_t              n_states;
    int32_t              state_cap;
    nc_sam_edge_t       *edges;
    int32_t              n_edges;
    int32_t              edge_cap;
    nc_sam_ht_slot_t    *ht;
    uint32_t             ht_cap;
    uint32_t             ht_mask;
    int32_t             *topo_cnt;
    size_t               topo_cnt_cap;
    int32_t             *topo_ord;
    size_t               topo_ord_cap;
    nc_sam_undo_state_t *undo_states;
    size_t               n_undo_states;
    size_t               cap_undo_states;
    nc_sam_undo_edge_t  *undo_edges;
    size_t               n_undo_edges;
    size_t               cap_undo_edges;
    uint32_t            *undo_ht;
    size_t               n_undo_ht;
    size_t               cap_undo_ht;
    int                  undo_active;
    size_t               ckpt_seq_len;
    int32_t              ckpt_n_states;
    int32_t              ckpt_n_edges;
    int32_t              ckpt_last;
    int32_t              last;
    int32_t              last_match_len;
    int32_t              last_match_end;
    int32_t              last_match_state;
    int32_t              last_match_occ;
} nc_sam_t;

typedef struct {
    int32_t match_len;
    int32_t match_end;
    int32_t occ_count;
    int     consistent;
    int     n_draft;
} nc_sam_match_t;

int  nc_sam_init(nc_sam_t *s, size_t initial_cap);
void nc_sam_free(nc_sam_t *s);
int  nc_sam_reset(nc_sam_t *s, size_t expected_cap);
int  nc_sam_append(nc_sam_t *s, int32_t tok);
int  nc_sam_append_batch(nc_sam_t *s, const int32_t *toks, size_t n);
void nc_sam_checkpoint(nc_sam_t *s);
int  nc_sam_rollback(nc_sam_t *s);
int  nc_sam_sync_prompt(nc_sam_t *s, const int32_t *prompt_ids, size_t n_prompt);

nc_sam_match_t nc_sam_draft_direct(const nc_sam_t *s, int min_match, int max_draft, int32_t *out_draft);
nc_sam_match_t nc_sam_draft_after(const nc_sam_t *s, const int32_t *extra, int n_extra,
                                  int min_match, int max_draft, int32_t *out_draft);

#endif
