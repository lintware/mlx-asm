#ifndef MLX_ASM_NEMOCHONK_H
#define MLX_ASM_NEMOCHONK_H

#include <stddef.h>
#include <stdint.h>

#ifdef AI_HAS_METAL

int mlxasm_run_nemochonk(const char *model_dir, const char *shader_path,
                         const char *prompt, int max_new, int raw,
                         int n_draft, uint32_t max_ctx);

#endif

#endif
