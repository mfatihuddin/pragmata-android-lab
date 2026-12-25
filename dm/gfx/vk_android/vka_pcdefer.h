#ifndef VKA_PCDEFER_H
#define VKA_PCDEFER_H

/* Pure predicates for preserving deferred whole-attachment clears (PC) across
 * pure OP_BARRIERs when no render pass is open:
 * - Only whole-attachment clears (loadOp CLEAR candidates) are deferred.
 * - If the next draw targets different RTs, uses a bindless texture pool /
 *   unknown bindings, writes memory, or samples any cleared PC target, PC must
 *   flush outside the pass (vkCmdClear*Image + vka_barrier) before rp_begin. */
static inline int vka_pc_can_defer_barrier(int rp_on, int pc_n, int all_whole) {
    return !rp_on && pc_n > 0 && all_whole;
}

static inline int vka_pc_draw_must_flush(int pc_bar_after, int rt_matches,
                                         int has_pool_or_unknown,
                                         int draw_writes_mem,
                                         int samples_pc_target) {
    if (!rt_matches) return 1;
    if (!pc_bar_after) return 0;
    return has_pool_or_unknown || draw_writes_mem || samples_pc_target;
}
#endif
