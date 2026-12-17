#pragma once
#include "wt_stream.h"
// Only nonshared host-proxy connections. Store a real lower-exclusive,
// upper-inclusive step range. opCount is the proxy ID, never a GPU work ID.
static inline void wtNetPush(ncclProxyState* state, ncclProxyArgs* args,
                             ncclProxySubArgs* sub, unsigned stage, uint64_t end) {
  WtNetPage* net=__atomic_load_n(&state->wtNet,__ATOMIC_ACQUIRE);
  if (!net || args->protocol!=NCCL_PROTO_SIMPLE || args->coll!=ncclFuncAllReduce ||
      args->algorithm!=NCCL_ALGO_RING || sub->reg || args->sliceSteps<=0) return;
  uint64_t seq=++net->written;
  uint64_t step=sub->base+end;
  WtEvent ev{WT_NET_EVENT,0,0,{unsigned(sub->channelId),unsigned(sub->peer),stage,
             step-args->sliceSteps,step,args->opCount,wtMonoNs()}};
  wtWriteCPU(net->stream[(seq-1)%WT_NET_SLOTS],seq,ev);
}
#define WT_NET_PUSH(stage,progress) do { \
  if (!resources->shared) wtNetPush(proxyState,args,sub,stage,progress); \
} while (0)
