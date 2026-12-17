"""Readable online reports. Preserve uncertainty and the evidence behind each hop."""
SLOW = {
    "mixed": "检查与后续推进都慢",
    "after_barrier": "会合后的推进慢，优先检查本地搬运、规约和同步",
    "worker_join_or_check": "检查或 worker 会合慢，未读到不足",
    "data_candidate": "检查段慢，曾缺 DATA",
    "space_candidate": "检查段慢，曾缺 SPACE",
    "both_candidates": "检查段慢，两方向都曾不足",
    "long_interval": "总间隔异常，无法单独归到某段",
}
STATES = {
    "target_changed_or_cleared": "告警输出时目标已改变或等待已解除",
    "stale_at_report": "告警输出时状态已过期",
    "polling_below_target": "持续轮询，读数未推进",
    "heartbeat_stopped": "等待状态不再刷新",
    "no_new_slice_or_heartbeat": "未见新片段或等待心跳",
    "observer_silent": "观察线程无新输出",
    "unclosed_work": "工作缺少结束记录",
    "work_aborted": "工作已中止",
    "aborted_or_lost": "证据丢失或工作中止",
    "file_gap": "文件序号不连续",
    "gpu_overrun": "GPU 历史被覆盖",
    "proxy_overrun": "proxy 历史被覆盖",
}
EVIDENCE = {"active": "活跃等待", "history": "历史记录", "slow_record": "已完成的慢片"}
PROXY = {"tx_submitted": "已提交，未见完成确认", "tx_confirmed": "已确认发送完成",
         "head_returned": "已写回 head", "rx_posted": "已挂接，未见接收完成",
         "rx_received": "已确认接收完成", "tail_published": "已写回 tail"}


def branches(edges, indent="  "):
    for e in edges:
        line = indent + "→ "
        if "direction" in e:
            line += (f"R{e['rank']} {e['direction']} 需要 {e['counter']} ≥ {e['target']}"
                     f"  [{e['route']}]  ")
        if e["status"] == "peer_action":
            line += (f"查 R{e['peer']} work {e['next_work']} action {e['next_action']}"
                     f"（{EVIDENCE[e['evidence']]}）")
            if e.get("stop"):
                line += "，" + SLOW["after_barrier" if e["stop"] == "after_barrier" else "long_interval"]
            elif e["insufficient"] == 0:
                line += "，未读到不足"
        elif e["status"] == "proxy":
            begin, end = e["range"]
            line += (f"本机 proxy 请求 {e['op']}，覆盖 ({begin}, {end}]，"
                     + PROXY[e["stage"]])
        elif e["status"] == "initial_credit":
            line += "初始空间足够"
        else:
            line += f"停止回查（{e['status']}）"
        yield line
        yield from branches(e.get("dependencies", []), indent + "  ")


def duration(ns):
    for scale, unit in ((1_000_000_000, "s"), (1_000_000, "ms"), (1000, "μs"), (1, "ns")):
        if ns >= scale or scale == 1:
            return f"{ns/scale:.6g} {unit}"


def explain(r):
    category = r["category"]
    line = f"[{category.upper()}] {r['comm']}  R{r['rank']}"
    if r["ch"] >= 0:
        line += f"  Channel {r['ch']}"
    if r["work"]:
        line += f"  work {r['work']}"
    if r["action"] is not None:
        line += f"  action {r['action']}"
    if category == "slow":
        line += (f"  {SLOW[r['reason']]}。检查与会合 {duration(r['check_ns'])}，"
                 f"后续推进 {duration(r['after_ns'])}")
    else:
        line += "  " + STATES.get(r["state"], r["state"])
        if category == "hang":
            line += (f"。{r['direction']} 读数 {r['seen']}，需要 {r['target']}，"
                     f"已观察 {duration(r['observed_ns'])}")
        if category == "gap":
            line += f"，丢失 {r['lost']} 条"
    if r.get("short_settle"):
        line += "（提前输出，相关记录可能未到齐）"
    return "\n".join([line, *branches(r.get("dependencies", []))])
