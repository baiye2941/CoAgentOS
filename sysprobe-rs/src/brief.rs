//! 主机概况探针（brief）。
//!
//! 这是 SysDoctor 总控发给 Planner 的"第一段话"（波次 0）：
//! 一次调用拿齐主机名、内核、运行时长、负载、核数、内存、最满的挂载点，
//! 全部输出控制在约 200 token，让 Planner 只花很少的成本就看清主机概况。
//!
//! 数据来源（全部直接读 /proc，不引第三方库）：
//! - /proc/sys/kernel/hostname —— 主机名；
//! - /proc/sys/kernel/osrelease —— 内核版本；
//! - /proc/uptime —— 运行时长（秒）；
//! - /proc/loadavg —— 1 分钟负载；
//! - /proc/cpuinfo —— CPU 核数（数 processor 行）；
//! - /proc/meminfo —— 内存总量与可用量；
//! - 挂载点复用 disk 模块的 collect_mounts()，保证 id 和 use_pct
//!   与 `sysprobe disk` 输出完全一致
//!
//! brief 不产生证据项（没有 items/anomalies），只输出一个平铺的 JSON 对象；
//! 阈值判断也不在这里做——异常判定交给 resource 等探针，模型不参与。

use serde_json::{json, Value};

use crate::disk;

/// 读取一个 /proc 伪文件，读不到就返回空字符串。
///
/// /proc 下的文件都是内核现生成的，理论上必在；
/// 但万一（容器、seccomp 限制）读不到，也绝不让探针 panic——
/// 返回空串，后面解析自然得到默认值，整体仍输出合法 JSON。
// resource 复用这些帮助函数，确保负载、核数和内存口径与 brief 一致。
pub(crate) fn read_proc(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

/// 读取主机名。
///
/// /proc/sys/kernel/hostname 是内核视角的主机名，与 `hostname` 命令同源。
/// 读不到时用 "unknown" 占位，Planner 拿到的仍是一段完整 JSON。
fn hostname() -> String {
    let s = read_proc("/proc/sys/kernel/hostname");
    let s = s.trim();
    if s.is_empty() { "unknown".to_string() } else { s.to_string() }
}

/// 读取内核版本，如 "6.8.0-45-generic"。
///
/// /proc/sys/kernel/osrelease 要与 `uname -r` 输出一致。
fn kernel() -> String {
    let s = read_proc("/proc/sys/kernel/osrelease");
    let s = s.trim();
    if s.is_empty() { "unknown".to_string() } else { s.to_string() }
}

/// 运行时长，单位秒（整数）。
///
/// /proc/uptime 格式为 "秒.小数 空闲秒.小数"
fn uptime_s() -> u64 {
    let s = read_proc("/proc/uptime");
    s.split_whitespace()
        .next()
        .and_then(|v| v.parse::<f64>().ok())
        // as: float -> int 会向零截断，先 .round() 四舍五入后再截断可以减小误差 
        .map(|v| v.round() as u64)
        // 读不到就给 0，调用方不至于缺字段
        .unwrap_or(0)
}

/// 1 分钟平均负载（load1），保留两位小数。
///
/// /proc/loadavg 前三列依次是 1/5/15 分钟负载，我们只要第一列。
pub(crate) fn load1() -> f64 {
    let s = read_proc("/proc/loadavg");
    let v = s
        .split_whitespace()
        .next()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.0);
    // 保留两位小数，例：0.5345 -> 53.45 -> 53.0 -> 0.53
    (v * 100.0).round() / 100.0
}

/// CPU 逻辑核数。
///
/// 数 /proc/cpuinfo 里 "processor" 开头的行：每个逻辑核一行，
/// 物理核/超线程都会列出来，与 `nproc` 一致。
/// 阈值表里 "load1 > 2 × cpu_count" 用的是同一个数，两侧必须对得上。
pub(crate) fn cpu_count() -> u32 {
    let n = read_proc("/proc/cpuinfo")
        .lines()
        .filter(|l| l.starts_with("processor"))
        .count();
    // cpuinfo 为空（极端环境）时兜底为 1，避免下游除零或空判断
    n.max(1) as u32
}

/// 单次扫描 `/proc/meminfo` 同时提取两个 kB 字段，避免 `mem_gb()` 重复读取伪文件。
///
/// 两个键都命中后立即提前结束遍历；缺失键返回 `0.0`。
pub(crate) fn meminfo_pair(key_a: &str, key_b: &str) -> (f64, f64) {
    let mut val_a = None;
    let mut val_b = None;
    let raw = read_proc("/proc/meminfo");
    for line in raw.lines() {
        let Some((k, rest)) = line.split_once(':') else {
            continue;
        };
        let key = k.trim();
        if val_a.is_none() && key == key_a {
            val_a = rest.split_whitespace().next().and_then(|v| v.parse::<f64>().ok());
        } else if val_b.is_none() && key == key_b {
            val_b = rest.split_whitespace().next().and_then(|v| v.parse::<f64>().ok());
        }
        if val_a.is_some() && val_b.is_some() {
            break;
        }
    }
    (val_a.unwrap_or(0.0), val_b.unwrap_or(0.0))
}

/// 内存总量与可用量（十进制 GB，保留一位小数）。
///
/// 用 MemAvailable 而不是 MemFree：
/// MemFree 只算完全空闲页，MemAvailable 还包括可回收的缓存/缓冲，
/// 才是"应用还能用多少"的真实口径（OOM 判断也用它，阈值 < 10%）。
/// 换算：kB × 1024 / 1e9，不要乘 1024 两次。
fn mem_gb() -> (f64, f64) {
    let (total_kb, avail_kb) = meminfo_pair("MemTotal", "MemAvailable");
    let total = total_kb * 1024.0 / 1e9;
    let avail = avail_kb * 1024.0 / 1e9;
    // 都保留1位小数
    ((total * 10.0).round() / 10.0, (avail * 10.0).round() / 10.0)
}

/// 基于已采集挂载点列表构造主机概况，供 `record` 复用单次 `/proc/mounts` 扫描。
pub(crate) fn probe_with_mounts(mounts: &[disk::MountInfo]) -> Value {
    // 按 use_pct 从高到低排序后取前 3；仅借用切片避免克隆 MountInfo。
    let mut ranked: Vec<&disk::MountInfo> = mounts.iter().collect();
    // partial_cmp：f64 没有全序，这里没有 NaN（collect 时已保证），unwrap_or 安全
    ranked.sort_by(|a, b| {
        b.use_pct
            .partial_cmp(&a.use_pct)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let top_mounts: Vec<Value> = ranked
        .iter()
        .take(3)
        .map(|m| {
            json!({
                "id": m.id,
                "mount": m.mount,
                // 与 disk 一致：一位小数
                "use_pct": (m.use_pct * 10.0).round() / 10.0,
            })
        })
        .collect();

    // mem 只算一次，json! 宏里只做取值
    let (mem_total_gb, mem_avail_gb) = mem_gb();
    json!({
        "host": hostname(),
        "kernel": kernel(),
        "uptime_s": uptime_s(),
        "load1": load1(),
        "cpu_count": cpu_count(),
        "mem_total_gb": mem_total_gb,
        "mem_avail_gb": mem_avail_gb,
        "top_mounts": top_mounts,
    })
}

/// 采集主机概况。
///
/// 这是 brief 的唯一入口，被 main.rs 的 Cmd::Brief 分支调用。
pub fn probe() -> Value {
    // 拿到全部挂载点（复用 disk 探针的采集逻辑）
    // 只输出 id/mount/use_pct 三个字段——brief 是概况不是证据，
    // fs/inode/avail_gb 这些细节等 Planner 选了 disk 再看，能省不少 token。
    let mounts = disk::collect_mounts();
    probe_with_mounts(&mounts)
}
