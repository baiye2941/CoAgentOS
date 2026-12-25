//! 磁盘探针。
//!
//! 数据来源分两步：
//! 1. 读 /proc/mounts 拿到"有哪些挂载点"；
//! 2. 对每个挂载点调 statvfs，拿到"用了多少、还剩多少"。
//!
//! 输出是统一的证据结构：{"items": [...], "anomalies": [...]}。
//! 阈值判断（超过 90% 才算异常）在 Rust 里做完，模型只负责解释，
//! 不让模型自己看数字判断"这算不算满"。
//!
//! 采集逻辑抽成 pub 的 collect_mounts() 供两个调用方共用：
//! - 本模块的 probe()：输出全量证据；
//! - brief 模块：取最满的 3 个挂载点做主机概况。
//! 共用一份实现，保证 brief 的 top_mounts 的 id、use_pct
//! 与 disk 子命令的输出完全一致。

use nix::sys::statvfs::statvfs;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

/// 不参与统计的虚拟、控制接口或天然只读文件系统。
///
/// 它们的大小没有现实意义（proc/sysfs/debugfs/bpf 等为 0 字节、tmpfs/ramfs 随内存变化），
/// squashfs/iso9660 这类只读镜像则永远接近 100%——尤其 Ubuntu 的 snap
/// 会把每个系统包都挂成 squashfs。把它们算成磁盘异常会产生固定噪声，
/// 模型会被迫先排除一堆“正常满盘”，真正的数据盘反而退到后面。
/// 注意：故意不跳过 overlay —— 容器里的根文件系统就是 overlay。
const SKIP_FS: &[&str] = &[
    "proc", "sysfs", "devtmpfs", "tmpfs", "cgroup2", "devpts", "mqueue", "squashfs", "iso9660",
    "cramfs", "erofs", "autofs", "tracefs", "debugfs", "nsfs", "efivarfs", "pstore", "bpf",
    "securityfs", "configfs", "fusectl", "hugetlbfs", "rpc_pipefs", "nfsd", "binfmt_misc", "ramfs",
];

/// 一条挂载点的采集结果，disk 与 brief 共用。
///
/// 放成结构体而不是直接产 JSON，是因为两个调用方要的字段不同：
/// disk 全要，brief 只要 id/mount/use_pct。先采齐，各自挑着输出。
pub struct MountInfo {
    /// 证据 ID，格式 disk:<挂载点>，如 "disk:/var"
    pub id: String,
    /// 挂载点路径
    pub mount: String,
    /// 文件系统类型：overlay、xfs、ext4…
    pub fs: String,
    /// 空间使用率（0–100）
    pub use_pct: f64,
    /// inode 使用率（0–100）
    pub inode_pct: f64,
    /// 可用空间（十进制 GB）
    pub avail_gb: f64,
}

/// 还原 `/proc/mounts` 中的八进制转义（如 `\040`、`\011`、`\012`、`\134`）。
///
/// 内核 `mangle_path` 会把空格、制表符、换行与反斜杠编码为三位八进制字节；
/// 非法转义原样保留，最终用 lossy UTF-8 解码确保绝不 panic。
fn unescape_mount_field(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 3 < bytes.len() {
            let (d1, d2, d3) = (bytes[i + 1], bytes[i + 2], bytes[i + 3]);
            if (b'0'..=b'3').contains(&d1)
                && (b'0'..=b'7').contains(&d2)
                && (b'0'..=b'7').contains(&d3)
            {
                out.push((d1 - b'0') * 64 + (d2 - b'0') * 8 + (d3 - b'0'));
                i += 4;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// 采集所有真实挂载点。
///
/// 只负责"采"，不做阈值判断、不产 JSON，异常判定留给调用方。
/// 单项失败（statvfs 出错、伪文件系统）直接跳过，绝不 panic。
/// 同路径重复挂载时保留靠后的条目，与 Linux 挂载覆盖语义一致（如 ext4 覆盖 rootfs）。
/// 解析 `SYSPROBE_INCLUDE_MOUNTS`（冒号分隔）白名单，允许在容器限容挂载场景显式纳入指定挂载点。
fn parse_included_mounts(raw: &str) -> HashSet<String> {
    raw.split(':')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            let trimmed = s.trim_end_matches('/');
            if trimmed.is_empty() {
                "/".to_string()
            } else {
                trimmed.to_string()
            }
        })
        .collect()
}

fn included_mounts_from_env() -> HashSet<String> {
    std::env::var("SYSPROBE_INCLUDE_MOUNTS")
        .map(|v| parse_included_mounts(&v))
        .unwrap_or_default()
}

pub fn collect_mounts() -> Vec<MountInfo> {
    // 读不到 /proc/mounts 就返回空串，后面自然得到空列表，不会 panic。
    let mounts = std::fs::read_to_string("/proc/mounts").unwrap_or_default();
    let included_mounts = included_mounts_from_env();
    let mut out: Vec<MountInfo> = vec![];
    let mut index_by_mount: HashMap<String, usize> = HashMap::new();

    // /proc/mounts 每行六列：设备 挂载点 文件系统类型 挂载选项 dump pass
    // 用迭代器取前三列，避免每行分配 Vec<&str>。
    for line in mounts.lines() {
        let mut fields = line.split_whitespace();
        let (Some(_device), Some(raw_mount), Some(fs_type)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        let mount_path = unescape_mount_field(raw_mount);
        if SKIP_FS.contains(&fs_type) && !included_mounts.contains(&mount_path) {
            continue;
        }

        // 真正的挂载点一定是目录。Docker 会把宿主机的单个文件挂进来
        // （如 /etc/hosts、/etc/hostname），它们不是文件系统，数字会误导模型。
        let is_dir = std::fs::metadata(&mount_path)
            .map(|m| m.is_dir())
            .unwrap_or(false);
        if !is_dir {
            continue;
        }

        // statvfs 可能失败：权限不足，或者挂载点在两次调用之间消失了。
        // 拿不到就跳过这一项，绝不让整个探针崩掉。
        let Ok(st) = statvfs(mount_path.as_str()) else {
            continue;
        };

        // blocks_available 而不是 blocks_free：
        // ext4 默认给 root 保留 5% 空间，blocks_free 含这部分，
        // 用它会得出"还剩很多"的假象，而普通进程其实已经写不进去了。
        // mount_used_bytes() 采用同一口径（blocks - blocks_available），
        // 保证 pct_of_used 与 use_pct 的分母语义一致。
        let (total, free) = (st.blocks() as f64, st.blocks_available() as f64);
        if total == 0.0 {
            // 总块数为 0 的伪文件系统，没法算比例，也避免除零。
            continue;
        }

        let use_pct = (1.0 - free / total) * 100.0;

        // inode 也算一份：空间没满但 inode 用完（大量小文件），
        // 表现同样是"写不进去"，对应场景 S5。
        let inode_pct = if st.files() > 0 {
            (1.0 - st.files_available() as f64 / st.files() as f64) * 100.0
        } else {
            0.0
        };

        let info = MountInfo {
            // 证据 ID：格式为 <域>:<标识>，模型引用证据时只能用它。
            id: format!("disk:{mount_path}"),
            mount: mount_path.clone(),
            fs: fs_type.to_string(),
            use_pct,
            inode_pct,
            // 换算成 GB 用 fragment_size（f_frsize），不是 512 字节的扇区大小。
            avail_gb: free * st.fragment_size() as f64 / 1e9,
        };
        if let Some(&idx) = index_by_mount.get(&mount_path) {
            out[idx] = info;
        } else {
            index_by_mount.insert(mount_path, out.len());
            out.push(info);
        }
    }

    out
}

/// 一次目录大小扫描中可继续扩展的直接子项。
///
/// `kind` 区分目录和普通文件；`size_bytes` 使用实际分配块数，`files` 统计其
/// 子树中的唯一普通文件 inode 数（顶层重复硬链接兄弟为 0，与 `size_bytes` 口径一致）。
struct ChildUsage {
    path: PathBuf,
    kind: &'static str,
    size_bytes: u64,
    files: u64,
}

/// 目录扫描的部分结果。
///
/// 截止时间到达时保留已完成的 lower-bound 大小；无法打开的目录只增加
/// `skipped_dirs`，不使整个探针失败。
struct ScanResult {
    children: Vec<ChildUsage>,
    scanned_files: u64,
    skipped_dirs: u64,
    truncated: bool,
}

/// `--target` 支持的两种磁盘细节查询。
///
/// `Mount` 指真实挂载点，`Directory` 指绝对目录路径。
enum DiskTarget {
    Mount(String),
    Directory(PathBuf),
}

/// 将目标文本解析为挂载点或目录路径。
///
/// `target` 是 `disk:<mount>` 或 `dir:<path>`；不支持的格式、相对路径和含
/// `..` 的目录路径返回接口约定的中文错误。
fn parse_target(target: &str) -> Result<DiskTarget, String> {
    let format_error = || "target 格式应为 disk:<挂载点> 或 dir:<目录>".to_string();
    if let Some(mount) = target.strip_prefix("disk:") {
        let path = Path::new(mount);
        if mount.is_empty()
            || !path.is_absolute()
            || path
                .components()
                .any(|component| component == Component::ParentDir)
        {
            return Err(format_error());
        }
        return Ok(DiskTarget::Mount(
            clean_path(path).to_string_lossy().into_owned(),
        ));
    }
    if let Some(directory) = target.strip_prefix("dir:") {
        let path = PathBuf::from(directory);
        if !path.is_absolute()
            || path
                .components()
                .any(|component| component == Component::ParentDir)
        {
            return Err(format_error());
        }
        return Ok(DiskTarget::Directory(clean_path(&path)));
    }
    Err(format_error())
}

/// 清理绝对路径中的重复分隔符和当前目录组件。
///
/// `path` 已验证为绝对且不含父目录跳转；保留普通组件，避免路径前缀比较
/// 因 `/./` 或重复斜线产生错误结果。
fn clean_path(path: &Path) -> PathBuf {
    let mut cleaned = PathBuf::new();
    for component in path.components() {
        if component != Component::CurDir {
            cleaned.push(component.as_os_str());
        }
    }
    cleaned
}

/// 查找能拥有目标路径的最长真实挂载点。
///
/// `directory` 是待扫描绝对路径，`mounts` 来自 `collect_mounts`；Path 组件前缀
/// 匹配可避免把 `/var` 错认成 `/variable` 的父挂载。
fn owning_mount<'a>(directory: &Path, mounts: &'a [MountInfo]) -> Option<&'a MountInfo> {
    mounts
        .iter()
        .filter(|mount| directory.starts_with(Path::new(&mount.mount)))
        .max_by_key(|mount| Path::new(&mount.mount).components().count())
}

/// 将文件或目录的已分配块数累加到直接子项（移动 `path` 避免叶子文件多余 clone）。
///
/// `metadata` 必须来自 `symlink_metadata`；只接受同一设备上的普通文件和目录。
/// 只有 `nlink > 1` 的普通文件可能被硬链接重复遇到，因此仅对它们写入 `seen_files`，
/// 数学结果完全等价且百万小文件场景内存下降约两个数量级；目录返回路径供栈继续遍历。
fn account_entry(
    path: PathBuf,
    metadata: &std::fs::Metadata,
    device: u64,
    child: &mut ChildUsage,
    seen_files: &mut HashSet<(u64, u64)>,
    scanned_files: &mut u64,
) -> Option<PathBuf> {
    if metadata.dev() != device {
        return None;
    }
    if metadata.is_dir() {
        child.size_bytes = child
            .size_bytes
            .saturating_add(metadata.blocks().saturating_mul(512));
        return Some(path);
    }
    if metadata.is_file() {
        *scanned_files = scanned_files.saturating_add(1);
        let is_new_inode = metadata.nlink() <= 1 || seen_files.insert((metadata.dev(), metadata.ino()));
        if is_new_inode {
            child.size_bytes = child
                .size_bytes
                .saturating_add(metadata.blocks().saturating_mul(512));
            child.files = child.files.saturating_add(1);
        }
    }
    None
}

/// 扫描目录的直接子项并递归累计已分配磁盘块。
///
/// `dir` 是扫描根目录，`deadline` 是整个扫描共享的停止时刻；目录遍历采用
/// 显式栈避免递归深度风险，跨设备节点和符号链接不跟随，结果按大小降序排列。
/// 每次弹出目录及每 256 个目录项采样一次 `Instant::now()`，降低大目录扫描的时钟调用开销。
fn scan_children(dir: &Path, deadline: Instant) -> ScanResult {
    let mut result = ScanResult {
        children: Vec::new(),
        scanned_files: 0,
        skipped_dirs: 0,
        truncated: false,
    };
    if Instant::now() >= deadline {
        result.truncated = true;
        return result;
    }
    let Ok(root_metadata) = std::fs::symlink_metadata(dir) else {
        result.skipped_dirs = 1;
        return result;
    };
    if !root_metadata.is_dir() {
        result.skipped_dirs = 1;
        return result;
    }
    let device = root_metadata.dev();
    let Ok(entries) = std::fs::read_dir(dir) else {
        result.skipped_dirs = 1;
        return result;
    };
    let mut seen_files = HashSet::new();
    let mut stack = Vec::new();
    let mut entry_counter: u32 = 0;

    for entry in entries {
        if entry_counter & 0xff == 0 && Instant::now() >= deadline {
            result.truncated = true;
            break;
        }
        entry_counter = entry_counter.wrapping_add(1);
        let Ok(entry) = entry else { continue };
        let path = entry.path();
        let Ok(metadata) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        let kind = if metadata.is_dir() {
            "dir"
        } else if metadata.is_file() {
            "file"
        } else {
            continue;
        };
        if metadata.dev() != device {
            continue;
        }
        let mut child = ChildUsage {
            path,
            kind,
            size_bytes: 0,
            files: 0,
        };
        // 仅顶层目录需要把路径克隆进 DFS 栈；叶子文件零 clone。
        let dir_path = if kind == "dir" {
            child.path.clone()
        } else {
            PathBuf::new()
        };
        let directory = account_entry(
            dir_path,
            &metadata,
            device,
            &mut child,
            &mut seen_files,
            &mut result.scanned_files,
        );
        let index = result.children.len();
        result.children.push(child);
        if let Some(directory) = directory {
            stack.push((directory, index));
        }
    }

    while let Some((directory, child_index)) = stack.pop() {
        if Instant::now() >= deadline {
            result.truncated = true;
            break;
        }
        let Ok(entries) = std::fs::read_dir(&directory) else {
            result.skipped_dirs = result.skipped_dirs.saturating_add(1);
            continue;
        };
        for entry in entries {
            if entry_counter & 0xff == 0 && Instant::now() >= deadline {
                result.truncated = true;
                break;
            }
            entry_counter = entry_counter.wrapping_add(1);
            let Ok(entry) = entry else { continue };
            let path = entry.path();
            let Ok(metadata) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            if metadata.dev() != device {
                continue;
            }
            if metadata.is_dir() || metadata.is_file() {
                let directory = account_entry(
                    path,
                    &metadata,
                    device,
                    &mut result.children[child_index],
                    &mut seen_files,
                    &mut result.scanned_files,
                );
                if let Some(directory) = directory {
                    stack.push((directory, child_index));
                }
            }
        }
        if result.truncated {
            break;
        }
    }
    result.children.sort_by(|left, right| {
        right
            .size_bytes
            .cmp(&left.size_bytes)
            .then_with(|| left.path.cmp(&right.path))
    });
    result
}

/// 计算挂载点当前对普通进程而言已占用的字节数。
///
/// `mount` 是 `collect_mounts` 提供的真实挂载点；与 `use_pct` 统一采用
/// `blocks - blocks_available` 口径（包含 ext4 预留给 root 的空间），
/// 再乘 fragment size，statvfs 失败时返回 None。
fn mount_used_bytes(mount: &str) -> Option<u64> {
    let stats = statvfs(mount).ok()?;
    Some(
        stats
            .blocks()
            .saturating_sub(stats.blocks_available())
            .saturating_mul(stats.fragment_size()),
    )
}

/// 将扫描结果和所属挂载点转换成细节 JSON。
///
/// `target_path` 是扫描目录，`mount` 是其所属挂载点；预算固定 8 秒，输出最多
/// 五个直接子项，大小在超时时是下界。细节模式不定义额外阈值，因此异常列表为空。
fn detail_output(target_path: &Path, mount: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(8);
    let scan = scan_children(target_path, deadline);
    let used_bytes = mount_used_bytes(mount).unwrap_or(0);
    let items: Vec<Value> = scan
        .children
        .iter()
        .take(5)
        .map(|child| {
            let path = child.path.to_string_lossy();
            let pct_of_used = if used_bytes > 0 {
                (child.size_bytes as f64 / used_bytes as f64 * 1000.0).round() / 10.0
            } else {
                0.0
            };
            json!({
                "id": format!("{}:{path}", child.kind),
                "entities": [format!("path:{path}")],
                "path": path,
                "kind": child.kind,
                "size_gb": (child.size_bytes as f64 / 1_000_000_000.0 * 1000.0).round() / 1000.0,
                "files": child.files,
                "pct_of_used": pct_of_used,
            })
        })
        .collect();
    json!({
        "items": items,
        "anomalies": [],
        "target_path": target_path.to_string_lossy(),
        "mount": mount,
        "scanned_files": scan.scanned_files,
        "skipped_dirs": scan.skipped_dirs,
        "truncated": scan.truncated,
    })
}

/// 仅规范化父目录路径以便匹配 `owning_mount`，避免误跟随末端符号链接。
fn canonicalize_parent_for_mount(path: &Path) -> PathBuf {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => match std::fs::canonicalize(parent) {
            Ok(canon_parent) => match path.file_name() {
                Some(name) => canon_parent.join(name),
                None => canon_parent,
            },
            Err(_) => path.to_path_buf(),
        },
        _ => path.to_path_buf(),
    }
}

/// 复用已采集挂载点执行磁盘全量或细节探测（供 `record` 单次扫描复用）。
pub(crate) fn probe_with_mounts(target: Option<&str>, mounts: &[MountInfo]) -> Result<Value, String> {
    if let Some(target) = target {
        let target = parse_target(target)?;
        return match target {
            DiskTarget::Mount(mount) => {
                let Some(info) = mounts.iter().find(|info| info.mount == mount) else {
                    return Ok(json!({
                        "items": [],
                        "anomalies": [],
                        "note": format!("挂载点 {mount} 不存在或不是真实挂载点")
                    }));
                };
                let path = Path::new(&info.mount);
                Ok(detail_output(path, &info.mount))
            }
            DiskTarget::Directory(path) => {
                let Ok(metadata) = std::fs::symlink_metadata(&path) else {
                    return Ok(json!({
                        "items": [],
                        "anomalies": [],
                        "note": format!("目录 {} 不存在或不是目录", path.display())
                    }));
                };
                if !metadata.is_dir() {
                    return Ok(json!({
                        "items": [],
                        "anomalies": [],
                        "note": format!("目录 {} 不存在或不是目录", path.display())
                    }));
                }
                let mount_lookup_path = canonicalize_parent_for_mount(&path);
                let Some(mount) = owning_mount(&mount_lookup_path, mounts) else {
                    return Ok(json!({
                        "items": [],
                        "anomalies": [],
                        "note": format!("目录 {} 不属于真实挂载点", path.display())
                    }));
                };
                Ok(detail_output(&path, &mount.mount))
            }
        };
    }

    let mut items: Vec<Value> = vec![];
    let mut anomalies: Vec<String> = vec![];

    for m in mounts {
        // 证据 ID：格式为 <域>:<标识>，模型引用证据时只能用它。
        if m.use_pct > 90.0 || m.inode_pct > 90.0 {
            anomalies.push(m.id.clone());
        }

        // 保留一位小数：模型不需要更高精度，少几个字符就少几个 token。
        items.push(json!({
            "id": m.id,
            // entities 供 Diagnoser 做跨领域关联（同一个路径出现在磁盘和日志里）。
            "entities": [format!("path:{}", m.mount)],
            "mount": m.mount,
            "fs": m.fs,
            "use_pct": (m.use_pct * 10.0).round() / 10.0,
            "inode_pct": (m.inode_pct * 10.0).round() / 10.0,
            "avail_gb": m.avail_gb
        }));
    }

    Ok(json!({"items": items, "anomalies": anomalies}))
}

/// 采集磁盘信息。
///
/// - `target = None`：全量模式，列出所有真实挂载点；
/// - `target = Some("disk:/var")`：扫描挂载点下的直接子项；
/// - `target = Some("dir:/var/log")`：扫描指定目录并归属到最长匹配挂载点。
///
/// 全量模式始终成功；无效目标返回 Err，未知挂载点或目录以 note 表示。
pub fn probe(target: Option<&str>) -> Result<Value, String> {
    let mounts = collect_mounts();
    probe_with_mounts(target, &mounts)
}

#[cfg(test)]
mod tests {
    use super::{
        DiskTarget, MountInfo, owning_mount, parse_target, probe, scan_children,
        unescape_mount_field,
    };
    use nix::unistd::geteuid;
    use std::fs;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    /// 建立带测试名和 PID 的临时目录，析构时删除整个测试树。
    struct TestTree(PathBuf);

    impl TestTree {
        /// 创建唯一测试目录。
        ///
        /// `name` 是测试函数标识；返回的路径位于系统临时目录且不与其他测试冲突。
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "sysprobe-disk-{}-{name}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("创建测试目录");
            Self(path)
        }
    }

    impl Drop for TestTree {
        /// 清理临时测试树。
        ///
        /// `self` 持有测试根路径；清理失败不影响其他测试或探针进程。
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// 根据文件实际分配块数读取测试期望值。
    ///
    /// `path` 是普通文件；返回 `st_blocks * 512`，与扫描器的磁盘占用口径相同。
    fn allocated_bytes(path: &Path) -> u64 {
        fs::symlink_metadata(path).unwrap().blocks() * 512
    }

    /// 目录按子树实际块数降序排列，并在相同大小时按路径升序。
    #[test]
    fn orders_nested_directory_sizes() {
        let tree = TestTree::new("orders_nested_directory_sizes");
        let first = tree.0.join("a-small");
        let second = tree.0.join("z-large");
        fs::create_dir_all(first.join("nested")).unwrap();
        fs::create_dir_all(&second).unwrap();
        fs::write(first.join("nested/data"), vec![1_u8; 8_000]).unwrap();
        fs::write(second.join("data"), vec![2_u8; 40_000]).unwrap();
        let result = scan_children(&tree.0, Instant::now() + Duration::from_secs(2));
        assert_eq!(result.children.len(), 2);
        assert_eq!(result.children[0].path, second);
        assert_eq!(result.children[1].path, first);
        assert!(result.children[0].size_bytes > result.children[1].size_bytes);
    }

    /// 扫描挂载根目录时必须保留直接普通文件项。
    #[test]
    fn includes_root_level_big_file() {
        let tree = TestTree::new("includes_root_level_big_file");
        let file = tree.0.join("big.bin");
        fs::write(&file, vec![7_u8; 64_000]).unwrap();
        let result = scan_children(&tree.0, Instant::now() + Duration::from_secs(2));
        assert_eq!(result.children.len(), 1);
        assert_eq!(result.children[0].kind, "file");
        assert_eq!(result.children[0].files, 1);
        assert_eq!(result.children[0].size_bytes, allocated_bytes(&file));
    }

    /// 符号链接不能进入目标文件，也不作为普通文件计入结果。
    #[test]
    fn does_not_follow_symlinks() {
        let tree = TestTree::new("does_not_follow_symlinks");
        let target = tree.0.join("large-target");
        let link = tree.0.join("shortcut");
        fs::write(&target, vec![3_u8; 32_000]).unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let result = scan_children(&tree.0, Instant::now() + Duration::from_secs(2));
        assert_eq!(result.children.len(), 1);
        assert_eq!(result.children[0].path, target);
        assert_eq!(result.scanned_files, 1);
    }

    /// 同 inode 硬链接（nlink > 1）只计一次，而单链接文件无需进入 seen_files。
    #[test]
    fn counts_hard_linked_file_once() {
        let tree = TestTree::new("counts_hard_linked_file_once");
        let first = tree.0.join("first");
        let second = tree.0.join("second");
        let solo = tree.0.join("solo");
        fs::write(&first, vec![4_u8; 40_000]).unwrap();
        fs::hard_link(&first, &second).unwrap();
        fs::write(&solo, vec![5_u8; 16_000]).unwrap();
        let result = scan_children(&tree.0, Instant::now() + Duration::from_secs(2));
        let total: u64 = result.children.iter().map(|child| child.size_bytes).sum();
        let total_files: u64 = result.children.iter().map(|child| child.files).sum();
        assert_eq!(total, allocated_bytes(&first) + allocated_bytes(&solo));
        assert_eq!(total_files, 2);
        assert_eq!(result.scanned_files, 3);
        let mut seen = std::collections::HashSet::new();
        let mut child = super::ChildUsage {
            path: solo.clone(),
            kind: "file",
            size_bytes: 0,
            files: 0,
        };
        let mut scanned = 0;
        let meta = fs::symlink_metadata(&solo).unwrap();
        assert_eq!(meta.nlink(), 1);
        super::account_entry(solo, &meta, meta.dev(), &mut child, &mut seen, &mut scanned);
        assert!(seen.is_empty(), "nlink == 1 文件不应占用 seen_files 内存");
        assert_eq!(child.files, 1);
    }

    /// 普通用户无法进入的子目录被计数；root 运行测试时跳过权限断言。
    #[test]
    fn counts_unreadable_subdirectory() {
        if geteuid().is_root() {
            return;
        }
        let tree = TestTree::new("counts_unreadable_subdirectory");
        let locked = tree.0.join("locked");
        fs::create_dir(&locked).unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        let result = scan_children(&tree.0, Instant::now() + Duration::from_secs(2));
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(result.skipped_dirs, 1);
    }

    /// 过期预算立即停止扫描并标记结果为下界。
    #[test]
    fn marks_expired_scan_as_truncated() {
        let tree = TestTree::new("marks_expired_scan_as_truncated");
        fs::write(tree.0.join("present"), b"data").unwrap();
        let result = scan_children(&tree.0, Instant::now() - Duration::from_secs(1));
        assert!(result.truncated);
        assert!(result.children.is_empty());
    }

    /// 接受挂载点和绝对目录，拒绝相对路径、父目录跳转及未知前缀。
    #[test]
    fn parses_disk_targets() {
        assert!(matches!(
            parse_target("disk:/"),
            Ok(DiskTarget::Mount(mount)) if mount == "/"
        ));
        assert!(matches!(
            parse_target("disk:/var/"),
            Ok(DiskTarget::Mount(mount)) if mount == "/var"
        ));
        assert!(matches!(
            parse_target("dir:/var/log/"),
            Ok(DiskTarget::Directory(path)) if path == Path::new("/var/log")
        ));
        assert_eq!(unescape_mount_field(r"/mnt/my\040drive\011a\012b\134c"), "/mnt/my drive\ta\nb\\c");
        assert_eq!(unescape_mount_field(r"/mnt/bad\999"), r"/mnt/bad\999");
        for invalid in [
            "dir:relative",
            "dir:/var/../etc",
            "foo:/x",
            "disk:relative",
        ] {
            assert!(parse_target(invalid).is_err(), "target={invalid}");
        }
    }

    /// 不存在的挂载点返回 note，目录挂载归属使用组件边界而非字符串前缀。
    #[test]
    fn unknown_mount_note_and_component_prefix() {
        let output = probe(Some("disk:/__sysprobe_nonexistent_mount__")).unwrap();
        assert_eq!(
            output["note"],
            "挂载点 /__sysprobe_nonexistent_mount__ 不存在或不是真实挂载点"
        );
        let mounts = vec![
            MountInfo {
                id: "disk:/var".to_string(),
                mount: "/var".to_string(),
                fs: "ext4".to_string(),
                use_pct: 0.0,
                inode_pct: 0.0,
                avail_gb: 0.0,
            },
            MountInfo {
                id: "disk:/".to_string(),
                mount: "/".to_string(),
                fs: "ext4".to_string(),
                use_pct: 0.0,
                inode_pct: 0.0,
                avail_gb: 0.0,
            },
        ];
        assert_eq!(
            owning_mount(Path::new("/var/log"), &mounts).unwrap().mount,
            "/var"
        );
        assert_eq!(
            owning_mount(Path::new("/variable"), &mounts).unwrap().mount,
            "/"
        );
    }

    /// 不存在的目录和普通文件目标都返回说明项，不当作格式错误。
    #[test]
    fn missing_and_non_directory_targets_return_notes() {
        let tree = TestTree::new("missing_and_non_directory_targets_return_notes");
        let missing = tree.0.join("missing");
        let missing_target = format!("dir:{}", missing.display());
        let missing_output = probe(Some(&missing_target)).unwrap();
        assert!(missing_output["note"].as_str().unwrap().contains("不存在"));
        let file = tree.0.join("file");
        fs::write(&file, b"not a directory").unwrap();
        let file_target = format!("dir:{}", file.display());
        let file_output = probe(Some(&file_target)).unwrap();
        assert!(file_output["note"].as_str().unwrap().contains("不是目录"));
    }

    #[test]
    fn parses_included_mounts_whitelist() {
        let parsed = super::parse_included_mounts(" /tmp/demo/mnt/ : :/var/data/ ");
        assert!(parsed.contains("/tmp/demo/mnt"));
        assert!(parsed.contains("/var/data"));
        assert_eq!(parsed.len(), 2);
        let root_only = super::parse_included_mounts("/");
        assert!(root_only.contains("/"));
    }
}
