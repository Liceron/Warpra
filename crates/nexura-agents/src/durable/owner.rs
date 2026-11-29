//! Lease owner identities: `nx1.<host>.<pid>.<start ticks>.<uuid>`.
//!
//! The process part lets a recoverer on the same host see that an owner process is gone
//! ([`lease_owner_is_dead`]) and take its run over at once instead of waiting for the lease to
//! expire. The uuid keeps every owner unique, so a lost lease is never reused.

use std::fs;
use std::sync::OnceLock;

use nexura_core::canonical::sha256_hex;

const OWNER_PREFIX: &str = "nx1";

/// Hash of hostname, boot id and pid-namespace inode: processes that can see each other's pids.
/// Without a boot id the identity starts with `u` ("unverifiable") and no owner is ever
/// declared dead.
fn host_identity() -> &'static str {
    static ID: OnceLock<String> = OnceLock::new();
    ID.get_or_init(|| {
        let host = fs::read_to_string("/proc/sys/kernel/hostname")
            .or_else(|_| fs::read_to_string("/etc/hostname"))
            .map(|s| s.trim().to_string())
            .or_else(|_| std::env::var("HOSTNAME"))
            .unwrap_or_default();
        let boot_id = fs::read_to_string("/proc/sys/kernel/random/boot_id").map(|s| s.trim().to_string()).unwrap_or_default();
        let pid_ns = fs::read_link("/proc/self/ns/pid").map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
        let digest = sha256_hex(format!("{host}\0{boot_id}\0{pid_ns}").as_bytes());
        if boot_id.is_empty() {
            format!("u{}", &digest[..15])
        } else {
            digest[..16].to_string()
        }
    })
}

/// Fields after the command name in `/proc/<pid>/stat` (state first); `None` when unreadable.
fn proc_stat(pid: u32) -> std::io::Result<Vec<String>> {
    let raw = fs::read_to_string(format!("/proc/{pid}/stat"))?;
    let tail = raw.rfind(')').map(|i| &raw[i + 1..]).unwrap_or("");
    Ok(tail.split_whitespace().map(str::to_string).collect())
}

fn start_ticks(pid: u32) -> String {
    match proc_stat(pid) {
        // after the command name: state is field 0, starttime is field 19
        Ok(f) if f.len() > 19 => f[19].clone(),
        _ => "0".into(),
    }
}

/// A unique lease owner naming this process.
pub fn new_lease_owner() -> String {
    let pid = std::process::id();
    format!("{OWNER_PREFIX}.{}.{pid}.{}.{}", host_identity(), start_ticks(pid), uuid::Uuid::new_v4().simple())
}

/// True only for an owner on this host (same pid namespace) whose process has exited, whose pid
/// was reused (start time differs) or that is a zombie. Conservative otherwise: other hosts,
/// other formats, hosts without a boot id and this process itself are never reported dead.
pub fn lease_owner_is_dead(owner: Option<&str>) -> bool {
    let Some(owner) = owner else { return false };
    let parts: Vec<&str> = owner.split('.').collect();
    let identity = host_identity();
    if parts.len() != 5 || parts[0] != OWNER_PREFIX || parts[1] != identity || identity.starts_with('u') {
        return false;
    }
    let Ok(pid) = parts[2].parse::<u32>() else { return false };
    if pid == 0 || pid == std::process::id() {
        return false;
    }
    if !std::path::Path::new("/proc/self/stat").exists() {
        return false;
    }
    match proc_stat(pid) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => !std::path::Path::new(&format!("/proc/{pid}")).exists(),
        Err(_) => false,
        Ok(fields) => {
            if fields.len() <= 19 {
                return false;
            }
            if parts[3] != "0" && fields[19] != parts[3] {
                return true; // the pid now belongs to another process
            }
            matches!(fields[0].as_str(), "Z" | "X" | "x")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owner_format_names_this_process_and_is_unique() {
        let a = new_lease_owner();
        let b = new_lease_owner();
        assert_ne!(a, b);
        let parts: Vec<&str> = a.split('.').collect();
        assert_eq!(parts.len(), 5);
        assert_eq!(parts[0], "nx1");
        assert_eq!(parts[2], std::process::id().to_string());
        assert_eq!(parts[4].len(), 32);
        assert!(!lease_owner_is_dead(Some(&a)), "this process is alive");
        assert!(!lease_owner_is_dead(None));
    }

    #[test]
    fn dead_owner_detection_is_conservative() {
        let mine = new_lease_owner();
        let host = mine.split('.').nth(1).unwrap().to_string();
        if !host.starts_with('u') && std::path::Path::new("/proc/self/stat").exists() {
            // a pid that cannot exist on this host
            let gone = format!("nx1.{host}.4294967290.123.{}", uuid::Uuid::new_v4().simple());
            assert!(lease_owner_is_dead(Some(&gone)));
            // pid 1 (alive) with a mismatching start time means a reused pid
            let reused = format!("nx1.{host}.1.999999999999.{}", uuid::Uuid::new_v4().simple());
            assert!(lease_owner_is_dead(Some(&reused)));
        }
        // other hosts and other formats are never dead
        assert!(!lease_owner_is_dead(Some("nx1.otherhost0000000.4294967290.1.abc")));
        assert!(!lease_owner_is_dead(Some("legacy-owner")));
    }
}
