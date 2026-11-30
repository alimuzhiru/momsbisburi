//! `victory pipelines`: a shader list (`.vplist`), the recorded draw
//! pipelines of a cache (`VICTORY_PIPELINE_BOOK=1`) in a form that can be
//! passed from one player to another, so that a fresh install's `victory
//! prepare` has pipelines to build in its step 3.
//!
//! A list holds no game content and nothing about the machine it came from:
//! for each pipeline only its key (a hash), the stage and hash of each of its
//! shaders (blake3 of the container: a number, not the container) and its
//! draw state (blend, rasterizer, depth and stencil, formats, topology, the
//! vertex layout with its semantic names). The containers themselves come
//! from the player's own game files: `prepare` finds them there by those
//! hashes after its step 1. Static samplers are not in it at all (they come
//! with each shader's own translation, and their order is the cache's own
//! `static-samplers.txt`), so a list does not depend on any cache's order.
//!
//! The file: `VPLIST\r\n`, the version (u32), the entries (u32), the date
//! (`YYYY-MM-DD`), the body's length unpacked and packed (u32 each), the
//! body's blake3 (16 bytes), then the body, zlib-packed: per entry, sorted by
//! key, a flag byte (1: drawn with, so `prepare` builds it), the entry's
//! length (u32) and the entry in the form `known-pipelines.bin` has it.

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};

const MAGIC: &[u8; 8] = b"VPLIST\r\n";
const VERSION: u32 = 1;
/// Flag: an earlier run drew with it (in `early-pipelines.txt`).
const USED: u8 = 1;
/// What a cache remembers of the lists it took in: their hashes.
const IMPORTED_FILE: &str = "imported-lists.txt";
const EARLY_FILE: &str = "early-pipelines.txt";
/// Stages a pipeline entry may name.
const STAGES: u8 = 8;
/// Numbers in a graphics state (blend, sample mask, rasterizer, depth and
/// stencil, strip cut, topology, targets, depth format, samples).
const STATE_NUMBERS: usize = 120;
/// Longest semantic name taken.
const NAME_MOST: usize = 64;

/// A list: entries by key, with their flags.
#[derive(Default, Clone, PartialEq, Debug)]
pub struct List {
    pub entries: BTreeMap<[u8; 16], (u8, Vec<u8>)>,
    pub date: String,
}

impl List {
    /// Adds `entry` with `flags`; whether it was new. A known one gains the flags.
    fn put(&mut self, flags: u8, entry: Vec<u8>) -> bool {
        let Some(key) = entry.first_chunk::<16>().copied() else { return false };
        match self.entries.get_mut(&key) {
            Some(had) => {
                had.0 |= flags;
                false
            }
            None => {
                self.entries.insert(key, (flags, entry));
                true
            }
        }
    }

    pub fn used(&self) -> usize {
        self.entries.values().filter(|(f, _)| f & USED != 0).count()
    }

    pub fn shaders(&self) -> usize {
        let mut all = HashSet::new();
        for (_, e) in self.entries.values() {
            for (_, hash) in victory_hle::known_pipelines::shaders_of(e) {
                all.insert(hash);
            }
        }
        all.len()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut body = Vec::new();
        for (flags, e) in self.entries.values() {
            body.push(*flags);
            body.extend((e.len() as u32).to_le_bytes());
            body.extend(e);
        }
        let mut packed = vec![0u8; zlib_rs::compress_bound(body.len())];
        let (packed, rc) = zlib_rs::compress_slice(&mut packed, &body, zlib_rs::DeflateConfig::new(9));
        assert_eq!(rc, zlib_rs::ReturnCode::Ok, "packing a list");
        let mut out = MAGIC.to_vec();
        out.extend(VERSION.to_le_bytes());
        out.extend((self.entries.len() as u32).to_le_bytes());
        let mut date = [b'0'; 10];
        if self.date.len() == 10 && is_date(&self.date) {
            date.copy_from_slice(self.date.as_bytes());
        }
        out.extend(date);
        out.extend((body.len() as u32).to_le_bytes());
        out.extend((packed.len() as u32).to_le_bytes());
        out.extend(&blake3::hash(&body).as_bytes()[..16]);
        out.extend(&*packed);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<List> {
        ensure!(bytes.len() >= 50 && bytes.starts_with(MAGIC), "not a shader list (.vplist)");
        let word = |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        let version = word(8);
        ensure!(version == VERSION, "shader list version {version}; this program reads version {VERSION}");
        let count = word(12) as usize;
        let date = String::from_utf8_lossy(&bytes[16..26]).into_owned();
        let (raw, packed) = (word(26) as usize, word(30) as usize);
        ensure!(raw <= 1 << 30, "shader list too large");
        let packed = bytes.get(50..50 + packed).context("shader list cut short")?;
        let mut body = vec![0u8; raw];
        let (got, rc) = zlib_rs::decompress_slice(&mut body, packed, zlib_rs::InflateConfig::default());
        ensure!(rc == zlib_rs::ReturnCode::Ok && got.len() == raw, "shader list damaged");
        ensure!(blake3::hash(&body).as_bytes()[..16] == bytes[34..50], "shader list damaged");
        let mut list = List { date: if is_date(&date) { date } else { String::new() }, ..List::default() };
        let mut at = 0;
        while at < body.len() {
            let flags = body[at];
            let len = body.get(at + 1..at + 5).context("shader list damaged")?;
            let len = u32::from_le_bytes([len[0], len[1], len[2], len[3]]) as usize;
            let entry = body.get(at + 5..at + 5 + len).context("shader list damaged")?;
            at += 5 + len;
            // One that is not plain draw state is left out.
            if check(entry).is_ok() {
                list.put(flags & USED, entry.to_vec());
            }
        }
        ensure!(list.entries.len() <= count, "shader list damaged");
        Ok(list)
    }
}

fn is_date(s: &str) -> bool {
    s.len() == 10 && s.bytes().enumerate().all(|(n, b)| if n == 4 || n == 7 { b == b'-' } else { b.is_ascii_digit() })
}

/// Whether an entry is a pipeline's key, its shaders' stages and hashes and
/// plain draw state, nothing else: what may go into a list.
pub fn check(entry: &[u8]) -> Result<()> {
    let bad = || anyhow::anyhow!("not a pipeline entry");
    let mut rest = entry.get(16..).ok_or_else(bad)?;
    let (&count, after) = rest.split_first().ok_or_else(bad)?;
    rest = after;
    ensure!((1..=5).contains(&count), "a pipeline with {count} shaders");
    for _ in 0..count {
        let (head, after) = rest.split_first_chunk::<33>().ok_or_else(bad)?;
        ensure!(head[0] < STAGES, "unknown stage");
        rest = after;
    }
    let (&graphics, after) = rest.split_first().ok_or_else(bad)?;
    rest = after;
    match graphics {
        0 => {}
        1 => {
            // Depth bounds, two numbers of the rasterizer, the others.
            rest = rest.get(1 + 8 + 4 * STATE_NUMBERS..).ok_or_else(bad)?;
            let (&inputs, after) = rest.split_first().ok_or_else(bad)?;
            rest = after;
            for _ in 0..inputs {
                let (&len, after) = rest.split_first().ok_or_else(bad)?;
                let (name, after) = after.split_at_checked(usize::from(len)).ok_or_else(bad)?;
                ensure!(is_name(name), "a semantic name that is not one");
                rest = after.get(24..).ok_or_else(bad)?;
            }
        }
        _ => bail!("not a pipeline entry"),
    }
    ensure!(rest.is_empty(), "more in an entry than a pipeline");
    Ok(())
}

/// A semantic name: a letter or `_`, then letters, digits and `_`.
fn is_name(name: &[u8]) -> bool {
    !name.is_empty()
        && name.len() <= NAME_MOST
        && (name[0].is_ascii_alphabetic() || name[0] == b'_')
        && name.iter().all(|b| b.is_ascii_alphanumeric() || *b == b'_')
}

/// Today as `YYYY-MM-DD` (UTC).
fn today() -> String {
    let days = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() / 86_400) as i64;
    // Days to a civil date (H. Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

/// The list of the cache in `dir` (its pipelines folder).
pub fn of_cache(dir: &Path) -> List {
    let early = std::fs::read_to_string(dir.join(EARLY_FILE)).unwrap_or_default();
    let early: HashSet<&str> = early.lines().map(str::trim).collect();
    let mut list = List { date: today(), ..List::default() };
    for e in victory_hle::known_pipelines::entries(dir) {
        if check(&e).is_err() {
            continue;
        }
        let key: String = e[..16].iter().map(|b| format!("{b:02x}")).collect();
        list.put(if early.contains(key.as_str()) { USED } else { 0 }, e);
    }
    list
}

/// Takes `list` into the cache in `dir`: the entries it does not have, and
/// those drawn with into its early list. How many entries and early keys it
/// gained.
pub fn into_cache(dir: &Path, list: &List) -> Result<(usize, usize)> {
    std::fs::create_dir_all(dir)?;
    let had: HashSet<String> = victory_hle::known_pipelines::keys(dir).into_iter().collect();
    let hex = |k: &[u8; 16]| k.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let new: Vec<Vec<u8>> =
        list.entries.iter().filter(|(k, _)| !had.contains(&hex(k))).map(|(_, (_, e))| e.clone()).collect();
    victory_hle::known_pipelines::add(dir, &new).context("adding to known-pipelines.bin")?;
    let early_path = dir.join(EARLY_FILE);
    let early = std::fs::read_to_string(&early_path).unwrap_or_default();
    let listed: HashSet<&str> = early.lines().map(str::trim).collect();
    let mut added = String::new();
    let mut gained = 0;
    for (k, (flags, _)) in &list.entries {
        let k = hex(k);
        if flags & USED != 0 && !listed.contains(k.as_str()) {
            added += &k;
            added.push('\n');
            gained += 1;
        }
    }
    if gained > 0 {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&early_path)?;
        if !early.is_empty() && !early.ends_with('\n') {
            f.write_all(b"\n")?;
        }
        f.write_all(added.as_bytes())?;
    }
    Ok((new.len(), gained))
}

pub fn read(path: &Path) -> Result<List> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    List::from_bytes(&bytes).with_context(|| path.display().to_string())
}

/// Lists in the folder `pipelines` beside this program (`starter.vplist`
/// first) that the cache in `dir` has not taken in yet are taken in, once
/// each (by their hash, in `imported-lists.txt`). How many entries and
/// early keys the cache gained.
pub fn import_starters(dir: &Path) -> (usize, usize) {
    let Some(beside) = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.join("pipelines"))) else {
        return (0, 0);
    };
    let mut files: Vec<PathBuf> = std::fs::read_dir(&beside)
        .map(|r| {
            r.filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("vplist")))
                .collect()
        })
        .unwrap_or_default();
    files.sort_by_key(|p| (p.file_name().is_none_or(|n| n != "starter.vplist"), p.clone()));
    let done = std::fs::read_to_string(dir.join(IMPORTED_FILE)).unwrap_or_default();
    let done: HashSet<&str> = done.lines().filter_map(|l| l.split(' ').next()).collect();
    let mut gained = (0, 0);
    for file in files {
        let Ok(bytes) = std::fs::read(&file) else { continue };
        let hash = blake3::hash(&bytes).to_hex()[..32].to_owned();
        if done.contains(hash.as_str()) {
            continue;
        }
        let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        match List::from_bytes(&bytes).and_then(|list| into_cache(dir, &list)) {
            Ok((n, e)) => {
                gained.0 += n;
                gained.1 += e;
                remember(dir, &hash, &name);
            }
            Err(e) => println!("shader list {name} not taken in: {e:#}"),
        }
    }
    gained
}

fn remember(dir: &Path, hash: &str, name: &str) {
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join(IMPORTED_FILE)) {
        let _ = writeln!(f, "{hash} {name}");
    }
}

fn write(path: &Path, list: &List) -> Result<u64> {
    let bytes = list.to_bytes();
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, &bytes).with_context(|| format!("writing {}", path.display()))?;
    Ok(bytes.len() as u64)
}

fn describe(list: &List) -> String {
    format!("{} pipelines ({} drawn with), {} distinct shaders", list.entries.len(), list.used(), list.shaders())
}

pub fn export(out: &Path) -> Result<()> {
    let dir = crate::warm::folder()?;
    let list = of_cache(&dir);
    ensure!(
        !list.entries.is_empty(),
        "no recorded pipelines in {} (play once with VICTORY_PIPELINE_BOOK=1)",
        dir.display()
    );
    let size = write(out, &list)?;
    println!("exported {} to {} ({size} bytes)", describe(&list), out.display());
    println!("entries {}", list.entries.len());
    Ok(())
}

pub fn import(files: &[PathBuf]) -> Result<()> {
    ensure!(!files.is_empty(), "no shader list given");
    let dir = crate::warm::folder()?;
    for file in files {
        let list = read(file)?;
        let (n, e) = into_cache(&dir, &list)?;
        let bytes = std::fs::read(file)?;
        remember(&dir, &blake3::hash(&bytes).to_hex()[..32], &file.file_name().unwrap_or_default().to_string_lossy());
        println!(
            "imported {}: {}; {n} new pipelines, {e} new to build (by victory prepare, step 3)",
            file.file_name().unwrap_or_default().to_string_lossy(),
            describe(&list)
        );
    }
    println!("cache now knows {} pipelines", victory_hle::known_pipelines::count(&dir));
    Ok(())
}

pub fn merge(out: &Path, inputs: &[PathBuf]) -> Result<()> {
    ensure!(!inputs.is_empty(), "no shader list given");
    let mut all = List { date: today(), ..List::default() };
    for file in inputs {
        let list = read(file)?;
        let before = (all.entries.len(), all.used());
        let (len, used) = (list.entries.len(), list.used());
        for (flags, e) in list.entries.into_values() {
            all.put(flags, e);
        }
        println!(
            "{}: {} pipelines ({} drawn with), {} new, {} newly drawn with",
            file.display(),
            len,
            used,
            all.entries.len() - before.0,
            all.used() - before.1
        );
    }
    let size = write(out, &all)?;
    println!("merged {} lists: {} into {} ({size} bytes)", inputs.len(), describe(&all), out.display());
    Ok(())
}

pub fn show(file: &Path) -> Result<()> {
    let list = read(file)?;
    println!("{}: version {VERSION}, made {}, {}", file.display(), list.date, describe(&list));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An entry: two shaders and a graphics state with one vertex element.
    fn entry(key: u8, name: &[u8]) -> Vec<u8> {
        let mut e = vec![key; 16];
        e.push(2);
        for (stage, h) in [(0u8, key), (1, key.wrapping_add(1))] {
            e.push(stage);
            e.extend([h; 32]);
        }
        e.push(1);
        e.push(0);
        e.extend([0u8; 8]);
        e.extend([7u8; 4 * STATE_NUMBERS]);
        e.push(1);
        e.push(name.len() as u8);
        e.extend(name);
        e.extend([3u8; 24]);
        e
    }

    fn list(keys: &[(u8, u8)]) -> List {
        let mut l = List { date: "2026-11-30".into(), ..List::default() };
        for &(k, f) in keys {
            l.put(f, entry(k, b"POSITION"));
        }
        l
    }

    #[test]
    fn a_list_comes_back_as_it_was() {
        let l = list(&[(1, USED), (2, 0), (9, USED)]);
        let bytes = l.to_bytes();
        let back = List::from_bytes(&bytes).unwrap();
        assert_eq!(back, l);
        assert_eq!(back.used(), 2);
        assert_eq!(back.shaders(), 5);
        assert!(List::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut damaged = bytes.clone();
        *damaged.last_mut().unwrap() ^= 0x55;
        assert!(List::from_bytes(&damaged).is_err());
    }

    #[test]
    fn merging_keeps_one_of_each_and_their_flags() {
        let mut a = list(&[(1, 0), (2, USED)]);
        let b = list(&[(1, USED), (3, 0)]);
        let mut new = 0;
        for (f, e) in b.entries.into_values() {
            new += usize::from(a.put(f, e));
        }
        assert_eq!(new, 1);
        assert_eq!(a.entries.len(), 3);
        assert_eq!(a.used(), 2);
    }

    #[test]
    fn only_plain_draw_state_goes_in() {
        assert!(check(&entry(1, b"TEXCOORD")).is_ok());
        assert!(check(&entry(1, b"C:\\Users\\x")).is_err());
        assert!(check(&entry(1, b"")).is_err());
        let mut longer = entry(1, b"COLOR");
        longer.extend(b"DXBC");
        assert!(check(&longer).is_err());
        let mut compute = vec![5u8; 16];
        compute.push(1);
        compute.push(5);
        compute.extend([4u8; 32]);
        compute.push(0);
        assert!(check(&compute).is_ok());
    }

    #[test]
    fn a_list_names_no_path_and_no_machine() {
        let l = list(&[(0x43, USED), (0x5c, 0), (0x3a, 0)]);
        let bytes = l.to_bytes();
        // Header: only the magic, numbers and the date are text.
        assert_eq!(&bytes[16..26], b"2026-11-30");
        let body_text: Vec<String> = List::from_bytes(&bytes)
            .unwrap()
            .entries
            .values()
            .flat_map(|(_, e)| names(e))
            .collect();
        assert!(body_text.iter().all(|n| n == "POSITION"));
        for needle in [&b"Users"[..], b":\\", b"\\\\", b"/home", b".exe"] {
            assert!(!bytes.windows(needle.len()).any(|w| w == needle), "{needle:?}");
        }
    }

    /// The semantic names of an entry with a graphics state.
    fn names(e: &[u8]) -> Vec<String> {
        let count = usize::from(e[16]);
        let mut at = 17 + 33 * count;
        if e[at] == 0 {
            return Vec::new();
        }
        at += 1 + 1 + 8 + 4 * STATE_NUMBERS;
        let n = e[at];
        at += 1;
        let mut all = Vec::new();
        for _ in 0..n {
            let len = usize::from(e[at]);
            all.push(String::from_utf8_lossy(&e[at + 1..at + 1 + len]).into_owned());
            at += 1 + len + 24;
        }
        all
    }

    #[test]
    fn a_cache_takes_a_list_in_once() {
        let dir = std::env::temp_dir().join(format!("victory-vplist-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(EARLY_FILE), "ab").unwrap();
        let l = list(&[(1, USED), (2, 0)]);
        assert_eq!(into_cache(&dir, &l).unwrap(), (2, 1));
        assert_eq!(into_cache(&dir, &l).unwrap(), (0, 0));
        let back = of_cache(&dir);
        assert_eq!(back.entries, l.entries);
        let early = std::fs::read_to_string(dir.join(EARLY_FILE)).unwrap();
        assert_eq!(early, format!("ab\n{}\n", "01".repeat(16)));
        // The shaders named, none held.
        assert_eq!(victory_hle::known_pipelines::missing_shaders(&dir).len(), 3);
        victory_hle::known_pipelines::add_shaders(&dir, &[(0, vec![1, 2, 3])]).unwrap();
        assert_eq!(victory_hle::known_pipelines::missing_shaders(&dir).len(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
