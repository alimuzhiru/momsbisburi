//! Draws, mesh dispatches and dispatches recorded but not run on the host,
//! by kind and reason, in every build: the frame line's "dropped N" says
//! how many, this says which and why, per frame, so a change that makes
//! more of the world draw can be measured from any run's log.
//!
//! The reason a bind or a preparation fails is set by the failing step on
//! the recording thread ([`fail`]); the drop site reads it ([`note`]). The
//! first failure since [`begin`] wins.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

/// Why a command did not run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Why {
    /// A stage of the ray-tracing structure builder, which is off.
    BuilderOff,
    /// Its host pipeline is still being made.
    BeingMade,
    /// No host pipeline: refused by the host, a shader that does not
    /// translate, or no pipeline set.
    NoPipeline,
    /// A descriptor table found no free dynamic slots.
    Tables,
    /// Views it needs could not be made (title memory by address without
    /// a view heap, write marks without their table, a root view table).
    Views,
    /// The pipeline is of another kind (or rectangles it cannot draw).
    Kind,
    /// Indirect arguments outside title buffers, not clamped, no host
    /// signature.
    Arguments,
    /// Switched off on purpose (`VICTORY_MESH_TEST`, skipped shaders,
    /// walks of unbuilt structures).
    Off,
    /// Anything else.
    Other,
}

const WHYS: usize = 9;

impl Why {
    const ALL: [Why; WHYS] = [
        Why::BuilderOff,
        Why::BeingMade,
        Why::NoPipeline,
        Why::Tables,
        Why::Views,
        Why::Kind,
        Why::Arguments,
        Why::Off,
        Why::Other,
    ];

    /// Its name in the log line.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Why::BuilderOff => "ray-tracing builder off",
            Why::BeingMade => "pipeline being made",
            Why::NoPipeline => "no host pipeline",
            Why::Tables => "no free descriptor table slots",
            Why::Views => "views not made",
            Why::Kind => "pipeline of another kind",
            Why::Arguments => "indirect arguments",
            Why::Off => "switched off",
            Why::Other => "other",
        }
    }
}

/// What was dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Kind {
    /// A draw or indexed draw.
    Draw,
    /// A mesh dispatch.
    Mesh,
    /// A compute dispatch.
    Dispatch,
}

const KINDS: usize = 3;
const KIND_NAMES: [&str; KINDS] = ["draws", "mesh draws", "dispatches"];

/// Counts by (indirect, kind, reason).
pub(crate) struct Census {
    counts: [AtomicU64; 2 * KINDS * WHYS],
}

impl Census {
    pub(crate) const fn new() -> Census {
        Census {
            counts: [const { AtomicU64::new(0) }; 2 * KINDS * WHYS],
        }
    }

    fn at(indirect: bool, kind: Kind, why: Why) -> usize {
        (usize::from(indirect) * KINDS + kind as usize) * WHYS + why as usize
    }

    pub(crate) fn add(&self, indirect: bool, kind: Kind, why: Why) {
        self.counts[Self::at(indirect, kind, why)].fetch_add(1, Ordering::Relaxed);
    }

    /// The counts since the last call.
    pub(crate) fn take(&self) -> Counts {
        Counts(std::array::from_fn(|i| self.counts[i].swap(0, Ordering::Relaxed)))
    }
}

/// A taken [`Census`].
pub(crate) struct Counts([u64; 2 * KINDS * WHYS]);

impl Counts {
    pub(crate) fn get(&self, indirect: bool, kind: Kind, why: Why) -> u64 {
        self.0[Census::at(indirect, kind, why)]
    }

    /// Draws and mesh draws dropped: the ones that can be models.
    pub(crate) fn models(&self) -> u64 {
        [false, true]
            .iter()
            .flat_map(|&i| Why::ALL.iter().map(move |&w| (i, w)))
            .map(|(i, w)| self.get(i, Kind::Draw, w) + self.get(i, Kind::Mesh, w))
            .sum()
    }

    /// One log line's text: per frame, by kind (direct, then indirect)
    /// and reason, the reasons with none left out.
    pub(crate) fn line(&self, frames: f64) -> String {
        let frames = frames.max(1.0);
        let mut parts = Vec::new();
        for indirect in [false, true] {
            for (k, kind) in [Kind::Draw, Kind::Mesh, Kind::Dispatch].into_iter().enumerate() {
                let whys: Vec<String> = Why::ALL
                    .iter()
                    .filter_map(|&w| {
                        let n = self.get(indirect, kind, w);
                        (n > 0).then(|| format!("{} {:.1}", w.name(), n as f64 / frames))
                    })
                    .collect();
                if whys.is_empty() {
                    continue;
                }
                parts.push(format!(
                    "{}{}: {}",
                    if indirect { "indirect " } else { "" },
                    KIND_NAMES[k],
                    whys.join(", ")
                ));
            }
        }
        if parts.is_empty() {
            "none".to_owned()
        } else {
            parts.join("; ")
        }
    }
}

static CENSUS: Census = Census::new();

/// Dynamic descriptor slots (`crate::descriptor::host::DYNAMIC`) since the
/// last [`slots_line`]: tables asked for, slots asked for, tables refused,
/// and the most slots in use at once.
pub(crate) static SLOTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A table asked for `n` dynamic slots: refused, or granted with `in_use`
/// slots taken after it.
pub(crate) fn slots_asked(n: u32, granted: Option<u32>) {
    SLOTS[0].fetch_add(1, Ordering::Relaxed);
    SLOTS[1].fetch_add(u64::from(n), Ordering::Relaxed);
    match granted {
        Some(in_use) => {
            SLOTS[3].fetch_max(u64::from(in_use), Ordering::Relaxed);
        }
        None => {
            SLOTS[2].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Descriptor tables holding constant buffers since the last
/// [`slots_line`]: read from the title's own slots (their constant
/// buffers 256-byte aligned on the host, `VICTORY_CBV_IN_PLACE=2`), the
/// same after their dynamic slots were refused (`=1` or `2`), and made
/// afresh because a constant buffer was not aligned or the table lay past
/// the host heap.
pub(crate) static TABLES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(crate) const TABLE_IN_PLACE: usize = 0;
pub(crate) const TABLE_IN_PLACE_REFUSED: usize = 1;
pub(crate) const TABLE_FRESH_UNALIGNED: usize = 2;
pub(crate) const TABLE_FRESH_PAST_HEAP: usize = 3;

pub(crate) fn table(what: usize) {
    TABLES[what].fetch_add(1, Ordering::Relaxed);
}

/// Dynamic slots granted to tables before the first entry their shader
/// reads, since the last [`slots_line`]: what a table made from its first
/// read entry on would save.
pub(crate) static LEADING: AtomicU64 = AtomicU64::new(0);

/// The dynamic slots' text for the log, per frame, and resets the counts.
pub(crate) fn slots_line(frames: f64, of: u32) -> String {
    let frames = frames.max(1.0);
    let [tables, slots, refused, high] = [0, 1, 2, 3].map(|i| SLOTS[i].swap(0, Ordering::Relaxed));
    let [place, after, unaligned, past] = [0, 1, 2, 3].map(|i| TABLES[i].swap(0, Ordering::Relaxed));
    let leading = LEADING.swap(0, Ordering::Relaxed);
    format!(
        "{:.0} tables asked ({:.0} slots, {:.0} of them before a table's first entry read), {:.1} refused, \
         at most {high} of {of} slots in use; \
         tables of constants: {:.0} read in place, {:.1} in place after a refusal, {:.0} made afresh \
         (not aligned), {:.0} made afresh (past the host heap)",
        tables as f64 / frames,
        slots as f64 / frames,
        leading as f64 / frames,
        refused as f64 / frames,
        place as f64 / frames,
        after as f64 / frames,
        unaligned as f64 / frames,
        past as f64 / frames,
    )
}

thread_local! {
    static FAIL: Cell<Option<Why>> = const { Cell::new(None) };
}

/// A command starts on this thread: no failure yet.
pub(crate) fn begin() {
    FAIL.with(|f| f.set(None));
}

/// A step of the current command failed for `why` (the first one counts).
pub(crate) fn fail(why: Why) {
    FAIL.with(|f| {
        if f.get().is_none() {
            f.set(Some(why));
        }
    });
}

/// A command of `kind` was dropped: for `why`, or for what [`fail`] said.
pub(crate) fn note(indirect: bool, kind: Kind, why: Option<Why>) {
    let why = why.or_else(|| FAIL.with(Cell::get)).unwrap_or(Why::Other);
    CENSUS.add(indirect, kind, why);
}

/// The drops since the last call.
pub(crate) fn take() -> Counts {
    CENSUS.take()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_by_kind_and_reason_and_resets() {
        let c = Census::new();
        c.add(false, Kind::Mesh, Why::Tables);
        c.add(false, Kind::Mesh, Why::Tables);
        c.add(true, Kind::Mesh, Why::Tables);
        c.add(false, Kind::Dispatch, Why::BuilderOff);
        c.add(true, Kind::Draw, Why::BeingMade);
        let t = c.take();
        assert_eq!(t.get(false, Kind::Mesh, Why::Tables), 2);
        assert_eq!(t.get(true, Kind::Mesh, Why::Tables), 1);
        assert_eq!(t.get(false, Kind::Dispatch, Why::BuilderOff), 1);
        // Dispatches are not models.
        assert_eq!(t.models(), 4);
        assert_eq!(
            t.line(2.0),
            "mesh draws: no free descriptor table slots 1.0; dispatches: ray-tracing builder off 0.5; \
             indirect draws: pipeline being made 0.5; indirect mesh draws: no free descriptor table slots 0.5"
        );
        assert_eq!(c.take().line(1.0), "none");
    }

    #[test]
    fn the_first_failure_on_the_thread_is_the_reason() {
        begin();
        fail(Why::Tables);
        fail(Why::Views);
        assert_eq!(FAIL.with(Cell::get), Some(Why::Tables));
        begin();
        assert_eq!(FAIL.with(Cell::get), None);
    }
}
