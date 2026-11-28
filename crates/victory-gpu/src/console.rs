//! Which console the title runs on. Titles pick settings (resolution,
//! memory budgets) by it, so the user chooses; Series X unless told.

use std::sync::atomic::{AtomicBool, Ordering};

const GIB: usize = 1 << 30;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Console {
    #[default]
    SeriesX,
    SeriesS,
}

impl Console {
    /// Title memory in bytes: (GPU-optimal, standard). Series X in the
    /// advanced configuration (the title's MicrosoftGame.config asks for
    /// it): 13,312 MiB in all, 10 GiB GPU-optimal and 3 GiB standard. It was
    /// 3.5 GiB standard (13,824 MiB), 512 MiB more than a console gives, and
    /// the title sizes itself from the figure it is told
    /// (`XMemGetWorkingSetStatistics`, asked once at start). Series S has
    /// one range, counted as standard (7,776 MiB, the published
    /// console-mode figure).
    // shortcut: later system updates gave Series S titles more (amount not
    // published here); the title sizes nothing from this figure
    // (it goes by the device type), so update it if a title does.
    pub const fn title_memory(self) -> (usize, usize) {
        match self {
            Console::SeriesX => (10 * GIB, 3 * GIB),
            Console::SeriesS => (0, 7_776 << 20),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Console::SeriesX => "Xbox Series X",
            Console::SeriesS => "Xbox Series S",
        }
    }
}

static SERIES_S: AtomicBool = AtomicBool::new(false);

/// Set before the title starts.
pub fn set(console: Console) {
    SERIES_S.store(console == Console::SeriesS, Ordering::Relaxed);
}

pub fn current() -> Console {
    if SERIES_S.load(Ordering::Relaxed) {
        Console::SeriesS
    } else {
        Console::SeriesX
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_x_gives_the_advanced_title_memory() {
        let (gpu_optimal, standard) = Console::SeriesX.title_memory();
        assert_eq!(gpu_optimal >> 20, 10_240);
        assert_eq!((gpu_optimal + standard) >> 20, 13_312);
    }
}
